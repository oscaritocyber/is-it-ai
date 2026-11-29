"""Fine-tune ViT-S/16 DINOv3 + classifier (no teacher), compiled, with on-the-fly data.

    python -u train.py --preflight     # benchmarks, writes no results
    python -u train.py                 # train; same command resumes
Only metrics.jsonl, config.json, last.pt and best.pt are written (checkpoints are overwritten).
"""
# Heavy imports live inside main(): DataLoader workers re-import this file.
import argparse
import json
import math
import time

BATCH, ACCUM = 64, 2


def parameter_groups(model, config):
    """Layer-wise decay: the earlier the layer, the smaller its learning rate."""
    depth = len(model.backbone.blocks)
    groups = {}
    for name, p in model.named_parameters():
        # the new high-pass weights start at zero: at the first layer's tiny rate they would never move
        head = name.startswith('head.') or '.proj.residual.' in name
        if head:
            lr = config['head_lr']
        else:
            parts = name.split('.')
            layer = int(parts[2])+1 if parts[1] == 'blocks' else (depth+1 if parts[1].startswith('norm') else 0)
            lr = config['backbone_lr']*config['layer_decay']**(depth+1-layer)
        decay = 0. if p.ndim <= 1 or 'token' in name or 'pos_embed' in name else config['weight_decay']
        groups.setdefault((head, lr, decay), []).append(p)
    return [dict(params=ps, lr=lr, base_lr=lr, weight_decay=wd, head=head) for (head, lr, wd), ps in groups.items()]


def factor(step, config):
    if step <= config['warmup_steps']:
        return step/config['warmup_steps']
    t = (step-config['warmup_steps'])/max(1, config['max_steps']-config['warmup_steps'])
    return .05+.95*.5*(1+math.cos(math.pi*min(1, t)))


def mix_pictures(x, y, probability=.5):
    """Paste a random rectangle of another picture of the batch. -> x, per-pixel AI mask, which images stay pure."""
    import torch
    n, side = len(x), x.shape[1]
    other = torch.randperm(n, device=x.device)
    area = torch.empty(n, device=x.device).uniform_(.1, .6)
    aspect = torch.empty(n, device=x.device).uniform_(-.7, .7).exp()
    w = (area*aspect).sqrt().clamp(max=1)*side
    h = (area/aspect).sqrt().clamp(max=1)*side
    left = torch.rand(n, device=x.device)*(side-w)
    top = torch.rand(n, device=x.device)*(side-h)
    axis = torch.arange(side, device=x.device)+.5
    inside = (((axis[None] >= top[:, None]) & (axis[None] < (top+h)[:, None]))[:, :, None]
              & ((axis[None] >= left[:, None]) & (axis[None] < (left+w)[:, None]))[:, None, :])
    inside &= (torch.rand(n, device=x.device) < probability)[:, None, None]
    mixed = torch.where(inside[..., None], x[other], x)
    mask = torch.where(inside, y[other][:, None, None], y[:, None, None])
    pure = ~(inside.any(2).any(1) & (y[other] != y))
    return mixed, mask, pure


def load_compiler_environment():
    """torch.compile needs cl.exe; import the Build Tools variables into this process if absent."""
    import os
    import shutil
    import subprocess
    if shutil.which('cl'):
        return
    script = r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
    output = subprocess.run(f'"{script}" >nul && set', shell=True, capture_output=True, text=True,
                            errors='replace', check=True).stdout
    for line in output.splitlines():
        key, separator, value = line.partition('=')
        if separator and key:
            os.environ[key] = value
    if not shutil.which('cl'):
        raise RuntimeError('cl.exe still not found; run with --no-compile')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--workers', type=int, default=19)
    parser.add_argument('--no-compile', action='store_true')
    parser.add_argument('--run', default='main', help='folder under runs/')
    parser.add_argument('--stop', type=int, default=0, help='stop here, keeping the learning-rate schedule')
    parser.add_argument('--extra', action='store_true', help='also train on the ordinary-photo fakes')
    parser.add_argument('--mix', action='store_true', help='cut-and-paste plus patch localisation loss')
    parser.add_argument('--color', action='store_true', help='colour jitter')
    parser.add_argument('--backbone', default='')
    parser.add_argument('--residual', action='store_true', help='6-channel input: RGB plus high-pass residual')
    args = parser.parse_args()
    import os
    os.environ['DINO_EXTRA'] = '1' if args.extra else '0'

    if not args.no_compile:
        load_compiler_environment()
    import runtime                                  # local compiler caches; must precede torch use
    import torch
    import torch.nn.functional as F
    import data as dino_data
    import model as detector
    import stream as dino_stream
    from model import Detector, RULES, calibrate, calibration_set
    RUN_DIR = detector.ROOT/'runs'/args.run
    backbone = args.backbone or detector.BACKBONE

    config = dict(max_steps=args.steps, warmup_steps=500, head_only_steps=300, backbone_lr=2e-5, head_lr=2e-4,
                  layer_decay=.75, weight_decay=.05, ema_decay=.999, batch=BATCH, accum=ACCUM,
                  modern_share=dino_data.MODERN_SHARE,
                  seed=dino_stream.SEED, pipeline='full_resolution_files')
    for key, value in (('extra', args.extra), ('mix', args.mix), ('color', args.color), ('backbone', args.backbone),
                       ('residual', args.residual)):
        if value:                                   # absent means off: older runs keep resuming
            config[key] = value
    runtime.configure(dino_stream.SEED)
    import ctypes                                   # keep Windows awake while this process lives
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.set_num_threads(2)
    model = Detector(backbone=backbone, residual=args.residual).cuda().train()
    patch_head = torch.nn.Linear(model.backbone.embed_dim, 1).cuda() if args.mix else None
    groups = parameter_groups(model, config)
    if args.mix:                                    # training only, never part of the detector
        groups.append(dict(params=list(patch_head.parameters()), lr=config['head_lr'], base_lr=config['head_lr'],
                           weight_decay=config['weight_decay'], head=True))
    optimizer = torch.optim.AdamW(groups, fused=True)
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    ema_keys = [k for k, v in ema.items() if v.is_floating_point()]
    start, best = 0, -1.
    last = RUN_DIR/'last.pt'
    if last.exists() and not args.preflight:
        ck = torch.load(last, map_location='cpu', weights_only=False)
        assert ck['config'] == config, 'Different settings from the saved run'
        model.load_state_dict(ck['model'])
        if args.mix:
            patch_head.load_state_dict(ck['patch_head'])
        optimizer.load_state_dict(ck['optimizer'])
        ema = {k: v.cuda() for k, v in ck['ema'].items()}
        start, best = ck['step'], ck['best']
        del ck
    if not args.preflight:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        (RUN_DIR/'config.json').write_text(json.dumps(config, indent=2))
    if backbone != detector.BACKBONE and not last.exists():     # no frozen probe: standardise from data
        features = []
        hook = model.head.register_forward_pre_hook(lambda _, inputs: features.append(inputs[0].float().cpu()))
        model.eval()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for x, _ in dino_stream.loader(BATCH, 10**7, 40, 8):
                model(x.cuda())
        model.train()
        hook.remove()
        features = torch.cat(features)
        model.feature_mean.copy_(features.mean(0))
        model.feature_std.copy_(features.std(0)+1e-4)
        ema = {k: v.clone() for k, v in model.state_dict().items()}
        del features
    compiled = model if args.no_compile else runtime.compile_model(model)
    live = model.state_dict()                       # same tensors the optimizer updates

    def report(**fields):
        line = json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), **fields))
        print(line, flush=True)
        if not args.preflight:
            with (RUN_DIR/'metrics.jsonl').open('a') as f:
                print(line, file=f)

    def save(path, **fields):
        temp = path.with_suffix('.tmp')
        torch.save(fields, temp)
        temp.replace(path)

    def train_step(step, batches):
        """One optimizer update; returns (loss tensor, seconds spent waiting for data)."""
        scale = factor(step, config)
        head_only = not args.preflight and step <= config['head_only_steps']
        for group in optimizer.param_groups:        # lr 0 instead of requires_grad: no recompilation
            group['lr'] = 0. if head_only and not group['head'] else group['base_lr']*scale
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device='cuda')
        waited = 0.
        for _ in range(ACCUM):
            clock = time.perf_counter()
            x, y = next(batches)
            waited += time.perf_counter()-clock
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            if args.mix:
                x, mask, pure = mix_pictures(x, y)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logit, tokens = compiled(x, patches=True)
                    local = patch_head(tokens)[..., 0]
                grid = F.avg_pool2d(mask[:, None], 16).flatten(1)    # AI share of every patch
                image = F.binary_cross_entropy_with_logits(logit.float(), y, reduction='none')
                loss = (image*pure).sum()/pure.sum().clamp(min=1)
                loss = loss+F.binary_cross_entropy_with_logits(local.float(), grid)
            else:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logit = compiled(x)
                loss = F.binary_cross_entropy_with_logits(logit.float(), y)
            (loss/ACCUM).backward()
            total += loss.detach()/ACCUM
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        decay = min(config['ema_decay'], step/(step+10))
        with torch.no_grad():
            torch._foreach_lerp_([ema[k] for k in ema_keys], [live[k] for k in ema_keys], 1-decay)
        return total, waited

    if args.preflight:
        def repeat(batch):
            while True:
                yield batch

        def timed(first, count, batches):
            torch.cuda.synchronize()
            clock, waited = time.perf_counter(), 0.
            for step in range(first, first+count):
                waited += train_step(step, batches)[1]
            torch.cuda.synchronize()
            return (time.perf_counter()-clock)/count, waited/count

        data = dino_stream.loader(BATCH, 0, 100000, args.workers, args.color)
        clock = time.perf_counter()
        stream = iter(data)
        fixed = next(stream)
        print(f'first batch after {time.perf_counter()-clock:.1f}s ({args.workers} workers)', flush=True)
        clock = time.perf_counter()
        timed(1, 5, repeat(fixed))
        print(f'compile + first 5 steps: {time.perf_counter()-clock:.1f}s', flush=True)
        gpu, _ = timed(6, 40, repeat(fixed))
        print(f'GPU only (fixed batch): {gpu:.3f} s/step = {BATCH*ACCUM/gpu:.0f} img/s', flush=True)
        for _ in range(40):                          # let the workers reach steady state
            next(stream)
        clock = time.perf_counter()
        for _ in range(120):
            next(stream)
        rate = 120*BATCH/(time.perf_counter()-clock)
        print(f'loader only: {rate:.0f} img/s', flush=True)
        timed(46, 20, stream)
        full, waited = timed(66, 150, stream)
        print(f'real training: {full:.3f} s/step = {BATCH*ACCUM/full:.0f} img/s, waiting for data {waited/full:.1%}', flush=True)
        print(f'peak CUDA {torch.cuda.max_memory_allocated()/2**30:.2f} GiB; 20000 steps = {20000*full/3600:.1f} h plus validations')
        return

    per_step = BATCH*ACCUM
    stop = args.stop or args.steps
    stream = iter(dino_stream.loader(BATCH, start*ACCUM, (stop-start)*ACCUM, args.workers, args.color))
    cal = calibration_set()
    report(event='start', start_step=start, workers=args.workers, compiled=not args.no_compile, **config)
    clock, waited, since = time.perf_counter(), 0., start
    for step in range(start+1, stop+1):
        total, wait = train_step(step, stream)
        waited += wait
        if step % 100 == 0 or step <= start+3:
            elapsed = time.perf_counter()-clock
            report(event='train', step=step, loss=total.item(), lr_scale=factor(step, config),
                   img_s=round((step-since)*per_step/elapsed, 1), data_wait=round(waited/elapsed, 3))
            clock, waited, since = time.perf_counter(), 0., step
        if step % 1000 == 0 or step == stop:
            backup = {k: v.clone() for k, v in live.items()}
            model.load_state_dict(ema)
            model.eval()
            result = calibrate(model, cal)
            rule = max(RULES, key=lambda r: result[r]['detection'])
            score = result[rule]['detection']
            report(event='validation', step=step, rule=rule, score=score, **result[rule])
            if score > best:
                best = score
                save(RUN_DIR/'best.pt', step=step, model=ema, rule=rule, calibration=result, config=config)
            model.load_state_dict(backup)
            model.train()
            save(last, step=step, model=live, ema=ema, patch_head=patch_head.state_dict() if args.mix else None, optimizer=optimizer.state_dict(), config=config, best=best)
            clock, waited, since = time.perf_counter(), 0., step


if __name__ == '__main__':
    main()
