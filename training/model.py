"""Detector model, scoring of files and threshold calibration."""
import os
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import cv2
import numpy as np
import timm
import torch

from data import REAL_FAMILY, fakes, reals
from views import WEB, inference_views, load, whole_count

ROOT = Path(__file__).resolve().parent
PROBE_HEAD = ROOT/'probe_head.pt'      # warm start: a head fitted on the frozen backbone
BACKBONE = 'vit_small_patch16_dinov3.lvd1689m'
IMAGE = {'.png', '.jpg', '.jpeg', '.webp'}
# (logits of all views, number of 'whole' views) -> one score per picture
RULES = {'mean': lambda s, n: float(s.mean()), 'top3': lambda s, n: float(np.sort(s)[-3:].mean()),
         'max': lambda s, n: float(s.max()),
         'squares_mean': lambda s, n: float(s[:n].mean()), 'squares_max': lambda s, n: float(s[:n].max())}
CAL_TRANSFORMS = ('original', 'jpeg60', 'thumb384_jpeg75', 'short512')


def highpass(image):
    """float NCHW in 0..255 -> image minus Gaussian blur (sigma 1), clipped and divided by its own spread.
    Plain tensor arithmetic: a convolution would run in bf16 under autocast and lose the faint trace."""
    kernel = [float(np.exp(-i*i/2)) for i in range(-3, 4)]
    total = sum(kernel)
    blur = image
    for dim in (2, 3):
        pad = (0, 0, 3, 3) if dim == 2 else (3, 3, 0, 0)
        padded = torch.nn.functional.pad(blur, pad, mode='reflect')
        blur = sum(padded.narrow(dim, i, image.shape[dim])*(k/total) for i, k in enumerate(kernel))
    residual = (image-blur).clamp(-12, 12)          # strong edges must not dominate
    return residual/(residual.std((1, 2, 3), keepdim=True)+1)


class SixChannelPatches(torch.nn.Module):
    """Patch embedding of RGB + high-pass. The new half starts at zero, so training starts at the RGB model."""
    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb
        self.residual = torch.nn.Conv2d(3, rgb.out_channels, rgb.kernel_size, rgb.stride, bias=False)
        torch.nn.init.zeros_(self.residual.weight)

    def forward(self, x):
        return self.rgb(x[:, :3])+self.residual(x[:, 3:])


class Detector(torch.nn.Module):
    def __init__(self, pretrained=True, backbone=BACKBONE, residual=False):
        super().__init__()
        self.residual = residual
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=256)
        if residual:
            self.backbone.patch_embed.proj = SixChannelPatches(self.backbone.patch_embed.proj)
        depth = len(self.backbone.blocks)
        self.layers = [depth*i//4-1 for i in (1, 2, 3, 4)]
        dim = self.backbone.embed_dim*(len(self.layers)+1)
        probe = None
        if backbone == BACKBONE:                    # the frozen-backbone probe gives a warm start
            probe = torch.load(PROBE_HEAD, map_location='cpu', weights_only=False)
            assert probe['kind'] == 'mlp' and len(probe['mean']) == dim
        self.register_buffer('feature_mean', probe['mean'].float() if probe else torch.zeros(dim))
        self.register_buffer('feature_std', probe['std'].float() if probe else torch.ones(dim))
        self.head = torch.nn.Sequential(torch.nn.Linear(dim, 512), torch.nn.GELU(), torch.nn.Dropout(.3),
                                        torch.nn.Linear(512, 1))
        if probe:
            self.head.load_state_dict(probe['head'])
        cfg = timm.data.resolve_model_data_config(self.backbone)
        self.register_buffer('mean', torch.tensor(cfg['mean']).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(cfg['std']).view(1, 3, 1, 1), persistent=False)

    def forward(self, batch, patches=False):
        """uint8 NHWC 256px -> logit (positive = AI); with patches=True also the last patch tokens."""
        image = batch.permute(0, 3, 1, 2).float()
        x = (image/255-self.mean)/self.std
        if self.residual:
            x = torch.cat([x, highpass(image)], 1)
        out = self.backbone.forward_intermediates(
            x, indices=self.layers, return_prefix_tokens=True, norm=True, output_fmt='NLC', intermediates_only=True)
        features = torch.cat([prefix[:, 0] for _, prefix in out]+[out[-1][0].mean(1)], 1)
        logit = self.head((features.float()-self.feature_mean)/self.feature_std)[:, 0]
        return (logit, out[-1][0]) if patches else logit


class Files(torch.utils.data.Dataset):
    def __init__(self, paths, transforms):
        self.paths, self.transforms = paths, transforms

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        image = WEB[self.transforms[i % len(self.transforms)]](load(self.paths[i]))
        return torch.from_numpy(inference_views(image)), whole_count(*image.size)


@torch.inference_mode()
def run(model, batch):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model(batch.cuda(non_blocking=True)).float().cpu().numpy()


def score_files(model, paths, transforms=('original',), workers=6):
    """-> {rule: score per file}. File i gets transforms[i % len(transforms)]."""
    loader = torch.utils.data.DataLoader(Files(paths, transforms), batch_size=None, num_workers=workers)
    out = {name: [] for name in RULES}
    pending, whole = [], []

    def flush():
        if pending:
            logits = run(model, torch.cat(pending))
            for part, n in zip(np.split(logits, np.cumsum([len(v) for v in pending])[:-1]), whole):
                for name, rule in RULES.items():
                    out[name].append(rule(part, n))
            pending.clear()
            whole.clear()

    for views, n in loader:
        pending.append(views)
        whole.append(n)
        if sum(len(v) for v in pending) >= 96:
            flush()
    flush()
    return {name: np.array(v) for name, v in out.items()}


def sample(files, n, rng):
    return [files[i] for i in sorted(rng.choice(len(files), min(n, len(files)), replace=False))]


def calibration_set():
    """Files that are used neither for training nor for the exam, labelled with their group."""
    rng = np.random.default_rng(11)
    files, fake, group = [], [], []

    def add(paths, is_fake, name):
        files.extend(paths)
        fake.extend([is_fake]*len(paths))
        group.extend([name]*len(paths))

    for source, paths in reals()['cal'].items():
        add(sample(paths, 250, rng), False, REAL_FAMILY[source])
    for publisher, generators in fakes()['cal'].items():
        per = max(1, 600//len(generators))
        add([p for paths in generators.values() for p in sample(paths, per, rng)], True, publisher)
    return dict(files=files, fake=np.array(fake), group=np.array(group))


def threshold_at(real_scores, rate=.01):
    return float(np.quantile(real_scores, 1-rate, method='higher'))+1e-6


def calibrate(model, cal):
    scores = score_files(model, cal['files'], CAL_TRANSFORMS)
    real_groups = sorted(set(cal['group'][~cal['fake']]))
    fake_groups = sorted(set(cal['group'][cal['fake']]))
    result = {}
    for name in RULES:
        s = scores[name]
        # one threshold for the extension: no family of real pictures may exceed 1% false alarms
        t = max(threshold_at(s[cal['group'] == g]) for g in real_groups)
        detected = {str(g): float(np.mean(s[cal['group'] == g] >= t)) for g in fake_groups}
        result[name] = dict(threshold=t, detection=float(np.mean(list(detected.values()))), detected_by_source=detected,
                            false_alarms={str(g): float(np.mean(s[cal['group'] == g] >= t)) for g in real_groups})
    return result
