"""Which full-resolution file belongs to train / calibration / exam, and how often each group is drawn.

Reals: reals/<source>/manifest.jsonl.
Fakes: the Rapidata renders plus every fakes/<publisher>/manifest.jsonl (rows: file, width, height, generator).
Splits are deterministic, so adding a source never moves an existing picture to another split.
"""
import hashlib
import json
import math
import os
import re
import sqlite3
from pathlib import Path


BASE = Path(os.environ.get('DATA_ROOT', Path(__file__).resolve().parent/'data'))
HUB = BASE/'rapidata'              # index.sqlite plus images/, see docs/DATA.md
EXTRA_REALS = BASE/'extra_reals'      # optional: more real photographs
REALS = BASE/'reals'
FAKES = BASE/'fakes'
IMAGE = {'.jpg', '.jpeg', '.png', '.webp'}


def rank(key):
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8, person=b'detector5').digest(), 'big')


def natives():
    """Optional extra photographs and Rapidata renders; 5% of file names and of prompts are never trained on."""
    train, val = [[], [], [], []], []
    paths = [p for p in sorted(EXTRA_REALS.rglob('*')) if p.suffix.lower() in IMAGE]
    keys = sorted({p.stem for p in paths}, key=rank)
    chosen = set(keys[:round(.05*len(keys))])
    for p in paths:
        if p.stem in chosen:
            val.append((str(p), 0))
        else:
            train[0].append(str(p))
    with sqlite3.connect((HUB/'index.sqlite').as_uri()+'?mode=ro', uri=True) as db:
        prompts = [r[0] for r in db.execute('select distinct prompt_sha from candidates')]
        held = set(sorted(prompts, key=rank)[:round(.05*len(prompts))])
        models = {}
        for model, key, md in db.execute('select model,prompt_sha,metadata from saved order by model,prompt_sha'):
            path = str(HUB/json.loads(md)['image_path'])
            if key in held:
                val.append((path, 2))
            else:
                models.setdefault(model, []).append(path)
    train[3] = list(models.values())
    return train, val


MAX_PIXELS = 50_000_000                 # larger files only slow the loader down
SPLITS = ('train', 'cal', 'exam')
# share of the real draws
REAL_WEIGHT = dict(vision_whatsapp=.15, extra_reals=.10, megalith=.20, commoncatalog=.18, pd12m=.12, unsplash=.08,
                   wikiart=.12, capturas_web=.05)
REAL_FAMILY = dict(vision_whatsapp='phones', extra_reals='phones', megalith='web', commoncatalog='web', pd12m='web',
                   unsplash='web', wikiart='art_screenshots', capturas_web='art_screenshots')
RAPIDATA_SHARE = .4                     # of the fake draws; other publishers split the rest equally
MODERN = re.compile(r'gpt[ _-]?image[ _-]?2\.[56]|sunburst|flare', re.I)
EXTRA = ('nano_edits', 'gpt_edits')       # ordinary-photo content, used when DINO_EXTRA=1
EXTRA_SHARE = .12                       # of the fake draws, each
MODERN_SHARE = .2                       # of the fake draws, on top of their normal share


def split_of(key):
    """1.5% calibration, 1.5% exam, by a hash of the grouping key."""
    h = rank(key) % 1000
    return 'cal' if h < 15 else 'exam' if h < 30 else 'train'


def manifest(folder):
    path = folder/'manifest.jsonl'
    if not path.exists():
        return
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row['width']*row['height'] <= MAX_PIXELS:
                yield row, str(folder/row['file'])


def reals():
    """-> {split: {source: [paths]}}"""
    out = {s: {} for s in SPLITS}

    def add(split, source, path):
        out[split].setdefault(source, []).append(path)

    for source in REAL_WEIGHT:
        if source == 'extra_reals':
            continue
        rows = sorted(manifest(REALS/source), key=lambda r: r[0]['sha256'])
        if source == 'vision_whatsapp':             # whole phones are held out
            devices = sorted({row['device'] for row, _ in rows}, key=rank)
            held = max(1, round(.1*len(devices)))
            of = {d: 'cal' if i < held else 'exam' if i < 2*held else 'train' for i, d in enumerate(devices)}
            for row, path in rows:
                add(of[row['device']], source, path)
        else:
            for row, path in rows:                  # CommonCatalog: all pictures of an author stay together
                add(split_of(f"{source}:{row.get('author') or row['sha256']}"), source, path)
    train, val = natives()
    if train[0]:
        out['train']['extra_reals'] = train[0]
    if any(kind == 0 for _, kind in val):
        out['cal']['extra_reals'] = [p for p, kind in val if kind == 0]
    return out


def fakes():
    """-> {split: {publisher: {generator: [paths]}}}"""
    out = {s: {} for s in SPLITS}

    def add(split, publisher, generator, path):
        out[split].setdefault(publisher, {}).setdefault(generator, []).append(path)

    _, val = natives()
    held = {p for p, kind in val if kind != 0}      # pictures of held-out prompts
    with sqlite3.connect((HUB/'index.sqlite').as_uri()+'?mode=ro', uri=True) as db:
        for model, meta in db.execute('select model,metadata from saved order by model,prompt_sha'):
            path = str(HUB/json.loads(meta)['image_path'])
            add('cal' if path in held else 'train', 'rapidata', model, path)
    if FAKES.exists():
        for folder in sorted(p for p in FAKES.iterdir() if p.is_dir() and not p.name.startswith('_')):
            if folder.name in EXTRA and os.environ.get('DINO_EXTRA') != '1':
                continue
            for row, path in manifest(folder):
                add(split_of(f"{folder.name}:{row.get('group') or row['sha256']}"), folder.name, row['generator'], path)
    return out


class Sampler:
    """Training draws: class balanced, then source -> (publisher -> generator) -> file."""
    def __init__(self):
        real, fake = reals()['train'], fakes()['train']
        self.real = [real[s] for s in REAL_WEIGHT if s in real]
        self.real_p = [REAL_WEIGHT[s] for s in REAL_WEIGHT if s in real]
        extra = [p for p in fake if p in EXTRA]
        others = [p for p in fake if p != 'rapidata' and p not in EXTRA]
        share = {p: (1-RAPIDATA_SHARE-EXTRA_SHARE*len(extra))/len(others) for p in others}
        share.update({p: EXTRA_SHARE for p in extra})
        share['rapidata'] = RAPIDATA_SHARE if others else 1.
        self.fake, self.fake_p, self.modern = [], [], []
        for publisher, generators in fake.items():
            weight = {g: math.sqrt(len(paths)) for g, paths in generators.items()}
            total = sum(weight.values())
            for generator, paths in generators.items():
                self.fake.append(paths)
                self.fake_p.append(share[publisher]*weight[generator]/total)
                if MODERN.search(generator):
                    self.modern.append(paths)
        self.real_cdf = _cdf(self.real_p)
        self.fake_cdf = _cdf(self.fake_p)

    def draw(self, rng):
        """-> (path, is_fake)"""
        fake = bool(rng.random() < .5)
        if not fake:
            pool = self.real[_pick(self.real_cdf, rng)]
        elif self.modern and rng.random() < MODERN_SHARE:
            pool = self.modern[rng.integers(len(self.modern))]
        else:
            pool = self.fake[_pick(self.fake_cdf, rng)]
        return pool[rng.integers(len(pool))], fake


def _cdf(weights):
    total, acc, out = sum(weights), 0., []
    for w in weights:
        acc += w/total
        out.append(acc)
    return out


def _pick(cdf, rng):
    from bisect import bisect_right
    return min(bisect_right(cdf, rng.random()), len(cdf)-1)


def summary():
    real, fake = reals(), fakes()
    for split in SPLITS:
        print(split, 'real', {k: len(v) for k, v in real[split].items()})
        print(split, 'fake', {p: f'{sum(map(len, g.values()))} from {len(g)} generators' for p, g in fake[split].items()})


if __name__ == '__main__':
    summary()
