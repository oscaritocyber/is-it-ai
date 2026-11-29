"""On-the-fly training batches from full-resolution files. Nothing is written to disk.

One dataset item is a whole batch, built by one worker process. Keeps imports light because
every DataLoader worker on Windows is a fresh interpreter.
"""
import math

import numpy as np
import torch
from PIL import Image, ImageOps

from data import Sampler
from views import SIZE, web_view

SEED = 20261126
VIEWS_PER_FILE = 3         # one expensive full-resolution decode feeds three independent views


def native_views(path, rng, count, color=False):
    """Views of one full-resolution file; each gets its own independent web history."""
    with Image.open(path) as source:
        w, h = source.size
        if source.getexif().get(274, 1) >= 5:
            w, h = h, w
        grow = max(1., SIZE/min(w, h))
        w, h = max(w, round(w*grow)), max(h, round(h*grow))     # virtual size of at least 256
        short = min(w, h)
        whole = rng.random() < .5
        plans = []
        for _ in range(count):
            if whole:           # large region, mild aspect change (web pages squash and stretch a little)
                side = short*rng.uniform(.6, 1.)
                aspect = math.exp(rng.uniform(math.log(.7), math.log(1.43)))
                bw, bh = min(w, side*math.sqrt(aspect)), min(h, side/math.sqrt(aspect))
                r = math.exp(rng.uniform(0, math.log(min(3., max(1., min(bw, bh)/SIZE)))))
            else:               # 1:1 pixels of a web copy that is 1x to 4x smaller than the original
                scale = 1. if rng.random() < .4 else math.exp(rng.uniform(0, math.log(min(4., short/SIZE))))
                bw = bh = SIZE*scale
                r = 1.
            x, y = rng.uniform(0, w-bw), rng.uniform(0, h-bh)
            if bw == SIZE and bh == SIZE:
                x, y = int(x), int(y)
            plans.append(((x, y, bw, bh), r))
        # JPEG only: decode already reduced when every region would be shrunk 4x or more anyway
        reduction = min(min(box[2], box[3])/(SIZE*r) for box, r in plans)
        if source.format == 'JPEG' and reduction >= 4:
            factor = 4 if reduction >= 8 else 2
            source.draft('RGB', (source.width//factor, source.height//factor))
        image = ImageOps.exif_transpose(source)
        if 'A' in image.getbands() or 'transparency' in image.info:
            image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image.convert('RGBA'))
        image = image.convert('RGB')
    sx, sy = image.width/w, image.height/h
    return [web_view(image, (x*sx, y*sy, min(bw*sx, image.width-x*sx), min(bh*sy, image.height-y*sy)), r, rng, color)
            for (x, y, bw, bh), r in plans]


class Stream(torch.utils.data.Dataset):
    """Batch i is fully determined by (SEED, i), so a resumed run sees what it would have seen."""
    def __init__(self, batch, start, length, color=False):
        self.color = color
        self.sampler = Sampler()
        self.batch, self.start, self.length = batch, start, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([SEED, self.start+i])
        images = np.empty((self.batch, SIZE, SIZE, 3), np.uint8)
        labels = np.empty(self.batch, np.float32)
        n = failures = 0
        while n < self.batch:
            path, fake = self.sampler.draw(rng)
            try:
                views = native_views(path, rng, min(VIEWS_PER_FILE, self.batch-n), self.color)
            except (OSError, ValueError, SyntaxError) as error:     # a damaged file must not stop a long run
                print(f'unreadable {path}: {error}', flush=True)
                failures += 1
                if failures > 20:
                    raise
                continue
            for view in views:
                images[n], labels[n] = view, fake
                n += 1
        return torch.from_numpy(images), torch.from_numpy(labels)


def _background(_):
    """Data workers yield the CPU to the process that feeds the GPU (Windows below-normal priority)."""
    import ctypes
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def loader(batch, start, length, workers, color=False):
    return torch.utils.data.DataLoader(Stream(batch, start, length, color), batch_size=None, num_workers=workers,
                                       pin_memory=True, persistent_workers=workers > 0,
                                       prefetch_factor=4 if workers else None, worker_init_fn=_background)
