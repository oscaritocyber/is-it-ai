"""256x256 input pipeline. Nothing is ever padded or stretched to fit; every class gets identical processing.

Inference (what the extension must reproduce):
  * 'whole' views: up to 3 squares covering the long axis, each resized to 256;
  * 'native' views: up to 4 crops of 256x256 at 1:1 pixels (only if the short side is >= 384).
"""
import io
import math

import numpy as np
from PIL import Image, ImageFilter, ImageOps

Image.MAX_IMAGE_PIXELS = None
SIZE = 256
FILTERS = (Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BOX)


def load(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if 'A' in image.getbands() or 'transparency' in image.info:
            image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image.convert('RGBA'))
        return image.convert('RGB')


def recompress(image, fmt, quality):
    buffer = io.BytesIO()
    image.save(buffer, fmt, quality=int(quality))
    return Image.open(io.BytesIO(buffer.getvalue())).convert('RGB')


def at_least(image, side=SIZE):
    w, h = image.size
    if min(w, h) >= side:
        return image
    scale = side/min(w, h)
    return image.resize((max(side, round(w*scale)), max(side, round(h*scale))), Image.Resampling.BICUBIC)


def whole_count(w, h):
    """How many of the inference views are 'whole' views (they come first)."""
    grow = max(1., SIZE/min(w, h))
    w, h = max(SIZE, round(w*grow)), max(SIZE, round(h*grow))
    return max(1, min(3, math.ceil(max(w, h)/min(w, h)-.15)))


def inference_views(image):
    """-> uint8 array (n, 256, 256, 3). Deterministic."""
    image = at_least(image)
    w, h = image.size
    side = min(w, h)
    count = whole_count(w, h)
    views = []
    for i in range(count):
        offset = round((max(w, h)-side)*(i/(count-1) if count > 1 else .5))
        x, y = (offset, 0) if w >= h else (0, offset)
        views.append(image.resize((SIZE, SIZE), Image.Resampling.BICUBIC, box=(x, y, x+side, y+side)))
    if side >= 384:
        for fx, fy in ((.3, .3), (.7, .3), (.3, .7), (.7, .7)):
            x, y = round((w-SIZE)*fx), round((h-SIZE)*fy)
            views.append(image.crop((x, y, x+SIZE, y+SIZE)))
    return np.stack([np.asarray(v) for v in views])


# Reformatting a web page or CDN may apply to a picture. Used by the exam, never by training directly.
def _short(image, side):
    w, h = image.size
    scale = min(1., side/min(w, h))
    return image.resize((round(w*scale), round(h*scale)), Image.Resampling.LANCZOS)


def _crop_aspect(image, aspect):
    w, h = image.size
    if w/h > aspect:
        nw = round(h*aspect)
        return image.crop(((w-nw)//2, 0, (w-nw)//2+nw, h))
    nh = round(w/aspect)
    return image.crop((0, (h-nh)//2, w, (h-nh)//2+nh))


WEB = {
    'original': lambda im: im,
    'jpeg60': lambda im: recompress(im, 'JPEG', 60),
    'webp60': lambda im: recompress(im, 'WEBP', 60),
    'short512': lambda im: _short(im, 512),
    'thumb384_jpeg75': lambda im: recompress(_short(im, 384), 'JPEG', 75),
    'crop_9_20': lambda im: _crop_aspect(im, .45),
    'squashed_x0.75': lambda im: im.resize((im.width, round(im.height*.75)), Image.Resampling.BILINEAR),
}


def _filter(rng):
    return FILTERS[rng.integers(4)]


def _compress(image, rng):
    fmt = 'JPEG' if rng.random() < .65 else 'WEBP'
    buffer = io.BytesIO()
    options = {} if fmt == 'JPEG' else {'method': 0}
    image.save(buffer, fmt, quality=int(rng.integers(35, 96)), **options)
    return Image.open(io.BytesIO(buffer.getvalue())).convert('RGB')


def _rescale_and_back(image, low, high, rng):
    w, h = image.size
    scale = math.exp(rng.uniform(math.log(low), math.log(high)))
    other = image.resize((max(8, round(w*scale)), max(8, round(h*scale))), _filter(rng))
    if rng.random() < .5:
        other = _compress(other, rng)
    return other.resize((w, h), _filter(rng))


def _recolor(image, rng):
    """Brightness, contrast, saturation and colour cast: tone must not tell the classes apart."""
    x = np.asarray(image, np.float32)
    x = x*(rng.uniform(.9, 1.1, 3)*rng.uniform(.8, 1.2)).astype(np.float32)
    luma = x @ np.array([.299, .587, .114], np.float32)
    saturation = 0. if rng.random() < .05 else rng.uniform(.6, 1.45)
    x = luma[..., None]+(x-luma[..., None])*np.float32(saturation)
    x = (x-128)*np.float32(rng.uniform(.75, 1.3))+128
    x = 255*np.clip(x/255, 0, 1)**np.float32(math.exp(rng.uniform(-.25, .25)))
    return Image.fromarray(x.round().astype(np.uint8))


def web_view(source, box, r, rng, color=False):
    """One 256px training view of region `box` = (x, y, w, h), as an extension would see it after a web history.

    r is the number of web-image pixels per view pixel (1 = native 1:1 view). The region is first brought to
    web resolution with a margin (so compression grids fall anywhere), processed, and only then turned into the
    view with a plain resize, in the order of: publish/resize/compress -> browser -> extension crop.
    """
    x, y, bw, bh = box
    side = max(SIZE, round(SIZE*r))
    px, py = bw/side, bh/side                      # source pixels per web pixel
    left = min(int(rng.integers(0, 16)), int(x/px))
    top = min(int(rng.integers(0, 16)), int(y/py))
    right = max(0, min(8, int((source.width-x-bw)/px)))
    bottom = max(0, min(8, int((source.height-y-bh)/py)))
    outer = (max(0., x-left*px), max(0., y-top*py),
             min(source.width, x+bw+right*px), min(source.height, y+bh+bottom*py))
    size = (left+side+right, top+side+bottom)
    if abs(px-1) < 1e-6 and abs(py-1) < 1e-6 and all(float(v).is_integer() for v in outer):
        web = source.crop(tuple(int(v) for v in outer))
        size = web.size
    else:
        web = source.resize(size, _filter(rng), box=outer)
    if color and rng.random() < .8:
        web = _recolor(web, rng)
    if rng.random() < .25:                          # an earlier upload at another size
        web = _rescale_and_back(web, .6, 1.6, rng)
    if rng.random() < .12:                          # a small copy enlarged again by a page or CDN
        web = _rescale_and_back(web, .4, .8, rng)
    if rng.random() < .1:
        if rng.random() < .5:
            web = web.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.)))
        else:
            web = web.filter(ImageFilter.UnsharpMask(radius=1, percent=int(rng.integers(40, 140))))
    for probability in (.8, .15):
        if rng.random() < probability:
            web = _compress(web, rng)
    inner = (left, top, min(size[0], left+side), min(size[1], top+side))
    if inner[2]-inner[0] == SIZE and inner[3]-inner[1] == SIZE:
        view = web.crop(inner)
    else:
        view = web.resize((SIZE, SIZE), _filter(rng), box=inner)
    if rng.random() < .5:
        view = view.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return np.array(view)
