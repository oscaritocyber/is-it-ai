"""Put the generated files into extension/: ONNX Runtime Web, the decision settings and the icons.

    npm install            (in tools, once)
    python export_onnx.py
    python setup.py
"""
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
EXTENSION = BASE/'extension'
DIST = HERE/'node_modules'/'onnxruntime-web'/'dist'


def main():
    ort = EXTENSION/'ort'
    ort.mkdir(parents=True, exist_ok=True)
    shutil.copy(DIST/'ort.webgpu.min.mjs', ort)
    # the loader names the .wasm/.mjs pair it needs
    text = (DIST/'ort.webgpu.min.mjs').read_text(encoding='utf-8', errors='ignore')
    for path in DIST.glob('ort-wasm*'):
        if path.name.rsplit('.', 1)[0]+'.mjs' in text:        # the loader (.mjs) and its .wasm
            shutil.copy(path, ort)
    shutil.copy(HERE/'node_modules'/'onnxruntime-web'/'package.json', ort/'onnxruntime-web.package.json')

    settings = json.loads((EXTENSION/'model'/'detector.json').read_text())
    (EXTENSION/'model').mkdir(exist_ok=True)
    (EXTENSION/'model'/'detector.json').write_text(json.dumps(settings, indent=2))

    icons = EXTENSION/'icons'
    icons.mkdir(exist_ok=True)
    big = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    draw.rounded_rectangle((16, 16, 496, 496), 96, fill=(36, 52, 92, 255))
    draw.ellipse((110, 90, 350, 330), outline='white', width=36)
    draw.line((308, 300, 420, 420), fill='white', width=52)
    for x in range(180, 300, 40):                  # a little pixel grid under the lens
        for y in range(160, 280, 40):
            if (x+y)//40 % 2:
                draw.rectangle((x, y, x+30, y+30), fill=(255, 196, 80, 255))
    for size in (16, 48, 128):
        big.resize((size, size), Image.Resampling.LANCZOS).save(icons/f'{size}.png')
    for path in sorted(p for p in EXTENSION.rglob('*') if p.is_file()):
        print(f'{path.stat().st_size:>10,} {path.relative_to(EXTENSION)}')


if __name__ == '__main__':
    main()
