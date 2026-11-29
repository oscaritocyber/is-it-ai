"""Grade the detector on your own folders of pictures.

    python evaluate.py --model ../extension/model --ai FOLDER... --real FOLDER...
        [--transform original|jpeg_q60|short_side_512]

Prints, per folder, the share of pictures flagged as AI: detection for --ai, false alarms for --real.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image

from spectral import peak_strength

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'training'))
from views import inference_views, load

IMAGE = {'.png', '.jpg', '.jpeg', '.webp'}


def jpeg_q60(image):
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=60)
    return Image.open(io.BytesIO(buffer.getvalue())).convert('RGB')


def short_side_512(image):
    scale = min(1., 512/min(image.size))
    return image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.LANCZOS)


TRANSFORMS = {'original': lambda image: image, 'jpeg_q60': jpeg_q60, 'short_side_512': short_side_512}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=str(Path(__file__).resolve().parent.parent/'extension'/'model'))
    parser.add_argument('--ai', nargs='*', default=[])
    parser.add_argument('--real', nargs='*', default=[])
    parser.add_argument('--transform', choices=TRANSFORMS, default='original')
    args = parser.parse_args()
    folder = Path(args.model)
    settings = json.loads((folder/'detector.json').read_text())
    providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider')
                 if p in onnxruntime.get_available_providers()]
    session = onnxruntime.InferenceSession(str(folder/'model.onnx'), providers=providers)

    for label, folders in (('AI detected', args.ai), ('false alarms', args.real)):
        for name in folders:
            flags = []
            for path in sorted(p for p in Path(name).rglob('*') if p.suffix.lower() in IMAGE):
                image = TRANSFORMS[args.transform](load(path))
                score = session.run(None, {'views': inference_views(image)})[0].mean()
                peak = peak_strength(image)
                flags.append(score >= settings['model_threshold']
                             or (peak is not None and peak >= settings['peak_threshold']))
            share = f'{np.mean(flags):.1%}' if flags else 'no pictures'
            print(f'{label:13s} {share:>7s}  n={len(flags):<6d} {name}')


if __name__ == '__main__':
    main()
