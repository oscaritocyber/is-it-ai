"""training/checkpoint.pt -> extension/model/model.onnx, checked against PyTorch.

Input: uint8 (n, 256, 256, 3) RGB views. Output: float (n,) logits, positive-ish = AI (see detector.json).
"""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE/'training'))
import model as e

import numpy as np
import onnxruntime
import torch

OUT = BASE/'extension'/'model'


def main():
    ck = torch.load(BASE/'training'/'checkpoint.pt', map_location='cpu', weights_only=False)
    model = e.Detector().eval()
    model.load_state_dict(ck['model'])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'model.onnx'
    rng = np.random.default_rng(0)
    example = torch.from_numpy(rng.integers(0, 256, (2, 256, 256, 3), np.uint8))
    torch.onnx.export(model, (example,), str(path), input_names=['views'], output_names=['logits'],
                      dynamic_axes={'views': {0: 'n'}, 'logits': {0: 'n'}}, opset_version=17, dynamo=False)
    session = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    for n in (1, 7):                        # the batch size must really be free
        batch = rng.integers(0, 256, (n, 256, 256, 3), np.uint8)
        with torch.inference_mode():
            expected = model(torch.from_numpy(batch)).numpy()
        got = session.run(None, {'views': batch})[0]
        print(f'n={n}: max |onnx - torch| = {np.abs(got-expected).max():.2e}')
    print(f'{path} {path.stat().st_size/2**20:.1f} MB')


if __name__ == '__main__':
    main()
