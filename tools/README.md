# Tools

Only needed to rebuild the files inside `extension/`.

```bash
npm install                      # ONNX Runtime Web
python export_onnx.py            # training/checkpoint.pt -> extension/model/model.onnx
python setup.py                  # copies the runtime into extension/ort and draws the icons
```

`export_onnx.py` expects the trained checkpoint (a dict with a `model` state dict) at `training/checkpoint.pt`.
