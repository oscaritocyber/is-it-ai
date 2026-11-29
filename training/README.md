# Training

Research code, as used on Windows with an RTX 3060 laptop (6 GB) and 32 GB of RAM, cleaned of local paths.
For the public sources, the data split was checked to be identical to the original one; a full training run has **not** been
repeated from this copy.

```bash
pip install torch timm numpy pillow opencv-python pyarrow huggingface_hub requests
python download_reals.py megalith        # one process per source, see docs/DATA.md
python download_fakes.py openfake_core
python train.py --no-compile             # same command resumes
```

- `data.py`: which file is for training, calibration or exam, and how often each group is drawn.
- `views.py`: training augmentation and inference views.
- `stream.py`: batches built on the fly from full-resolution files.
- `model.py`: the detector and threshold calibration.
- `probe_head.pt`: warm start, a head fitted on the frozen DINOv3 backbone.

Output goes to `runs/main/`. `torch.compile` (default, without `--no-compile`) needs a C++ compiler.
`data.py` expects every source folder and the Rapidata index described in `docs/DATA.md`.
