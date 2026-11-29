# How it works

```mermaid
flowchart LR
  A[Picture] --> B[Decode: EXIF rotation,<br>transparency over white]
  B --> C[Up to 3 whole squares<br>resized to 256 px]
  B --> D[4 native 1:1 crops<br>if short side ≥ 384]
  C --> E[DINOv3 ViT-S/16 + head]
  D --> E
  E --> F[Mean logit]
  B --> G[2-pixel trace test<br>if short side ≥ 512]
  F --> H{logit ≥ 0.035<br>or trace ≥ 4.886}
  G --> H
```

## Views

- Short side under 256 px: enlarged (bicubic) to 256.
- 1 to 3 squares covering the long side, each resized to 256×256.
- If the short side is at least 384 px: four 256×256 crops at the original pixels.
- No padding, no stretching, no mirroring. At most 7 views.

## Model

`timm/vit_small_patch16_dinov3.lvd1689m` at 256 px. Class tokens of blocks 3, 6, 9, 12 plus the mean of the last
patch tokens → standardise → Linear(1920, 512) → GELU → Linear(512, 1).

## The 2-pixel trace

Some generator outputs carry a faint pattern that repeats every two pixels. The test takes up to four 512×512
crops, removes low frequencies, averages the power spectra and measures how far the horizontal and vertical
Nyquist points stand above their neighbourhood. Resizing or recompression usually destroys it, so it only adds
detections on untouched files. It was designed while looking at development data.

## Calibration

Thresholds were chosen on a development set (half of MNW and WasItAIGenerated plus held-aside real pictures)
for 1 % total false alarms, 0.25 points of it given to the trace test. On the exam the real rate was 2.56 %.
Without the trace test the model threshold is −0.132.

## In the browser

Manifest V3. The model is exported to ONNX (opset 17) and runs with ONNX Runtime Web on WebGPU, or on
multithreaded WebAssembly. The Python preprocessing is reimplemented in JavaScript, including Pillow's
antialiased bicubic resize: on 45 test pictures the views match byte for byte. Scores on WebGPU differ from
PyTorch by at most 0.09 logits, with no decision changed.
