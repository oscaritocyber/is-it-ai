# Is It AI?

**Catch GPT Image 2.5 right in your browser. No cloud. No uploads. No account.**

A browser extension that tells you whether a picture looks AI-generated. Right-click, get an answer, and the
picture never leaves your computer. Open code, open weights, non-commercial project. Built with DINOv3.

<img src="docs/screenshot.png" width="360" alt="The extension flagging a GPT Image 2.5 picture">

[Model on Hugging Face](https://huggingface.co/oscaritocyber/is-it-ai) ·
[How it works](docs/ARCHITECTURE.md) · [Data](docs/DATA.md) · [Experiments](docs/EXPERIMENTS.md)

> [!IMPORTANT]
> **Disclaimer: our model is based on DINOv3, and the DINOv3 License applies to it.**
> It is a fine-tuned version of Meta's DINOv3 ViT-S/16. By downloading or using the model weights you accept
> the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/). This project is **non-commercial**.

## Why it is worth a try

| | |
|---|---|
| **Current generators** | **99 %** of 843 fully generated GPT Image 2.5 pictures from four collections never used for training (lowest: 90 %, the smallest one) |
| **Not only GPT** | Nano Banana Pro **93 – 98 %**, Midjourney, Qwen Image, FLUX 3, Grok Imagine and more at **100 %** on small tests ([details](#not-only-gpt-image-nano-banana-and-the-rest)) |
| **Survives the web** | Still **99 %** on those after JPEG quality 60, and **98.7 %** after shrinking to 512 px |
| **Easy on your phone photos** | **0 false alarms** in 300 WhatsApp photos from phones never seen in training |
| **Private** | The whole analysis runs on your machine. The only request is fetching the picture you right-clicked |
| **Small** | ViT-S, 22.6 M parameters, 11.2 GFLOPs per 256×256 view |
| **Fast** | About 0.35 s per picture on a laptop RTX 3060, about 1 s on its CPU (i7-12700H, 8 threads) |
| **Two detectors, one verdict** | A fine-tuned DINOv3 model plus a forensic test for a 2-pixel periodic trace |

It can be wrong. Read [what it cannot do](#what-it-cannot-do) before trusting an answer.

## Install (Chrome or Edge 116+)

1. Download `is-it-ai-extension-0.2.0.zip` from [Releases](../../releases) and unzip it.
   (The model and the WebAssembly runtime are too big for the source tree, so only the ZIP is complete.)
2. Open `chrome://extensions`, turn on **Developer mode**.
3. **Load unpacked** → choose the unzipped `extension` folder.

Then right-click any picture → **Is It AI? Analyze this image**. Or click the icon and drop or paste a file.

## Benchmarks

Share of pictures flagged. Decision thresholds were fixed on a separate development set before the exam.

### AI pictures from collections never trained on (higher is better)

| Collection | Pictures | Untouched | JPEG q60 | Short side 512 |
|---|---:|---:|---:|---:|
| GPT Image 2.5, [bigr.cz benchmark](https://bigr.cz/gpt-image-2-5-benchmark/) | 300 | 99.7 | 99.3 | 99.3 |
| GPT Image 2.5, WonderLines colouring sheets | 400 | 100 | 100 | 100 |
| GPT Image 2.5, SynthID research set | 20 | 90.0 | 90.0 | 90.0 |
| GPT Image 2.5, MNW generated ¹ | 123 | 96.7 | 96.7 | 94.3 |
| GPT Image 2.5, MNW **inpainted** ¹ | 117 | **76.9** | **29.1** | **34.2** |
| OpenFake Reddit "in the wild" ² | 387 | 95.3 | 94.3 | 96.9 |
| WasItAIGenerated, originals ¹ | 128 | 85.9 | 85.9 | 85.9 |
| WasItAIGenerated, WhatsApp copies ¹ | 128 | 86.7 | 79.7 | 85.9 |

### Real pictures wrongly flagged (lower is better)

| Collection | Pictures | Untouched | JPEG q60 | Short side 512 |
|---|---:|---:|---:|---:|
| Phone photos | 500 | 0.2 | 0.2 | 0.4 |
| WhatsApp photos, unseen phones | 300 | 0.0 | 0.0 | 0.3 |
| Galaxy S21 originals | 200 | 1.5 | 0.0 | 0.0 |
| Web photos (held out) | 300 | 1.7 | 3.0 | 2.3 |
| Art and screenshots (held out) | 200 | 0.5 | 0.5 | 1.5 |
| WasItAIGenerated, originals ¹ | 240 | 5.0 | 2.5 | 5.4 |
| OpenFake Reddit "in the wild" ² | 294 | **7.5** | 4.4 | **11.6** |

¹ Half of this benchmark was used to set thresholds; the numbers are for the other half.
² Same publisher as some training data, different split.

Over **all** real pictures of the exam the false-alarm rate is 2.56 % (target was 1 %). The complete exam,
including held-out pictures from the training sources, is in [`evaluation/results.json`](evaluation/results.json).
We have not compared it with other detectors.

Grade it on your own folders:

Get `model.onnx` from [Hugging Face](https://huggingface.co/oscaritocyber/is-it-ai) into `extension/model/`, then:

```bash
cd evaluation
pip install onnxruntime numpy pillow opencv-python
python evaluate.py --ai my_ai_pictures --real my_photos
```

## Not only GPT Image: Nano Banana and the rest

Percentage detected on the [WasItAIGenerated](https://huggingface.co/datasets/wasitaigeneratedcom/frontier-image-video-bench-2026-10)
frontier benchmark, **never trained on**. Each picture was tested as the original and as three social-media
copies. Listed: the generators it handles best. These are **small samples** (3 to 14 pictures per generator):
read them as a hint, not a measurement.

| Generator | Pictures | Untouched | JPEG q60 | Short side 512 |
|---|---:|---:|---:|---:|
| Nano Banana Pro | 14 | 92.9 | 87.5 | 92.9 |
| Nano Banana 2.1 | 7 | 96.4 | 92.9 | 100 |
| GPT Image 2 | 4 | 100 | 87.5 | 100 |
| Qwen Image 3 | 9 | 100 | 100 | 100 |
| Qwen Image 2512 | 5 | 100 | 85 | 95 |
| FLUX 3 | 6 | 100 | 100 | 83.3 |
| HiDream O1 | 9 | 100 | 97.2 | 100 |
| Krea 2 Turbo | 8 | 100 | 96.9 | 100 |
| Grok Imagine 2.0 | 7 | 100 | 82.1 | 92.9 |
| MAI Image 2.5 | 6 | 100 | 100 | 100 |
| Kling Image v3 | 3 | 100 | 100 | 100 |
| Seedream 5 Pro | 6 | 83.3 | 83.3 | 83.3 |
| Z-Image Turbo | 6 | 83.3 | 83.3 | 87.5 |
| Meta Muse | 5 | 80 | 80 | 80 |

Larger samples, but from the **same sources as the training data** (pictures held out, so an easier test):

| Generator | Pictures | Untouched | JPEG q60 | Short side 512 |
|---|---:|---:|---:|---:|
| GPT Image 2 | 109 | 99.1 | 99.1 | 99.1 |
| Nano Banana Pro | 87 | 97.7 | 97.7 | 97.7 |
| Midjourney | 29 | 100 | 100 | 100 |
| Qwen Image 2.1 | 27 | 100 | 100 | 100 |
| FLUX 2 | 21 | 100 | 100 | 100 |

## What it cannot do

- **Partial edits.** Inpainted pictures are often missed, above all after recompression (29 % detected).
- **Guarantee authenticity.** "No signs of AI" does not mean a picture is real.
- **Be evidence.** Never accuse anyone on the strength of this tool: real pictures do get flagged.
- **The 2-pixel trace** only helps with files that were not resized or recompressed.
- **Every generator.** Some generators are caught less often than the ones above, and new ones released after training may well slip through.
- **Video** is not supported.

## Hardware

WebGPU when the browser offers it, otherwise multithreaded CPU; if the GPU fails mid-analysis it is repeated on
the CPU. One picture takes up to 7 views (about 78 GFLOPs). Tested on Windows 11 with Chrome; other systems
and browsers are untested. Windows laptops with two GPUs often give the browser the integrated one
(Settings → System → Display → Graphics).

## Repository

| Folder | Content |
|---|---|
| `extension/` | Extension source: manifest, UI, preprocessing (the complete build is the release ZIP) |
| `training/` | Data download, training and calibration code |
| `evaluation/` | Exam results and a script to grade your own pictures |
| `tools/` | ONNX export and extension setup |
| `docs/` | Architecture, data, experiment log |

## Licences

- **Model weights: our model is based on DINOv3 and the [DINOv3 License](LICENSE-DINOv3.md) applies to it.**
  They are not covered by Apache 2.0.
- **Non-commercial use only** for the model: part of its training data is licensed for non-commercial use.
- Code: [Apache 2.0](LICENSE).
- Third-party components and picture credits: [NOTICE](NOTICE).

Built with the help of Claude Code.
