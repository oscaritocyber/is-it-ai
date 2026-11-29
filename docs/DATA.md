# Data

No pictures are distributed in this repository (the README screenshot is the one exception, see NOTICE).
Check each source's terms yourself before downloading or using it.

## Training: real pictures

| Source | Pictures | Licence |
|---|---:|---|
| Megalith-10M (Flickr) | 58,199 | Flickr "no known copyright" / public domain / CC0 |
| CommonCatalog CC-BY | 29,040 | CC BY (per picture) |
| PD12M | 19,398 | public domain / CC0 (per picture) |
| WikiArt (`huggan/wikiart`) | 14,540 | |
| Unsplash Lite | 7,638 | |
| VISION (WhatsApp copies) | 3,113 | |
| Website screenshots (`silatus/1k_Website_Screenshots_and_Metadata`) | 956 | |

## Training: AI pictures (115,809)

| Source | Pictures | Licence |
|---|---:|---|
| `Rapidata/text-to-image-human-feedback-benchmark` (57 generators, incl. GPT Image 2.5 and 2.6) | 80,869 | |
| `Goku-OpenLab/gpt-image-2-prompts-datasets` | 7,781 | CC BY 4.0 |
| `ComplexDataLab/OpenFake` core, Civitai, Reddit | 13,580 | **non-commercial** (CC BY-NC 4.0) |
| `Goku-OpenLab/nano-banana-pro-prompts-datasets` | 5,828 | CC BY 4.0 |
| `zr-zhang/MLLM-Generated-Image-Detection-Dataset` | 5,804 | **non-commercial** (research only) |
| `wafflefan/felix-midjourney-archive` | 1,947 | CC0 |

## Exam only (never trained on)

bigr.cz GPT Image 2.5 benchmark (CC BY 4.0), WonderLines (CC BY 4.0), SynthID Research Set (CC BY 4.0),
Microsoft–Northwestern–WITNESS (MNW) benchmark, WasItAIGenerated frontier benchmark, OpenFake Reddit test
split, phone photographs (some of them the author's own; not published).

## Downloading

`training/download_reals.py SOURCE` and `training/download_fakes.py SOURCE` fetch the original bytes into
`data/`. Rapidata renders go in `data/rapidata/` with an `index.sqlite` listing model, prompt hash and file;
the downloader for that source is not included. Point `DATA_ROOT` at another folder if needed.
