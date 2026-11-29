# Experiment log

What worked and what did not. "Dev" is the mean detection on the development set at the stated false-alarm rule;
figures from different rows of different tables are not comparable with the exam.

## Variants of the training run (stopped at step 5000 of the schedule)

| Run | Change | Dev | Verdict |
|---|---|---:|---|
| baseline | — | 72.9 | kept |
| mix | cut-and-paste mixing plus patch localisation loss | 72.6 | no gain |
| extra | more ordinary-photo content among the AI pictures | 65.9 | worse |
| residual | 6-channel input: RGB plus high-pass residual | 65.3 | worse |
| color | colour jitter | — | stopped, not graded |
| larger backbone | ViT-S+ | — | never run |

## Final model

The baseline was trained on to step 20,000; the best checkpoint is step 16,500.

| Development set | Dev |
|---|---:|
| model alone | 79.2 |
| model + 2-pixel trace test | 86.2 |

Dropping mirrored views halved the cost per picture; thresholds were set again afterwards.

## Lessons

- The cheap hand-made spectral test added more than any change to the training.
- It found something the network misses, but only on untouched files.
- Feeding the high-pass residual to the network did not help: few training fakes carry the trace clearly.
- The weak spot is inpainting: few training pictures resemble a real photograph with a generated region.
