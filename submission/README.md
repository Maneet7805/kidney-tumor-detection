# Kidney Tumor Detection (CT036-3-3 IPPR)

Classical image processing on kidney CT slices from KiTS23.

    pip install -r requirements.txt
    python phase1.py              # results, then a window with one tab per step
    python phase1.py --settings   # also redo the settings comparison, about 20 minutes
    python phase2.py              # segmentation, Dice and IoU tables, overlay pictures (under a minute)

- `data/slices/`: 53 kidney-tumour slices (raw values, kidney mask, tumor mask): 40 training slices from 6 patients
- **Common format (PNG):** input per slice is `case_XXXXX_zNNN.png` (16-bit grey, raw value + 2048; read with `cv2.IMREAD_UNCHANGED`, then subtract 2048) plus `_kidney.png` and `_tumor.png` masks (0/255). Output masks (0/255) go to `results/masks/case_XXXXX_zNNN_<method>.png`.
  and 13 test slices from 2 patients (cases 114 and 516).
- `prepare_data.py`: how the slices were made. Only needed to rebuild them (12 GB download).
- `phase1.py`: image enhancement. Opens a window with one tab per step of the brief (normalisation,
  noise filtering, contrast, frequency, validation) and Previous/Next for the test slices. Tables and one
  PNG per step (first test slice) are written to `results/`.
- `phase2.py`: morphology and segmentation. Method A (Multi-Otsu threshold) and method B+Canny (seeded
  region growing with a Canny edge stop). Writes `results/phase2_*`: scores per slice, summary and overlay
  sheets (ours red, doctors' tumour green).
- `test_images/`: the test slices as PNG, each with its true tumor mask (written by `phase1.py`).

| Method | Train Dice | Train IoU | Test Dice | Test IoU |
|---|---|---|---|---|
| A | 0.772 | 0.691 | 0.597 | 0.533 |
| B+Canny | 0.782 | 0.700 | 0.594 | 0.527 |

Phase 1 picks, on the training slices, the highest CNR among the methods with PSNR of at least 32 (a change no bigger than
the grain inside the training tumours, about 6 grey levels). That is
anisotropic diffusion, which is passed to Phase 2. On 17 Dec the cyst-only slices were removed, 7 slices were added and Phase 1 to 3 were re-run, so the test slices have been
looked at again. Phase 2 changed two settings, BONE_PCT 97 to 99 and a wider search area ZONE, each from a fixed list tried one at a time on the training scores (see `docs/rules.md`).
