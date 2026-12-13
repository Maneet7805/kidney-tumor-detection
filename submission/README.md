# Kidney Tumor Detection (CT036-3-3 IPPR)

Classical image processing on kidney CT slices from KiTS23.

    pip install -r requirements.txt
    python phase1.py              # results, then a window with one tab per step
    python phase1.py --settings   # also redo the settings comparison, about 20 minutes
    python phase2.py              # segmentation, Dice and IoU tables, overlay pictures (under a minute)

- `data/slices/`: 57 tumour slices (raw values, kidney mask, tumor mask): 44 training slices from 7 patients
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
| A | 0.717 | 0.641 | 0.596 | 0.497 |
| B+Canny | 0.766 | 0.711 | 0.618 | 0.533 |

Phase 1 ranks the six methods by PSNR and CNR (training slices); Butterworth low-pass comes first.
`phase2.py` takes the normalised picture after anisotropic diffusion as its input. Diffusion ranked first when
the Phase 2 method was developed, on an earlier set of images; Butterworth was not tried as the Phase 2 input.
