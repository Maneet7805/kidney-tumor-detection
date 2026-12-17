# Tumour A (Maneet): kidney tumour, KiTS23

Run each file from this folder, in order. They read `data/tumourA/` and write to `results/`.
Only the final pipeline is here. The image-picking scripts and the settings checks are kept outside the repo.

| File | What it does |
|---|---|
| `phase1.py` | Phase 1. Six enhancement methods compared by PSNR and CNR on the training slices; the winner (Butterworth low-pass) goes on. `--settings` redoes the settings comparison (about 15 minutes) |
| `phase2.py` | Phase 2. Two segmentation methods, Multi-Otsu and Canny + seeded region growing, scored with Dice and IoU. Settings were picked on the training slices only |
| `phase3.py` | Phase 3. 30 features from our own predicted mask, every Lab 13 classifier family compared by cross-validation on training; the winner is scored once on the test patients |
| `results/`, `test_images/` | Saved tables and pictures; `test_images/` is ordinary PNGs to try in the window |

Winners (all chosen on training only): Butterworth low-pass, then Multi-Otsu, then Logistic Regression with a cut-off of 0.61.
Test numbers are in the top-level README. Every rule and every decision, with its reason: `docs/rules.md`.
