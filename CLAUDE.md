# Kidney tumor detection (CT036-3-3 IPPR), Tumor A

Clean rebuild started 2026-12-09, due 2026-12-13.

## Layout
- `submission/`: only what is handed in. One file per phase (`phase1.py`, ...), plain .py run in VS Code.
- `extra/`: not handed in. `check_phase1.py` (run `python -m pytest -q`), `old/`, `raw_downloads/` (ignored).
- `extra/old/` is reference only: it mixes an HU pipeline with a no-HU one, uses the ground-truth kidney
  mask as the search region and tuned on test slices. Never import from it; copy only after checking.

## Code style (user)
Simple, short, reads top to bottom, one small function per job, library functions where they exist.
Every number has a written reason or says plainly that it was not tuned. Results: one clean table
(best first, original picture as baseline), simple titled charts. Follow the lecturer's simplicity,
not notebooks.

## Hard rules
- Classical methods only: no deep learning, TensorFlow, Haar cascades, template matching, pretrained models.
- No HU values: work from the 8-bit normalised image.
- Ground-truth masks are for scoring only, never an input to enhancement or segmentation.
- Split by patient: test 104, 107, 111, 112 (all 24 slices), training the other 8 patients (48 slices).
- One fixed value per setting for all images. Never tune on test slices.
- Verify every formula once (second source or hand calculation) and note it.

## Phase 1 (plan approved 2026-12-09)
Order: normalise (done) -> Gaussian, anisotropic, HE, CLAHE, Butterworth + spectrum, homomorphic ->
PSNR and CNR -> settings comparison -> final run on test slices. User looks at each step.
- Six methods run independently (not chained); background kept black in all six.
- Settings are compared inside phase1.py, on training slices only (no waiting for the lecturer).
- Rank each combination on PSNR and CNR, average the ranks; a tie goes to the higher CNR.
- Gaussian window: smallest size within 1 grey level of 11x11.
- CNR: tumor against healthy kidney (the brief's "soft tissue and surrounding background").
- Show histograms of the original and all six outputs.

## Phase 2
At least 75% Dice or IoU with no ground-truth input.

## Data
`submission/prepare_data.py` writes `submission/data/slices/*.npz` (raw, kidney, tumor, case, z). Already extracted.
