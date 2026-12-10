# Kidney tumor detection (CT036-3-3 IPPR), Tumor A

The plan and progress are in `../roadmap.md`. This file is only instructions for working in this repo.
**Before any decision, read `docs/rules.md`** (the brief and the lecturer's rulings, in one place).

## Layout
- `submission/`: only what is handed in. One file per phase (`phase1.py`, ...), plain .py run in VS Code.
- `extra/`: not handed in. `check_phase1.py` (run `python -m pytest -q`), `old/`, `raw_downloads/` (ignored).
- `extra/old/` is reference only: it mixes an HU pipeline with a no-HU one, uses the ground-truth kidney
  mask as the search region and tuned on test slices. Never import from it; copy only after checking.
- `submission/prepare_data.py` writes `submission/data/slices/*.npz` (raw, kidney, tumor, case, z). Already extracted.

## Code style
Simple, short, reads top to bottom, one small function per job, library functions where they exist.
Every number has a written reason or says plainly that it was not tuned. Results: one clean table
(fixed order, original picture as baseline; the method passed to Phase 2 is chosen on the training slices with best_first, as the lecturer asked: pick the best by PSNR and CNR and justify it), simple titled charts. Follow the lecturer's simplicity,
not notebooks.

## Hard rules
- Classical methods only: no deep learning, TensorFlow, Haar cascades, template matching, pretrained models.
- No HU values: work from the 8-bit normalised image.
- Ground-truth masks are for scoring only, never an input to enhancement or segmentation.
- Split by patient: test 104, 107, 111, 112 (all 24 slices), training the other 8 patients (48 slices).
- One fixed value per setting for all images. Never tune on test slices.
- Verify every formula once (second source or hand calculation) and note it.
- Never pick images or settings to inflate results; state every selection rule.
- Every changeable setting in every phase is compared on training slices first; keep one fixed value and log it.
- Phase 2 settings: value lists fixed before looking at results, tried on training slices only, chosen by
  highest mean Dice, exact tie to the smaller or milder setting (see `../roadmap.md`).
- Do not code a phase before its walkthrough and plan are agreed (see the roadmap). Commit locally; push only when told.

## Phase 1 conventions (in `phase1.py`)
- The six methods run independently, not chained; the background stays black.
- Settings are compared on training slices only. Ranking: average of PSNR and CNR ranks, tie to higher PSNR.
- CNR: tumor against healthy kidney. `python phase1.py --settings` redoes the settings comparison (about 20 min).
