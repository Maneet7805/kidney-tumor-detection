# Kidney tumor detection (CT036-3-3 IPPR), Tumor A

Clean rebuild started 2026-12-09, due 2026-12-13.

## old/ is reference only
`old/` holds the previous code and results. It has known mistakes: it mixes an HU pipeline with
a no-HU one, uses the ground-truth kidney mask as the search region, and tuned settings on test
slices. Never import from it. Copy a function only after checking it and its formula.

## Hard rules
- Classical methods only: no deep learning, TensorFlow, Haar cascades, template matching, pretrained models.
- No HU values: work from the 8-bit normalised image.
- Ground-truth masks are for scoring only, never an input to enhancement or segmentation.
- Split by patient: test 104, 107, 111, 112 (all 24 slices), training the other 8 patients (48 slices).
- One fixed value per setting for all images. Never tune on test slices.
- Verify every formula once (second source or hand calculation) and note it.

## Phase 1
- Normalise: Otsu body mask, background 0, stretch body percentiles 1 to 99.7 onto 0-255.
- Six methods, run independently (not chained): anisotropic diffusion, Gaussian, HE, CLAHE,
  Butterworth low-pass, homomorphic.
- Settings: sweep, rank each combination on PSNR and CNR, average the ranks. Ties need a rule (open).
- Open: Gaussian window size (measure 5/7/9/11, difference limit agreed with the user).
- Do not run the sweep or change defaults until the user confirms the lecturer's answers.

## Phase 2
At least 75% Dice or IoU with no ground-truth input.

## Data
`python prepare_data.py` writes `data/slices/*.npz` (hu, kidney, tumor, case, z). Already extracted.
