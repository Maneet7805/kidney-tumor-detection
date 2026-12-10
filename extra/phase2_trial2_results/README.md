# Phase 2 trial 2: results in plain words

Scripts: `extra/phase2_trial2.py` (methods) and `extra/phase2_visibility.py` (how visible the tumour is).
Data: the EXISTING 72 slices (12 patients: 48 training slices, 24 test slices from patients 104, 107, 111, 112).
Rules: every setting comes from a short list written before the results and is chosen by the mean Dice on the
training patients. When two settings score exactly the same, the milder one wins. The test patients were run
once, with the chosen settings only. The doctors' masks were used only for scoring and for the visibility
measurement.

## Short answer

**No method reaches a mean Dice of 0.75.** The best test mean Dice is about **0.28-0.29**, up from 0.04-0.05 in
trial 1. If we choose honestly, by training Dice, the winner is **H, region splitting and merging, with no extra
smoothing**: training 0.285, test 0.275.

## All methods, existing 72 slices (`all_methods_current_12.csv`)

"No extra smoothing" uses the Phase 1 picture as it is. "Chosen smoothing" lets training pick an extra
smoothing step first (lever 2).

| Method | Course topic | Train mean Dice (no extra / chosen smoothing) | Test mean Dice (no extra / chosen) | Test slices ≥ 0.75 (no extra / chosen) |
|---|---|---|---|---|
| A Multi-Otsu (core) | threshold, multilevel | 0.178 / 0.193 | 0.042 / 0.045 | 1 / 1 of 24 |
| B seeded region growing (core) | region | 0.200 / 0.183 | 0.050 / 0.083 | 1 / 2 |
| C watershed on gradient: **taken by partner, fallback only** | region | 0.207 / 0.216 | 0.047 / 0.051 | 1 / 1 |
| D adaptive local-mean threshold | threshold, adaptive | 0.102 / 0.103 | 0.001 / 0.021 | 0 / 0 |
| E region growing vs running mean | region | 0.275 / 0.249 | 0.276 / 0.153 | 2 / 1 |
| F texture (local std + Otsu) | texture | 0.208 / 0.212 | 0.263 / 0.285 | 4 / 4 |
| G Canny edges + region filling | edge | 0.274 / 0.250 | 0.233 / 0.165 | 2 / 1 |
| **H region splitting and merging** | region | **0.285** / 0.261 | **0.275** / 0.155 | 2 / 1 |
| I = A + texture | combo | 0.223 / 0.228 | 0.048 / 0.063 | 1 / 1 |
| J = B + Canny edge stop | combo | 0.258 / 0.247 | 0.223 / 0.162 | 2 / 1 |
| K = B + texture | combo | 0.253 / 0.250 | **0.291** / 0.163 | 4 / 1 |

The median Dice is close to 0 for every method. On most slices the result misses the tumour completely, while
a few slices (patient 102) score about 0.9. The table therefore shows an average of "mostly 0, a few very good",
not a set of "almost right" results.

## What each lever did

1. **Lever 2, more smoothing: no help.** On training, the chosen smoothing changed the mean Dice by at most
   ±0.03. On test it made all five of the best methods worse (E, G, H, J, K: about -0.06 to -0.13). It gave
   only tiny gains to the weak ones. This is a sign of overfitting: the setting fits the training slices but
   does not carry over to new patients.
2. **Lever 3, more methods: helped, but not enough.** The methods that grow from a seed and adapt as they go
   (E, H, K, G, J) moved the test mean from about 0.05 to about 0.22-0.29. No method passes 0.3. D (adaptive
   threshold) is the worst: the tumour is larger than its window, so the tumour's own pixels set the local mean.
3. **Lever 1, other images: measured only, dataset not rebuilt** (as the user ordered).
   - Rule, fixed before any Dice was seen: a slice counts as "visible" if the tumour's mean grey differs from
     the healthy kidney's mean by at least one healthy-kidney spread (CNR ≥ 1 on the Phase 1 picture).
   - Existing 72 slices: only **20 are visible** (median CNR 0.52). Patients 102 (5 slices), 103 (6) and
     107 (4) carry most of them. Patients 100, 101, 105, 109 and 111 have none.
   - 48 downloaded cases (958 candidate slices): 213 are visible. **12 patients have 6 visible slices**
     (72 slices). Split by patient, with every 4th patient as test: training 56, 60, 107, 163, 178, 203,
     293, 418, 450 (54 slices); test 114, 257, 575 (18 slices). List: `new_image_set.csv`.
   - **Important check that needed no new data:** on the existing slices that ARE visible, the methods reach
     only about **0.36-0.51 mean Dice** (training: A 0.45, I 0.51, H 0.36; test: about 0.45). So picking
     visible tumours would probably raise the mean, but on its own it would still not reach 0.75. A second
     problem remains: the method often picks the wrong blob in the search area, or leaks into the kidney.

## Risks and points to check with the group

- **Watershed (C)** is used by the partner (Tumor B) and by Kidney 2. It is reported here only as a fallback.
- Case **107** is a test patient in our current set, and it would also be a training patient in the new set.
  The 48 downloaded cases in `../data/kits23` may also be on teammates' lists. Check case IDs 56, 60, 107,
  114, 163, 178, 203, 257, 293, 418, 450, 575 with the group before using any of them.
- Choosing images by visibility uses the doctors' masks. This is allowed only if it is stated openly, and the
  lecturer may see it as "selecting easy images".
- Region growing and watershed are in Gonzalez & Woods and were named by the lecturer. Thresholding (global,
  multilevel, adaptive), texture, Canny and region filling, and split-and-merge are in the slides or labs.
  No clustering was used.

## What was skipped or fixed

- The methods were NOT run on the new image set (the user's order: no data change unless everything fails).
  Running it is now the next decision.
- G was first run with a faulty Canny input (a 0-255 float picture, which made 2.5x too many edge pixels). That
  was fixed, and G was rerun. The G rows in `summary.csv` / `per_slice.csv` are the faulty run; use
  `all_methods_current_12.csv` and `summary_GIJK.csv`.
- No montage pictures were made in this trial.
- 75 of the 958 candidate slices have no visibility value (the healthy kidney there has no spread, or fewer
  than 100 pixels); they count as not visible.
