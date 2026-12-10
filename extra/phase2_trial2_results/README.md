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
smoothing**: training 0.285, test 0.275. A "visible tumours only" image set did not help either (best test 0.28),
because our kidney search area misses about half of the tumour on those new patients (see "Lever 1 trial").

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

## Lever 1 trial: the "visible" image set (run after everything above failed)

This is a trial inside `extra/` only; `submission/` and its data are unchanged. Patients: the 12 with 6 visible
slices (CNR ≥ 1), **minus case 107** (a current test patient). That leaves training 56, 60, 163, 178, 203, 293,
418, 450 (48 slices) and test 114, 257, 575 (18 slices). There was no extra smoothing. The same rules apply:
lists fixed first, settings chosen on training, test run once.
Files: `summary_new_nosmooth_BEFGHK.csv`, `per_slice_new_nosmooth_BEFGHK.csv`, `blob_diagnostic_new.csv`,
`montage_test_new.png`.

| Method | Train mean Dice | Test mean Dice | Test median Dice | Test slices ≥ 0.75 |
|---|---|---|---|---|
| A Multi-Otsu | 0.159 | 0.262 | 0.102 | 3/18 |
| B seeded region growing | 0.180 | 0.235 | 0.000 | 3/18 |
| E region growing vs running mean | 0.165 | 0.250 | 0.078 | 3/18 |
| F texture (best on training) | **0.188** | **0.280** | 0.122 | 2/18 |
| G Canny + region filling | 0.162 | 0.230 | 0.000 | 2/18 |
| H split and merge | 0.186 | 0.238 | 0.000 | 3/18 |
| K = B + texture | 0.180 | 0.250 | 0.105 | 3/18 |

**Visible tumours did NOT help.** Training is lower than on the current set (about 0.16-0.19), and test is about
the same (0.23-0.28).

**Is the wrong blob the main loss? No.** `blob_diagnostic_new.csv` uses the same settings and changes only
which blob is kept at the end:

| Kept blob | A train / test | B | E | F | H | K |
|---|---|---|---|---|---|---|
| kidney contact (the method) | 0.16 / 0.26 | 0.18 / 0.24 | 0.17 / 0.25 | 0.19 / 0.28 | 0.19 / 0.24 | 0.18 / 0.25 |
| nearest A's seed | 0.16 / 0.26 | 0.17 / 0.25 | 0.16 / 0.25 | 0.19 / 0.28 | 0.16 / 0.25 | 0.18 / 0.25 |
| largest | 0.09 / 0.26 | 0.13 / 0.24 | 0.17 / 0.25 | 0.12 / 0.27 | 0.14 / 0.24 | 0.18 / 0.25 |
| best possible [uses ground truth, upper limit] | 0.27 / 0.40 | 0.20 / 0.25 | 0.17 / 0.25 | 0.21 / 0.32 | 0.21 / 0.30 | 0.18 / 0.25 |

Even a perfect choice of blob would reach only about 0.2-0.4.

**The real loss on this set is our kidney search area.** It was designed on the old 12 patients (where it covered
96-98% of the tumour). On the new patients the tight area covers a **median of only 47%** of the tumour: 0-11% for
cases 56, 60, 178 and 203, and 97-100% for 163, 257 and 293. The montage shows this. On case 114 the area fits and
F scores 0.81. On 257 the area is a huge block of bowel or liver. On 575 z129 the area lies next to the tumour,
not on it. The search area is the next thing to fix, more than the segmentation method.

## Diagnosis: does the 0-255 picture squeeze the kidney into too few grey levels? (`phase2_greylevels.py`)

Current 72 slices; the masks are used only to measure (`greylevels_current_12.csv`, `montage_train_current_B_K.png`).

- Inside kidney+tumour the 8-bit picture keeps a **median of 76 distinct grey levels** (range 33-151). The raw
  scan has a median of 281 distinct values there, so the picture keeps about 1 level per 4 raw values.
- On the Phase 1 picture the tumour's mean is 140 and the healthy kidney's mean is 147 (medians 147 vs 152).
  The spreads are 7.5 and 12.4. The tumour differs from the kidney by only about 5 grey levels, much less than
  the kidney's own spread of about 12. Per patient the difference is about 0-2 levels for 100, 101, 109 and 111,
  and 28 levels for 102.
- **Direct test:** tumour-vs-kidney CNR is **0.487 on the raw scan and 0.486 on the 8-bit picture** (median; the
  largest difference on any slice is 0.05). The 0-255 stretch loses no contrast at all. The tumour and the kidney
  are simply about the same brightness in the scan itself.
- So the hypothesis is **not supported**, and the search-area contrast stretch was **not run**. A stretch is a
  straight-line rescaling: it cannot create contrast that is not in the scan. It would only rescale the
  tolerance lists.
- The montage shows where the loss really comes from: (a) on 101 and 105 the search area is a big block of
  liver or spleen, and the tumour is a small spot in it; (b) on 102, 108 and 109 the zone's straight edge cuts
  the tumour off; (c) on 100 z271 the tumour lies just outside the area. Again, this points at the search area.

## Decisive check: what if the search area were perfect? (DIAGNOSTIC, uses ground truth)

Current 72 slices, no extra smoothing. The search area is replaced by the doctors' kidney+tumour mask. Settings
were re-chosen on training and the test was run once. This shows the best that a perfect search area could give;
it is never a method. Files: `summary_nosmooth_doctorsarea_EFHK.csv` and `summary_nosmooth_doctorsarea_L.csv`;
our-area L: `summary_nosmooth_L.csv`.

| Method | Search area | Train mean Dice | Test mean Dice | Test slices ≥ 0.75 |
|---|---|---|---|---|
| A Multi-Otsu | doctors' mask | 0.277 | 0.133 | 2/24 |
| E region growing vs running mean | doctors' mask | 0.368 | 0.366 | 6/24 |
| F texture | doctors' mask | 0.419 | **0.448** | 6/24 |
| H split and merge | doctors' mask | **0.428** | 0.403 | **9/24** |
| K = B + texture | doctors' mask | 0.371 | 0.361 | 6/24 |
| L Chan-Vese (**not taught: needs lecturer approval**) | doctors' mask | 0.320 | 0.385 | 8/24 |
| L Chan-Vese | our search area | 0.148 | 0.194 | 2/24 |
| (for comparison) H split and merge | our search area | 0.285 | 0.275 | 2/24 |

**Plain answer:** a perfect search area would raise the test mean from about 0.28 to about **0.40-0.45**. That is
still far below 0.75, and below the 0.6 bar that was set for building a better area (so step 2 was skipped).
Chan-Vese, a method we would need permission for, does no better than the taught ones. **Nothing tried reaches
0.75 on these slices.** The main reason is that on most slices the tumour has about the same brightness and
texture as the kidney around it (CNR median 0.49, see the diagnosis). No grey-level method can separate them
reliably, even inside the right kidney. Only patients like 102, where the tumour is clearly darker, work well.

## Same check on the visible set (DIAGNOSTIC, uses ground truth)

Visible set (11 patients, no 107; 48 training / 18 test slices), no extra smoothing. The search area is the
doctors' kidney+tumour mask. Settings were re-chosen on training and the test was run once.
File: `summary_new_nosmooth_doctorsarea_EFHKL.csv`.

| Method | Train mean Dice | Train median | Test mean Dice | Test median | Test slices ≥ 0.75 |
|---|---|---|---|---|---|
| A Multi-Otsu | 0.576 | 0.806 | **0.641** | 0.693 | 8/18 |
| E region growing vs running mean | 0.594 | 0.892 | 0.586 | 0.610 | 8/18 |
| F texture | 0.321 | 0.101 | 0.153 | 0.000 | 2/18 |
| H split and merge | 0.589 | 0.850 | 0.538 | 0.451 | 8/18 |
| K = B + texture | **0.602** | 0.890 | 0.568 | 0.467 | 8/18 |
| L Chan-Vese (needs approval) | 0.485 | 0.532 | 0.429 | 0.347 | 6/18 |

**Plain answer:** a visible tumour plus a perfect search area is the first combination that works on most slices.
The training median is 0.8-0.9, but the mean is pulled down by slices that fail completely. The best test mean
is still **0.64 (A), below 0.75**. The rule was "build our own search area only if some method reaches 0.75
here", so that step was not done. Our own area could only do worse than the doctors' mask. For comparison, with
our current area these methods score 0.23-0.28 on the same set.

## Stricter visibility (CNR ≥ 1.5 / ≥ 2.0), upper-bound check (DIAGNOSTIC, uses ground truth)

Only the 48 downloaded cases, case 107 out. The rule, written first (`phase2_visibility_sets.py`): up to 6
passing slices per patient (largest tumour, same gap rule), keep a patient with at least 4, and make every 4th
patient a test patient. The search area is the doctors' mask, there is no extra smoothing, and settings were
re-chosen on training with the test run once. Files: `visibility_sets.txt`, `new_image_set_cnr15.csv`,
`summary_cnr15_nosmooth_doctorsarea_BHKL.csv`.

| Threshold | Patients | Slices (train / test) | Best test mean Dice (method) | Best train mean Dice |
|---|---|---|---|---|
| CNR ≥ 1.0 (earlier) | 11 | 48 / 18 | 0.64 (A) | 0.60 (K) |
| CNR ≥ 1.5 | 8: train 56, 60, 114, 418, 450, 575; test 178, 587 | 34 / 10 | **0.74 (H)**, 7/10 slices ≥ 0.75 | 0.82 (K), 0.81 (H) |
| CNR ≥ 2.0 | 0 (only 22 slices pass in all; no patient has 4) | - | not run | - |

CNR ≥ 1.5 per method, test mean Dice: H 0.742, K 0.677, A 0.536, B 0.383, Chan-Vese 0.158.

**Plain answer:** even with a perfect search area, the upper bound is about **0.74 on test and about 0.81 on
training**. That is below the roughly 0.85 needed for a real (non-ground-truth) search area to have a chance at
0.75. The test result also rests on only 2 patients (10 slices), so it is shaky. Stricter visibility cannot go
further either: at CNR ≥ 2.0 no patient is left.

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

- At first the methods were not run on the new image set (the user's order). They were run later as a trial
  (section "Lever 1 trial"), with no extra smoothing, and without C, D, I or J.
- G was first run with a faulty Canny input (a 0-255 float picture, which made 2.5x too many edge pixels). That
  was fixed, and G was rerun. The G rows in `summary.csv` / `per_slice.csv` are the faulty run; use
  `all_methods_current_12.csv` and `summary_GIJK.csv`.
- No montage pictures were made in this trial.
- 75 of the 958 candidate slices have no visibility value (the healthy kidney there has no spread, or fewer
  than 100 pixels); they count as not visible.
