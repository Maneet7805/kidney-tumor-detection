# Audit of alt_small against docs/rules.md (read-only check, 17 Dec 2026)

Files read: phase1.py, phase2.py, phase3.py, prepare_data.py (plus pick_small.py, trial_dice.py, check_settings_alt.py and results/*.csv as evidence). Nothing was run.
The files were still changing while I read, so line numbers may move.

## Problems first

**FAIL**
1. **Images were chosen by our own Dice scores, test patients included** (prepare_data.py:24-26). The 8 patients were kept because they scored best in Phase 1+2 (trial_dice.py). `pick_small.py` has a rule fixed before any result (patients in case order, 4th and 7th go to test) but the final list is not that rule's output (it has 8 patients, the rule makes 7). Two rules broken: ground truth only for scoring and the stated selection rule; and test must not be used to choose anything. The code comment already says "say so in the report". This also helps explain why training Dice (0.81) is far above test Dice (0.51).

**UNCLEAR**
2. **Phase 2 "lists fixed beforehand"** cannot be proved from these files. `check_settings_alt.py` has fixed lists for most settings (FAT_CLASSES, BONE_PCT, A_CLOSE, ZONE, TOLERANCE, ...), but `A_ROUND = 0.7` and `A_POST = (12, 0)` are not in any list I can see (phase2.py:40-41, comment says "chosen on training"). Also nothing shows the lists were written before the scores were seen.
3. **Phase 1 PSNR line (35)** is worked out from the tumour mask on training slices (phase1.py:235-244, 482). That is ground truth used to set a rule, not only to score. It is training-only, but the line was set after seeing scores (rules.md says so for the earlier 31/32). Butterworth passes by only 0.4 dB (35.40).
4. **Test numbers were seen while tuning.** phase2.py prints test every run and the docstring (lines 12-15) admits test was looked at before. Phase 2 settings were not chosen on test in code, but I cannot prove they were not influenced.
5. **Live demo wiring.** The algorithm code runs live on one picked image (good), but the GUI adapter reads `members/tumourA`, not `alt_small`, and has `MODEL_NAME`, `CUT` hard-coded to the old Phase 3 winner (tumourA.py:15-18). It must be re-pointed to the alt_small files and the new Phase 3 winner (Decision Tree depth 2, cut-off 0.50).
6. **Phase 2 input is hard-wired to Butterworth** (phase2.py:188). It does not read Phase 1's winner. Fine today (winner is Butterworth), wrong if the winner changes.
7. **Phase 3 uses Method A only** (phase3.py:118), fixed in code, not chosen by a rule. A is better on training, so it is defensible; say so in the report.
8. **No HU** is a PASS with a note (row 1): the PNGs hold raw scanner values and nothing uses fixed HU numbers, but a strict reading of "no HU input" could still object.

**Result worth knowing (not a rule):** Phase 3 test is weak: Decision Tree depth 2, accuracy 0.55, specificity 0.17 (1 of 6 no-tumour right), worse than the dummy 0.70 (results/phase3_scores.csv). Phase 2 test Dice A 0.51, B+Canny 0.52.

## Checklist

| # | Rule | Verdict | Proof (file:line) |
|---|------|---------|-------------------|
| 1 | No HU input | PASS (note) | phase1.py:99-107 `to_grey` stretches each scan's own 1st-99.5th percentile to 0-255, Otsu body mask (71-87). No HU window or HU number anywhere (searched). Raw values are in the PNG (prepare_data.py:18, 83), so "scanner values", not HU thresholds. |
| 2 | Ground truth only for scoring | FAIL | Scoring uses are fine: phase1.py:213-222 (CNR), phase2.py:198, phase3.py:117 (label only). `segment()` (phase2.py:185-193) never touches truth. But the image set itself was chosen by Dice (prepare_data.py:24-26, trial_dice.py:1-3). See problem 1. Phase 1 grain line also uses the mask (item 3 above). |
| 3 | Stated image-selection rule followed | FAIL | pick_small.py:1-9 states a rule; final `SLICES` (prepare_data.py:26) has 8 patients chosen "by best mean Dice". |
| 4 | Settings chosen on TRAINING only | PASS (code) | phase1.py:277 `compare_settings(training)` / main 477; phase3.py:213-221 (CV on `train` only); check_settings_alt.py:81 `load_slices()` = training. |
| 5 | Settings from value lists fixed beforehand | UNCLEAR | Phase 1: lists in code, phase1.py:256-262, and the winners in results/settings_comparison.csv match the constants (lines 35-46): PASS. Phase 3: lists in code, phase3.py:133-147, seeds fixed (46): PASS. Phase 2: partly (problem 2). |
| 6 | Test set not used to choose anything | FAIL | Image/patient choice used test patients' Dice (problem 1). In code, Phase 1 winner (phase1.py:483), Phase 3 model and cut-off (phase3.py:220-221) use training only, and test is scored once (224-230): PASS for those. |
| 7 | Phase 1 winner chosen on training only | PASS | phase1.py:482-485 `pick_method(compare_methods(training...))`; test only reported (490-494). Result: Butterworth, PSNR 35.40, CNR 1.338 (results/method_choice_training.csv). |
| 8 | Phase 2: at least one method >= 0.75 Dice on training | PASS | results/phase2_summary.csv: train A 0.806 (31 of 42 slices >= 0.75), B+Canny 0.744. Results file dated 16:52, after phase2.py (16:51). |
| 9 | No teammate kidney outline used | PASS | phase2.py never loads a kidney mask; search area comes from the spine (49-98). Kidney mask is read only for CNR scoring (phase1.py:64, 219) and a `has_kidney` label (phase3.py:101, 117). |
| 10 | Teammates' cases not in our images | PASS | Our cases: 417, 107, 211, 408, 453, 427, 88, 135 (prepare_data.py:26); no-tumour 42, 56, 192, 572, 582, 5, 50 / 8, 25, 41 (31-34). None is in Kidney 1 (12, 16-23, 36-38), Kidney 2 (0-4, 6, 7, 9-11, 13-15) or Tumour B (24, 26, 28, 29, 30, 47, 55, 67, 70, 73, 78, 79, 90, 92, 99, 102, 139, 160, 186, 189, 236, 481, 573, 577). pick_small.py:19-23 also excludes them. |
| 11 | No watershed | PASS | Searched all four files: none. |
| 12 | No Sobel | PASS | None found. |
| 13 | No Laplacian of Gaussian | PASS | None found. Gaussian only as a blur (phase1.py:124, phase2.py:83). |
| 14 | No adaptive thresholding | PASS | None found. Threshold methods are Multi-Otsu (phase2.py:85, 168) and Otsu (phase1.py:75). |
| 15 | Canny only as a helper in region growing | PASS | phase2.py:178 (allowed on 18 Dec). Region growing is lines 172-182. |
| 16 | Two methods from two categories | PASS | A = threshold (164-169), B+Canny = region (172-182). |
| 17 | Morphology before and after segmentation | PASS | Before: phase2.py:91 (custom 11x11 SE, line 33). After: 103-107, 141-159. |
| 18 | Images not preloaded; algorithm runs live on a picked image | UNCLEAR | Code side PASS: `segment(raw)` (phase2.py:185) takes one raw slice, `extract_features(grey, mask)` (phase3.py:82) one picture; no cache. Wiring side: see problem 5. Only summary tables should come from results files. |
| 19 | 10-20 no-tumour rows | PASS | prepare_data.py:31-34: 7 training cases x 2 = 14, 3 test cases x 2 = 6, total 20. Files on disk match (data/slices_no_tumour). |
| 20 | At least 50 images, at least 10 test | PASS | 42 train + 14 test tumour slices + 14 + 6 no-tumour = 56 train, 20 test rows (phase3.py:110-111). |
| 21 | Phase 3 model, cut-off chosen on training only; test once | PASS | phase3.py:216-230. Patient-grouped 5-fold CV (153). |
| 22 | Phase 3 features come from our own mask, no HU | PASS | phase3.py:118 (`masks["A"]`), 82-93; docstring line 7. |
| 23 | Overlay red = ours, green = truth | PASS | phase2.py:214 (lime truth, red ours). |
| 24 | Failed images kept for the report | PASS | results/phase3_wrong_images.csv written (phase3.py:240-242). Phase 2 weak test slices are in results/phase2_scores_per_slice.csv. |
