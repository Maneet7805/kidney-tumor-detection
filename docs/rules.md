# Rules: source of truth

Taken from the brief (`CT036-3-3-IPPR - Assignment Question (September 2026 intake).pdf`) and the class recording.
Read this before any decision. If something here conflicts with a later idea, this file wins.
B = brief, L = lecturer in the recording (automatic captions; "nice" = Dice).

## General rules
- B: Group of 4, KiTS dataset. Each member works on at least one target (kidney or tumour).
- B: **Each member uses different algorithms in each phase. No two members may use the same algorithm.**
- B: **Each member uses different images (different cases/patients).**
- B: **At least 10 test images per organ.**
- B: No deep learning, no pre-trained models, no Haar cascade, TensorFlow or pattern matching. Classical algorithms only.
- L: Any algorithm from the lectures or the reference book is allowed. Anything else, **especially clustering**, needs his approval.
- L: Two members in the same category must pick different algorithms (e.g. one region growing, one watershed; Roberts vs Sobel/Canny).
- L: AI rating is **yellow**: AI is allowed for some tasks, **not for writing the report** (penalty, possibly 0). The AI use goes in an appendix.

## Phase 1: enhancement
- B: Normalise the clipped array to a grey range.
- B: Compare edge-preserving filtering (bilateral or anisotropic diffusion) against median or Gaussian.
- B: CLAHE on the soft-tissue band vs histogram equalisation; compare.
- B: 2D DFT and log-magnitude spectrum; Butterworth low-pass or homomorphic filter.
- B: Validate with **PSNR and CNR** (soft tissue vs background).
- L: No minimum or maximum for enhancement; choose by your own judgement.

## Phase 2: morphology and segmentation (main part of the assignment)
- B goal: **isolate the target organ (kidney) and the lesion masks** from surrounding anatomy.
- B step 1, **morphological operations**: **design custom structuring elements** for erosion, dilation, opening and closing, to **disconnect touching organs** and **fill internal holes** in organ masks.
- B step 2: **implement and compare at least two classical segmentation approaches**.
  - Strategy A example: Multi-Otsu or adaptive local thresholding.
  - Strategy B example: marker-controlled watershed **or** seeded region growing initialised via spatial centroids.
- L: **Two algorithms from two different categories.**
- L: If an algorithm gives bad results you may add more (3 or 4 is fine). Show all of the work.
- L: Morphology is applied **after** segmentation, "if you need": you decide the structuring element's size and shape to improve the result.
- B step 3: measure overlap with the expert masks using **Dice and IoU**.
- L: Choose the best output **by the two metrics and by visual inspection**.
- L: **"Segmentation accuracy minimum 75%, Dice or IoU, whatever. I will not accept less than this."** Answered 11 Dec: the average over the TRAINING images (test may be lower).
- L: A segmentation accuracy around 50% means "you did something wrong", whether in image choice, segmentation or enhancement.
- B learning outcome: edge-, threshold-, **morphological**- and region-based segmentation all count as categories.

## Phase 3: features and classification
- B: Shape (compactness, circularity, eccentricity, area, perimeter-to-area, solidity), GLCM over several angles (energy, contrast, homogeneity, correlation, entropy), first-order stats (mean, variance, skewness, kurtosis).
- B: Normalised feature vectors; a **classical** classifier; **70/30 split with 5-fold cross-validation**.
- B: Confusion matrix; accuracy, sensitivity (recall), specificity, F1.
- L (recorded lecturer briefing): CSV with **one row per image** and yes/no label columns; at least 10 features; features come from **your own segmented mask**; no-tumour cases = all-zero rows with label 0, or 10–20 images without a tumour; no HU. 40 train / 10 test or 70/30 with 5-fold are both fine (at least 50 images, 10 test). Corrected 14 Dec (Tumor A): the lecturer said the group uses ONE shared CSV for all 4 members; each member then does their own classification.
- Phase 3 reference: **Lab 13** (given by the lecturer). It includes Random Forest, so Random Forest needs no separate approval.
- Decided 13 Dec (Tumor A): compare **Random Forest and Decision Tree**, chosen by 5-fold cross-validation on training. Still open: group approval of the shared columns.
- No-tumour slices (13 Dec): 10 training (patients 42, 56, 192, 572, 582) and 6 test (patients 8, 25, 41), in `submission/data/slices_no_tumour/`. Rule in `submission/prepare_data.py`. Phase 1 and 2 do not use them. Patients 8, 25 and 41 are new: check against Tumor B's cases.

## Deliverables
- B code: commented, modular Python from raw slice to final class; include all test files.
- B prototype minimum:
  1. load an image or group of images;
  2. show the segmented mask per organ;
  3. overlay the **detected mask in red** and the **ground truth in green** on the original image, per organ and all organs together;
  4. show Dice for segmentation, and accuracy, F1 and recall for classification.
- L: In the demo, load one of your 10 test images and show the mask and overlay.
- B report: about 8000 words (updated by the lecturer), APA, scholarly references. Must include maths, block diagrams, raw vs enhanced images, overlays and GLCM tables. **Critical analysis of failed images.**
- B: Individual 10–15 min video: slides, live demo, and walking through the source code. Each member presents individually.
- B marks: techniques 20, implementation 30, results 20, critical analysis 20, overall 10; prototype/video 20.
- B: Workload matrix, plus one page per member of reflection.

## Lecturer's answers, 11 Dec (asked in class)
- **75% Dice is the average over the training images.** The test set may score lower.
- **Algorithms:** any algorithm from the Ch. 7 segmentation diagram (slide 64) is fine. The four categories are edge, clustering, thresholding and region. A member using more than two algorithms may overlap with another member, with a justification. The justification must be strong: show that the other methods were tried and failed, so the overlap is a last resort.
- **Failed images:** yes, write about them in the report and explain why they failed. This includes our first image set.
- **Morphology:** use it both **before** and **after** segmentation.
- **Image format:** any (NPZ, PNG, ...), but smaller files are preferred, since there will be 40+ images.
- **Group:** the code is combined into one GUI. Phase 3 feature columns are the same for every member.

## Our own standing decisions (Tumor A)
- No HU input. Ground truth is used only for scoring and the stated image-selection rule: CNR ≥ 1.8 (raised from 1.5 on 11 Dec, after seeing training results), up to 8 slices per patient, at least 4 per patient.
- Final image set (12 Dec): training 42, 56, 178, 192, 465, 572, 582 (44 slices); test 114, 516 (13 slices); held-out 172, 519. Patient 60 and slice 56 z58 were removed by score (user's decision), and the report must say so.
- Settings are chosen on training from value lists fixed beforehand. Test is used once. The held-out set is kept for the final frozen method.
- Phase 2 pair (current): Multi-Otsu (threshold) + seeded region growing from A's centroid with a Canny edge stop as a helper (region). Texture was dropped because it isn't in the lecturer's four categories.
- No watershed, not even as a helper, unless there is truly no other way. It is Tumor B's main method, i.e. our direct tumour partner's, so the overlap is closer than Canny (a kidney teammate's). Decided 11 Dec. The kidney search area is our own, not a teammate's.

- Common input and output format for the combined code is PNG (13 Dec): 16-bit image (raw + 2048), 0/255 masks. Teammates still need to agree to the same layout.

## Teammates' cases (11 Dec, never use in our sets)
- Kidney 1: 12, 16, 17, 18, 19, 20, 21, 22, 23, 36, 37, 38.
- Kidney 2: 0, 1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15.
- Tumor B: not known yet. Check for overlap once known.

## Teammates' Phase 2 algorithms (11 Dec, avoid as a main method)
- Kidney 1: global thresholding + Canny edges.
- Kidney 2: Laplacian of Gaussian + region splitting and merging.
- Tumor B: adaptive local thresholding + marker-controlled watershed.
- Tumor A (us): Multi-Otsu + seeded region growing. Canny is used only as a stop rule inside region growing (overlap with Kidney 1, justified as a helper, not our main method).

## Phase 3 change log
- 15 Dec (Tumor A), three changes, all chosen without looking at test results:
  1. 4 more no-tumour TRAINING slices: cases 5 (z414, z610) and 50 (z35, z43), the two lowest-numbered scans already on disk that nobody uses, picked by the same `pick_no_tumour` rule. No-tumour rows are now 14 train + 6 test = 20 (brief: 10-20). Training rows 58 (44 tumour, 14 none).
  2. Model choice now uses the MEAN macro F1 of 5-fold patient-grouped CV repeated over 20 shuffled fold arrangements (seeds 100-119, fixed beforehand), with spread (SD) reported. Winner changed from Gradient Boosting (mean macro F1 0.721, SD 0.060) to Decision Tree depth 3 (0.757, SD 0.052).
  3. The probability cut-off is chosen on training CV probabilities (best balanced accuracy), not fixed at 0.5: 0.68. Applied once to test.
- Test numbers (Decision Tree depth 3): accuracy 0.895, recall 0.846, specificity 1.00, macro F1 0.887, AUC 0.923 (before: Gradient Boosting, accuracy 0.842, macro F1 0.825, AUC 0.872). The cut-off made no difference on test (same answers at 0.5).
- The test set has now been used THREE times (and it was looked at after the change in the dummy baseline's tumour F1, 0.81 on test). The test gain is not clean evidence: models changed after seeing results. The report must say this. Test has only 6 no-tumour rows, so specificity 1.00 is 6 of 6.

## Phase 2 change log
- 15 Dec (Tumor A): region-growing TOLERANCE 10 -> 14 in `submission/phase2.py`. Nothing else changed.
  - Why: 28 one-at-a-time changes were tried on the 44 TRAINING slices from fixed lists; only this one helped. Our rule: reopen Phase 2 if training Dice improves. (SOLIDITY 0.95 on top gave 0.811 but was NOT adopted.)
  - Train B+Canny: Dice 0.793 -> 0.808, IoU 0.719 -> 0.731, slices at 0.75 or higher 34 -> 35. Method A unchanged (0.744). Test B+Canny (not used to choose): Dice 0.616 -> 0.609, IoU 0.529 -> 0.518.
  - Caution for the report: the gain was found on the same 44 slices it is scored on, and comes mostly from four slices (56 z65, 582 z86/z88/z90). Patients 572, 465, 178 and 192 got slightly worse. It is a small, tuned-on-training gain, not proof of better generalisation.
  - Test (114, 516) looked at again: Phase 2 test and Phase 3 test have now been used a FOURTH time. Held-out 172, 519 still unused.
  - Phase 3 re-run on the new masks (features, model, cut-off all re-chosen on training CV). Chosen model changed: Decision Tree depth 3 -> depth 5, cut-off 0.68 -> 0.50. CV mean macro F1 0.757 -> 0.768, CV specificity 0.757 -> 0.736, CV AUC 0.788 -> 0.788. Test: accuracy 0.895 -> 0.737, recall 0.846 -> 0.769, specificity 1.00 -> 0.667, macro F1 0.887 -> 0.708, AUC 0.923 -> 0.718. Test is only 19 rows (6 no-tumour), so one slice moves these a lot. The earlier 0.895 was already not clean evidence (see Phase 3 change log).

### 2026-12-16: Phase 3 features switched to the group formulas

- Tumor A now uses Suhail's feature formulas (commit ae323f9; Abdul's copy is identical). Grey picture and mask unchanged.
- Changed: compactness = P^2/(4 pi A), kurtosis = excess (normal 0), 45 and 135 degree texture columns swap names, separate mask pieces are averaged (all of our masks are one piece, so no value changed from this).
- Re-run: same chosen model (Decision Tree depth 5, cut-off 0.50), test result identical. Training CV accuracy 0.816 -> 0.801, recall 0.841 -> 0.819, specificity 0.736 -> 0.743, macro F1 0.768 -> 0.755, AUC 0.788 -> 0.781. The values are only rescaled or renamed, so the small change should come from column order affecting the tree's tie-breaks (not tested).

## Group GUI (16 Dec 2026)

- Lives in `gui/` of this repo. Teammates' code stays in `members/<name>/` and is not edited; `gui/adapters/` only calls their functions.
- One orientation for every slice: front at the top, patient's right on the image's right. Stephie's slices are flipped into their own view before their code runs and flipped back for display.
- The GUI shows each member's own result files for averages and Phase 3 tables; it does not recalculate their numbers.
- Checked (`gui/check.py <member>`): per-slice Dice equals the member's own table for Maneet (57), Abdul (72), Suhail (50); Stephie's 40 feature rows are identical.
- Truth differs between members: Stephie's tumour = label 2 only; Maneet and Abdul count tumour or cyst (label 2 or 3).
- Stephie's cases 236, 481, 573, 577 are not on the laptop, so those slices are not listed.

## Phase 3 feature chart (16 Dec 2026)
- The top-10 feature chart now comes from the chosen Decision Tree (permutation importance on training, macro F1), not from Random Forest. Model, cut-off and all scores unchanged. Random Forest stays in the comparison until the lecturer answers about repeated classifiers.

## Phase 1 winner rule changed (16 Dec 2026, Tumor A's decision)
- Old: average of the PSNR rank and CNR rank. New: highest CNR among methods with PSNR >= 30, training slices (the same rule Abdul uses). Settings of each method still chosen by the old rank rule.
- Reason: CNR says whether the tumour is easier to find; PSNR only rejects filters that change the picture heavily.
- Changed AFTER seeing that the old rule ties three methods when all slices are averaged. Winner is Butterworth either way; Phase 2 and 3 unchanged.
- Open: ask the lecturer whether the winner should come from training images or all images.
- Line moved from 30 to 31 (16 Dec): 30 was copied from Abdul and had no reason of its own. 31 = PSNR of a change as big as the grain inside the training tumours (5 x 5 grey spread, median 7.2 levels; phase1.grain_psnr). Worked out after seeing the scores. Limits: a whole-body Laplacian noise estimate gives about 44 (rejects all); per-slice quartiles give about 28 to 34; Butterworth (31.26) passes only just. Winner unchanged.

## Kidney tumour only: data and re-run (17 Dec 2026, Tumor A)
- Our organ is KIDNEY TUMOUR. The truth is now label 2 only (was 2 and 3). Cyst-only slices removed: patient 465 (8 slices) and 178 z68, 69, 72 (11 in all). Patient 114's test slices still hold a tiny cyst, not counted any more.
- Training slices back to 40: +7 (178 z56, 58, 59; 192 z41, 46; 56 z57, 58). Same rule as before (largest tumour first, 8 per patient) but CNR >= 1.5, because CNR >= 1.8 gave only 1 more. Patients 172 and 519 (held out) and 60 untouched. Training: 6 patients; test unchanged (114, 516, 13 slices).
- Phase 1: settings from the fixed lists are unchanged. The grain line is now 32 (31.96; was 31 on the old slices), so Butterworth (PSNR 31.78) fails by 0.2 and Anisotropic diffusion (33.41, CNR 2.03) is the winner by the rule. Rule not changed: moving the line back to keep Butterworth would be choosing the rule to suit the answer. Same line on all 53 slices: 32.35, same winner.
- Phase 2: input is now anisotropic diffusion. With the old settings training Dice was A 0.699, B+Canny 0.710 (below 0.75). From the 66 one-at-a-time changes (extra/check_settings.py, fixed lists, training only) BONE_PCT 97 -> 99 gave the best result, A 0.763 and B+Canny 0.773; adopted alone. Test (used again): A 0.621, B+Canny 0.615.
- Phase 3: re-run, the winner is now Random Forest (cut-off 0.81, chosen on training CV). Test: accuracy 0.684 (the dummy baseline also gets 0.684), recall 0.615, specificity 0.833, macro F1 0.676 on 19 rows (13 tumour, 6 none).
- Old version kept as git tag before-cyst-fix.
- 17 Dec, second round (extra/check_settings.py again from the new settings, training only): best single change was the wider search area ZONE ((-0.6, 0.2), (0.05, 0.7)): training A 0.763 -> 0.772, B+Canny 0.773 -> 0.782 (gain under 0.01, within noise for 40 slices; no-tumour slices with a mark 16 -> 15 of 20). Adopted by the owner's decision. Other changes gave 0.78 at most.
- After it: Phase 2 test A 0.597, B+Canny 0.594 (was 0.621 / 0.615, so test went DOWN). Phase 3 re-run: Random Forest again, cut-off 0.75; test accuracy 0.789, recall 0.846, specificity 0.667, macro F1 0.756 (19 rows: TN 4, FP 2, FN 2, TP 11). Test now used a sixth time.

## Lecturer's answers, 18 Dec 2026 (Tumor A asked; replaces older notes where they differ)
- Phase 1 winner: TRAINING images are enough. No change.
- Canny as a helper inside region growing: allowed.
- Kidney tumour: it only has to be provable that the tumour is a kidney tumour; spread outside the kidney (liver etc.) is fine.
- Classifiers: compare ALL Lab 13 classifiers (like Kidney 1). The old rule "avoid k-NN, SVM, LDA, LR, Naive Bayes" is cancelled. phase3.py now compares the nine Lab 13 models plus extra tree depths.
- Phase 2: at least ONE of the two methods must reach 0.75 on training (not both). Ours do (A 0.772, B+Canny 0.782).
- Phase 3 test set: still unclear whether to use it; to be asked again on 19 Dec by showing the output.
- AI use: allowed for the report as well. Tumor A must understand what was done. (Replaces the 'yellow, no report' line above.)
- Demo: images are NOT preloaded. Pick an image and the algorithm runs live on it. The window already does this (adapters/tumourA.py calls phase1/2/3 on the picked image); only the summary tables are read from results files.
- Phase 3 re-run with the nine Lab 13 models (chosen by training CV, test used once more): winner Gaussian Naive Bayes (mean macro F1 0.645, Random Forest 0.626; gaps are inside the spread of about 0.08), cut-off 0.45. Test: accuracy 0.632, recall 0.769, specificity 0.333, macro F1 0.552 (TN 2, FP 4, FN 3, TP 10). Worse than the Random Forest run (0.789) but the rule is training CV only.
- 18 Dec, Phase 3 settings now ours, not Lab 13's: each classifier has a short list of settings fixed beforehand (phase3.py candidates()); the best setting per classifier is picked by training CV, then the best classifier. Winner: Logistic Regression (C=0.1), mean macro F1 0.671 (Random Forest depth 3 0.654, Naive Bayes 0.648; gaps inside the spread of about 0.08), cut-off 0.77. Test (used once more, eighth time): accuracy 0.895, recall 0.846, specificity 1.00, macro F1 0.887 (TN 6, FP 0, FN 2, TP 11). Many settings were tried on training, so the test result is lucky-sized evidence only (19 rows).
- Test patients 114 and 516 were picked by the same rule as training (CNR >= 1.8, 114 z138 is 1.70 by the final measure). 516 z31, z48, z51, z54 get Dice about 0 although CNR is 2.3 to 5.8 (large tumours): the failed images for the report. Not diagnosed yet; the owner said test images need no improving.

## Smaller-tumour image set, widened to 10 patients (17 Dec 2026, folder `alt_small/`)

Rule fixed before the set was built (nothing below was changed after seeing results):
- Candidates: patients with at least 5 usable slices (tumour 1 to 3 times the healthy kidney, separability >= 0.78, CNR >= 0.9, from `ct_stage.json`) and a mean B+Canny Dice of at least 0.45 in `trial_dice.json` (first try with the original settings). This keeps 10 patients: 88, 107, 135, 211, 249, 274, 408, 417, 427, 453.
- Slices: up to 6 per patient, evenly spaced among that patient's usable slices (Dice is not used to pick slices).
- Split: sort patients by case number; every third patient is test (135, 274, 427); the other 7 are training.
- No-tumour rows unchanged (14 training + 6 test). Teammates' patients are not used.
- Phase 1 setting rule: each method is judged at its best setting that passes the PSNR line (highest CNR); the winner is the method with the highest CNR among those. Settings and line come from training slices only.
- The earlier 8-patient version of this set gave Phase 3 test accuracy 0.50 (6 training patients, 2 test patients); that is why the set was widened.

### Final new-set decisions and numbers (17 Dec 2026, Tumor A). The new set replaces the old one; the old set is kept outside the repo
- Phase 1: winner picked on the 42 TRAINING slices only (highest CNR among settings with PSNR at least 35, the grain level, 34.97 on training). Butterworth low-pass (cutoff 120, order 1) PSNR 35.37 / CNR 1.345. Others on training: Anisotropic diffusion 37.40 / 1.294, Gaussian 42.81 / 1.289; Histogram equalisation, CLAHE and Homomorphic fail the PSNR line. The test patients only report scores (Butterworth CNR 1.161, original 1.081).
- Phase 2: only change after the settings check on training: `A_OPEN` 2 to 1. Multi-Otsu: training Dice 0.757 (30 of 42 at or above 0.75), test 0.637. Canny + seeded region growing: training 0.703, test 0.661. At least one method reaches 0.75 on training (the lecturer's rule).
- Phase 3: classifier settings and the winner chosen by training repeated GroupKFold cross-validation, mean AUC (20 shuffles); cut-off from training (best balanced accuracy). Winner Logistic Regression (C=10), training AUC 0.806. A slice whose predicted mask is empty gets probability 0. Test, used once for the final score: cut-off 0.61, accuracy 0.783 (18 of 23), recall 0.765, specificity 0.833, AUC 0.794, macro F1 0.753. The "always tumour" baseline gets accuracy 0.739.
- Test looks, counted honestly: the test patients were scored many times on this set during Phase 2 and Phase 3 trials (several printed runs, a shortlist of 9 variants, a batch of 4 lighter variants, and the widened run). Nothing was chosen by them: every setting, winner and cut-off above comes from the training numbers. Say this plainly in the report.
- Weak points to state in the report: accuracy is only slightly above the baseline; Phase 2 training Dice is just above the 0.75 line; the test set is small (3 patients with tumour, 6 no-tumour slices).
- GUI (decision 17 Dec): nothing is preloaded; the user opens one image or a folder and everything is calculated live. Panel titles use method names (Multi-Otsu, Canny + seeded region growing), never letters. The averages come from saved result files and are shown for reference only.
- Repository (17 Dec): clean layout `gui/`, `members/`, `data/`, `docs/`; old `submission/` and `extra/` moved out of the repo (nothing deleted). `main` is protected and teammates work through pull requests (see `CONTRIBUTING.md`).
- Picture layout (18 Dec): every member keeps ALL pictures in `data/<member>/train/` and `data/<member>/test/`, one patient never in both, no separate demo folder (`test/` is the demo set). Reason: the demo folder `members/tumourA/test_images/` held left-over pictures of training and old patients (408, 223, 483) because the phase script never deleted old files. `gui/check_layout.py` enforces it on every pull request; members not yet moved only get a warning. Tumour A moved first; results unchanged.
- Phase 3 results table (18 Dec): the extra "test at 0.5" row and its confusion box are removed. It gave the same counts as the chosen cut-off 0.61, so it showed nothing new and only confused. Nothing else changed: test numbers identical.
- One feature file (18 Dec): the group keeps ONE feature table, `data/shared/group_features.csv`. Each member's Phase 3 writes its own rows into it and reads them back from it; the separate tables (`members/tumourA/results/phase3_features.csv`, `members/kidney1/results/tables/phase3_shared_features.csv`, `members/kidney2/outputs/phase3_features.csv`) are removed and `image_id` is added to the shared file. Only where the table is read from changed: no number changed. Kidney 1's own table was the current one (re-made from the saved slices: same numbers); the older shared rows had the 45 and 135 degree texture columns swapped and were replaced.
- Tumour B follow-up (19 Dec): Tumour B joined the one feature file (rows with member `Stephie`, all real, no placeholders). Phase 3 no longer saves a second copy of its table as an Excel file, and the default dataset path of her scripts is no longer a laptop path (set `KITS_DATASET`). Only where files are written changed: no result changed.
