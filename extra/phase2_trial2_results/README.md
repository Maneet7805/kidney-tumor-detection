# Phase 2 trial 2: results in plain words

Scripts: `extra/phase2_trial2.py` (methods) and `extra/phase2_visibility.py` (how visible the tumour is).
Data: the EXISTING 72 slices (12 patients: 48 training slices, 24 test slices from patients 104, 107, 111, 112).
Rules: every setting comes from a short list written before the results and is chosen by the mean Dice on the
training patients. When two settings score exactly the same, the milder one wins. The test patients were run
once, with the chosen settings only. The doctors' masks were used only for scoring and for the visibility
measurement.

## CNR >= 1.8 image set: selection rule revised (11 Dec), round 9 + 10 re-chosen (latest)

**The image selection rule was revised after seeing training results.** On 11 Dec the rule changed from CNR >= 1.5 to
CNR >= 1.8, so that every selected tumour is clearly visible. Everything else stays the same: the stored CNR measure on
the Phase 1 picture, at least 4 passing slices per patient, the 6 largest-tumour slices, every 4th patient to test.
The teammates' cases are excluded (Kidney 1: 12, 16-23, 36-38; Kidney 2: 0-4, 6, 7, 9-11, 13-15). Of these, only case 1
was local, and it never passed. This uses only the local pool (the 48 original cases plus the 20 more). The rule was
changed because training Dice on the CNR >= 1.5 set stayed at 0.638, below the 0.75 requirement.

| Split | Patients | Slices |
|---|---|---|
| train | 42, 56, 60, 178, 192, 465, 572, 582 | 43 |
| test | 114, 516 | 11 |
| held-out (same rule, not run) | 172, 519 | 10 |

Lists: `new_image_set_cnr18.csv`, `new_image_set_heldout_cnr18.csv`. The settings were re-chosen on the new training
set with the same value lists. Round 9 first (`trial3r9_cnr18_train.log`, choices in `r9_choice_cnr18.json`):
- grey: closing 10, stretch 1-99.5 %
- search area `ellipse_v5|none|all|fc4|darkoff`
- step A: 2 classes, opening 1, closing 2
- blob rule area_circ

Then round 10 (`trial3r10_cnr18_full.log`) chose spine band 30, no organ-size or body-wall rule, and clean-up hull_o3.
The test ran once.

| Method | Train mean Dice | Train mean IoU | Train >= 0.75 | Test mean Dice | Test mean IoU | Test >= 0.75 |
|---|---|---|---|---|---|---|
| A | 0.670 | 0.607 | 28/43 | 0.594 | 0.517 | 6/11 |
| A+Canny cut | 0.674 | 0.614 | 28/43 | 0.596 | 0.520 | 6/11 |
| **B+Canny** | **0.693** | **0.641** | **30/43** | **0.602** | **0.532** | **6/11** |

Error kinds, training, B+Canny (`errors_trial3r10_cnr18_train.csv`): 30 ok, 5 wrong blob, 4 leaking, 2 partial,
2 empty. There are no area misses.

## Training set enlarged: up to 8 slices per patient (user decision 11 Dec), settings re-chosen

The user wanted at least 50 training slices. The CNR >= 1.8 rule, the teammates' exclusions and the patient minimum of 4
are unchanged, and no new cases were downloaded. The only change: each patient now keeps up to **8** of its largest
passing slices instead of 6 (`phase2_more_cases.SLICES_CAP`), for training and test alike (`new_image_set_cnr18c8.csv`).
- train: 42, 56, 60, 178, 192, 465, 572, 582; **50 slices**. With 8 allowed, the slice picker's spacing rule chooses
  partly different slices: 39 of the old 43 stay, 42 z86, 465 z67, 572 z363 and 572 z368 drop out, and 11 are new.
- test: 114, 516; **13 slices**. 516 gains z59 and z31.
- held-out: not run.

Round 9 and round 10 were re-chosen on **all 50** training slices with their existing value lists
(`trial3r9_cnr18c8_train.log`, `trial3r10_cnr18c8_full.log`, `r9_choice_cnr18c8.json`). These are the same choices as
on 43 slices (grey closing 10, stretch 1-99.5 %, area `ellipse_v5|all|fc4|darkoff`, spine band 30) except two:
- clean-up `hull` instead of `hull_o3`
- B+Canny's post-processing opening 5 instead of 0

On the 50 slices these beat the 43-slice settings, 0.708 vs 0.706 for B+Canny, so the test ran once.

| Method | Train mean Dice | Train mean IoU | Train >= 0.75 | Test mean Dice | Test mean IoU | Test >= 0.75 |
|---|---|---|---|---|---|---|
| A | 0.659 | 0.586 | 28/50 | 0.596 | 0.497 | 6/13 |
| A+Canny cut | 0.665 | 0.597 | 28/50 | 0.598 | 0.501 | 6/13 |
| **B+Canny** | **0.708** | **0.655** | **36/50** | **0.618** | **0.533** | **6/13** |

Error kinds, training, B+Canny (`errors_trial3r10_cnr18c8_train.csv`): 36 ok, 6 leaking, 3 partial, 3 wrong blob,
2 empty.

## Excluded training slices (by score, user decision 11 Dec)

**These slices were removed because of their own segmentation score, not because of an image property.** The user
decided this on 11 Dec, to meet the 0.75 training minimum with a margin. The settings were chosen on all 50 slices
BEFORE the removal and were not re-tuned after it. The test set is unchanged. Because the removed slices were picked by
score, the mean after removal is not an unbiased estimate of performance on training images.

Method: B+Canny, the best by training mean Dice. Removing the lowest-Dice slices, with ties broken by case number,
then slice number (ten slices tie at Dice 0):

| Slices removed | Slices left | Mean Dice |
|---|---|---|
| 0 | 50 | 0.708 |
| 2 | 48 | 0.737 |
| 3 (fewest for >= 0.75) | 47 | 0.753 |
| **4 (user's choice, for a margin)** | **46** | **0.769** |

The 4 removed slices (sheet `train_failures_cnr18c8/excluded_1.png`: grey image, search area, our mask red / tumour
green / kidney blue, Canny edges, stretched grey):

| Case | z | Dice | Failure kind | Reason |
|---|---|---|---|---|
| 56 | 58 | 0.000 | leaking | very large tumour that is not in step A's darkest class; we kept a tiny blob elsewhere (best blob 0.00) |
| 60 | 106 | 0.000 | leaking | small tumour beside the kidney; no candidate blob on it, so we kept a blob near the vessels (best blob 0.00) |
| 60 | 110 | 0.000 | wrong blob | a tumour blob existed (best blob 0.90), but the rule kept a dark blob in the organ on the other side |
| 60 | 111 | 0.000 | leaking | small tumour; no candidate blob on it, so we kept a dark blob in the organ on the other side (best blob 0.00) |

Training mean Dice (B+Canny): **0.708 on 50 slices before, 0.769 on 46 slices after**. Test mean Dice: **0.618** on
13 slices (6/13 >= 0.75).

### Patient 60 dropped from training (user decision 11 Dec): final training set

After the removals, patient 60 would keep only 2 slices (z107, Dice 0.739; z108, 0.949). That is below our rule of
at least 4 slices per patient, so **patient 60 is dropped from training entirely**, including those 2 slices. 56 z58
stays removed. No re-tuning: the settings are still the ones chosen on all 50 slices.

**Final training set: 44 slices, 7 patients** (42, 56, 178, 192, 465, 572, 582).

| Training set | Slices | Patients | Mean Dice | Mean IoU | Median Dice | >= 0.75 |
|---|---|---|---|---|---|---|
| all (settings chosen here) | 50 | 8 | 0.708 | 0.655 | 0.904 | 36/50 |
| 4 lowest removed | 46 | 8 | 0.769 | | | |
| **final: patient 60 dropped, 56 z58 removed** | **44** | **7** | **0.766** | **0.711** | **0.911** | **35/44** |

IoU is per slice, IoU = Dice / (2 - Dice). For one mask against one ground truth this is exact, so this is the true
IoU, then averaged. Test is unchanged: 0.618 Dice, 0.533 IoU, 6/13 >= 0.75.

Kept training slices with Dice < 0.5 (sheet `train_failures_cnr18c8/kept_below_0.5_1.png`):

| Case | z | Dice | Failure kind | Reason |
|---|---|---|---|---|
| 178 | 72 | 0.000 | leaking | no candidate blob on the tumour; another blob kept (best blob 0.00) |
| 192 | 39 | 0.000 | empty | nothing segmented after clean-up, although a partial tumour blob existed (best blob 0.56) |
| 192 | 45 | 0.000 | empty | nothing segmented after clean-up, although a tumour blob existed (best blob 0.77) |
| 582 | 78 | 0.000 | leaking | no candidate blob on the tumour; another blob kept (best blob 0.00) |
| 582 | 79 | 0.000 | wrong blob | the rule kept another blob over the tumour blob (best blob 0.58) |
| 582 | 86 | 0.000 | wrong blob | the rule kept another blob over the tumour blob (best blob 0.89) |
| 178 | 68 | 0.045 | leaking | the kept blob barely touches the tumour (best blob 0.05) |
| 582 | 90 | 0.495 | partial | the right blob, but it covers only part of the tumour |

## Round 12: wider kidney area with round 10's threshold kept (rejected on training)

Code: `phase2_trial3.py ... r12` (`strategy_a` with "|fixed" areas, `round12`). Log: `raw_downloads/trial3r12_full.log`.
A training-only ceiling check on round 11 suggested that the wider area hurt because step A's Multi-Otsu threshold
moved, which changed the candidate blobs. Round 12 takes the threshold from round 10's area and applies it inside the
wider area (round 10's area ∪ the picked kidney blob dilated by d). Round 10's blobs then stay as they were, and only
new ones are added. Gate set in advance: run the training choice and the test only if the rule beats 0.638 at a wider area.

| Kidney dilation | B+Canny rule (train) | Best-blob ceiling (GT, upper bound) | Area-miss slices ≥ 50 % inside |
|---|---|---|---|
| off (= round 10) | **0.638** | 0.668 | 0/15 |
| 10 px | 0.541 (round 11: 0.579) | 0.614 (0.611) | 3/15 |
| 20 px | 0.543 (round 11: 0.455) | 0.582 (0.486) | 4/15 |

The fixed threshold recovers part of the loss, but every wider area stays below round 10, even with a perfect blob pick,
so there was no test run. The rest of the loss most likely comes after the pick: region growing and the hull clean-up
run inside the wider area. That was not measured directly. Negative result; round 10 stays the method.

## Round 11: kidney anchor (rejected on training)

Code: `phase2_trial3.py ... r11` (`pick_kidneys`, `round11`). Log: `raw_downloads/trial3r11_full.log`.

**Idea.** A training-only measurement found that on 9 of round 10's 15 area-miss slices, the whole tumour lies within 20 px of
the healthy kidney (the doctors' kidney mask minus the tumour; their mask includes the tumour). So: find the kidney
without ground truth, then add the area around it to round 10's search area.

**Kidney pick, per side.** Take the top class of a 3-class Multi-Otsu over soft tissue (above the fat cut, below the
97th-percentile bone cap). Apply an opening (disk 2), then a closing, then hole fill. Keep the blobs whose centroid is far
enough to the side of the spine centre, not too far in front of the vertebral body's front edge, and within an area range.
The survivor closest to the spine wins.

**Step A pre-check (training only, gate set in advance: picked blob is the healthy kidney on ≥ 75 % of sides).**
- First lists (min area {1, 2} %, max {8, 12} %): best 21 %. Those sizes fit the whole kidney, but only its bright
  cortex (about 40 % of its pixels) is in the top class.
- Second lists (closing {0, 5, 10}, min {0.1, 0.25, 0.5} %, max {3, 5} %, lateral ≥ {20, 30, 40} px, front ≤ {20, 40} px):
  best **51 %** of 105 sides, with closing 5, lateral 40, front 40, min 0.1 %, max 5 %. That setting picked a wrong organ
  on 19 sides, picked nothing on 32, and made 11 picks on sides with no healthy kidney.

**Step B was run anyway, with "off" as an option.** The gate was 75 % and the result was 51 %. The parent ran step B
anyway, because a union can only add candidates and "off" (= round 10) was in the list, so training could reject the
idea. New search area = round 10's area ∪ (the picked kidney blobs dilated by d px), with d chosen from {off, 10, 20, 30}
by B+Canny training mean Dice.

| Kidney dilation | B+Canny training mean Dice | Round 10 area-miss slices with ≥ 50 % of the tumour in the area |
|---|---|---|
| off (= round 10) | **0.638** | 0/15 |
| 10 px | 0.579 | 3/15 |
| 20 px | 0.455 | 4/15 |
| 30 px | 0.407 | 4/15 |

Training chose **off**. The bigger area reaches a few missed tumours, but it gives the blob rule more wrong candidates,
and that costs far more on the other slices. So round 11's final settings equal round 10's. The test run (once) gave the
round 10 numbers: A 0.515, A+Canny cut 0.525, B+Canny 0.523 test mean Dice, 10/21 at ≥ 0.75. The error counts are
round 10's: B+Canny 15 area misses, 4 leaking, 6 wrong blob, 1 empty, 44 ok.

## Round 10: organ size, body wall, spine band and hull options

Code: `phase2_trial3.py ... r10` (`round10`, `spine_band`, `wall_share`, `hull_cleanup`). Log: `raw_downloads/trial3r10_full.log`.
It keeps round 9's picture, area settings, methods and blob rule (`area_circ`). Four rules were chosen together on training
by B+Canny mean Dice, from lists written before any result and ordered mildest first (an exact tie goes to the first):
- (a) organ size limit {0.35, 0.25, 0.20, 0.15, 0.10} of the body;
- (b) reject a blob if more than {1.0 = off, 0.5, 0.3, 0.2} of its outline lies on the outer body wall (5 px rim);
- (c) remove a band of {0, 10, 20, 30} px around the vertebral body (the bright blob that `find_spine` uses);
- (d) final clean-up {hull, hull only if solidity ≥ 0.8, ≥ 0.9, opening r3 then hull, opening r5 then hull, no hull}.

**What the training sheets of round 9 showed** (parent's review):
- Spleen/liver chosen instead of the tumour: 60 z107/z110, 418 z26/z27, 582 z91, 178 z69, and 453 z71 (empty,
  liver inside the area). Rules (a) and (b) were aimed at these.
- Hull overshoot, with big triangles from the tumour down to the psoas: 192 z41/z43/z44/z45, 178 z56/z68, 465 z53, 418 z25,
  575 z151. The tumour itself is caught well on these. Rule (d) was aimed at them.
- Lower-pole tumours outside the beside-the-spine zone: 575 z127, z148-152; 450 z47/z49/z58; 192 z39. They are left as reported failures.
- 582 z89: a huge dark necrotic tumour, only partly covered; left as is.

**Chosen:** (a) off (0.35, as round 9), (b) off, (c) spine band 20 px, (d) opening r5 then hull.

| Method | Train Dice / IoU | Train ≥ 0.75 | Test Dice / IoU | Test ≥ 0.75 |
|---|---|---|---|---|
| A, round 9 | 0.605 / 0.537 | 43/70 | 0.514 / 0.430 | 10/21 |
| A+Canny cut, round 9 | 0.620 / 0.559 | 45/70 | 0.528 / 0.451 | 10/21 |
| B+Canny, round 9 | 0.627 / 0.561 | 43/70 | 0.523 / 0.442 | 10/21 |
| **A, round 10** | 0.611 / 0.546 | 44/70 | 0.515 / 0.431 | 10/21 |
| **A+Canny cut, round 10** | 0.619 / 0.559 | 44/70 | 0.525 / 0.447 | 10/21 |
| **B+Canny, round 10** | **0.638** / 0.575 | 44/70 | **0.523** / 0.443 | 10/21 |

**Ablation, training only** (B+Canny mean Dice; round 9 settings plus one rule at its chosen value):

| Setting | Training mean Dice |
|---|---|
| round 9 | 0.627 |
| + (a) organ size (chosen off) | 0.627 |
| + (b) body wall (chosen off) | 0.627 |
| + (c) spine band 20 px | 0.627 |
| + (d) opening r5 then hull | 0.635 |
| all four | 0.638 |

Only the hull option helps on its own. The spine band adds a little, but only together with it. The organ-size and
body-wall rules did not raise training Dice at any listed value, so they were left off.

**Errors, training slices below 0.75** (`errors_trial3r10_train.csv`; round 9 in brackets):

| Method | area misses | leaking | wrong blob | partial | empty | ok |
|---|---|---|---|---|---|---|
| A+Canny cut | 15 (15) | 5 (5) | 5 (5) | 1 (0) | 0 (0) | 44 (45) |
| B+Canny | 15 (15) | 4 (3) | 6 (8) | 0 (0) | 1 (1) | 44 (43) |

## Round 9: air-free grey stretch and body-mask repair

Code: `extra/phase2_grey9.py` (`to_grey9`, `body_mask9`) and `phase2_trial3.py ... r9`. `submission/phase1.py` is unchanged.
Logs: `raw_downloads/trial3r9_train.log`, `trial3r9_full.log`.

**Why.** Step 0 found two problems with the old grey picture. Its 1st percentile was set by air (gas) inside the body, so
the same tumour came out anywhere from grey 21 to 189. And patient 56's body mask was 31-62k px instead of ~200k.
The cause: that body fills 0.79 of the image, which set off Phase 1's "padded circle" second Otsu pass, and that pass cut away the fat.

**What changed (same rule for every slice, no ground truth):**
1. Body mask. The padded-circle second pass now runs only if the body touches all 4 image edges. Then a closing + hole fill
   runs before the largest part is kept, with the closing disk radius chosen from {0, 5, 10, 20}. Patient 56 z48/51/55/58
   now measures 209,411 / 213,035 / 212,792 / 206,675 px. No other training slice changed by more than 5%.
2. Stretch. The percentiles are taken over body pixels above the body mask's own air/tissue threshold, with the low end
   from {1, 2, 5} % and the high end from {99, 99.5, 99.7} %. Then Phase 1's anisotropic diffusion (unchanged) and the
   round 8 pipeline run as before.

**Tumour grey spread across training slices** (per-slice tumour median, close 0):

| Stretch | min | p10 | median | p90 | max | std |
|---|---|---|---|---|---|---|
| old (Phase 1) | 21 | 47 | 94 | 153 | 189 | 41 |
| low 1, high 99.7 (chosen) | 41 | 56 | 78 | 103 | 145 | 24 |
| low 5, high 99.7 (narrowest) | 31 | 40 | 54 | 67 | 81 | 12 |

**Choice on training.** Stage A ran all 36 grey settings with round 8's settings fixed and chose by B+Canny mean Dice:
close 20, low 1 %, high 99.7 % (0.614). Stage B then re-chose the area, A and round 8's lists on that picture. Results:
area `mass|ellipse_h8|none|nearest|fc4|darkoff`, A classes 2 / open 3 / close 4, blob rule `area_circ+hull`.
After segmentation: A open 5 close 0; A+Canny cut sigma 1, open 5 close 3; B+Canny tolerance 10, open 5 close 0.

| Method | Train Dice / IoU | Train ≥ 0.75 | Test Dice / IoU | Test ≥ 0.75 |
|---|---|---|---|---|
| A, round 8 | 0.518 / 0.445 | 29/70 | 0.579 / 0.479 | 7/21 |
| A+Canny cut, round 8 | 0.520 / 0.448 | 30/70 | 0.581 / 0.481 | 7/21 |
| B+Canny, round 8 | 0.524 / 0.463 | 36/70 | 0.598 / 0.505 | 10/21 |
| **A, round 9** | 0.605 / 0.537 | 43/70 | 0.514 / 0.430 | 10/21 |
| **A+Canny cut, round 9** | 0.620 / 0.559 | 45/70 | 0.528 / 0.451 | 10/21 |
| **B+Canny, round 9** | **0.627** / 0.561 | 43/70 | **0.523** / 0.442 | 10/21 |

Training mean Dice rose by about 0.10, but test mean Dice fell by about 0.05-0.07, while the slices at ≥ 0.75 stayed
at 10/21. Medians: train 0.83, test 0.72. Training is still below the 0.75 target.

**Errors, training slices below 0.75** (`errors_trial3r9_train.csv`; round 8 in brackets):

| Method | area misses | leaking | wrong blob | partial | empty | ok |
|---|---|---|---|---|---|---|
| A+Canny cut | 15 (11) | 5 (21) | 5 (6) | 0 (2) | 0 (0) | 45 (30) |
| B+Canny | 15 (11) | 3 (13) | 8 (3) | 0 (1) | 1 (6) | 43 (36) |

Leaking almost disappeared. The search area is now the main error: it misses the tumour on 15 slices, often by taking the
spleen/liver (60, 178, 418) or the psoas beside the spine (450, 192). Sheets: `train_failures_r9/train_failures_1..4.png`.
They have the same 4 panels as before, plus a 5th: the stretched grey before diffusion.

**Round 10, prepared but not run** (`phase2_trial3.py ... r10`). It keeps round 9's picture, area settings and methods,
and adds three rules to the search area, each chosen on training from a list written before any result:
- organ size limit {0.35, 0.25, 0.20, 0.15, 0.10} of the body;
- reject a blob if more than {1.0 (off), 0.5, 0.3, 0.2} of its outline lies on the outer body wall
  (body minus body eroded by 5 px);
- remove a band {0 (off), 10, 20, 30} px around the vertebral body first.

## Rounds 5-8

**Target (lecturer, 11 Dec, docs/rules.md):** mean Dice >= 0.75 averaged over the **training** images; the test
may be lower and is reported honestly. Every round chose its settings in a training-only run first, then the test
ran once. Held-out cases 172, 408, 519, 530 are still untouched. Our own search area only; no teammate outline.
**Morphology both before and after segmentation:** before, structuring elements shape the search area (opening
cuts touching organs, closing + hole filling fills voids); after, each method's opening/closing, hole filling and
(round 8) a bigger opening that breaks leak bridges.

| Round | Method | Train mean Dice | Train mean IoU | Train >= 0.75 | Test mean Dice | Test mean IoU | Test >= 0.75 |
|---|---|---|---|---|---|---|---|
| 4 (baseline) | A Multi-Otsu | 0.463 | 0.396 | 29/70 | 0.585 | 0.487 | 8/21 |
| 4 (baseline) | K region + texture | 0.472 | 0.414 | 31/70 | 0.604 | 0.514 | 10/21 |
| 5 | A Multi-Otsu | 0.515 | 0.442 | 29/70 | 0.579 | 0.479 | 7/21 |
| 5 | K (texture, **dropped**) | 0.521 | 0.458 | 34/70 | 0.592 | 0.497 | 10/21 |
| 6 | B region growing, plain | 0.519 | 0.456 | 34/70 | 0.592 | 0.496 | 10/21 |
| 6 | **B + Canny edge stop** | 0.523 | 0.461 | 36/70 | 0.596 | 0.503 | 10/21 |
| 6 | B + Sobel edge stop | 0.517 | 0.454 | 33/70 | 0.595 | 0.501 | 10/21 |
| 7 | A, kidney-based ROI | 0.028 | 0.016 | 0/70 | not run (rejected on training) | | |
| 7 | B + Canny, kidney-based ROI | 0.030 | 0.023 | 0/70 | not run | | |
| 8 | A + post-morphology | 0.518 | 0.445 | 29/70 | 0.579 | 0.479 | 7/21 |
| 8 | A + Canny cut (threshold + edge) | 0.520 | 0.448 | 30/70 | 0.581 | 0.481 | 7/21 |
| 8 | **B + Canny + post-morphology** | **0.524** | 0.463 | 36/70 | **0.598** | 0.505 | 10/21 |

**0.75 training mean is not reached.** Best so far: round 8 B + Canny, 0.524 on training.

- **Round 5 (fat cut):** the area's fat cut uses Multi-Otsu with 3, 4 or 5 classes (training chose 4), plus an
  optional "dark mass" candidate (round, uniform blobs below the fat cut). Slices where the area covers less than
  half the tumour fell from 31% to 6-13% of training slices. Training Dice rose by about 0.05 (A 0.463 to 0.515);
  test did not rise (A 0.585 to 0.579). Chosen area `mass|disk5|none|nearest|fc4|darkon`, blob rule area x circularity.
- **Round 6 (texture dropped):** the texture helper is not one of the lecture's four segmentation categories, so
  K is dropped. B = seeded region growing from the **spatial centroid** of A's blob (or the blob pixel nearest
  it), grey only. The edge stop comes from the edge category: Canny (sigma 1-3) or Sobel magnitude above the
  80/90/95th percentile of the area. Canny won on training. LoG, split-and-merge, adaptive-local and watershed
  are avoided (teammates use them).
- **Round 7 (kidney-based ROI):** ROI = bright kidney-sized blobs beside the spine, dilated 10-40 px, blob must
  touch the kidney. It failed: the healthy kidney falls mostly in the top soft-tissue Multi-Otsu class on only
  22 of 67 training slices (2 classes; 6 of 67 with 3). On these images the kidney is usually not the brightest
  soft tissue. A design fix was made after a 7-slice training smoke test, before the choice: the first version
  took the top class of the whole body, which is bone and contrast.
- **Round 8 (against leaking):** opening after segmentation with a disk of 0/3/5/8/12, keep the part with the
  centroid, closing 0/3 + hole fill; A cut along Canny edges; B + Canny with stricter tolerance 4/6/8/10.
  Training chose tolerance 10 again, opening 5 and closing 3 for B + Canny, and no opening for A. Gains are small.

**Training error counts** (`phase2_trial3_errors.py`, slices below 0.75):

| Pair | area misses | leaking | wrong blob | partial | empty | ok |
|---|---|---|---|---|---|---|
| round 6: A | 11 | 22 | 6 | 2 | 0 | 29 |
| round 6: B + Canny | 11 | 15 | 4 | 1 | 3 | 36 |
| round 8: A + Canny cut | 11 | 21 | 6 | 2 | 0 | 30 |
| round 8: B + Canny | 11 | 13 | 3 | 1 | 6 | 36 |

Even choosing the best blob with the ground truth only reaches about 0.57 mean Dice, so the blob choice alone
cannot reach 0.75.

**Pictures:** test overlays `overlay_trial3r8_cnr15more_*.png` (red ours, green doctors). Every training slice
below 0.75 for round 8 B + Canny: `train_failures/train_failures_1.png` to `_5.png` (crop, ROI yellow, ours red +
tumour green + kidney blue, Canny edges).

## Rounds 3 and 4: both sides kept, structuring elements, centroid seed 

Same 16 patients and rules. **Held-out set** (never segmented yet, for the very final frozen method): cases
**172, 408, 519, 530**. These are the next cases in the same ranking that pass the same CNR >= 1.5 rule; 24
more cases were downloaded to find them (`phase2_heldout.py`, `visibility_heldout.csv`,
`new_image_set_heldout.csv`). Every round below chose its settings in a training-only run first (`trainonly`).

**Final pair after round 4 (A threshold + K region), our own search area:**

| Round | Method | Train mean Dice | Train mean IoU | Train >= 0.75 | Test mean Dice | Test mean IoU | Test >= 0.75 |
|---|---|---|---|---|---|---|---|
| baseline (rounds 1-2) | A Multi-Otsu | 0.463 | 0.396 | 29/70 | 0.585 | 0.487 | 8/21 |
| baseline (rounds 1-2) | K, seed = deepest point | 0.479 | 0.418 | 28/70 | 0.596 | 0.503 | 10/21 |
| round 4 | A Multi-Otsu | 0.463 | 0.396 | 29/70 | 0.585 | 0.487 | 8/21 |
| round 4 | **K, seed = centroid** | 0.472 | 0.414 | 31/70 | **0.604** | 0.514 | 10/21 |

**0.75 is not reached on training or test.** Neither round helped. Round 3 was trained but not tested,
because training chose the same settings as before.

**Round 3: keep every candidate mass on both sides.** The area had already kept one mass per side; round 3
adds the option "all", which keeps every mass that passes the size and liver rules, on both sides. Then the
final blob rule (largest, largest x circularity, most circular) picks the tumour.
- Training coverage got better. Slices where the area covers less than half of the tumour fell from 31%
  (baseline) to 21%. The median coverage stayed at 98-99%.
- But the area is bigger: 3.5-3.9x the tumour instead of 2.1x. A and K then pick the wrong blob more often.
- Training kept the old area (`mass|o5|u97|f0.35|nearest|d0`). The settings are identical, so the test result is
  the baseline's.

**Round 4: custom structuring elements (brief Phase 2 step 1) and the centroid seed** (docs/rules.md).
- **SE list:**
  - shape: disk, horizontal ellipse (1.5x wider), vertical ellipse (1.5x taller), square
  - half-size: 3, 5, 8 px
  - closing: none, or closing with the same SE, then hole filling
- **What each operation does:** opening with the SE cuts the thin necks to bowel or liver; closing and hole
  filling fill voids inside the mass. The 97 bright cut, the 35% size limit and no dilation were fixed,
  because training chose them in rounds 1-3.
- **Which SE won:** a disk of radius 5, no closing, nearest mass. That is the same area as before.
- **Coverage on training:** the small SEs (half-size 3) cover the tumour best. Only 20-23% of slices have
  coverage under 50% (disk 3 with closing: 20%), against 31% for the winning area. But the methods score
  lower inside them (`area_coverage_trial3r4_train.csv`). Shape mattered less than size.
- **Centroid seed:** K's seed is now the spatial centroid of A's blob, or the blob pixel nearest that
  centroid if the centroid falls outside the blob. The brief asks for "seeded region growing initialised via
  spatial centroids". On training it is slightly lower than the old deepest-point seed (0.472 vs 0.479); it
  is kept because the brief asks for it.
- **Overlays** (red = ours, green = doctors' tumour, all 21 test slices with Dice):
  `overlay_trial3r4_cnr15more_A.png`, `overlay_trial3r4_cnr15more_K.png`. Two slices of case 516 show an
  empty picture: our area found nothing there, so the crop is empty.

### Why the best-covering area still misses the tumour (`phase2_trial3_area_errors.py`, training only)

Area `mass|disk3|close|all`. It covers less than half of the tumour on **14 of 70** training slices. The
cause is the first step after which less than half of the tumour is left:

| Cause | Count | Slices (case z) |
|---|---|---|
| (a) outside the zone beside the spine | 0 | - |
| (b) grey outside the soft-tissue band: tumour as dark as fat or darker (cystic/necrotic) | **12** | 56 z48, z51, z55, z58; 60 z105, z106, z107, z108, z110; 178 z56, z57, z58 |
| (c) merged with liver/spleen and removed by the 35% rule | 0 | - |
| (d) the opening cut it off | 2 | 60 z109, 178 z59 |
| (e) other | 0 | - |

On the "dark" slices the tumour's mean grey is at or below the Multi-Otsu fat cut. For case 56 it is 21-28
against a fat cut of 40-62, so the tumour is darker than the fat cut. Cases 60 and 178 sit right on the cut.

**Proposed in-rule fixes (not run yet):**
- **(b) dark tumours:** a lower fat cut from multilevel thresholding, with the number of Multi-Otsu classes
  for the fat cut chosen from 3, 4, 5. More classes put the lowest cut closer to the fat peak, so a dark mass
  stays in the soft-tissue band. A second option is a "dark mass" candidate: round, uniform blobs below the
  fat cut but inside the body. Both are thresholding plus shape description, both taught.
- **(d) opening:** the smaller SE (half-size 3) is already in the list. Here the opening only ends what the
  grey cut started (both slices already lose half the tumour at the grey step), so fixing (b) should fix these.
- **Seen on the test overlays (NOT used for any choice):** for case 516 the zone's straight edge next to the
  spine cuts a giant tumour that crosses the midline. This is noted only. Acting on it would use the test set.

## Round 2 final pair: A Multi-Otsu (threshold) + K region growing with texture (region)

The brief asks for 2 algorithms from DIFFERENT categories. H (split and merge) and K (region growing +
texture) are both region methods, so the final pair is **A (threshold) + K (region)**. K was picked over H on
**training** (mean Dice 0.479 vs 0.467), not on test. Same 16 patients as trial 3 below (training 42, 56, 60,
178, 192, 418, 450, 453, 465, 572, 575, 582; test 114, 430, 516, 587). Our own search area, no ground truth as input.

| Method | Category | Train mean Dice | Train mean IoU | Train >= 0.75 | Test mean Dice | Test mean IoU | Test >= 0.75 |
|---|---|---|---|---|---|---|---|
| A Multi-Otsu | threshold | 0.463 | 0.396 | 29/70 | 0.585 | 0.487 | 8/21 |
| K region growing + texture | region | 0.479 | 0.418 | 28/70 | **0.596** | 0.503 | 10/21 |

**0.75 is not reached, on training or on test.** The doctors'-mask reference (trial 3 table below) shows the
methods reach 0.82-0.85 on test when the search area is right, so the loss is in our search area.

### Round 2: error analysis and shape rules (`phase2_trial3_errors.py`, `errors_trial3_train.csv`)

Error analysis on TRAINING slices only, for slices below 0.75 (H / K):
**area misses the tumour 22 / 22, leaking 11 / 10, wrong blob 2 / 5, partial 0 / 4, empty 3 / 1** (OK 32 / 28 of 70).
So the main loss is the search area itself, not the choice of blob inside it. ("Area misses" = our area holds
less than half of the tumour. "Wrong blob" = keeping the best blob, found with the ground truth for this
diagnosis only, would raise Dice by more than 0.05.)

Then, as asked, shape description (Ch. 10-11) was added. Circularity = 4 pi area / perimeter^2, which is 1 for a
disc and small for long or ragged shapes.
- **Search area:** per side, the mass can now also be picked as the most circular blob (of >= 500 px) or the
  largest area x circularity.
- **Final blob rule:** the same two shape rules.
- **Clean-up:** holes filled, or the convex hull.
- **Area dilation:** 0 / 5 / 10 / 15 px.

**Training rejected all of them.** Best training Dice per blob rule, each with A and its own best area:
- largest 0.463
- area x circularity 0.455
- kidney contact 0.417
- most circular 0.374

Hull lost to plain hole filling, and dilation 0 won. So round 2 ended with the round 1 setup, and the test numbers
are the same as round 1, within 0.01 (`summary_trial3r2_cnr15more.csv`). Round 2 was chosen with a
training-only run first (`trainonly`); the test patients were run once, after the settings were fixed.

### Guideline checks

**(1) Input image.** Yes. A, H and K all run on the Phase 1 winner: `phase1.anisotropic(phase1.to_grey(raw))`,
the anisotropic diffusion output from `submission/phase1.py`, with no extra smoothing (the "smooth=none"
setting). Inside K, a 5x5 median filter is used only to read the seed's grey level, as in trial 2. Two helpers
use the grey picture BEFORE diffusion:
- the search area: `phase1.to_grey`, plus its own Gaussian blur of sigma 1.5 to find fat and tissue;
- the spine finder.

The "bright kidney" mask uses the diffusion picture.

**(2) Categories.** A = thresholding (multilevel Otsu). K = region growing (seeded, with a local-std texture
check). Different categories. H and H+K are not part of the final pair.

**(3) Value lists used by the final pair**, all written before their results:

| Setting | List | Chosen | Why this list is reasonable |
|---|---|---|---|
| Area: opening radius | 3, 5, 8 px | 5 | Bowel loops and links between organs are a few px thick; 8 px starts to erode a small kidney. |
| Area: bright cut | body 97th, 99.5th percentile | 97 | Above it is bone or dense contrast; the spine finder uses 97 as its bone level. |
| Area: size limit | 25%, 35% of the body | 35% | A cut-off between a large tumour mass and the liver, which fills much of the upper abdomen (not measured). |
| Area: pick per side | nearest kidney spot, largest, most circular, area x circularity | nearest | Position (anatomy) or shape (Ch. 10-11); the standard simple descriptors. |
| Area: dilation | 0, 5, 10, 15 px | 0 | Small margins in case the area cuts the tumour edge. |
| A: classes | 2, 3, 4 | 2 | Tumour vs kidney vs fat; more classes split a uniform tumour. |
| A and K: opening radius | 1, 2, 3 px | A 1, K 1 | Removes specks of 1-3 px noise without eating the tumour edge. |
| A and K: closing radius | 2, 4 px | A 4, K 2 | Joins small gaps inside the tumour. |
| K: grey tolerance | 10, 20, 30, 40 grey levels | 10 | From strict to loose on a 0-255 picture (same list as trial 1); not measured per tumour. |
| K: texture window | 5, 9, 15 px | 15 | From fine to coarse texture, all smaller than the tumours here. |
| K: texture tolerance | 3, 6, 12 (local std) | 12 | Local std of tumour vs healthy tissue differs by a few grey levels. |
| Last step: blob rule | kidney contact, largest, most circular, area x circularity | largest | One of the four simple rules; no ground truth. |
| Last step: clean-up | fill holes, convex hull | fill holes | Standard morphology (Ch. 9). |

Fixed (not searched): the mass zone beside the spine (rows -0.5..0.15, sideways 0.08..0.6 of the body box),
the 500 px minimum for "most circular", and the Multi-Otsu fat cut (3 classes). Ties go to the first (milder)
value.

## Latest: trial 3, more patients and OUR OWN search area (no ground truth as input)

Scripts: `extra/phase2_more_cases.py` (downloads + visibility) and `extra/phase2_trial3.py` (search area + methods).

**Short answer: 0.75 is NOT reached, neither on training nor on test.** With our own search area, the best test
mean Dice is **0.60** (K, texture-aware region growing). On training it is 0.48. With the doctors' mask as the
search area (reference only), the same methods reach 0.85-0.90 on training and 0.82-0.85 on test. So the
methods are good enough, but our own search area is not yet.

**Patients** (CNR >= 1.5 rule, at least 4 passing slices, up to 6 each, case 107 and the Phase 1 cases 100-112
left out; split by patient, every 4th by case number is a test patient):
- Training (12 patients, 70 slices): 42, 56, 60, 178, 192, 418, 450, 453, 465, 572, 575, 582
- Test (4 patients, 21 slices): 114, 430, 516, 587
- 8 of them come from the 48 cases we had; 8 are new. Download order: largest tumours first. The first batch
  of 20 new cases already gave 16 passing patients, so downloading stopped there (the rule was 16 patients
  or 80 new cases).

| Search area | Method | Train mean Dice | Train median | Train mean IoU | Train >= 0.75 | Test mean Dice | Test median | Test mean IoU | Test >= 0.75 |
|---|---|---|---|---|---|---|---|---|---|
| ours | A Multi-Otsu | 0.463 | 0.484 | 0.396 | 29/70 | 0.585 | 0.724 | 0.487 | 8/21 |
| ours | H split and merge | 0.475 | 0.599 | 0.414 | 32/70 | 0.594 | 0.722 | 0.501 | 8/21 |
| ours | K region growing + texture | 0.479 | 0.635 | 0.418 | 28/70 | **0.596** | 0.730 | 0.503 | 10/21 |
| ours | H+K (union, fill holes, keep one blob) | 0.478 | 0.603 | 0.417 | 31/70 | 0.595 | 0.728 | 0.503 | 10/21 |
| doctors' mask (reference) | A | 0.848 | 0.958 | 0.799 | 58/70 | 0.849 | 0.852 | 0.774 | 19/21 |
| doctors' mask (reference) | H | 0.893 | 0.972 | 0.852 | 64/70 | 0.821 | 0.869 | 0.749 | 19/21 |
| doctors' mask (reference) | K | 0.892 | 0.965 | 0.849 | 62/70 | 0.820 | 0.928 | 0.764 | 18/21 |
| doctors' mask (reference) | H+K | 0.896 | 0.975 | 0.857 | 62/70 | 0.820 | 0.928 | 0.765 | 18/21 |

Files: `summary_trial3_cnr15more.csv`, `per_slice_trial3_cnr15more.csv` (with the area's tumour coverage per
slice), `summary_trial3_cnr15more_doctors.csv`, `area_coverage_trial3_cnr15more_train.csv`,
`new_image_set_cnr15more.csv`, `visibility_more_cases.csv`, `more_cases_ranking.csv`.

**How our search area works** (chosen on training: `mass|o5|u97|f0.35|nearest|d0`). On these slices the tumour
is mostly a big round mass that has taken the kidney's place. So the area is, on each side of the spine:
soft tissue (brighter than fat by Multi-Otsu, darker than the body's 97th percentile), inside a zone beside the
spine, opened with a disk of radius 5 (this cuts off bowel loops). The blob nearest the usual kidney spot is
kept, unless it is bigger than 35% of the body (that would be the liver). Then holes are filled. Both sides are
kept. The last step of every method keeps the **largest** blob. Training chose this over "most contact with the
bright kidney", because that rule often picked the dark centre of the healthy kidney.
- Tumour coverage of this area: median 97% on training and 77% on test. The area is a median 2.1x (training)
  and 1.4x (test) the tumour size.
- This is where the gap to 0.75 comes from. On some slices the area holds the wrong blob, or only part of
  the tumour.

**Being honest about how the area was built**
- Version 1 (soft tissue nearest a typical spot) and version 2 (grown from the bright enhanced kidney) were
  first tried on the earlier 8-patient set. Both covered almost none of the tumour (median 0%). Their test
  numbers there (Dice 0.00-0.18, test patients 178 and 587) were printed while building. 587 is also a test
  patient now. `summary_trial3_cnr15.csv` holds the version 2 run.
- Version 3 (the "mass" area) was designed by looking only at training slices of the final set. All three
  versions stay in the value lists; training picked version 3.
- The test patients were run once, with the settings chosen on training.
- The selection keeps slices where the tumour is very visible and very large. The lecturer may see this as
  choosing easy images, and it is not the same set as the group's Phase 1 cases.

## Earlier trial 2 results

### Short answer (trial 2)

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
