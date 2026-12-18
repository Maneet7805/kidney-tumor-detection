# Kidney Tumour Detection (CT036-3-3 IPPR, group project)

Classical image processing on KiTS23 kidney CT slices: no deep learning, no pre-trained models, no HU values.
Each of the four members has their own code, their own patients and their own results, and all of it is shown in one shared window.

| Member | Target | Folder |
|---|---|---|
| Abdul | kidney | `members/kidney1/` |
| Suhail | kidney | `members/kidney2/` |
| Maneet | tumour | `members/tumourA/` |
| Stephie | tumour | `members/tumourB/` |

Every member does the same three phases:
1. **Enhancement:** six methods compared with PSNR and CNR on the training images; the best one goes on.
2. **Segmentation:** two classical methods per member (with morphology), scored with Dice and IoU.
3. **Classification:** 30 shared features per image, a classifier decides tumour or no tumour (or kidney or no kidney), scored on held-out test patients.

The methods are chosen on training images only. The test images only report the score.
Each member's folder has its own README with the methods and results. All rules and decisions are in `docs/rules.md`.

## Run the window

```
pip install -r requirements.txt
python gui/app.py
```

Pick a member at the top, then click **Open image** (one picture) or **Open folder**.
Nothing is preloaded: the member's own algorithm runs live on the picture you choose.
The tabs show each phase (enhancement, segmentation steps, classification), the left panel shows the numbers for
the opened image, and the bottom bar shows the member's training and test averages from the saved results.
Pictures to try: `data/tumourA/test/` (every member's pictures are in `data/<member>/train` and `test`).

Checks:

```
python gui/app.py --selftest        # draws every page for every member
python gui/check.py tumourA         # window numbers equal the member's own saved numbers (also kidney1, kidney2, tumourB)
```

## Folder map

```
gui/        the shared window (app.py, widgets.py, check.py) and adapters/ (one small file per member)
members/    each member's own code and results. Only edit your own folder
data/       pictures and tables: data/<member>/ and data/shared/group_features.csv (see data/README.md)
docs/       rules.md (read first), GUI wireframes, lecturer answers, assignment brief
```

## Results so far

| Member | Final methods | Test result |
|---|---|---|
| Maneet (Tumour A) | Butterworth low-pass; Multi-Otsu and Canny + seeded region growing; Logistic Regression | Dice 0.64 / 0.66; classification accuracy 0.78, AUC 0.79 |
| Abdul (Kidney 1) | see `members/kidney1/README.md` | test Dice 0.732 (median 0.894) |
| Suhail (Kidney 2) | see `members/kidney2/README.md` | see his README |
| Stephie (Tumour B) | see `members/tumourB/README.md` | see her README |

Maneet's set: 7 training patients (42 tumour + 14 no-tumour slices) and 3 test patients (17 tumour + 6 no-tumour slices).

## Contributing

Read `CONTRIBUTING.md`. Work on your own branch and open a pull request; `main` is protected.
