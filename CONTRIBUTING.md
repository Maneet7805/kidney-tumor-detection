# Contributing

For the three teammates (and any AI assistant they use: point it at this file and at `CLAUDE.md`).
The goal: you can change your own part and see it in the shared window without breaking anybody else's.

## 1. Where things are

```
gui/                  the shared window. app.py, widgets.py, check.py
gui/adapters/         ONE small file per member: tumourA.py, kidney1.py, kidney2.py, tumourB.py (+ common.py, shared helpers)
members/<you>/        your own code and result files
data/<you>/           your own pictures (see data/README.md)
docs/rules.md         the assignment rules and lecturer rulings. Read before any decision.
docs/gui_wireframe_group.png        the agreed look of every page
docs/gui_wireframe_live_image.png   the layout with nothing preloaded: one image at a time + averages bar
```

Your folders: `members/<you>/`, `data/<you>/`, `gui/adapters/<you>.py`. Do not edit anyone else's.
`gui/app.py`, `gui/widgets.py` and `gui/adapters/common.py` are shared: change them only in a pull request of their own, and say why.

## 2. The rules that decide marks (short version, full text in `docs/rules.md`)

- Classical methods only: no deep learning, no pre-trained models. Only algorithms from the lectures or the reference book. **No clustering.**
- **No HU values** as thresholds, windows or features: normalise to grey levels first.
- Use **different algorithms and different patients from your teammates** (Canny is the one shared helper that is allowed). Never use a patient from another member's list.
- Ground-truth masks are for scoring only, never an input to your method.
- Settings and methods are chosen on **training** images only. The test images never choose anything.
- At least 40 training images and 10 test images per organ.
- No images preloaded in the window: the user opens one image (or a folder) and everything is calculated live for it.
- Do not rename or move files, except to put your pictures in the standard layout: ALL your pictures in `data/<you>/train/` and `data/<you>/test/`, one patient never in both, no separate demo folder (`test/` is the demo). `python gui/check_layout.py` checks it and runs on every pull request. Tumour A is the worked example.
- No attribution lines (such as "Co-Authored-By" or "Generated with ...") in commit messages or pull request descriptions, including when an AI assistant writes them.

## 3. How to make a change

```
git clone <repo url>
git switch -c yourname/short-description         # your own branch, a copy of main
pip install -r requirements.txt
python gui/app.py                                # run the window from your branch to see how it looks
```

Edit only your own files. Before you push:

```
python -m compileall -q gui members              # no syntax errors anywhere
python gui/app.py --selftest                     # draws every page for all four members, must end without an error
python gui/check.py <yourname>                   # your window numbers must match your own result files
git add -A && git commit -m "what and why"
git push -u origin yourname/short-description
```

Then open a **pull request into `main`** on GitHub. Say what changed and which numbers moved. Maneet reviews it
(with help) and merges it. Do not push to `main` and do not merge your own pull request.

## 4. What your adapter has to provide (`gui/adapters/<you>.py`)

| Name | What it is |
|---|---|
| `NAME` | the name shown in the member list, e.g. `"Tumour A (Maneet)"` |
| `ORGAN` | `"kidney"` or `"tumor"` |
| `items()` | only used by the self-check: a few of your own images. The window itself never preloads |
| `segment(d)` | your final mask (a boolean array) for one image `d` |
| `pages(d)` | a dictionary with one entry per tab: `P1-1 P1-2a P1-2b P1-3 P1-4 P2-1 P2-2 P2-3 P2-4 P3-1 P3-2 P3-3` |
| `averages()` (optional) | one table of your training and test averages for the bottom bar of the window |
| `pages(d)["INFO"]` (optional) | a list of `(name, value)` pairs shown in the "This image" panel on the left |

`d` is a dictionary: `d["raw"]` (the scanner values), `d["kidney"]` and `d["tumor"]` (the doctors' masks, or `None`).
Build each page with the helpers in `gui/adapters/common.py` (`page`, `img`, `hist`, `bar`, `table`, `csv_table`).
Use plain method names in titles ("Multi-Otsu", "Canny + seeded region growing"), not "A" and "B".
Copy `gui/adapters/tumourA.py` as a worked example.

## 5. Pull request checklist (the reviewer will check these)

- [ ] Only your own folders changed (plus a clearly explained shared change, if any)
- [ ] No file renamed or moved, no files over 50 MB, no `.git` folders copied in
- [ ] `compileall`, `--selftest` and `check.py <you>` all pass
- [ ] No HU thresholds, no clustering, no deep learning, no test-set tuning
- [ ] No patient from another member's list
- [ ] Numbers in the window match your result files
