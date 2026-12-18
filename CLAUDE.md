# Instructions for AI assistants working in this repo (CT036-3-3 IPPR, KiTS23 kidney tumours)

Read, in this order: `CONTRIBUTING.md` (structure, workflow, checklist) then `docs/rules.md` (the assignment rules).
The person you are helping owns exactly one member folder. Touch only that member's files.

## Layout
- `gui/`: the shared Tkinter + Matplotlib window. `gui/adapters/<member>.py` connects each member's code to it.
- `members/<member>/`: that member's code and result files. `data/<member>/`: their pictures. `docs/`: rules and wireframes.
- Member ids: `tumourA` (Maneet), `kidney1` (Abdul), `kidney2` (Suhail), `tumourB` (Stephie).

## Hard rules
- Classical methods only; no deep learning, pre-trained models or clustering; only algorithms taught in the course.
- No HU thresholds, windows or features: work from normalised grey levels.
- Ground truth is for scoring only, never an input to a method. Choose methods and settings on **training** images only.
- Different algorithms and different patients from every other member. Never use another member's patient.
- The window preloads nothing: one opened image, calculated live.
- Every member's Phase 3 writes its rows into the group's ONE feature file `data/shared/group_features.csv` (it replaces only its own member's rows) and reads them back from it (only rows with its own member name). Do not keep a separate feature table of your own. Use the columns by name, never by position. Helper: `members/group_table.py`.
- No attribution lines (no "Co-Authored-By", no "Generated with") in commit messages or pull request descriptions.
- Do not rename or move files, except to put the member's pictures in `data/<member>/train/` and `data/<member>/test/` (see `CONTRIBUTING.md` section 3a; `python gui/check_layout.py`). Do not copy `.git` folders in. Do not push to `main`; work on a branch and open a pull request.

## Commands (run from the repo root)
- `python gui/app.py` runs the window. `python gui/app.py --selftest` draws every page for every member.
- `python gui/check_layout.py` checks the picture layout (also runs on every pull request).
- `python gui/check.py <member>` compares the window's numbers with the member's own result file.
- `python -m compileall -q gui members` is the basic syntax check.

## Style
Simple, short, reads top to bottom, one small function per job, library functions where they exist.
Every number has a written reason or says plainly that it was not tuned. Plain method names in anything the user reads.
Log every decision (what, why, and what was chosen on) in `docs/rules.md`. Never state in a report or a table
something that is not true: if a number was looked at on the test set, say so.
