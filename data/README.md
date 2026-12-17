# Data

| Folder | What is in it |
|---|---|
| `tumourA/slices/` | Maneet's tumour slices. `case_XXXXX_zNNN.png` is the 16-bit scanner slice (value + 2048), `_kidney.png` and `_tumor.png` are the doctors' masks. 7 training patients (42 slices) and 3 test patients (17 slices): the test patients are 135, 274 and 427 |
| `tumourA/slices_no_tumour/` | Slices of the same kind with no tumour, in `train/` (14) and `test/` (6) folders. Used by Phase 3 only |
| `tumourB/` | Stephie's slices as `.npz` files |
| `shared/group_features.csv` | One row per image with the group's 30 shared features plus `has_kidney` / `has_tumor`, written by each member's Phase 3 (Maneet's rows are from `members/tumourA/results/phase3_features.csv`) |

Kidney 1 and Kidney 2 keep their images inside their own member folders (`members/kidney1/`, `members/kidney2/`).
The original KiTS23 scans are not in the repo (too big).
Patient (case) numbers are never shared between members.
