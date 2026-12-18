# Data

| Folder | What is in it |
|---|---|
| `tumourA/train/`, `tumourA/test/` | Maneet's pictures, split by patient. `case_XXXXX_zNNN.png` is the 16-bit scanner slice (value + 2048), `_kidney.png` and `_tumor.png` are the doctors' masks. A slice with an empty tumour mask is a no-tumour slice (Phase 3 only). Train: 42 tumour + 14 no-tumour slices; test: 17 + 6. `test/` is also the demo set |
| `tumourB/train/`, `tumourB/test/` | Stephie's slices as `.npz` files (raw scan values + kidney and tumour masks), split by patient. `test/` is the demo set |
| `shared/group_features.csv` | One row per image with the group's 30 shared features plus `has_kidney` / `has_tumor`, plus `image_id`. The group's ONE feature file: each member's Phase 3 writes its own rows into it and reads them back from it (`members/group_table.py`) |

**Standard layout for every member (checked by `gui/check_layout.py` on each pull request):** ALL of your pictures live in `data/<you>/train/` and `data/<you>/test/`, one patient never in both. No separate demo folder: the window's Open folder on `data/<you>/test/` is the demo. Image files are `case_XXXXX_zNNN.png` (or `.npz`); masks end in `_kidney` / `_tumor`.
The original KiTS23 scans are not in the repo (too big).
Patient (case) numbers are never shared between members.
