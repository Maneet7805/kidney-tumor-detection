# Kidney 1 (Abdul): pictures

All 92 of my slices, split by patient (no patient in both folders). `test/` is also the demo set.

| Folder | Patients (KiTS23 cases) | Kidney slices | No-kidney slices | Total |
|---|---|---|---|---|
| `train/` | 12, 17, 18, 20, 21, 22, 36, 38 | 48 | 15 | 63 |
| `test/` | 16, 19, 23, 37 | 24 | 5 | 29 |

The kidney slices are 6 per patient, evenly spaced from the top to the bottom of the kidney. The
no-kidney slices are taken 20-40 mm above or below the kidneys of the same patients and are used
in Phase 3 only. Their kidney masks are empty.

For each slice `case_XXXXX_zNNN` (`NNN` is the shared slice number, the same as in
`data/shared/group_features.csv`):
- `.npz`: the raw data. `hu` (int16 raw CT values), `kidney_mask` (1 = kidney, KiTS labels 1+2+3),
  `label_map` (KiTS labels 0-3), `pixel_spacing` (row_mm, col_mm), `case_id`, `slice_index`.
  `slice_index` is my own slice number (counted from the head end; shared number = slices in the
  volume - 1 - `slice_index`), which is the number used in my result tables.
- `_kidney.png`: the ground-truth kidney mask, 255 = kidney (KiTS labels 1+2+3), 0 = not kidney.

Orientation: the group's view (patient's front at the top, patient's right on the image's right).
My own code works in the radiology view (patient's right on the image's left), so these files are
my slices mirrored left to right; no values were changed. My pipeline mirrors them back itself
(`members/kidney1/src/pipeline.py`, `run_in_shared_orientation`).

## Source and licence

Data from the **KiTS23** challenge (2023 Kidney and Kidney Tumor Segmentation Challenge),
https://kits-challenge.org/kits23/ - Heller, N., Isensee, F., Trofimova, D., et al. (2023).
The KiTS21 challenge: Automatic segmentation of kidneys, renal tumors, and renal cysts in
corticomedullary-phase CT. arXiv:2307.01984.

The KiTS23 data is licensed under **CC BY-NC-SA 4.0**
(https://creativecommons.org/licenses/by-nc-sa/4.0/): attribution, non-commercial use
only, and derivatives shared under the same licence. The `.npz` slices are extracted from
the original volumes without changing their values; the PNG masks are derived from them.
