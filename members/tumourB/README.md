# Tumour B (Stephie): kidney tumour in CT slices (KiTS23)

- **Phase 1:** six enhancement methods (anisotropic diffusion, median, histogram equalisation, CLAHE,
  homomorphic, Butterworth low-pass) and two sequences, compared by CNR and PSNR on the training slices.
  Winner: anisotropic diffusion.
- **Phase 2:** search boxes beside the spine, then adaptive local thresholding (A) vs marker-controlled
  watershed (B), each with morphology before and after segmentation. Winner: A (mean Dice 0.829 on the training tumour slices).
- **Phase 3:** the group's 30 features per image, written into the group table
  `data/shared/group_features.csv` (rows with member `Stephie`), and nine Lab 13 classifiers compared.
  Winner chosen by training cross-validation: Decision Tree.

Slices: 52 training (19 patients) and 13 test (11 patients), listed in `TumourB_Selected_Slices.csv`
(tumour slices) and `TumourB_NoTumour_Slices.csv` (kidney but no tumour). The same slices are in
`data/tumourB/train/` and `data/tumourB/test/` for the group window.

## Running

The scripts read the KiTS23 scans. Set where they are (the default is
`C:\IPPR Assignment\IPPR_Kidney_Tumour\kits23\dataset`):

```
set KITS_DATASET=C:\path\to\kits23\dataset
```

Then, from this folder, in this order:

```
python TumourB_Load_Normalise.py     # read the slices, normalise to 0-255 (no HU values)
python TumourB_Phase1.py             # compare enhancement methods, pick the winner
python TumourB_ROI.py                # check the search boxes on every slice
python TumourB_Phase2.py             # segment with A and B, Dice / IoU, pick the winner
python TumourB_Phase3.py             # features into the group table, Excel copy, classifiers
```

Everything is written to `TumourB_Output/`. Only the result tables the group window reads are kept in
the repository; the pictures, the Excel file and the saved model are made again by the scripts.

## Files

| File | Purpose |
| --- | --- |
| `TumourB_Load_Normalise.py` | Read a slice, body mask, normalise to 0-255, Dice / IoU |
| `TumourB_Phase1.py` | Enhancement methods, CNR / PSNR, winner |
| `TumourB_ROI.py` | Spine-based search boxes for the kidneys |
| `TumourB_Phase2.py` | Segmentation A and B, morphology, region selection, winner |
| `TumourB_Phase3.py` | 30 features, group table, classifier comparison |
| `TumourB_Output/` | Result tables shown in the group window |
