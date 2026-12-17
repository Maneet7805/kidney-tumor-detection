# IPPR Assignment – Kidney Tumour Image Processing

Enhancement and segmentation of kidney tumours in CT slices from the
[KiTS23](https://github.com/neheller/kits23) dataset.

- **Phase 1:** image enhancement (anisotropic diffusion, median filter, histogram
  equalization, CLAHE, Butterworth low-pass, homomorphic filter), compared with PSNR and CNR.
- **Phase 2:** tumour segmentation inside an automatically found kidney region of interest.
- **Phase 3:** 30 features measured on each image and its predicted tumour mask.

## Setup

1. Install Python 3, then:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the KiTS23 dataset by following the instructions in the
   [KiTS23 repository](https://github.com/neheller/kits23). The dataset is not included here.
   It should contain one folder per patient:

   ```
   dataset/
     case_00000/
       imaging.nii.gz
       segmentation.nii.gz
     case_00001/
     ...
   ```

3. Tell the code where the dataset is by setting the `KITS23_DATASET` environment variable:

   ```powershell
   # Windows PowerShell
   $env:KITS23_DATASET = "C:\path\to\kits23\dataset"
   ```

   ```bash
   # macOS / Linux
   export KITS23_DATASET=/path/to/kits23/dataset
   ```

## Running

Run each step from this folder:

```bash
python TumourB_Load_Normalise.py      # load and normalize one example image
python TumourB_Phase1.py              # the six enhancement results for one image, with PSNR / CNR
python TumourB_Phase2.py train        # segment the training images (add "adaptive" for method 2)
python TumourB_Phase3.py train        # write the features to TumourB_Features.csv
```

Only run `TumourB_Phase3.py test` once, with the final settings.

## Files

| File | Purpose |
| --- | --- |
| `TumourB_Load_Normalise.py` | Loads a CT slice and normalizes it to 8-bit |
| `TumourB_ROI.py` | Automatic region-of-interest detection |
| `TumourB_Phase1.py` | Phase 1 enhancement algorithms and metrics |
| `TumourB_Phase2.py` | Phase 2 tumour segmentation |
| `TumourB_Phase3.py` | Phase 3 feature extraction |
| `TumourB_Selected_Slices.csv` | The chosen training and test slices |
| `Archive/` | Earlier scripts and results |
| `*.csv`, `*.png` | Saved results and figures |
