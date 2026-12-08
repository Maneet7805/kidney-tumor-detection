# Kidney Tumor Detection (CT036-3-3 IPPR)

Classical image processing on kidney CT slices from KiTS23.

    pip install -r requirements.txt
    python phase1.py              # results and figures, about 2 minutes
    python phase1.py --settings   # also redo the settings comparison, about 20 minutes

- `data/slices/`: 72 slices from 12 patients (raw values, kidney mask, tumor mask).
- `prepare_data.py`: how the slices were made. Only needed to rebuild them (12 GB download).
- `phase1.py`: image enhancement. Figures and tables are written to `results/`.
- `test_images/`: the 24 test slices as PNG, each with its true tumor mask.
