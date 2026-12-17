"""
TUMOR B - CAN DIFFERENT PHASE 1 SETTINGS GIVE A BETTER INPUT FOR PHASE 2?

For many Phase 1 settings, this measures how well the tumour can be separated by brightness:
the ground truth picks the best gray band [low, high] in the image (see Phase2Diagnosis.py),
and we record the best Dice. A higher value = a better input for thresholding.

Every variant starts from the SAME normalized image (never chained). The ground truth is
used only to MEASURE, on the training images, to compare settings. It is not part of any
algorithm. Pixels allowed = the big ROI with fat removed (same rule as Phase 2).

Output: phase1_diagnosis.csv (per image and variant) and a summary table.

Needs: Phase1.py, Phase2.py, Phase2Diagnosis.py, AutoROI.py, LoadDataAndNormalise.py
"""
import csv
import numpy as np

from LoadDataAndNormalise import list_images, load_image
from AutoROI import find_roi
import Phase1
import Phase2
from Phase2Diagnosis import best_band

# ---------------- SETTINGS ----------------
IMAGES_TO_RUN = "train"
OUTPUT_CSV = "phase1_diagnosis.csv"

# Each variant: (name, function that makes the enhanced image from the normalized one).
# "current" = the settings used so far.
def with_settings(function, **settings):
    """Run a Phase 1 function with temporary settings (module values are restored after)."""
    def run(image):
        old = {k: getattr(Phase1, k) for k in settings}
        for k, v in settings.items():
            setattr(Phase1, k, v)
        try:
            return function(image)
        finally:
            for k, v in old.items():
                setattr(Phase1, k, v)
    return run

VARIANTS = [
    ("Normalized, no enhancement",        lambda image: image),
    ("Anisotropic diff. 15 it, kappa 30 (current)", Phase1.anisotropic_diffusion),
    ("Anisotropic diff. 15 it, kappa 15", with_settings(Phase1.anisotropic_diffusion, AD_KAPPA=15)),
    ("Anisotropic diff. 15 it, kappa 60", with_settings(Phase1.anisotropic_diffusion, AD_KAPPA=60)),
    ("Anisotropic diff. 30 it, kappa 30", with_settings(Phase1.anisotropic_diffusion, AD_ITERATIONS=30)),
    ("Anisotropic diff. 60 it, kappa 30", with_settings(Phase1.anisotropic_diffusion, AD_ITERATIONS=60)),
    ("Median 3x3 (current)",              Phase1.median_filter),
    ("Median 5x5",                        with_settings(Phase1.median_filter, MEDIAN_KERNEL=5)),
    ("Median 7x7",                        with_settings(Phase1.median_filter, MEDIAN_KERNEL=7)),
    ("Histogram equalization",            Phase1.histogram_equalization),
    ("CLAHE clip 2, 8x8 (current)",       Phase1.clahe),
    ("CLAHE clip 4, 4x4",                 with_settings(Phase1.clahe, CLAHE_CLIP=4.0, CLAHE_TILES=(4, 4))),
    ("Butterworth cutoff 30 (current)",   Phase1.butterworth_lowpass),
    ("Butterworth cutoff 60",             with_settings(Phase1.butterworth_lowpass, BLPF_CUTOFF=60)),
    ("Butterworth cutoff 90",             with_settings(Phase1.butterworth_lowpass, BLPF_CUTOFF=90)),
    ("Homomorphic (current)",             Phase1.homomorphic_filter),
]

if __name__ == "__main__":
    rows = []
    images = list_images(IMAGES_TO_RUN)
    for n, info in enumerate(images, start=1):
        print(f"[{n}/{len(images)}] {info['image_id']}")
        data = load_image(info["case"], info["slice"])
        truth = data["tumor_gt"]                              # measuring only
        roi = find_roi(data["normalized"])["roi"]
        for name, make in VARIANTS:
            enhanced = make(data["normalized"])
            area = Phase2.candidate_area(enhanced, roi)
            dice, low, high, overlap = best_band(enhanced, area, truth)
            rows.append({"image_id": info["image_id"], "variant": name,
                         "best_dice": round(dice, 4), "overlap": round(overlap, 3)})

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV}\n")

    print("Best possible Dice of one gray band, per Phase 1 variant (big ROI, training images):")
    print(f"{'variant':46s} {'mean':>6s} {'median':>7s} {'max':>6s} {'>=0.5':>6s}  mean overlap")
    for name, _ in VARIANTS:
        mine = [r for r in rows if r["variant"] == name]
        d = np.array([r["best_dice"] for r in mine])
        ov = np.nanmean([r["overlap"] for r in mine])
        print(f"{name:46s} {d.mean():6.2f} {np.median(d):7.2f} {d.max():6.2f} {(d >= 0.5).sum():3d}/{len(d):<3d}  {ov:.2f}")