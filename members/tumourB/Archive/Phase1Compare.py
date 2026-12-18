"""
TUMOR B - PHASE 1: COMPARE THE SIX ALGORITHMS OVER MANY IMAGES

Runs the six Phase 1 algorithms on many images and measures each result:
    CNR  = |mean tumour - mean kidney| / std of kidney  (higher = tumour stands out more)
    PSNR = closeness to the normalized image (only for the three noise filters)
The ground-truth masks are used ONLY to measure (evaluation), never to change an image.

IMAGES_TO_RUN = "train" is the right choice for deciding which Phase 1 result to use in
Phase 2. The test images must not be used to choose anything.

Output: phase1_comparison.csv (one row per image and method), a summary table, and a
zoomed picture of one image (the zoom box is placed around the tumour for DISPLAY only).

Needs: numpy, opencv-python, scikit-image, matplotlib,
       LoadDataAndNormalise.py and tumor_b_phase1.py in the same folder.
"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio

from LoadDataAndNormalise import list_images, load_image
from Phase1 import ALGORITHMS, run_phase1, cnr

# ---------------- SETTINGS ----------------
IMAGES_TO_RUN = "train"              # "train", "test" or "all"
ZOOM_IMAGE_ID = "case00040_z066"     # the image shown zoomed at the end (None = no picture)
ZOOM_MARGIN = 40                     # pixels added around the tumour in the zoomed picture
OUTPUT_CSV = Path(__file__).resolve().parent / "phase1_comparison.csv"


def run_all(images):
    """Return one row per image and method."""
    rows = []
    for number, image_info in enumerate(images, start=1):
        data = load_image(image_info["case"], image_info["slice"])
        start = data["normalized"]
        results = run_phase1(start)                       # each method starts from `start`
        start_cnr = cnr(start, data["tumor_gt"], data["kidney_gt"])
        print(f"[{number}/{len(images)}] {image_info['image_id']}  "
              f"tumour {int(data['tumor_gt'].sum())} px, kidney {int(data['kidney_gt'].sum())} px, "
              f"start CNR {start_cnr:.2f}")
        for name, image in results.items():
            noise_filter = ALGORITHMS[name][1]
            rows.append({
                "image_id": image_info["image_id"], "set": image_info["set"], "method": name,
                "start_cnr": round(start_cnr, 3),
                "cnr": round(cnr(image, data["tumor_gt"], data["kidney_gt"]), 3),
                "psnr": round(peak_signal_noise_ratio(start, image, data_range=255), 2)
                        if noise_filter else "",
            })
    return rows


def print_summary(rows):
    """Average over the images. CNR is left out (not counted) where the kidney has under 50 pixels."""
    print("\n" + "=" * 92)
    print(f"{'method':<26}{'images':>7}{'mean CNR':>10}{'mean start':>12}"
          f"{'CNR up in':>11}{'mean PSNR':>11}")
    print("-" * 92)
    for name in ALGORITHMS:
        mine = [r for r in rows if r["method"] == name and not np.isnan(r["cnr"])]
        better = sum(r["cnr"] > r["start_cnr"] for r in mine)
        psnr_values = [r["psnr"] for r in mine if r["psnr"] != ""]
        psnr_text = f"{np.mean(psnr_values):.1f}" if psnr_values else "-"
        print(f"{name:<26}{len(mine):>7}{np.mean([r['cnr'] for r in mine]):>10.2f}"
              f"{np.mean([r['start_cnr'] for r in mine]):>12.2f}"
              f"{better:>6} of {len(mine):<4}{psnr_text:>9}")
    print("=" * 92)
    print("mean start = mean CNR of the normalized image on the same images")
    print("CNR up in  = in how many images the method gave a higher CNR than the normalized image")
    print("mean PSNR  = only for the three noise filters")


def show_zoom(image_id):
    """Zoom in around the tumour. The box position comes from the ground truth, so this is
    for LOOKING only: no algorithm ever sees it."""
    info = next(r for r in list_images() if r["image_id"] == image_id)
    data = load_image(info["case"], info["slice"])
    results = run_phase1(data["normalized"])
    rows, cols = np.where(data["tumor_gt"])
    r0, r1 = max(rows.min() - ZOOM_MARGIN, 0), rows.max() + ZOOM_MARGIN
    c0, c1 = max(cols.min() - ZOOM_MARGIN, 0), cols.max() + ZOOM_MARGIN
    panels = {"Normalized (start)": data["normalized"], **results}
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, image) in zip(axes.ravel(), panels.items()):
        ax.imshow(image[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=255)
        ax.contour(data["tumor_gt"][r0:r1, c0:c1], levels=[0.5], colors="lime", linewidths=1.2)
        ax.set_title(f"{name}  (CNR {cnr(image, data['tumor_gt'], data['kidney_gt']):.2f})", fontsize=11)
    fig.suptitle(f"{image_id} zoomed on the tumour (green outline = ground truth, drawing only)",
                 fontsize=13)
    fig.tight_layout()


if __name__ == "__main__":
    images = list_images(None if IMAGES_TO_RUN == "all" else IMAGES_TO_RUN)
    print(f"Running the six algorithms on {len(images)} {IMAGES_TO_RUN} images ...\n")
    rows = run_all(images)
    print_summary(rows)

    try:
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nTable saved: {OUTPUT_CSV}")
    except PermissionError:
        print(f"\nCould not save {OUTPUT_CSV.name}: close it in Excel and run again.")

    if ZOOM_IMAGE_ID:
        show_zoom(ZOOM_IMAGE_ID)
        plt.show()