"""
TUMOR B - ROI DIAGNOSTIC (evidence only, not part of the method)

Shows the automatic ROI on the training images and measures how much of the tumour lies
inside it. The ground truth is used ONLY to measure and to draw the green outline.

ROI_MODE = "big"    -> the box around the posterior abdomen (AutoROI.py)
ROI_MODE = "kidney" -> the smaller region around the kidney (KidneyROI.py)

Needs: numpy, matplotlib, AutoROI.py, KidneyROI.py, LoadDataAndNormalise.py
"""
import numpy as np
import matplotlib.pyplot as plt

from LoadDataAndNormalise import list_images, load_image
from AutoROI import find_roi
from KidneyROI import find_kidney_roi

# ---------------- SETTINGS ----------------
ROI_MODE = "big"                 # "big" or "kidney"
IMAGES_TO_RUN = "train"          # "train" or "test" or "all" (adjust settings on TRAIN only)
PICTURES_PER_SHEET = 20

images = list_images(None if IMAGES_TO_RUN == "all" else IMAGES_TO_RUN)
results = []                     # one entry per image
print(f"{'image_id':<17}{'ROI % of body':>14}{'tumour inside':>15}{'kidney inside':>15}")
for info in images:
    data = load_image(info["case"], info["slice"])
    normalized = data["normalized"]
    big = find_roi(normalized)                                    # body, spine, big ROI
    found = find_kidney_roi(normalized) if ROI_MODE == "kidney" else big
    roi = found["roi"]
    tumor, kidney = data["tumor_gt"], data["kidney_gt"]           # EVALUATION ONLY
    share = 100 * roi.sum() / max(big["body"].sum(), 1)
    tumor_in = 100 * (tumor & roi).sum() / max(tumor.sum(), 1)
    kidney_in = 100 * (kidney & roi).sum() / kidney.sum() if kidney.sum() > 50 else float("nan")
    fallback = found.get("fallback", False)
    print(f"{info['image_id']:<17}{share:>13.1f}%{tumor_in:>14.1f}%{kidney_in:>14.1f}%"
          f"{'  FALLBACK' if fallback else ''}")
    results.append((info["image_id"], share, tumor_in, fallback, data, found))

inside = np.array([r[2] for r in results])
print("\n" + "=" * 60)
print(f"ROI mode                            : {ROI_MODE}")
print(f"images                              : {len(results)}")
print(f"mean ROI size (% of body)           : {np.mean([r[1] for r in results]):.1f}")
print(f"mean tumour inside the ROI (%)      : {inside.mean():.1f}")
print(f"images with the WHOLE tumour inside : {int((inside >= 99.9).sum())}")
print(f"images with under 90% inside        : {[r[0] for r in results if r[2] < 90]}")
print(f"images using the FALLBACK           : {sum(r[3] for r in results)}")
print("=" * 60)

for start in range(0, len(results), PICTURES_PER_SHEET):
    chunk = results[start:start + PICTURES_PER_SHEET]
    fig, axes = plt.subplots(int(np.ceil(len(chunk) / 5)), 5, figsize=(20, 4 * int(np.ceil(len(chunk) / 5))))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (image_id, _, _, fallback, data, found) in zip(axes, chunk):
        ax.imshow(data["normalized"], cmap="gray", vmin=0, vmax=255)
        ax.contour(found["roi"], levels=[0.5], colors="red", linewidths=1.2)           # the ROI
        ax.contour(data["tumor_gt"], levels=[0.5], colors="lime", linewidths=1.0)      # check only
        ax.set_title(image_id + ("  FALLBACK" if fallback else ""), fontsize=9)
    fig.suptitle("red = ROI, green = ground-truth tumour (check only)")
    fig.tight_layout()
plt.show()