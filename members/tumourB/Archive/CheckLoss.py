"""
TUMOR B - CHECK WHERE THE TUMOUR IS LOST (evidence only, not part of the method)

For each image it measures how much of the true tumour is still allowed
    1. inside the ROI box                    (AutoROI.py)
    2. after the fat cut (candidate_area in Phase2.py), for each number of Otsu classes
       in FAT_CLASSES_TO_TRY (2 = the first version, 3 or 4 = Multi-Otsu, lowest cut)
If the tumour is already gone at 1 or 2, no threshold can find it.
The ground truth is used ONLY to measure.

Needs: numpy, and the other main files.
"""
import numpy as np

import Phase2
from LoadDataAndNormalise import list_images, load_image
from Phase1 import run_phase1
from AutoROI import find_roi

# ---------------- SETTINGS ----------------
IMAGES_TO_RUN = "train"          # "train" / "test" / "all"; adjust settings on TRAIN only
ONLY_THIS_IMAGE = None           # e.g. "case00044_z031" to check one image, None = all
SEGMENTATION_INPUT = "Anisotropic diffusion"
FAT_CLASSES_TO_TRY = [2, 3, 4]

images = list_images(None if IMAGES_TO_RUN == "all" else IMAGES_TO_RUN)
if ONLY_THIS_IMAGE:
    images = [i for i in images if i["image_id"] == ONLY_THIS_IMAGE]

header = f"{'image_id':<17}{'tumour px':>10}{'in ROI box':>12}"
for k in FAT_CLASSES_TO_TRY:
    header += f"{'kept, ' + str(k) + ' classes':>17}"
print(header)

box, kept = [], {k: [] for k in FAT_CLASSES_TO_TRY}
for info in images:
    data = load_image(info["case"], info["slice"])
    roi = find_roi(data["normalized"])["roi"]                        # step 1: ROI box
    enhanced = run_phase1(data["normalized"])[SEGMENTATION_INPUT]
    tumor = data["tumor_gt"]                                         # EVALUATION ONLY
    box.append(100 * (tumor & roi).sum() / max(tumor.sum(), 1))
    line = f"{info['image_id']:<17}{int(tumor.sum()):>10}{box[-1]:>11.1f}%"
    for k in FAT_CLASSES_TO_TRY:
        Phase2.FAT_CLASSES = k                                       # step 2: fat cut with k classes
        area = Phase2.candidate_area(enhanced, roi)
        kept[k].append(100 * (tumor & area).sum() / max(tumor.sum(), 1))
        line += f"{kept[k][-1]:>16.1f}%"
    print(line)

print("\n" + "=" * 60)
print(f"images                              : {len(images)}")
print(f"mean tumour inside the ROI box      : {np.mean(box):.1f} %")
for k in FAT_CLASSES_TO_TRY:
    loss = sum(b - a > 10 for b, a in zip(box, kept[k]))
    print(f"fat cut with {k} classes: mean kept {np.mean(kept[k]):.1f} %, images losing >10 points: {loss}")
print("=" * 60)