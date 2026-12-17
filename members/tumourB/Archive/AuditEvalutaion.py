"""
TUMOR B - AUDIT OF THE EVALUATION (Step 2). Checks only, nothing is changed.

Part 1: the Dice and IoU functions, on tiny pictures where the right answer is known.
Part 2: for every image, that the picture and its ground-truth mask belong together:
        - same shape and same affine (same position in space)
        - the label numbers found in the mask (expected: 0, 1, 2 and sometimes 3)
        - the tumour / kidney / cyst pixel counts equal the ones saved in selected_slices.csv
          when the slice was chosen (if the slice or axis were wrong, they would differ)
        - the normalized picture and the mask have the same size

The ground truth is only READ here. Nothing is used to segment.
Needs: numpy, nibabel, and the other main files.
"""
import numpy as np
import nibabel as nib

import LoadDataAndNormalise as L
from Phase2 import dice, iou

IMAGES_TO_AUDIT = "train"        # "train" / "test" / None (all). Checks only, but keep "train" for now.

# ---------------- PART 1: Dice and IoU on tiny pictures ----------------
print("PART 1: Dice and IoU on tiny pictures")
a = np.zeros((4, 4), bool); a[0:2, 0:2] = True          # 4 pixels
b = np.zeros((4, 4), bool); b[0:2, 0:2] = True          # the same 4 pixels
c = np.zeros((4, 4), bool); c[2:4, 2:4] = True          # 4 other pixels, no overlap
h = np.zeros((4, 4), bool); h[0:2, 0:1] = True; h[2:4, 0:1] = True   # 2 shared pixels, 4 pixels
tests = [("identical masks            ", a, b, 1.0, 1.0),
         ("no overlap                 ", a, c, 0.0, 0.0),
         ("2 shared, 4 and 4 pixels   ", a, h, 0.5, 1 / 3),
         ("prediction empty, truth 4 px", np.zeros_like(a), a, 0.0, 0.0),
         ("both empty                 ", np.zeros_like(a), np.zeros_like(a), 1.0, 1.0)]
ok = True
for name, p, t, want_dice, want_iou in tests:
    d, i = dice(p, t), iou(p, t)
    good = abs(d - want_dice) < 1e-9 and abs(i - want_iou) < 1e-9
    ok = ok and good
    print(f"  {name}  Dice {d:.3f} (want {want_dice:.3f})  IoU {i:.3f} (want {want_iou:.3f})  {'OK' if good else 'WRONG'}")
print("  Dice and IoU functions:", "OK" if ok else "PROBLEM")

# ---------------- PART 2: picture and mask of every image ----------------
print("\nPART 2: picture and mask of every image")
print(f"{'image_id':<17}{'same shape':>11}{'same affine':>12}{'labels in mask':>16}{'tumour px':>10}{'kidney px':>10}{'cyst px':>9}  counts match csv")
problems = []
for info in L.list_images(IMAGES_TO_AUDIT):
    folder = L.DATASET_ROOT / f"case_{info['case']:05d}"
    scan = nib.load(next(folder.glob("imaging.nii*")))
    seg = nib.load(next(folder.glob("segmentation.nii*")))
    same_shape = scan.shape == seg.shape
    same_affine = bool(np.allclose(scan.affine, seg.affine, atol=1e-3))
    axis = next(k for k, code in enumerate(nib.aff2axcodes(scan.affine)) if code in ("S", "I"))
    labels = L.read_slice(seg, axis, info["slice"])                     # the mask of this slice
    found = sorted(int(v) for v in np.unique(labels))
    tumour, kidney, cyst = (int((labels == k).sum()) for k in (2, 1, 3))
    data = L.load_image(info["case"], info["slice"])
    same_size = data["normalized"].shape == data["tumor_gt"].shape == labels.shape
    # compare with the counts saved when the slices were chosen (only if the csv has these columns)
    if "tumor_px" in info:
        match = (tumour == int(info["tumor_px"]) and kidney == int(info["kidney_px"])
                 and cyst == int(info["cyst_px"]))
        match_text = "yes" if match else "NO"
    else:
        match, match_text = True, "(csv has no counts)"
    print(f"{info['image_id']:<17}{str(same_shape):>11}{str(same_affine):>12}{str(found):>16}"
          f"{tumour:>10}{kidney:>10}{cyst:>9}  {match_text}")
    if not (same_shape and same_affine and same_size and match and tumour > 0 and set(found) <= {0, 1, 2, 3}):
        problems.append(info["image_id"])

print("\n" + "=" * 60)
print("images with a problem:", problems if problems else "none")
print("=" * 60)