"""
TUMOR B - LOADING AND NORMALIZATION (the finished part of the final code)

  list_images()  -> the chosen images (from TumourB_Selected_Slices.csv)
  load_image()   -> one slice of one patient, normalized to 8-bit (0-255)

"""
import csv
import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.filters import threshold_otsu

# ---------------- SETTINGS ----------------
# Set the KITS23_DATASET environment variable to point at your own copy of the dataset.
DATASET_ROOT = Path(os.environ.get("KITS23_DATASET", r"C:\IPPR Assignment\IPPR_Kidney_Tumour\kits23\dataset"))
IMAGE_LIST = Path(__file__).resolve().parent / "TumourB_Selected_Slices.csv"   # columns: set, case, slices (space-separated)
LOW_PERCENTILE, HIGH_PERCENTILE = 1, 99      # percentile clipping
LABEL_KIDNEY, LABEL_TUMOR = 1, 2             # ASSUMED labels (README still to confirm)


def list_images(which=None):
    """The chosen images as a list of dictionaries (image_id, set, case, slice), one per slice.
    The CSV has one row per patient with several slice numbers separated by spaces,
    e.g.  train,24,36 41  ->  case00024_z036, case00024_z041.
    which = "train", "test", or None for all."""
    images = []
    with open(IMAGE_LIST, newline="") as f:
        for row in csv.DictReader(f):
            if which is not None and row["set"] != which:
                continue
            case = int(row["case"])
            for s in row["slices"].split():
                images.append({"image_id": f"case{case:05d}_z{int(s):03d}", "set": row["set"],
                               "case": case, "slice": int(s)})
    return images


def read_slice(volume, axis, index):
    """Read ONE slice of a volume file (a whole scan can need 1.5 GB)."""
    wanted = [slice(None)] * 3
    wanted[axis] = index
    return np.asarray(volume.dataobj[tuple(wanted)])


def patient_limits(scan, axis):
    """One low and one high limit for the whole patient.
    Read a sparse sample (about 80 slices, every 4th pixel) -> Otsu splits air/empty corners
    from the body -> the 1st and 99th percentile of the BODY values are the limits."""
    wanted = [slice(None, None, 4)] * 3
    wanted[axis] = slice(None, None, max(1, scan.shape[axis] // 80))
    sample = np.asarray(scan.dataobj[tuple(wanted)], dtype=np.float32).ravel()
    # Some scanners fill the area outside the scan circle with one very low "padding" value.
    # If it is left in, Otsu separates padding from everything else, counts the AIR as body,
    # and the low limit falls far too low (the tissue then gets very few gray levels).
    # So the padding value (the minimum of the sample) is removed first. No fixed value is used.
    sample = sample[sample > sample.min()]
    body = sample[sample > threshold_otsu(sample[::7])]       # [::7] only makes Otsu faster
    return np.percentile(body, (LOW_PERCENTILE, HIGH_PERCENTILE))


def normalize_image(image, low, high):
    """Clip to [low, high], scale to 0-255, convert to 8-bit. The original is not changed."""
    clipped = np.clip(image.astype(np.float32), low, high)
    return ((clipped - low) / (high - low) * 255).astype(np.uint8)


_limits = {}        # remembers each patient's limits so they are worked out only once


def load_image(case, slice_index):
    """Load and normalize one slice. Returns a dictionary:
         original   raw stored values (not changed)
         normalized 8-bit image, THE INPUT OF ALL SIX PHASE 1 ALGORITHMS
         low, high  the patient's limits
         tumor_gt, kidney_gt  ground-truth masks, EVALUATION ONLY
    The image is not rotated or flipped (the spine is at the bottom)."""
    folder = DATASET_ROOT / f"case_{case:05d}"
    scan = nib.load(next(folder.glob("imaging.nii*")))          # .nii or .nii.gz
    seg = nib.load(next(folder.glob("segmentation.nii*")))
    if scan.shape != seg.shape:
        raise ValueError(f"case {case}: image and segmentation shapes differ")

    # The slice axis is the one labelled S or I in the file header (read, not guessed).
    axis = next(a for a, c in enumerate(nib.aff2axcodes(scan.affine)) if c in ("S", "I"))

    if case not in _limits:
        _limits[case] = patient_limits(scan, axis)
    low, high = _limits[case]

    original = read_slice(scan, axis, slice_index).astype(np.float32)
    labels = read_slice(seg, axis, slice_index)
    return {"case": case, "slice": slice_index, "original": original,
            "normalized": normalize_image(original, low, high), "low": low, "high": high,
            "tumor_gt": labels == LABEL_TUMOR, "kidney_gt": labels == LABEL_KIDNEY}


# ---------------- DEMO: run this file to see one image ----------------
if __name__ == "__main__":
    EXAMPLE_IMAGE_ID = "case00024_z036"         # any image_id from list_images()

    chosen = next(r for r in list_images() if r["image_id"] == EXAMPLE_IMAGE_ID)
    data = load_image(chosen["case"], chosen["slice"])
    print(f"{EXAMPLE_IMAGE_ID}: limits {data['low']:.0f} .. {data['high']:.0f}, "
          f"normalized {data['normalized'].dtype} {data['normalized'].min()}..{data['normalized'].max()}, "
          f"ground-truth tumour {int(data['tumor_gt'].sum())} px")
    print(f"original values {data['original'].min():.0f} .. {data['original'].max():.0f}  ->  "
          f"normalized values {data['normalized'].min()} .. {data['normalized'].max()}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    # 1) Original: the raw stored values. matplotlib stretches the slice's own minimum..maximum
    #    to black..white (nothing else is done), so the empty corners (a very low value)
    #    take up most of the gray scale and the tissue looks flat.
    axes[0].imshow(data["original"], cmap="gray")
    axes[0].set_title("Original (raw values, minimum to maximum of the slice)")
    # 2) Normalized: clipped to the patient's limits and scaled to 0-255.
    #    vmin=0 and vmax=255 stop matplotlib from stretching it again.
    axes[1].imshow(data["normalized"], cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Normalized (0-255): input of Phase 1")
    # 3) The normalized image with the ground-truth outline, to check the alignment.
    axes[2].imshow(data["normalized"], cmap="gray", vmin=0, vmax=255)
    axes[2].contour(data["kidney_gt"], levels=[0.5], colors="cyan", linewidths=0.8)
    axes[2].contour(data["tumor_gt"], levels=[0.5], colors="lime", linewidths=1.0)
    axes[2].set_title("Ground truth (green tumour, cyan kidney), check only")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()