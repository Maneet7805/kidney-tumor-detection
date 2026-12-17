"""
TUMOR B - PHASE 1: IMAGE ENHANCEMENT (six algorithms)

All six algorithms start from the SAME normalized image (from TumourB_Load_Normalise.py).
They are never chained: no algorithm uses the output of another one.

    Spatial   : anisotropic diffusion, median filter
    Histogram : histogram equalization, CLAHE
    Frequency : Butterworth low-pass filter, homomorphic filter

Run this file to see the six results for one image, with a small table:
    PSNR = how close the result is to the normalized image (higher = closer).
           Only fair for the noise filters (diffusion, median, Butterworth), because the
           other three change the contrast ON PURPOSE.
    CNR  = |mean tumour - mean kidney| / std of kidney (higher = tumour stands out more).
           This uses the ground-truth masks to MEASURE the result only (evaluation).

Needs: numpy, opencv-python, scikit-image, matplotlib, and TumourB_Load_Normalise.py
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio

from TumourB_Load_Normalise import list_images, load_image

# =====================================================================
#                              SETTINGS
# (the defaults of the earlier code; the group plan used other values,
#  see the findings log - change them here if the group decides so)
# =====================================================================
AD_ITERATIONS, AD_KAPPA, AD_GAMMA = 15, 30, 0.15   # anisotropic diffusion (gamma must be <= 0.25)
MEDIAN_KERNEL = 3                                  # odd number: 3 means a 3 x 3 neighbourhood
CLAHE_CLIP, CLAHE_TILES = 2.0, (8, 8)              # contrast limit, grid of tiles
BLPF_CUTOFF, BLPF_ORDER = 30, 2                    # Butterworth: cutoff (pixels), order
HOMO_GAMMA_L, HOMO_GAMMA_H = 0.8, 1.5              # homomorphic: low / high frequency gain (0.5 / 2.0 gave a nearly black image)
HOMO_CUTOFF, HOMO_C = 30, 1.0                      # homomorphic: cutoff and sharpness


# =====================================================================
#                          SPATIAL FILTERS
# =====================================================================
def anisotropic_diffusion(image):
    """Edge-preserving smoothing (Perona-Malik). In each round every pixel moves a little
    towards its 4 neighbours. The move is large where the difference is small (flat area,
    probably noise) and almost zero where the difference is large (an edge). So noise is
    smoothed but tumour and kidney borders stay sharp."""
    img = image.astype(np.float32)
    for _ in range(AD_ITERATIONS):
        padded = np.pad(img, 1, mode="edge")           # copy the border so nothing wraps around
        north = padded[2:, 1:-1] - img                 # difference to the neighbour below
        south = padded[:-2, 1:-1] - img                # ... above
        east = padded[1:-1, 2:] - img                  # ... right
        west = padded[1:-1, :-2] - img                 # ... left
        # conduction: close to 1 for a small difference, close to 0 for a big one (an edge)
        c = lambda d: np.exp(-(d / AD_KAPPA) ** 2)
        img += AD_GAMMA * (c(north) * north + c(south) * south + c(east) * east + c(west) * west)
    return np.clip(img, 0, 255).astype(np.uint8)


def median_filter(image):
    """Each pixel becomes the median of its 3 x 3 neighbourhood. Good against isolated
    noise pixels, but it rounds off very thin or very small structures."""
    return cv2.medianBlur(image, MEDIAN_KERNEL)


# =====================================================================
#                         HISTOGRAM METHODS
# =====================================================================
def histogram_equalization(image):
    """Spreads the gray levels over the whole 0-255 range for the entire image at once."""
    return cv2.equalizeHist(image)


def clahe(image):
    """Same idea, but done separately in small tiles. A clip limit stops the contrast
    (and the noise) from being boosted too much."""
    return cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILES).apply(image)


# =====================================================================
#                         FREQUENCY FILTERS
# =====================================================================
def _to_frequency(image):
    """Fourier transform with the low frequencies moved to the centre, plus each
    frequency's distance from that centre (D)."""
    rows, cols = image.shape
    dft = cv2.dft(np.float32(image), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft = np.fft.fftshift(dft, axes=(0, 1))
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    V, U = np.meshgrid(v, u)
    return dft, U, V


def _from_frequency(dft, H):
    """Multiply by the filter H, then go back to a normal image."""
    filtered = np.fft.ifftshift(dft * H[:, :, np.newaxis], axes=(0, 1))
    return cv2.idft(filtered, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)


def butterworth_lowpass(image):
    """Keeps low frequencies (smooth changes) and fades out high ones (noise, but also
    fine edges). H = 1 / (1 + (D / cutoff)^(2 x order)). A small cutoff blurs more."""
    dft, U, V = _to_frequency(image)
    D = np.sqrt(U ** 2 + V ** 2)
    H = 1 / (1 + (D / BLPF_CUTOFF) ** (2 * BLPF_ORDER))
    return np.clip(_from_frequency(dft, H), 0, 255).astype(np.uint8)


def homomorphic_filter(image):
    """Takes the log (so brightness = lighting x tissue becomes lighting + tissue), turns down
    the slow lighting changes (low frequencies) and turns up the detail (high frequencies),
    then takes the exponential back and rescales to 0-255 (1st to 99th percentile)."""
    dft, U, V = _to_frequency(np.log(image.astype(np.float32) + 1))   # +1: log of 0 is undefined
    D2 = U ** 2 + V ** 2
    H = (HOMO_GAMMA_H - HOMO_GAMMA_L) * (1 - np.exp(-HOMO_C * D2 / HOMO_CUTOFF ** 2)) + HOMO_GAMMA_L
    result = np.exp(np.clip(_from_frequency(dft, H), -20, 20)) - 1
    # Rescale to 0-255 with the 1st and 99th percentile (the same idea as the normalization).
    # A plain min-max rescale was dominated by a few extreme pixels and made the image almost black.
    low, high = np.percentile(result, (1, 99))
    if high <= low:
        return np.zeros(image.shape, np.uint8)
    return ((np.clip(result, low, high) - low) / (high - low) * 255).astype(np.uint8)


# =====================================================================
#              RUN ALL SIX (each one on the SAME normalized image)
# =====================================================================
# name -> (function, is it a noise filter so that PSNR is fair?)
ALGORITHMS = {
    "Anisotropic diffusion": (anisotropic_diffusion, True),
    "Median filter":         (median_filter, True),
    "Histogram equalization": (histogram_equalization, False),
    "CLAHE":                 (clahe, False),
    "Butterworth low-pass":  (butterworth_lowpass, True),
    "Homomorphic filter":    (homomorphic_filter, False),
}


def run_phase1(normalized):
    """Apply the six algorithms to the normalized image. Returns {name: 8-bit image}."""
    return {name: function(normalized) for name, (function, _) in ALGORITHMS.items()}


def cnr(image, tumor_mask, kidney_mask):
    """Contrast-to-noise ratio between tumour and kidney (evaluation, uses ground truth)."""
    if tumor_mask.sum() == 0 or kidney_mask.sum() < 50:
        return float("nan")
    kidney = image[kidney_mask].astype(np.float32)
    return abs(float(image[tumor_mask].mean()) - float(kidney.mean())) / max(float(kidney.std()), 1e-6)


# =====================================================================
#                  DEMO: run this file to see one image
# =====================================================================
if __name__ == "__main__":
    EXAMPLE_IMAGE_ID = "case00024_z036"          # any image_id from list_images() (TumourB_Selected_Slices.csv)

    chosen = next(r for r in list_images() if r["image_id"] == EXAMPLE_IMAGE_ID)
    data = load_image(chosen["case"], chosen["slice"])
    normalized = data["normalized"]
    results = run_phase1(normalized)

    # ---------- table ----------
    print(f"\n{EXAMPLE_IMAGE_ID}   (tumour {int(data['tumor_gt'].sum())} px, "
          f"kidney {int(data['kidney_gt'].sum())} px)")
    print(f"{'method':<26}{'PSNR (dB)':>10}{'CNR':>8}")
    print(f"{'Normalized (start)':<26}{'-':>10}{cnr(normalized, data['tumor_gt'], data['kidney_gt']):>8.2f}")
    for name, image in results.items():
        is_noise_filter = ALGORITHMS[name][1]
        psnr = peak_signal_noise_ratio(normalized, image, data_range=255) if is_noise_filter else None
        psnr_text = f"{psnr:.1f}" if psnr is not None else "-"
        print(f"{name:<26}{psnr_text:>10}{cnr(image, data['tumor_gt'], data['kidney_gt']):>8.2f}")
    print("PSNR is shown only for the noise filters. CNR is higher when the tumour stands out more.")

    # ---------- pictures: three windows, one per group, two methods each ----------
    # Each window also shows the normalized start image, so you can compare directly.
    groups = {
        "SPATIAL filters": ["Anisotropic diffusion", "Median filter"],
        "HISTOGRAM methods": ["Histogram equalization", "CLAHE"],
        "FREQUENCY filters": ["Butterworth low-pass", "Homomorphic filter"],
    }
    for group_name, methods in groups.items():
        panels = {"Normalized (start)": normalized, **{m: results[m] for m in methods}}
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for column, (name, image) in enumerate(panels.items()):
            axes[0, column].imshow(image, cmap="gray", vmin=0, vmax=255)
            axes[0, column].set_title(name, fontsize=12)
            axes[0, column].axis("off")
            axes[1, column].hist(image.ravel(), bins=64, range=(0, 255), color="gray")
            axes[1, column].set_yscale("log")
            axes[1, column].set_xlabel("gray level")
            axes[1, column].set_title("histogram (log scale)", fontsize=10)
        fig.suptitle(f"{group_name} - {EXAMPLE_IMAGE_ID}", fontsize=14)
        fig.tight_layout()
    plt.show()