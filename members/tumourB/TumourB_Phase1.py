"""
TumourB_Phase1.py - image enhancement.
Two methods per category, each applied to the normalised image, plus two sequences:
  Spatial: Anisotropic Diffusion vs Median | Histogram: HE vs CLAHE | Frequency: Homomorphic vs Butterworth LPF
Winner = best mean of min-max scaled CNR and PSNR on the training tumour slices.
The ground truth is only used to measure CNR. The winner is applied to every slice for Phase 2.
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio

from TumourB_Load_Normalise import ENHANCED_DIR, OUT_DIR, body_mask, load_gt, load_normalised, read_manifest

PHASE1_DIR = OUT_DIR / "02_phase1"
WINNER_FILE = PHASE1_DIR / "phase1_winner.txt"
RING_WIDTH = 10                                  # background ring around the tumour for CNR (pixels)

AD_ITERATIONS, AD_KAPPA, AD_GAMMA = 15, 15, 0.2
MEDIAN_KSIZE = 5
CLAHE_CLIP, CLAHE_TILE = 2.0, (8, 8)
BLPF_D0, BLPF_ORDER = 60, 2
HOMO_D0, HOMO_GAMMA_L, HOMO_GAMMA_H, HOMO_C = 30, 0.5, 1.5, 1.0


# ----------------------------------------------------------------------------- spatial domain
def anisotropic_diffusion(img, n_iter=AD_ITERATIONS, kappa=AD_KAPPA, gamma=AD_GAMMA):
    """Perona-Malik: smooths flat areas, stops at edges. g = exp(-(grad/kappa)^2)."""
    u = img.astype(np.float32)
    for _ in range(n_iter):
        grads = [np.roll(u, -1, 0) - u, np.roll(u, 1, 0) - u, np.roll(u, -1, 1) - u, np.roll(u, 1, 1) - u]
        u = u + gamma * sum(np.exp(-(g / kappa) ** 2) * g for g in grads)
    return np.clip(u, 0, 255).astype(np.uint8)


def median_filter(img, ksize=MEDIAN_KSIZE):
    """Median filter: each pixel becomes the middle value of its 5 x 5 neighbourhood."""
    return cv2.medianBlur(img, ksize)


# ----------------------------------------------------------------------------- histogram
def histogram_equalisation(img):
    """Spread the grey levels over the full 0-255 range."""
    return cv2.equalizeHist(img)


def clahe(img, clip=CLAHE_CLIP, tile=CLAHE_TILE):
    """Histogram equalisation in small tiles, with a limit on contrast boost."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tile).apply(img)


# ----------------------------------------------------------------------------- frequency domain
def distance_from_centre(shape):
    """D(u,v): distance of each frequency from the centre of the shifted spectrum."""
    rows, cols = shape
    u = np.arange(rows) - rows / 2
    v = np.arange(cols) - cols / 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def apply_frequency_filter(img, H):
    """DFT -> multiply by H -> inverse DFT."""
    F = np.fft.fftshift(np.fft.fft2(img))
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))


def log_magnitude_spectrum(img):
    """Log of the Fourier spectrum, centred, for display."""
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))))


def blpf_transfer(D, d0=BLPF_D0, order=BLPF_ORDER):
    """Butterworth low-pass filter: keeps low frequencies, fades out high ones."""
    return 1.0 / (1.0 + (D / d0) ** (2 * order))


def homomorphic_transfer(D, d0=HOMO_D0, gamma_l=HOMO_GAMMA_L, gamma_h=HOMO_GAMMA_H, c=HOMO_C):
    """Homomorphic filter: dims low frequencies, boosts high ones."""
    return (gamma_h - gamma_l) * (1 - np.exp(-c * D ** 2 / d0 ** 2)) + gamma_l


def butterworth_lowpass(img, d0=BLPF_D0, order=BLPF_ORDER):
    """Smooth the image in the frequency domain with the Butterworth filter."""
    H = blpf_transfer(distance_from_centre(img.shape), d0, order)
    return np.clip(apply_frequency_filter(img.astype(np.float32), H), 0, 255).astype(np.uint8)


def homomorphic(img, d0=HOMO_D0, gamma_l=HOMO_GAMMA_L, gamma_h=HOMO_GAMMA_H, c=HOMO_C):
    """log -> high-emphasis filter (less illumination, more detail) -> exp."""
    H = homomorphic_transfer(distance_from_centre(img.shape), d0, gamma_l, gamma_h, c)
    out = np.expm1(apply_frequency_filter(np.log1p(img.astype(np.float32)), H))
    low, high = np.percentile(out, (1, 99))               # rescale, ignoring edge overshoot
    return np.clip((out - low) / (high - low) * 255, 0, 255).astype(np.uint8)


METHODS = {
    "Anisotropic Diffusion": anisotropic_diffusion,
    "Median": median_filter,
    "Histogram Equalisation": histogram_equalisation,
    "CLAHE": clahe,
    "Homomorphic": homomorphic,
    "Butterworth LPF": butterworth_lowpass,
    "Anisotropic Diffusion + CLAHE": lambda im: clahe(anisotropic_diffusion(im)),
    "Median + CLAHE": lambda im: clahe(median_filter(im)),
}
CATEGORY = {"Anisotropic Diffusion": "Spatial", "Median": "Spatial",
            "Histogram Equalisation": "Histogram", "CLAHE": "Histogram",
            "Homomorphic": "Frequency", "Butterworth LPF": "Frequency",
            "Anisotropic Diffusion + CLAHE": "Sequence", "Median + CLAHE": "Sequence"}


def enhance(img, method_name):
    """Apply one Phase 1 method by name."""
    return METHODS[method_name](img)


def read_winner():
    """Name of the Phase 1 winner, saved by main()."""
    if not WINNER_FILE.exists():
        raise FileNotFoundError("Run TumourB_Phase1.py first.")
    return WINNER_FILE.read_text().strip()


# ----------------------------------------------------------------------------- metrics
def cnr(img, tumour, ring):
    """|mean_T - mean_B| / sqrt(var_T + var_B)"""
    t, b = img[tumour].astype(np.float64), img[ring].astype(np.float64)
    return abs(t.mean() - b.mean()) / np.sqrt(t.var() + b.var() + 1e-9)


def background_ring(tumour, body):
    """Ring of body pixels around the tumour, used as background for CNR."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING_WIDTH + 1, 2 * RING_WIDTH + 1))
    return (cv2.dilate(tumour.astype(np.uint8), kernel) > 0) & ~tumour & body


# ----------------------------------------------------------------------------- figures
def save_comparison_figure(name, img):
    """Figure: one slice with every Phase 1 method."""
    fig, axes = plt.subplots(3, 3, figsize=(13, 13))
    panels = [("Original (normalised)", img)] + [(m, enhance(img, m)) for m in METHODS]
    for ax, (title, im) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(f"Phase 1 enhancement comparison - {name}", fontsize=14)
    fig.tight_layout()
    fig.savefig(PHASE1_DIR / "phase1_comparison.png", dpi=110)
    plt.close(fig)


def save_spectrum_figure(name, img):
    """Figure: frequency filters with their spectra and transfer functions."""
    panels = [("Original", img), ("Butterworth LPF", butterworth_lowpass(img)), ("Homomorphic", homomorphic(img))]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for i, (title, im) in enumerate(panels):
        axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(title)
        axes[1, i].imshow(log_magnitude_spectrum(im), cmap="gray")
        axes[1, i].set_title(f"log-magnitude spectrum: {title}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"2D DFT and log-magnitude spectrum - {name}")
    fig.tight_layout()
    fig.savefig(PHASE1_DIR / "phase1_dft_spectrum.png", dpi=110)
    plt.close(fig)

    D = np.linspace(0, 256, 512)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(D, blpf_transfer(D), label=f"Butterworth LPF (D0={BLPF_D0}, n={BLPF_ORDER})")
    ax.plot(D, homomorphic_transfer(D), label=f"Homomorphic (D0={HOMO_D0}, gL={HOMO_GAMMA_L}, gH={HOMO_GAMMA_H})")
    ax.set_xlabel("Distance from spectrum centre D(u,v)")
    ax.set_ylabel("H(u,v)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PHASE1_DIR / "phase1_transfer_functions.png", dpi=110)
    plt.close(fig)


def save_metric_chart(summary):
    """Bar charts of mean CNR, PSNR and score per method."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, col in zip(axes, ["CNR", "PSNR", "Score"]):
        ax.barh(summary["Method"], summary[col], color="#4C72B0")
        ax.set_title(f"Mean {col}" if col != "Score" else "Combined score (0.5 CNR + 0.5 PSNR, scaled)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PHASE1_DIR / "phase1_metrics_chart.png", dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    """Score every method on the training slices, pick the winner, save enhanced images."""
    PHASE1_DIR.mkdir(parents=True, exist_ok=True)
    ENHANCED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()
    tumour_slices = manifest[manifest["tumour_slice"] == 1]

    # metrics on every tumour slice (test rows only for the GUI; the winner uses training rows)
    rows = []
    for _, r in tumour_slices.iterrows():
        img = load_normalised(r["name"])
        tumour = load_gt(r["name"], "tumour")
        ring = background_ring(tumour, body_mask(img))
        base_cnr = cnr(img, tumour, ring)
        for m in METHODS:
            out = enhance(img, m)
            rows.append({"image": r["name"], "set": r["set"], "Method": m, "Category": CATEGORY[m],
                         "CNR": cnr(out, tumour, ring), "CNR_original": base_cnr,
                         "PSNR": peak_signal_noise_ratio(img, out, data_range=255)})
    per_image = pd.DataFrame(rows)
    per_image.to_csv(PHASE1_DIR / "phase1_metrics_per_image.csv", index=False)

    train_rows = per_image[per_image["set"] == "train"]
    summary = train_rows.groupby(["Method", "Category"], sort=False)[["CNR", "PSNR"]].mean().reset_index()
    for col in ["CNR", "PSNR"]:
        v = summary[col]
        summary[col + "_scaled"] = (v - v.min()) / (v.max() - v.min())
    summary["Score"] = 0.5 * summary["CNR_scaled"] + 0.5 * summary["PSNR_scaled"]
    summary = summary.sort_values("Score", ascending=False).reset_index(drop=True)
    summary.insert(0, "Rank", range(1, len(summary) + 1))
    summary.to_csv(PHASE1_DIR / "phase1_summary.csv", index=False)
    winner = summary.loc[0, "Method"]
    WINNER_FILE.write_text(winner)

    print(f"Original (no enhancement) mean CNR: {train_rows.drop_duplicates('image')['CNR_original'].mean():.3f}")
    print(summary.round(3).to_string(index=False))
    print(f"\nPhase 1 winner: {winner}")

    example = train_rows.iloc[0]["image"]
    img = load_normalised(example)
    save_comparison_figure(example, img)
    save_spectrum_figure(example, img)
    save_metric_chart(summary)

    for name in manifest["name"]:
        cv2.imwrite(str(ENHANCED_DIR / f"{name}.png"), enhance(load_normalised(name), winner))
    print(f"Enhanced {len(manifest)} slices with '{winner}' -> {ENHANCED_DIR}")


if __name__ == "__main__":
    main()
