"""Checks that are not part of the submission. Run from the project root: python -m pytest -q"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.metrics import peak_signal_noise_ratio

SUBMISSION = Path(__file__).resolve().parent.parent / "submission"
sys.path.insert(0, str(SUBMISSION))
import phase1  # noqa: E402

SLICES = phase1.load_slices() + phase1.load_slices(test=True)


def test_data_contract():
    assert len(phase1.load_slices()) == 44 and len(phase1.load_slices(test=True)) == 13
    for s in SLICES:
        assert s["raw"].shape == (512, 512) and s["kidney"].dtype == bool and s["tumor"].dtype == bool
        assert not (s["tumor"] & ~s["kidney"]).any()


def test_no_banned_libraries():
    banned = ("tensorflow", "torch", "keras", "CascadeClassifier", "matchTemplate", "pretrained")
    for path in SUBMISSION.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not [b for b in banned if b in text], path


def test_normalisation():
    for s in SLICES:
        raw = s["raw"]
        body, grey = phase1.body_mask(raw), phase1.to_grey(raw)
        assert grey.dtype == np.uint8 and not grey[~body].any()
        assert not (s["kidney"] & ~body).any(), "the body outline cut off part of a kidney"
        # the stretch formula against a second way of computing it
        air_cut = phase1.body_mask(raw, with_threshold=True)[1]
        limits = np.percentile(raw[body][raw[body] > air_cut], [1, 99.5])
        assert np.abs(grey[body].astype(float) - np.interp(raw[body], limits, [0, 255])).max() <= 0.501


def test_same_picture_from_a_scanner_with_other_units():
    raw = SLICES[0]["raw"].astype(float)
    difference = phase1.to_grey(raw * 2 + 500).astype(int) - phase1.to_grey(raw)
    assert np.abs(difference).max() <= 1


def test_gaussian():
    image = phase1.to_grey(SLICES[0]["raw"])
    output = phase1.gaussian(image)
    assert output.dtype == np.uint8 and not output[~ndi.binary_fill_holes(image > 0)].any()
    # the formula by hand: weights exp(-distance^2 / (2 sigma^2)), scaled to add up to 1
    offsets = np.arange(phase1.WINDOW) - phase1.WINDOW // 2
    weights = np.exp(-(offsets**2 + offsets[:, None] ** 2) / (2 * phase1.SIGMA**2))
    by_hand = ndi.correlate(image.astype(float), weights / weights.sum(), mode="mirror")
    inside = ndi.binary_fill_holes(image > 0)
    assert np.abs(output[inside].astype(float) - by_hand[inside]).max() <= 1
    # the window is big enough: a 25 x 25 window changes at most 1 grey level
    for s in phase1.load_slices():
        image = phase1.to_grey(s["raw"])
        full = phase1.gaussian(image, window=25)
        assert np.abs(phase1.gaussian(image).astype(int) - full).max() <= 1


def test_anisotropic_by_hand():
    # noise: neighbours 10 darker. weight exp(-(10/20)^2) = 0.7788, new value 110 - 0.2 * 4 * 10 * 0.7788 = 103.8
    noise = np.full((3, 3), 100, np.uint8)
    noise[1, 1] = 110
    assert phase1.anisotropic(noise, kappa=20, iterations=1)[1, 1] == 104
    # edge: neighbours 100 darker. weight exp(-25) is about 0, so the pixel stays
    edge = np.full((3, 3), 100, np.uint8)
    edge[1, 1] = 200
    assert phase1.anisotropic(edge, kappa=20, iterations=1)[1, 1] == 200


def test_equalise_by_hand():
    # 20 pixels at five levels; new level = (running total - first) / (20 - first) * 255
    image = np.repeat([100, 101, 102, 103, 104], [5, 7, 5, 2, 1]).astype(np.uint8).reshape(4, 5)
    running = np.cumsum([5, 7, 5, 2, 1])
    expected = np.round((running - running[0]) / (20 - running[0]) * 255)
    output = phase1.equalise(image)
    assert [int(output[image == level][0]) for level in range(100, 105)] == expected.astype(int).tolist()


def test_frequency_filters():
    flat = np.full((64, 64), 90, np.uint8)
    assert np.abs(phase1.butterworth(flat).astype(int) - 90).max() <= 1
    assert np.abs(phase1.homomorphic(flat).astype(int) - 90).max() <= 1
    # a wave exactly at the cutoff must come out at half its height (H = 0.5 when D = cutoff)
    wave = np.cos(np.pi * 16 * (np.arange(64) + 0.5) / 64)          # 8 cycles across the picture
    image = np.tile(128 + 100 * wave, (64, 1))
    for order in (1, 2, 3):
        output = phase1.frequency_filter(image, lambda d: 1 / (1 + (d / 8) ** (2 * order)))
        assert np.allclose(output, 128 + 50 * wave)


def test_psnr_and_cnr():
    image = phase1.to_grey(SLICES[0]["raw"])
    output = phase1.gaussian(image)
    inside = phase1.body_of(image)
    assert np.isclose(phase1.psnr(image, output),
                      peak_signal_noise_ratio(image[inside], output[inside], data_range=255))
    # tumor 150, healthy kidney half 90 and half 110: mean 100, spread 10, CNR (150 - 100) / 10 = 5
    picture = np.zeros((20, 40), np.uint8)
    picture[:10, :20], picture[:10, 20:], picture[10:] = 90, 110, 150
    tumor = picture == 150
    assert phase1.cnr(picture, tumor, np.ones_like(tumor)) == 5


def test_settings_in_use_are_the_winners():
    # reads the saved comparison (python phase1.py --settings); each method's rows are saved best first
    table = pd.read_csv(SUBMISSION / "results" / "settings_comparison.csv")
    in_use = {
        "Gaussian": {"sigma": phase1.SIGMA},
        "Anisotropic diffusion": {"kappa": phase1.KAPPA, "iterations": phase1.ITERATIONS},
        "CLAHE": {"clip": phase1.CLIP, "tiles": phase1.TILES},
        "Butterworth low-pass": {"cutoff": phase1.BW_CUTOFF, "order": phase1.BW_ORDER},
        "Homomorphic": {"low": phase1.LOW_GAIN, "high": phase1.HIGH_GAIN, "cutoff": phase1.HM_CUTOFF},
    }
    for name, settings in in_use.items():
        winner = table[table["Method"] == name].iloc[0]
        assert {key: winner[key] for key in settings} == settings, name


def test_phase2_method_is_the_training_winner():
    # reads the saved training ranking (python phase1.py); the first row is the method passed to Phase 2
    choice = pd.read_csv(SUBMISSION / "results" / "method_choice_training.csv")
    assert len(choice) == 6 and choice["Method"].iloc[0] == phase1.best_first(choice)["Method"].iloc[0]
