"""Checks that are not part of the submission. Run from the project root: python -m pytest -q"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

SUBMISSION = Path(__file__).resolve().parent.parent / "submission"
sys.path.insert(0, str(SUBMISSION))
import phase1  # noqa: E402

SLICES = phase1.load_slices() + phase1.load_slices(test=True)


def test_data_contract():
    assert len(phase1.load_slices()) == 48 and len(phase1.load_slices(test=True)) == 24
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
        limits = np.percentile(raw[body], [1, 99.7])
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
    # the window is big enough: the full 3-sigma window changes nothing
    for s in phase1.load_slices():
        image = phase1.to_grey(s["raw"])
        full = phase1.keep_background_black(cv2.GaussianBlur(image, (0, 0), phase1.SIGMA), image)
        assert np.abs(phase1.gaussian(image).astype(int) - full).max() <= 1


def test_anisotropic_by_hand(monkeypatch):
    monkeypatch.setattr(phase1, "ITERATIONS", 1)
    # noise: neighbours 10 darker. weight exp(-(10/20)^2) = 0.7788, new value 110 - 0.2 * 4 * 10 * 0.7788 = 103.8
    noise = np.full((3, 3), 100, np.uint8)
    noise[1, 1] = 110
    assert phase1.anisotropic(noise)[1, 1] == 104
    # edge: neighbours 100 darker. weight exp(-25) is about 0, so the pixel stays
    edge = np.full((3, 3), 100, np.uint8)
    edge[1, 1] = 200
    assert phase1.anisotropic(edge)[1, 1] == 200
