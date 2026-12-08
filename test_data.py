"""Checks for the data and the brief's hard rules. Run: python -m pytest -q"""
import glob

import numpy as np


def test_data_contract():
    slices = sorted(glob.glob("data/slices/*.npz"))
    assert len(slices) == 72
    for path in slices:
        d = np.load(path)
        assert d["hu"].shape == (512, 512) and d["kidney"].dtype == bool and d["tumor"].dtype == bool
        assert not (d["tumor"] & ~d["kidney"]).any(), path


def test_no_banned_libraries():
    banned = ("tensorflow", "torch", "keras", "CascadeClassifier", "matchTemplate", "pretrained")
    for path in glob.glob("*.py"):
        if path != "test_data.py":
            text = open(path, encoding="utf-8").read()
            assert not [b for b in banned if b in text], path
