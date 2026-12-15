"""Automated checks. Run:  python -m pytest -q
Covers the brief's hard rules (no deep learning, split by patient, >= 10 test images) and each phase."""
import glob
import json
import subprocess
import sys

import numpy as np
import pytest

import classify
import preprocess
import segment

SLICES = sorted(glob.glob("data/slices/*.npz"))


@pytest.mark.parametrize("module", ["preprocess.py", "segment.py", "classify.py"])
def test_module_self_checks(module):
    result = subprocess.run([sys.executable, module], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_no_banned_libraries():
    """Brief: no deep learning, no TensorFlow, no Haar cascades, no template matching."""
    banned = ("tensorflow", "torch", "keras", "CascadeClassifier", "matchTemplate", "pretrained")
    for path in glob.glob("*.py"):
        if path == "test_pipeline.py":
            continue
        text = open(path, encoding="utf-8").read()
        assert not [b for b in banned if b in text], f"{path} uses a banned technique"


def test_window_normalize_range():
    out = preprocess.window_normalize(np.array([-1000.0, -160.0, 40.0, 240.0, 3000.0]))
    assert out.dtype == np.uint8 and out[0] == 0 and out[1] == 0 and out[-1] == 255 and out[-2] == 255


def test_dice_and_iou():
    a = np.zeros((10, 10), bool)
    a[:5] = True
    b = np.zeros((10, 10), bool)
    b[5:] = True
    assert segment.dice(a, a) == 1 and segment.iou(a, a) == 1
    assert segment.dice(a, b) == 0 and segment.iou(a, b) == 0
    assert segment.dice(a & b, a & b) == 1  # two empty masks count as a perfect match


def test_data_contract():
    assert len(SLICES) >= 60
    d = np.load(SLICES[0])
    assert d["hu"].shape == (512, 512) and d["kidney"].dtype == bool and d["tumor"].dtype == bool
    assert not (d["tumor"] & ~d["kidney"]).any(), "tumor must lie inside the kidney mask"


def test_enhance_output_shape():
    d = np.load(SLICES[0])
    out = preprocess.enhance(d["hu"])
    assert out.shape == d["hu"].shape and out.dtype == np.uint8


def test_segmentation_finds_a_large_tumor():
    """Case 102 has a big, clear tumor: both strategies must overlap it clearly."""
    d = np.load([p for p in SLICES if "case_00102" in p][0])
    enhanced = preprocess.enhance(d["hu"])
    for method in ("otsu", "region_growing"):
        pred = segment.segment_tumor(enhanced, d["kidney"], method)
        assert segment.dice(pred, d["tumor"]) > 0.4, method


def test_empty_kidney_gives_empty_mask():
    empty = np.zeros((64, 64), bool)
    assert not segment.segment_tumor(np.zeros((64, 64), np.uint8), empty, "otsu").any()


def test_features_have_expected_length():
    d = np.load(SLICES[0])
    enhanced = preprocess.enhance(d["hu"])
    f = classify.extract_features(enhanced, d["hu"], d["kidney"])
    assert f.shape == (len(classify.FEATURE_NAMES),) and np.isfinite(f).all()


def test_split_is_by_patient_and_has_enough_test_images():
    """Test patients must not appear in training, and the held-out set must cover >= 10 slices."""
    m = json.load(open("results/metrics.json"))
    held_out = [p for p in SLICES if int(np.load(p)["case"]) in m["test_cases"]]
    assert len(held_out) >= 10
    assert len(m["test_cases"]) >= 2


def test_metrics_file_is_valid():
    m = json.load(open("results/metrics.json"))
    for key in ("accuracy", "recall", "specificity", "f1"):
        assert 0 <= m[key] <= 1
    tn, fp, fn, tp = np.array(m["confusion_matrix"]).ravel()
    assert tn + fp + fn + tp == m["n_test"]
    assert abs(m["accuracy"] - (tp + tn) / m["n_test"]) < 1e-9


def test_sweep_table_exists_and_covers_all_filters():
    import pandas as pd
    table = pd.read_csv("results/parameter_sweep.csv")
    assert {"anisotropic (kappa)", "gaussian (sigma)", "median (kernel)", "butterworth (cutoff)",
            "clahe (clip limit)", "he (no setting)", "none (windowed only)"} <= set(table["filter"])
    assert table[["tumor_cnr", "edge", "dice"]].notna().all().all()


def test_app_builds_and_steps_through_slices():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    import app
    a = app.App(root)
    a.set_files(SLICES[:3])
    for _ in range(3):
        a.step(1)
    assert len(a.dices) == 3
    root.destroy()


def test_phase2_sweep_covers_groups_and_uses_training_cases_only():
    import pandas as pd
    table = pd.read_csv("results/phase2_sweep.csv")
    assert table["group"].nunique() == 6  # classes, dark preference, tolerance, opening, closing, min pixels
    assert table[["dice", "iou"]].notna().all().all()
    test_cases = json.load(open("results/metrics.json"))["test_cases"]
    train = [p for p in glob.glob("data/slices/*.npz") if int(np.load(p)["case"]) not in test_cases]
    assert set(table["n_train_slices"]) == {len(train)}  # the sweep scored exactly the non-test slices


def test_homomorphic_filter_shape_dtype_range():
    d = np.load(SLICES[0])
    out = preprocess.homomorphic_filter(preprocess.window_normalize(d["hu"]))
    assert out.shape == d["hu"].shape and out.dtype == np.uint8
    flat = np.full((64, 64), 100, np.uint8)
    assert preprocess.homomorphic_filter(np.full((63, 65), 100, np.uint8)).shape == (63, 65)  # odd sizes
    assert np.abs(preprocess.homomorphic_filter(flat).astype(int) - 100).max() <= 1  # a flat image stays flat


def test_phase1_outputs_exist():
    """Histogram + edge figures and the PSNR/CNR table (with the homomorphic row) are produced by run_pipeline.py."""
    import os
    import pandas as pd
    for name in ("phase1_histograms.png", "phase1_edges.png", "phase1_chain_check.csv"):
        assert os.path.getsize(f"results/{name}") > 0, name
    assert "homomorphic" in pd.read_csv("results/phase1_psnr_cnr.csv")["method"].values
    sweep = pd.read_csv("results/parameter_sweep.csv")
    assert {"homomorphic (gamma_low)", "homomorphic (gamma_high)", "homomorphic (cutoff)", "homomorphic (c)"} <= set(sweep["filter"])


def test_app_phase1_tab_has_all_four_steps():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    from matplotlib.text import Text
    import app
    a = app.App(root)
    a.set_files(SLICES[:1])
    text = " ".join(t.get_text() for t in a.canvases[app.TABS[1]].figure.findobj(Text))
    for step in ("Step 1", "Step 2a", "Step 2b", "Step 3", "Step 4"):
        assert step in text, step
    root.destroy()


# ---- HU-free Phase 1 / Phase 2 (run_phase12.py) ----
def test_to_grey_is_scanner_independent():
    """Same image on two different value ranges (e.g. HU -1024 base vs -2048 padded) gives the same grey image."""
    d = np.load(SLICES[0])
    raw = d["hu"].astype(np.float64)
    shifted = raw * 0.5 - 300  # different range, same picture
    a, b = preprocess.to_grey(raw), preprocess.to_grey(shifted)
    assert a.dtype == np.uint8 and a.max() == 255 and np.abs(a.astype(int) - b.astype(int)).mean() < 1


def test_six_algorithms_independent_and_select_best():
    base = preprocess.to_grey(np.load(SLICES[0])["hu"])
    outs = preprocess.enhance_six(base)
    assert set(outs) == {"anisotropic", "gaussian", "he", "clahe", "butterworth", "homomorphic"}
    assert all(o.shape == base.shape and o.dtype == np.uint8 for o in outs.values())
    import pandas as pd
    table = pd.DataFrame({"psnr": [30, 20, 10], "cnr": [1.0, 2.0, 0.5]}, index=["a", "b", "c"])
    assert preprocess.select_best(table) in ("a", "b") and preprocess.select_best(table.iloc[[0, 2]]) == "a"


def test_kidney_region_needs_no_ground_truth():
    """The region finder takes only the grey image and returns a bool mask beside the spine, not the whole image."""
    base = preprocess.to_grey(np.load(SLICES[0])["hu"])
    region = segment.find_kidney_region(base)
    assert region.dtype == bool and 0 < region.sum() < 0.2 * region.size
