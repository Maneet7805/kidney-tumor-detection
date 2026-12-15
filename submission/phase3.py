"""Phase 3: features from our own predicted tumour mask, then Random Forest vs Decision Tree.

Run from this folder:  python phase3.py   (about a minute: it segments all slices once)

1. Every slice (tumour slices and no-tumour slices) goes through Phase 1 and Phase 2 (B+Canny mask).
2. extract_features(grey, mask) gives the group's shared columns. No mask found -> every feature is 0.
3. Label has_tumor comes from the doctors' mask (a label, never a feature). No HU anywhere.
4. Random Forest and Decision Tree are compared by 5-fold cross-validation on the training patients
   (folds never split a patient). The better one is scored once on the test patients.
"""
import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from phase1 import PNG_OFFSET, RESULTS, ROOT, TEST_CASES, load_slices, to_grey
from phase2 import segment

LEVELS = 32                       # GLCM grey levels, distance 1 (the group's rule)
ANGLES = {0: 0, 45: np.pi / 4, 90: np.pi / 2, 135: 3 * np.pi / 4}
PROPS = ("energy", "contrast", "homogeneity", "correlation", "entropy")
SHAPE = ("area", "perimeter_area_ratio", "compactness", "circularity", "eccentricity", "solidity")
STATS = ("mean", "variance", "skewness", "kurtosis")
GLCM = [f"{p}_{a}" for p in PROPS for a in ANGLES]
FEATURES = list(SHAPE) + GLCM + list(STATS)
ID_LABEL = ["member", "organ", "case", "slice", "split", "has_kidney", "has_tumor"]
SEED = 42


def extract_features(grey, mask, stretch=False):
    """The group's shared feature columns (30) for one 8-bit picture and one predicted mask.

    stretch=True first spreads the grey shades inside the mask over the whole 0-255 range (off: undecided).
    Shape is in pixels. GLCM pairs are counted only when both pixels are inside the mask.
    """
    mask = mask.astype(bool)
    if not mask.any():
        return dict.fromkeys(FEATURES, 0.0)
    blob = max(regionprops(label(mask)), key=lambda r: r.area)
    area, perimeter = float(mask.sum()), blob.perimeter
    out = {"area": area, "perimeter_area_ratio": perimeter / area, "compactness": perimeter ** 2 / area,
           "circularity": 4 * np.pi * area / perimeter ** 2 if perimeter else 0.0,
           "eccentricity": blob.eccentricity, "solidity": blob.solidity}

    values = grey[mask].astype(float)
    if stretch and values.max() > values.min():
        grey = np.round((grey - values.min()) / (values.max() - values.min()) * 255).clip(0, 255)
        values = grey[mask]
    out.update(mean=values.mean(), variance=values.var(), skewness=skew(values) if values.std() else 0.0,
               kurtosis=kurtosis(values, fisher=False) if values.std() else 0.0)

    levels = (grey.astype(int) * LEVELS // 256)
    levels[~mask] = LEVELS                                   # extra level = outside the mask, dropped below
    counts = graycomatrix(levels.astype(np.uint8), [1], list(ANGLES.values()), levels=LEVELS + 1, symmetric=True)
    counts = counts[:LEVELS, :LEVELS].astype(float)          # shape (32, 32, 1, 4)
    totals = counts.sum((0, 1))
    probs = counts / np.where(totals == 0, 1, totals)
    for i, angle in enumerate(ANGLES):
        p = probs[:, :, :, i:i + 1]
        nonzero = p[p > 0]
        for prop in PROPS[:4]:
            out[f"{prop}_{angle}"] = float(graycoprops(p, prop)[0, 0])
        out[f"entropy_{angle}"] = float(-(nonzero * np.log2(nonzero)).sum())
    return out


def load_folder(folder):
    """Slices saved by prepare_data.py in one folder (tumour-free ones: the tumour mask is empty)."""
    rows = []
    for path in sorted(folder.glob("case_*_z???.png")):
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) - PNG_OFFSET
        kidney = cv2.imread(str(path.with_name(f"{path.stem}_kidney.png")), cv2.IMREAD_UNCHANGED) > 0
        rows.append({"raw": raw, "case": int(path.stem[5:10]), "z": int(path.stem[-3:]),
                     "tumor": np.zeros_like(kidney), "kidney": kidney})
    return rows


def make_table():
    """One row per slice: ids, labels from the doctors' masks, features from our own mask."""
    free = ROOT / "data" / "slices_no_tumour"
    sets = [("train", load_slices()), ("test", load_slices(test=True)),
            ("train", load_folder(free / "train")), ("test", load_folder(free / "test"))]
    rows = []
    for split, slices in sets:
        for s in slices:
            _, _, masks = segment(s["raw"])
            rows.append({"member": "Tumor A", "organ": "tumor", "case": s["case"], "slice": s["z"], "split": split,
                         "has_kidney": int(s["kidney"].any()), "has_tumor": int(s["tumor"].any()),
                         **extract_features(to_grey(s["raw"]), masks["B+Canny"])})
    return pd.DataFrame(rows, columns=ID_LABEL + FEATURES)


def metrics(truth, pred):
    """Confusion matrix and the four scores the brief asks for (tumour = positive)."""
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "accuracy": (tp + tn) / len(truth),
            "recall": recall, "specificity": specificity, "F1": f1}


def main():
    assert metrics([0, 0, 1, 1], [0, 1, 1, 1])["specificity"] == 0.5          # self-check
    table = make_table()
    assert table.shape[1] == 37 and set(table["split"]) == {"train", "test"}
    table.to_csv(RESULTS / "phase3_features.csv", index=False)
    train, test = table[table.split == "train"], table[table.split == "test"]
    print(f"train {len(train)} rows ({train.has_tumor.sum()} tumour), test {len(test)} rows ({test.has_tumor.sum()} tumour)")

    models = {"Random Forest": make_pipeline(StandardScaler(), RandomForestClassifier(
                  n_estimators=200, class_weight="balanced", random_state=SEED)),
              "Decision Tree": make_pipeline(StandardScaler(), DecisionTreeClassifier(
                  max_depth=5, class_weight="balanced", random_state=SEED))}
    baseline = DummyClassifier(strategy="most_frequent")      # always answers "tumour": the score to beat
    cv, scores, cv_pred = GroupKFold(n_splits=5), [], {}
    for name, model in {**models, "Dummy baseline": baseline}.items():
        cv_pred[name] = cross_val_predict(model, train[FEATURES], train.has_tumor, groups=train.case, cv=cv)
        scores.append({"model": name, "stage": "5-fold CV on training", **metrics(train.has_tumor, cv_pred[name])})
    best = max(scores[:2], key=lambda s: s["F1"])["model"]                    # chosen on training only
    fitted = models[best].fit(train[FEATURES], train.has_tumor)
    test_pred = fitted.predict(test[FEATURES])
    scores.append({"model": best, "stage": "test (used once)", **metrics(test.has_tumor, test_pred)})
    scores.append({"model": "Dummy baseline", "stage": "test (used once)", **metrics(
        test.has_tumor, baseline.fit(train[FEATURES], train.has_tumor).predict(test[FEATURES]))})
    result = pd.DataFrame(scores)
    result.to_csv(RESULTS / "phase3_scores.csv", index=False)
    print(result.round(3).to_string(index=False))

    # Failed images (for the report): the best model's wrong answers, in cross-validation and on test.
    wrong = [d.assign(stage=stage, predicted=p)[d.has_tumor.to_numpy() != p]
             for d, p, stage in ((train, cv_pred[best], "CV"), (test, test_pred, "test"))]
    wrong = pd.concat(wrong)[["stage", "case", "slice", "has_tumor", "predicted", "area", "solidity", "mean"]]
    wrong.to_csv(RESULTS / "phase3_wrong_images.csv", index=False)
    print("\nwrong answers of", best, "(has_tumor 0 = false alarm, 1 = missed tumour):")
    print(wrong.round(2).to_string(index=False))

    # Which features the Random Forest relied on (fitted on training only).
    forest = models["Random Forest"].fit(train[FEATURES], train.has_tumor)
    importance = pd.Series(forest[-1].feature_importances_, FEATURES).sort_values(ascending=False)
    importance.rename("importance").to_csv(RESULTS / "phase3_feature_importance.csv")
    print("\ntop 8 features:\n" + importance.head(8).round(3).to_string())


if __name__ == "__main__":
    main()
