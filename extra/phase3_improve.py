"""Can Phase 3 be improved? Training CV only (same 20 shuffles as phase3.py). Test rows are never used to choose;
angle (d) pools train+test only to report a stable number, it chooses nothing.

Value lists below were written down BEFORE running. Scores are at cut-off 0.5, like the model ranking in phase3.py.
Adopt rule (fixed before running): CV macro F1 AND specificity both beat the current model (Decision Tree depth 5,
all 30 columns) by MORE than one SD across shuffles (the larger of the two SDs). Otherwise change nothing.
Run:  python extra/phase3_improve.py [a b c d]      (default: all)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
from phase3 import FEATURES, GLCM, RESULTS, SEED, SHAPE, SHUFFLES, STATS, metrics, roc_auc_score  # noqa: E402

# ---- value lists (fixed before running) ----
SUBSETS = {"all30": FEATURES, "shape6": list(SHAPE), "stats4": list(STATS), "shape+stats10 (no GLCM)": list(SHAPE + STATS),
           "glcm20": GLCM, "shape+glcm26": list(SHAPE) + GLCM, "stats+glcm24": list(STATS) + GLCM}
TOP_K = (3, 5, 8, 12)                                   # SelectKBest(f_classif) inside each fold
SUBSET_MODELS = ("Tree d5", "Tree d3", "Forest 200")    # tried on every subset
TREE_DEPTH, TREE_LEAF = (2, 3, 4, 5, 8, None), (1, 2, 3, 5, 8)
FOREST_LEAF, FOREST_FEATURES = (1, 3, 5), ("sqrt", "log2", 0.5)   # 300 trees each
OTHER = {"AdaBoost stumps 50": lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=1, class_weight="balanced"), n_estimators=50, random_state=SEED),
         "AdaBoost stumps 100": lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=1, class_weight="balanced"), n_estimators=100, random_state=SEED),
         "AdaBoost depth2 50": lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=2, class_weight="balanced"), n_estimators=50, random_state=SEED),
         "ExtraTrees leaf3": lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=-1),
         "ExtraTrees leaf5": lambda: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1)}
POOL_MODELS = ("Tree d5", "Tree d3", "Forest 200")


def tree(depth, leaf=1):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight="balanced", random_state=SEED)


def forest(n=200, leaf=1, mf="sqrt"):
    return RandomForestClassifier(n_estimators=n, min_samples_leaf=leaf, max_features=mf, class_weight="balanced", random_state=SEED, n_jobs=-1)


NAMED = {"Tree d5": lambda: tree(5), "Tree d3": lambda: tree(3), "Forest 200": lambda: forest(200)}


def score(pipe, df, cols, label, group):
    """Mean and SD over the 20 shuffles of CV macro F1, specificity, recall, AUC (cut-off 0.5)."""
    per = []
    for s in SHUFFLES:
        p = cross_val_predict(pipe, df[cols], df.has_tumor, groups=df.case, method="predict_proba",
                              cv=GroupKFold(n_splits=5, shuffle=True, random_state=s))[:, 1]
        per.append({**metrics(df.has_tumor, p >= 0.5), "AUC": roc_auc_score(df.has_tumor, p)})
    per = pd.DataFrame(per)
    row = {"angle": group, "try": label, "rows": len(df)}
    for c in ("macro_F1", "specificity", "recall", "AUC"):
        row[c], row[c + "_sd"] = per[c].mean(), per[c].std()
    print(f"{group} | {label:45s} F1 {row['macro_F1']:.3f}±{row['macro_F1_sd']:.3f}  spec {row['specificity']:.3f}±{row['specificity_sd']:.3f}"
          f"  rec {row['recall']:.3f}  AUC {row['AUC']:.3f}±{row['AUC_sd']:.3f}", flush=True)
    return row


def main(angles):
    table = pd.read_csv(RESULTS / "phase3_features.csv")
    train = table[table.split == "train"]                                   # all choosing uses these rows only
    rows, sc = [], lambda m: make_pipeline(StandardScaler(), m)
    base = score(sc(tree(5)), train, FEATURES, "baseline: Tree d5, all30", "base")
    assert abs(base["macro_F1"] - 0.768) < 0.002 and abs(base["specificity"] - 0.736) < 0.002, "baseline does not match phase3_scores.csv"
    rows.append(base)
    if "a" in angles:
        for sub, cols in SUBSETS.items():
            for mn in SUBSET_MODELS:
                rows.append(score(sc(NAMED[mn]()), train, cols, f"{sub} | {mn}", "a"))
        for k in TOP_K:
            for mn in SUBSET_MODELS:
                rows.append(score(make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), NAMED[mn]()), train, FEATURES, f"top{k} in fold | {mn}", "a"))
    if "b" in angles:
        for d in TREE_DEPTH:
            for leaf in TREE_LEAF:
                rows.append(score(sc(tree(d, leaf)), train, FEATURES, f"Tree depth {d} leaf {leaf}", "b"))
        for leaf in FOREST_LEAF:
            for mf in FOREST_FEATURES:
                rows.append(score(sc(forest(300, leaf, mf)), train, FEATURES, f"Forest 300 leaf {leaf} max_features {mf}", "b"))
    if "c" in angles:
        for name, make in OTHER.items():
            rows.append(score(sc(make()), train, FEATURES, name, "c"))
    if "d" in angles:                                                       # reports only, chooses nothing
        for mn in POOL_MODELS:
            rows.append(score(sc(NAMED[mn]()), table, FEATURES, f"POOLED 77 rows | {mn}", "d"))
    out = pd.DataFrame(rows)
    out.to_csv(Path(__file__).with_name(f"phase3_improve_results_{''.join(angles)}.csv"), index=False)
    if "a" in angles or "b" in angles or "c" in angles:
        spread = np.maximum(out.macro_F1_sd, base["macro_F1_sd"])
        hit = out[(out.angle != "d") & (out.macro_F1 > base["macro_F1"] + spread) & (out.specificity > base["specificity"] + np.maximum(out.specificity_sd, base["specificity_sd"]))]
        print("\nbaseline SDs: F1", round(base["macro_F1_sd"], 3), "spec", round(base["specificity_sd"], 3))
        print("tries that pass the adopt rule:", "none" if hit.empty else "\n" + hit[["try", "macro_F1", "specificity", "recall", "AUC"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["a", "b", "c", "d"])
