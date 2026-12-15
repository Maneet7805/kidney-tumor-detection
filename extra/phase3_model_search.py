"""Phase 3 model search on TRAINING rows only (5-fold CV, folds never split a patient). The test rows are never read.
The candidate list was fixed before running. Scores: balanced accuracy = (recall + specificity) / 2, and macro F1."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
from phase3 import FEATURES, RESULTS

table = pd.read_csv(RESULTS / "phase3_features.csv")
train = table[table.split == "train"]
w = dict(class_weight="balanced", random_state=42)
models = {"Dummy": DummyClassifier(strategy="most_frequent")}
for d in (2, 3, 5, 8):
    models[f"Tree depth {d}"] = DecisionTreeClassifier(max_depth=d, **w)
for n in (100, 200, 500):
    models[f"Forest {n}"] = RandomForestClassifier(n_estimators=n, **w)
    models[f"Forest {n} (balanced_subsample)"] = RandomForestClassifier(n_estimators=n, class_weight="balanced_subsample", random_state=42)
models["ExtraTrees 200"] = ExtraTreesClassifier(n_estimators=200, **w)
models["HistGradientBoosting"] = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, class_weight="balanced", random_state=42)
rows = []
for name, m in models.items():
    p = cross_val_predict(make_pipeline(StandardScaler(), m), train[FEATURES], train.has_tumor, groups=train.case, cv=GroupKFold(5))
    rows.append({"model": name, "balanced_acc": balanced_accuracy_score(train.has_tumor, p),
                 "macro_F1": f1_score(train.has_tumor, p, average="macro"), "accuracy": (p == train.has_tumor).mean()})
print(pd.DataFrame(rows).round(3).sort_values("balanced_acc", ascending=False).to_string(index=False))
