"""Do the agent's anomaly flags point at wafers that actually failed?

Skill 1 runs an Isolation Forest with contamination=0.05 over all 590 SECOM
sensor columns, so it always flags 5 % of the 1,567 production runs. SECOM
also records which runs failed the in-house line test (label 1, 104 runs),
but the agent never compares its flags with those labels. This script does.

Lift is precision divided by the base failure rate: 1.0 means the flags are
no better than picking runs at random. The contamination sweep shows what a
user moving the dashboard slider gets. A small supervised check (random
forest, 5-fold stratified cross-validation) shows how much signal the
sensors carry when the labels are used.

    python download_data.py          # or copy secom.data and secom_labels.data into data/
    python eval/flags_vs_failures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    import os
    os.chdir(ROOT)
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from skills.skill1_anomaly_detect import load_secom_data

    df, labels = load_secom_data()
    fail = (labels["label"].to_numpy() == 1).astype(int)
    base = fail.mean()
    X = StandardScaler().fit_transform(df)
    lines = [f"SECOM: {len(df)} runs, {fail.sum()} failed ({base:.1%})", "",
             f"{'contamination':>14}{'flagged':>9}{'failed among flagged':>22}{'precision':>11}{'recall':>8}{'lift':>7}"]
    for c in (0.01, 0.05, 0.10, 0.20):
        preds = IsolationForest(contamination=c, random_state=42).fit_predict(X)
        flagged = preds == -1
        tp = int((flagged & (fail == 1)).sum())
        prec = tp / max(flagged.sum(), 1)
        lines.append(f"{c:>14.2f}{flagged.sum():>9}{tp:>22}{prec:>11.3f}{tp / fail.sum():>8.3f}{prec / base:>7.2f}")
    scores = -IsolationForest(random_state=42).fit(X).score_samples(X)
    lines += ["", f"Isolation Forest anomaly score as a failure ranking: ROC-AUC {roc_auc_score(fail, scores):.3f}"]
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=0, n_jobs=-1)
    proba = cross_val_predict(rf, df.to_numpy(), fail, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")[:, 1]
    lines.append(f"supervised random forest, 5-fold CV:                 ROC-AUC {roc_auc_score(fail, proba):.3f}")
    text = "\n".join(lines)
    print(text)
    (ROOT / "eval" / "flags_vs_failures_result.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
