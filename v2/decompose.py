"""Day-1 Proof-of-Concept: Exact Score-vs-Threshold Decomposition on Saved Predictions.

Decomposes every paired arm contrast (O - P and clean placebo C - P) on frozen
v1 predictions into:
    Delta_total = M(s_A, tau_A) - M(s_B, tau_B)
                = [M(s_A, tau_B) - M(s_B, tau_B)]   (Delta_score at fixed tau_B)
                + [M(s_A, tau_A) - M(s_A, tau_B)]   (Delta_threshold from calibration shift)

Also compares against default threshold (tau=0.50) and threshold-free ranking
metrics (AP, partial ROC-AUC @ FPR<=1%, and recall at exact empirical 1% FPR).
Zero frozen v1 files are modified.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


NPZ_RE = re.compile(r"^(?P<model>[A-Z0-9]+)_(?P<rep>[A-Z0-9]+)_(?P<arm>[CPO])_(?P<seed>\d+)_(?P<role>[EH])\.npz$")


def confusion_and_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    pred = score > threshold
    y_bool = y.astype(bool)
    tp = int(np.sum(y_bool & pred))
    fp = int(np.sum((~y_bool) & pred))
    tn = int(np.sum((~y_bool) & (~pred)))
    fn = int(np.sum(y_bool & (~pred)))
    denom_0 = 2 * tn + fp + fn
    denom_1 = 2 * tp + fp + fn
    f1_0 = (2 * tn / denom_0) if denom_0 else 0.0
    f1_1 = (2 * tp / denom_1) if denom_1 else 0.0
    macro_f1 = 0.5 * (f1_0 + f1_1)
    fpr = fp / (tn + fp) if (tn + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return dict(macro_f1=macro_f1, fpr=fpr, recall=recall, precision=precision, tn=tn, fp=fp, fn=fn, tp=tp)


def oracle_fpr_threshold(y: np.ndarray, score: np.ndarray, alpha: float = 0.01) -> float:
    benign = score[y == 0]
    allowed = int(np.floor(alpha * len(benign)))
    return float(np.sort(benign)[max(0, len(benign) - allowed - 1)])


def rank_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    ap = float(average_precision_score(y, score))
    pauc_1pct = float(roc_auc_score(y, score, max_fpr=0.01))
    tau_oracle = oracle_fpr_threshold(y, score, alpha=0.01)
    m_oracle = confusion_and_metrics(y, score, tau_oracle)
    return dict(
        ap=ap,
        pauc_1pct=pauc_1pct,
        oracle_1pct_macro_f1=m_oracle["macro_f1"],
        oracle_1pct_recall=m_oracle["recall"],
        oracle_1pct_tau=tau_oracle,
    )


def discover_triples(pred_dir: Path) -> list[tuple[str, str, str, int]]:
    found: dict[tuple[str, str, str, int], set[str]] = {}
    for p in sorted(pred_dir.glob("*.npz")):
        m = NPZ_RE.match(p.name)
        if not m:
            continue
        key = (m.group("model"), m.group("rep"), m.group("role"), int(m.group("seed")))
        found.setdefault(key, set()).add(m.group("arm"))
    return sorted([k for k, arms in found.items() if {"C", "P", "O"}.issubset(arms)])


def analyze_split(dataset: str, split_name: str, split_dir: Path) -> list[dict]:
    pred_dir = split_dir / "predictions"
    if not pred_dir.exists():
        return []
    triples = discover_triples(pred_dir)
    rows = []
    for model, rep, role, seed in triples:
        loaded = {}
        for arm in ("C", "P", "O"):
            z = np.load(pred_dir / f"{model}_{rep}_{arm}_{seed}_{role}.npz")
            loaded[arm] = (z["y"], z["score"], float(z["threshold"]))
        y_ref = loaded["P"][0]
        assert np.array_equal(y_ref, loaded["O"][0]) and np.array_equal(y_ref, loaded["C"][0])

        rm = {arm: rank_metrics(y_ref, loaded[arm][1]) for arm in ("C", "P", "O")}

        for contrast_arm in ("O", "C"):
            s_a, tau_a = loaded[contrast_arm][1], loaded[contrast_arm][2]
            s_p, tau_p = loaded["P"][1], loaded["P"][2]

            # Calibrated decomposition
            m_a_tau_a = confusion_and_metrics(y_ref, s_a, tau_a)
            m_a_tau_p = confusion_and_metrics(y_ref, s_a, tau_p)
            m_p_tau_p = confusion_and_metrics(y_ref, s_p, tau_p)

            delta_total = m_a_tau_a["macro_f1"] - m_p_tau_p["macro_f1"]
            delta_score = m_a_tau_p["macro_f1"] - m_p_tau_p["macro_f1"]
            delta_thresh = m_a_tau_a["macro_f1"] - m_a_tau_p["macro_f1"]
            assert abs(delta_total - (delta_score + delta_thresh)) < 1e-12

            # Default threshold (0.50)
            m_a_def = confusion_and_metrics(y_ref, s_a, 0.50)
            m_p_def = confusion_and_metrics(y_ref, s_p, 0.50)
            delta_default = m_a_def["macro_f1"] - m_p_def["macro_f1"]

            rows.append(
                dict(
                    dataset=dataset,
                    split=split_name,
                    model=model,
                    representation=rep,
                    role=role,
                    seed=seed,
                    contrast=f"{contrast_arm}-P",
                    tau_P=tau_p,
                    tau_A=tau_a,
                    delta_tau=tau_a - tau_p,
                    cal_f1_P=m_p_tau_p["macro_f1"],
                    cal_f1_A=m_a_tau_a["macro_f1"],
                    delta_cal_total=delta_total,
                    delta_cal_score=delta_score,
                    delta_cal_threshold=delta_thresh,
                    delta_cal_fpr=m_a_tau_a["fpr"] - m_p_tau_p["fpr"],
                    delta_cal_fpr_at_tauP=m_a_tau_p["fpr"] - m_p_tau_p["fpr"],
                    delta_cal_recall=m_a_tau_a["recall"] - m_p_tau_p["recall"],
                    def_f1_P=m_p_def["macro_f1"],
                    def_f1_A=m_a_def["macro_f1"],
                    delta_default_f1=delta_default,
                    def_fpr_P=m_p_def["fpr"],
                    def_fpr_A=m_a_def["fpr"],
                    delta_ap=rm[contrast_arm]["ap"] - rm["P"]["ap"],
                    delta_pauc_1pct=rm[contrast_arm]["pauc_1pct"] - rm["P"]["pauc_1pct"],
                    delta_oracle_1pct_f1=rm[contrast_arm]["oracle_1pct_macro_f1"] - rm["P"]["oracle_1pct_macro_f1"],
                    delta_oracle_1pct_recall=rm[contrast_arm]["oracle_1pct_recall"] - rm["P"]["oracle_1pct_recall"],
                )
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="results_v2/day1_poc")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)

    splits = [
        ("CICIDS2017", "split1_core", root / "results/core"),
        ("CICIDS2017", "split2", root / "results/core_split2"),
        ("CICIDS2017", "split3", root / "results/core_split3"),
        ("UNSW-NB15", "split1_core", root / "results/unsw"),
        ("UNSW-NB15", "split2", root / "results/unsw_split2"),
        ("UNSW-NB15", "split3", root / "results/unsw_split3"),
    ]

    all_rows = []
    for ds, sp, path in splits:
        part = analyze_split(ds, sp, path)
        print(f"Decomposed {ds:10s} {sp:12s}: {len(part):3d} paired contrasts", flush=True)
        all_rows.extend(part)

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "decomposition_per_seed.csv", index=False)

    # Aggregate summary (Split 1 core for full 3-model comparison, plus All-Splits pooled for RF)
    core_df = df[df["split"] == "split1_core"].copy()
    agg_cols = [
        "tau_P",
        "tau_A",
        "delta_tau",
        "delta_default_f1",
        "delta_cal_total",
        "delta_cal_score",
        "delta_cal_threshold",
        "delta_oracle_1pct_f1",
        "delta_ap",
        "delta_pauc_1pct",
        "def_fpr_P",
        "delta_cal_fpr",
    ]
    summary = (
        core_df.groupby(["dataset", "model", "representation", "role", "contrast"], as_index=False)[agg_cols]
        .mean()
        .sort_values(["dataset", "contrast", "role", "model", "representation"])
    )
    summary.to_csv(out / "decomposition_summary_core.csv", index=False)

    pooled_rf = (
        df[df["model"] == "RF"]
        .groupby(["dataset", "representation", "role", "contrast"], as_index=False)[agg_cols]
        .agg(["mean", "std", "count"])
    )
    pooled_rf.columns = ["_".join([c for c in col if c]).rstrip("_") for col in pooled_rf.columns]
    pooled_rf.to_csv(out / "decomposition_pooled_rf_all_splits.csv", index=False)

    # Print headline table (in percentage points)
    print("\n=== HEADLINE OPERATING-POINT DECOMPOSITION (O-P, Split 1 Core, percentage points) ===")
    head = summary[summary["contrast"] == "O-P"].copy()
    for col in ["delta_default_f1", "delta_cal_total", "delta_cal_score", "delta_cal_threshold", "delta_oracle_1pct_f1"]:
        head[col + "_pp"] = head[col] * 100.0
    cols_show = [
        "dataset", "model", "representation", "role",
        "tau_P", "tau_A",
        "delta_default_f1_pp", "delta_cal_total_pp", "delta_cal_score_pp", "delta_cal_threshold_pp", "delta_oracle_1pct_f1_pp"
    ]
    print(head[cols_show].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))


if __name__ == "__main__":
    main()
