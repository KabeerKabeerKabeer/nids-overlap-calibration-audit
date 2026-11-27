"""Resumable 10-Salt v2.2 Experiment Runner (Zero-Contamination, Cancellation-Free L2,
Upper-Envelope & Selection-First Selective Conformal Verified).

Upgrades v2.1 -> v2.2:
  1. 10-Salt Core & L3a/L3b Expansion: SALTS_10 = 1..10 (10 salts x 2 seeds = 20 replicates
     for `core`, and 10 independent salts for `L3a_host` / `L3b_temporal`), reusing all cached
     Salts 1..5 fits and adding Salts 6..10 cleanly.
  2. Cancellation-Free Mixed-Feature float64 Level 2: Uses signed_log1p(num) + OneHot(cat)
     with exact top-k chord & Euclidean float64 refinement (0.000% d==0 collapse), saving
     distance quantile diagnostics into every L2 ledger and running Euclidean L2 across all 3 corpora.
  3. Built-In Inductive Selection-First Selective Conformal Evaluation (Jin & Ren 2025;
     Bao et al. 2025) logged on core arm P fits alongside unified global_conformal_tau.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import gc
import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from v2.adapters.base import dump_json
from v2.conformal_v2 import (
    assign_roles_for_salt,
    eval_selective_conformal,
    fit_hierarchical_mondrian,
    fit_selective_conformal,
    group_weighted_fpr,
    ks_drift_alarm,
)
from v2.decompose import confusion_and_metrics
from v2.models import build_estimator, calibrate_benign_threshold, profile_predict_proba
from v2.overlap import (
    compute_neardup_distances,
    level1_exact_mask,
    level2_distance_diagnostics,
    level2_neardup_masks,
    level3_host_pair_partition_and_masks,
    level3_temporal_block_partition_and_masks,
)
from v2.protocols import build_confounding_arms, build_matched_arms


SALTS_10 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
SALTS_5 = [1, 2, 3, 4, 5]
SEEDS_2 = [11, 23]
SEED_1 = [11]
ALPHAS = [0.001, 0.005, 0.01, 0.02, 0.05]


def parse_salts_arg(s: str) -> list[int]:
    if s == "all":
        return list(SALTS_10)
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def val_f1_optimal_threshold(y_q: np.ndarray, s_q: np.ndarray) -> float:
    """Grid search validation-F1-optimal threshold on Q."""
    grid = np.unique(
        np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(s_q, np.linspace(0.05, 0.95, 37))])
    )
    best_tau, best_f1 = 0.5, -1.0
    y_b = y_q.astype(bool)
    for tau in grid:
        pred = s_q > tau
        tp = int(np.sum(y_b & pred))
        fp = int(np.sum((~y_b) & pred))
        tn = int(np.sum((~y_b) & (~pred)))
        fn = int(np.sum(y_b & (~pred)))
        d0, d1 = 2 * tn + fp + fn, 2 * tp + fp + fn
        mf1 = 0.5 * ((2 * tn / d0 if d0 else 0.0) + (2 * tp / d1 if d1 else 0.0))
        if mf1 > best_f1:
            best_f1, best_tau = mf1, float(tau)
    return best_tau


def eval_binary_fit(
    tag: str,
    dataset: str,
    model_name: str,
    rep: str,
    arm: str,
    salt_idx: int,
    seed: int,
    block: str,
    meta_extra: dict,
    train_df: pd.DataFrame,
    q_df: pd.DataFrame,
    e_df: pd.DataFrame,
    h_df: pd.DataFrame,
    features: list[str],
    cat_features: list[str],
    out_dir: Path,
    jobs: int = 4,
    save_npz: bool = True,
) -> dict:
    res_path = out_dir / "fits" / f"fit_{tag}.json"
    if res_path.exists():
        return json.loads(res_path.read_text(encoding="utf-8"))

    pipe = build_estimator(model_name, features, cat_features, seed=seed, jobs=jobs)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(train_df[features], train_df["_y"].to_numpy())
    fit_seconds = time.perf_counter() - t0

    q_proba, _ = profile_predict_proba(pipe, q_df[features])
    q_score = q_proba[:, 1].astype(np.float64)
    q_y = q_df["_y"].to_numpy()
    q_ben = q_score[q_y == 0]

    q_taus = {str(a): calibrate_benign_threshold(q_ben, alpha=a) for a in ALPHAS}
    tau_01 = q_taus["0.01"]
    tau_val_f1 = val_f1_optimal_threshold(q_y, q_score)
    mondrian_01 = fit_hierarchical_mondrian(q_df, q_score, dataset=dataset, alpha=0.01, min_group_n=100)

    evals = {}
    ks_alarms = {}
    selective_h = {}
    for role_name, r_df in (("E", e_df), ("H", h_df)):
        proba, prof = profile_predict_proba(pipe, r_df[features])
        score = proba[:, 1].astype(np.float64)
        y = r_df["_y"].to_numpy()
        groups = r_df["_group"].to_numpy()
        ap = float(average_precision_score(y, score))
        pauc_1pct = float(roc_auc_score(y, score, max_fpr=0.01))
        cal_01 = confusion_and_metrics(y, score, tau_01)
        cal_01["fpr_group"] = group_weighted_fpr(y, score > tau_01, groups)
        evals[role_name] = dict(
            calibrated_01=cal_01,
            default_50=confusion_and_metrics(y, score, 0.50),
            val_f1_opt=confusion_and_metrics(y, score, tau_val_f1),
            ap=ap,
            pauc_1pct=pauc_1pct,
            profile=prof,
        )
        ks_alarms[role_name] = ks_drift_alarm(q_score, score)

        # Evaluate Inductive Selection-First Selective Conformal on Holdout H for core arm P
        if block == "core" and arm == "P" and role_name == "H":
            for bud in (0.05, 0.10):
                sel_m = fit_selective_conformal(
                    q_df, q_score, dataset=dataset, alpha=0.01, budget=bud, min_group_n=100, seed=100 * salt_idx + seed
                )
                selective_h[f"{bud:.2f}"] = eval_selective_conformal(
                    r_df, y, score, groups, dataset=dataset, sel_model=sel_m, seed=200 * salt_idx + seed
                )

        if save_npz:
            pred_dir = out_dir / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                pred_dir / f"{tag}_{role_name}.npz",
                y=y.astype(np.int8),
                score=score.astype(np.float32),
                threshold=np.float64(tau_01),
            )

    if save_npz and block == "core" and arm == "P":
        pred_dir = out_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pred_dir / f"{tag}_Q.npz",
            y=q_y.astype(np.int8),
            score=q_score.astype(np.float32),
            threshold=np.float64(tau_01),
        )

    result = dict(
        tag=tag,
        dataset=dataset,
        block=block,
        model=model_name,
        representation=rep,
        arm=arm,
        partition_salt=int(salt_idx),
        seed=int(seed),
        training_rows=len(train_df),
        fit_seconds=float(fit_seconds),
        threshold_01=tau_01,
        threshold_val_f1=tau_val_f1,
        q_thresholds=q_taus,
        mondrian_01=mondrian_01,
        ks_drift=ks_alarms,
        selective_conformal_H=selective_h,
        evaluations=evals,
        **meta_extra,
    )
    dump_json(res_path, result)
    print(
        f"[{block:8s}] {tag:46s} | fit={fit_seconds:5.1f}s | "
        f"E_cal={evals['E']['calibrated_01']['macro_f1']:.4f} "
        f"H_fpr_r={evals['H']['calibrated_01']['fpr']*100:.2f}% "
        f"H_fpr_g={evals['H']['calibrated_01']['fpr_group']*100:.2f}%",
        flush=True,
    )
    return result


def run_multiclass_fit(
    tag: str,
    dataset: str,
    model_name: str,
    rep: str,
    arm: str,
    salt_idx: int,
    seed: int,
    train_df: pd.DataFrame,
    e_df: pd.DataFrame,
    h_df: pd.DataFrame,
    features: list[str],
    cat_features: list[str],
    out_dir: Path,
    jobs: int = 4,
) -> dict:
    res_path = out_dir / "fits" / f"fit_{tag}.json"
    if res_path.exists():
        return json.loads(res_path.read_text(encoding="utf-8"))

    pipe = build_estimator(model_name, features, cat_features, seed=seed, jobs=jobs, multiclass=True)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(train_df[features], train_df["_family"].to_numpy())
    fit_seconds = time.perf_counter() - t0

    evals = {}
    for role_name, r_df in (("E", e_df), ("H", h_df)):
        y_true = r_df["_family"].to_numpy()
        y_pred = pipe.predict(r_df[features])
        classes = sorted(set(y_true.tolist()))
        macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
        per_class_f1 = {c: float(f1_score(y_true == c, y_pred == c, zero_division=0)) for c in classes}
        evals[role_name] = dict(macro_f1=macro_f1, per_class_f1=per_class_f1, n=len(y_true))

    result = dict(
        tag=tag,
        dataset=dataset,
        block="multiclass",
        model=model_name,
        representation=rep,
        arm=arm,
        partition_salt=int(salt_idx),
        seed=int(seed),
        training_rows=len(train_df),
        fit_seconds=float(fit_seconds),
        evaluations=evals,
    )
    dump_json(res_path, result)
    print(
        f"[multicls] {tag:46s} | fit={fit_seconds:5.1f}s | "
        f"E_mF1={evals['E']['macro_f1']:.4f} H_mF1={evals['H']['macro_f1']:.4f}",
        flush=True,
    )
    return result


def run_dataset(
    dataset: str,
    blocks: list[str],
    prep_root: Path,
    out_root: Path,
    salts_list: list[int],
    jobs: int = 4,
    smoke: bool = False,
) -> None:
    prep_dir = prep_root / dataset
    audit = json.loads((prep_dir / "data_audit.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(prep_dir / "prepared.parquet")
    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_dir = out_dir / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    all_feats = audit["features"]
    red_feats = audit["reduced_features"]
    cat_feats = audit.get("categorical_features", [])
    cat_red_feats = [c for c in red_feats if c in cat_feats]
    num_red_feats = [c for c in red_feats if c not in cat_feats]

    salts = [1] if smoke else salts_list
    seeds_2 = [11] if smoke else SEEDS_2
    seed_1 = [11]

    for salt_idx in salts:
        print(f"\n--- [{dataset}] Partition Salt {salt_idx} ---", flush=True)
        roles = assign_roles_for_salt(df, dataset, salt_idx)
        df["_role"] = roles

        u_df = df.loc[roles == "U"]
        q_df = df.loc[roles == "Q"]
        e_df = df.loc[roles == "E"]
        h_df = df.loc[roles == "H"]

        exact_mask = level1_exact_mask(u_df, e_df)

        # --- BLOCK 1: CORE (10 salts x 2 seeds = 20 replicates, 5 models x 2 reps x 3 arms) ---
        if "core" in blocks:
            models_core = ["LR", "RF", "HGB", "LGBM", "MLP"]
            for seed in seeds_2:
                arms, ledger = build_matched_arms(u_df, exact_mask, cap=40000, seed=seed, fraction=0.10, max_dose=0.50)
                if seed == seeds_2[0]:
                    dump_json(ledger_dir / f"L1_exact_p{salt_idx}.json", dict(dataset=dataset, salt=salt_idx, ledger=ledger))
                ov_frac = float(exact_mask[u_df.index.get_indexer(arms["O"])].mean())
                for rep, feats in (("F0", all_feats), ("FR", red_feats)):
                    for model in models_core:
                        for arm in ("C", "P", "O"):
                            tag = f"core_{model}_{rep}_{arm}_p{salt_idx}_s{seed}"
                            eval_binary_fit(
                                tag, dataset, model, rep, arm, salt_idx, seed, "core",
                                dict(overlap_level="L1_exact", dose=0.10, realized_train_ov=ov_frac if arm == "O" else 0.0),
                                df.loc[arms[arm]], q_df, e_df, h_df, feats, cat_feats, out_dir, jobs=jobs, save_npz=True,
                            )

        # --- BLOCK 2: DOSE-RESPONSE (Salts 1..5) ---
        if "dose" in blocks and salt_idx <= 5:
            for dose in (0.05, 0.25, 0.50):
                dtag = int(round(dose * 100))
                for seed in seed_1:
                    arms, _ = build_matched_arms(u_df, exact_mask, cap=40000, seed=seed, fraction=dose, max_dose=0.50)
                    ov_frac = float(exact_mask[u_df.index.get_indexer(arms["O"])].mean())
                    for model in ("RF", "LGBM"):
                        for arm in ("P", "O"):
                            tag = f"dose{dtag}_{model}_F0_{arm}_p{salt_idx}_s{seed}"
                            eval_binary_fit(
                                tag, dataset, model, "F0", arm, salt_idx, seed, "dose",
                                dict(overlap_level="L1_exact", dose=dose, realized_train_ov=ov_frac if arm == "O" else 0.0),
                                df.loc[arms[arm]], q_df, e_df, h_df, all_feats, cat_feats, out_dir, jobs=jobs, save_npz=False,
                            )

        # --- BLOCK 3A: ZERO-CONTAMINATION MIXED-FEATURE FLOAT64 L2 (Salts 1..5) ---
        if ("overlap" in blocks or "overlap_l2" in blocks) and salt_idx <= 5:
            max_anc = 10000 if dataset == "cic17_full" else 15000
            cache_cos = out_dir / f"dist_v22_cos_p{salt_idx}.npy"
            if cache_cos.exists():
                dist_cos = np.load(cache_cos)
            else:
                print(f"[{dataset} p{salt_idx}] Computing mixed-feature float64 cosine distances (anchors={max_anc})...", flush=True)
                t0 = time.perf_counter()
                dist_cos = compute_neardup_distances(
                    u_df, e_df, num_red_feats, metric="cosine", max_e_anchors=max_anc,
                    seed=40 + salt_idx, categorical_features=cat_red_feats,
                )
                np.save(cache_cos, dist_cos)
                print(f"[{dataset} p{salt_idx}] Cosine v2.2 ready in {time.perf_counter()-t0:.1f}s", flush=True)

            diag_cos = level2_distance_diagnostics(u_df, e_df, dist_cos)
            print(
                f"[{dataset} p{salt_idx}] Cosine diag: frac_zero={diag_cos['frac_zero']:.5f} "
                f"q02={diag_cos['t_q02']:.2e} q05={diag_cos['t_q05']:.2e} q15={diag_cos['t_q15']:.2e} q50={diag_cos['t_q50']:.2e}",
                flush=True,
            )

            # L2_cos_q15: 3 models x 2 doses
            ov_15, el_15 = level2_neardup_masks(u_df, e_df, dist_cos, q_near=0.15, q_clean_floor=0.50)
            for dose in (0.10, 0.25):
                dtag = int(round(dose * 100))
                for seed in seed_1:
                    arms, ledger = build_matched_arms(
                        u_df, ov_15, cap=40000, seed=seed, fraction=dose, max_dose=0.50, eligible_mask=el_15
                    )
                    if dose == 0.10:
                        dump_json(
                            ledger_dir / f"L2_cos_q15_p{salt_idx}.json",
                            dict(dataset=dataset, salt=salt_idx, dist_diag=diag_cos, ledger=ledger),
                        )
                    for a in ("C", "P", "O"):
                        assert not np.any(exact_mask[u_df.index.get_indexer(arms[a])]), f"L1 leak in L2_cos_q15 {a}"
                    ov_frac = float(ov_15[u_df.index.get_indexer(arms["O"])].mean())
                    for model in ("LR", "RF", "LGBM"):
                        for arm in ("P", "O"):
                            tag = f"ov_L2_cos_q15_d{dtag}_{model}_FR_{arm}_p{salt_idx}_s{seed}"
                            eval_binary_fit(
                                tag, dataset, model, "FR", arm, salt_idx, seed, "overlap",
                                dict(overlap_level="L2_cos_q15", q_near=0.15, metric="cosine", dose=dose, realized_train_ov=ov_frac if arm == "O" else 0.0),
                                df.loc[arms[arm]], q_df, e_df, h_df, red_feats, cat_feats, out_dir, jobs=jobs, save_npz=False,
                            )

            # Multi-radius sweep: q_near in {0.02, 0.05} (RF & LGBM, dose=0.10)
            for q_near, lvl_name in ((0.02, "L2_cos_q02"), (0.05, "L2_cos_q05")):
                ov_q, el_q = level2_neardup_masks(u_df, e_df, dist_cos, q_near=q_near, q_clean_floor=0.50)
                for seed in seed_1:
                    arms, ledger = build_matched_arms(
                        u_df, ov_q, cap=40000, seed=seed, fraction=0.10, max_dose=0.50, eligible_mask=el_q
                    )
                    dump_json(
                        ledger_dir / f"{lvl_name}_p{salt_idx}.json",
                        dict(dataset=dataset, salt=salt_idx, dist_diag=diag_cos, ledger=ledger),
                    )
                    for a in ("C", "P", "O"):
                        assert not np.any(exact_mask[u_df.index.get_indexer(arms[a])])
                    ov_frac = float(ov_q[u_df.index.get_indexer(arms["O"])].mean())
                    for model in ("RF", "LGBM"):
                        for arm in ("P", "O"):
                            tag = f"ov_{lvl_name}_d10_{model}_FR_{arm}_p{salt_idx}_s{seed}"
                            eval_binary_fit(
                                tag, dataset, model, "FR", arm, salt_idx, seed, "overlap",
                                dict(overlap_level=lvl_name, q_near=q_near, metric="cosine", dose=0.10, realized_train_ov=ov_frac if arm == "O" else 0.0),
                                df.loc[arms[arm]], q_df, e_df, h_df, red_feats, cat_feats, out_dir, jobs=jobs, save_npz=False,
                            )

            # Metric-invariance cross-check: Standardized Mixed-Feature Euclidean (L2) on ALL 3 datasets!
            cache_l2 = out_dir / f"dist_v22_l2_p{salt_idx}.npy"
            if cache_l2.exists():
                dist_l2 = np.load(cache_l2)
            else:
                print(f"[{dataset} p{salt_idx}] Computing mixed-feature float64 L2 distances (anchors={max_anc})...", flush=True)
                t0 = time.perf_counter()
                dist_l2 = compute_neardup_distances(
                    u_df, e_df, num_red_feats, metric="l2", max_e_anchors=max_anc,
                    seed=40 + salt_idx, categorical_features=cat_red_feats,
                )
                np.save(cache_l2, dist_l2)
                print(f"[{dataset} p{salt_idx}] Euclidean v2.2 ready in {time.perf_counter()-t0:.1f}s", flush=True)

            diag_l2 = level2_distance_diagnostics(u_df, e_df, dist_l2)
            print(
                f"[{dataset} p{salt_idx}] L2 diag:     frac_zero={diag_l2['frac_zero']:.5f} "
                f"q02={diag_l2['t_q02']:.2e} q05={diag_l2['t_q05']:.2e} q15={diag_l2['t_q15']:.2e} q50={diag_l2['t_q50']:.2e}",
                flush=True,
            )
            ov_euc, el_euc = level2_neardup_masks(u_df, e_df, dist_l2, q_near=0.15, q_clean_floor=0.50)
            for seed in seed_1:
                arms, ledger = build_matched_arms(
                    u_df, ov_euc, cap=40000, seed=seed, fraction=0.10, max_dose=0.50, eligible_mask=el_euc
                )
                dump_json(
                    ledger_dir / f"L2_l2_q15_p{salt_idx}.json",
                    dict(dataset=dataset, salt=salt_idx, dist_diag=diag_l2, ledger=ledger),
                )
                for a in ("C", "P", "O"):
                    assert not np.any(exact_mask[u_df.index.get_indexer(arms[a])])
                ov_frac = float(ov_euc[u_df.index.get_indexer(arms["O"])].mean())
                for model in ("RF", "LGBM"):
                    for arm in ("P", "O"):
                        tag = f"ov_L2_l2_q15_d10_{model}_FR_{arm}_p{salt_idx}_s{seed}"
                        eval_binary_fit(
                            tag, dataset, model, "FR", arm, salt_idx, seed, "overlap",
                            dict(overlap_level="L2_l2_q15", q_near=0.15, metric="l2", dose=0.10, realized_train_ov=ov_frac if arm == "O" else 0.0),
                            df.loc[arms[arm]], q_df, e_df, h_df, red_feats, cat_feats, out_dir, jobs=jobs, save_npz=False,
                        )

        # --- BLOCK 3B: L3a_host (10 independent partition salts!) ---
        if ("overlap" in blocks or "overlap_l3" in blocks) and "_host_pair" in df.columns:
            u_h, e_h, ov_h, el_h = level3_host_pair_partition_and_masks(
                df, key_col="_host_pair", salt=f"l3a-p{salt_idx}"
            )
            exact_h = level1_exact_mask(u_h, e_h)
            doses_l3 = (0.10, 0.25) if salt_idx <= 5 else (0.10,)
            if int(ov_h.sum()) > 100 and len(np.unique(e_h["_y"])) == 2:
                for dose in doses_l3:
                    dtag = int(round(dose * 100))
                    for seed in seed_1:
                        arms, ledger = build_matched_arms(
                            u_h, ov_h, cap=40000, seed=seed, fraction=dose, max_dose=0.50, eligible_mask=el_h
                        )
                        if dose == 0.10:
                            dump_json(ledger_dir / f"L3a_host_p{salt_idx}.json", dict(dataset=dataset, salt=salt_idx, ledger=ledger))
                        for a in ("C", "P", "O"):
                            assert not np.any(exact_h[u_h.index.get_indexer(arms[a])]), f"L1 leak in L3a_host {a}"
                        if len(np.unique(df.loc[arms["P"], "_y"])) < 2:
                            print(f"[SKIP] L3a_host {dataset} p{salt_idx} d{dtag} single-class arm", flush=True)
                            continue
                        ov_frac = float(ov_h[u_h.index.get_indexer(arms["O"])].mean())
                        for model in ("LR", "RF", "LGBM"):
                            for arm in ("P", "O"):
                                tag = f"ov_L3a_host_d{dtag}_{model}_FR_{arm}_p{salt_idx}_s{seed}"
                                eval_binary_fit(
                                    tag, dataset, model, "FR", arm, salt_idx, seed, "overlap",
                                    dict(overlap_level="L3a_host", dose=dose, realized_train_ov=ov_frac if arm == "O" else 0.0),
                                    df.loc[arms[arm]], q_df, e_h, h_df, red_feats, cat_feats, out_dir, jobs=jobs, save_npz=False,
                                )

        # --- BLOCK 3C: L3b_temporal (10 independent partition salts on CICIDS2017!) ---
        if ("overlap" in blocks or "overlap_l3" in blocks) and "_block_60s" in df.columns:
            u_t, e_t, ov_t, el_t = level3_temporal_block_partition_and_masks(
                df, block_col="_block_60s", salt=f"l3b-p{salt_idx}"
            )
            exact_t = level1_exact_mask(u_t, e_t)
            doses_l3 = (0.10, 0.25) if salt_idx <= 5 else (0.10,)
            for dose in doses_l3:
                dtag = int(round(dose * 100))
                for seed in seed_1:
                    arms, ledger = build_matched_arms(
                        u_t, ov_t, cap=40000, seed=seed, fraction=dose, max_dose=0.50, eligible_mask=el_t
                    )
                    if dose == 0.10:
                        dump_json(ledger_dir / f"L3b_temporal_p{salt_idx}.json", dict(dataset=dataset, salt=salt_idx, ledger=ledger))
                    for a in ("C", "P", "O"):
                        assert not np.any(exact_t[u_t.index.get_indexer(arms[a])]), f"L1 leak in L3b_temporal {a}"
                    ov_frac = float(ov_t[u_t.index.get_indexer(arms["O"])].mean())
                    for model in ("LR", "RF", "LGBM"):
                        for arm in ("P", "O"):
                            tag = f"ov_L3b_temporal_d{dtag}_{model}_FR_{arm}_p{salt_idx}_s{seed}"
                            eval_binary_fit(
                                tag, dataset, model, "FR", arm, salt_idx, seed, "overlap",
                                dict(overlap_level="L3b_temporal", dose=dose, realized_train_ov=ov_frac if arm == "O" else 0.0),
                                df.loc[arms[arm]], q_df, e_t, h_df, red_feats, cat_feats, out_dir, jobs=jobs, save_npz=False,
                            )

        # --- BLOCK 4: CONFOUNDING ISOLATION (Salts 1..5 x 2 seeds) ---
        if "confound" in blocks and salt_idx <= 5:
            for seed in seeds_2:
                conf = build_confounding_arms(u_df, cap=40000, seed=seed)
                for arm_name, ids in conf.items():
                    ov_frac = float(exact_mask[u_df.index.get_indexer(ids)].mean())
                    for model in ("LR", "RF", "LGBM"):
                        tag = f"conf_{model}_F0_{arm_name}_p{salt_idx}_s{seed}"
                        eval_binary_fit(
                            tag, dataset, model, "F0", arm_name, salt_idx, seed, "confound",
                            dict(overlap_level="L1_exact", dose=-1.0, realized_train_ov=ov_frac),
                            df.loc[ids], q_df, e_df, h_df, all_feats, cat_feats, out_dir, jobs=jobs, save_npz=False,
                        )

        # --- BLOCK 5A: SCALE CHECK (CIC17 100k & 200k, Salts 1..5) ---
        if "scale" in blocks and dataset == "cic17_full" and salt_idx <= 5:
            for cap in (100000, 200000):
                for seed in seed_1:
                    arms, _ = build_matched_arms(u_df, exact_mask, cap=cap, seed=seed, fraction=0.10, max_dose=0.50)
                    ov_frac = float(exact_mask[u_df.index.get_indexer(arms["O"])].mean())
                    for model in ("RF", "LGBM"):
                        for arm in ("P", "O"):
                            tag = f"scale{cap//1000}k_{model}_F0_{arm}_p{salt_idx}_s{seed}"
                            eval_binary_fit(
                                tag, dataset, model, "F0", arm, salt_idx, seed, "scale",
                                dict(overlap_level="L1_exact", dose=0.10, train_cap=cap, realized_train_ov=ov_frac if arm == "O" else 0.0),
                                df.loc[arms[arm]], q_df, e_df, h_df, all_feats, cat_feats, out_dir, jobs=jobs, save_npz=False,
                            )

        # --- BLOCK 5B: MULTICLASS RARE-CLASS BRIDGE (Salts 1..5) ---
        if "multiclass" in blocks and salt_idx <= 5:
            for seed in seed_1:
                arms, _ = build_matched_arms(u_df, exact_mask, cap=40000, seed=seed, fraction=0.10, max_dose=0.50)
                for model in ("RF", "LGBM"):
                    for arm in ("P", "O"):
                        tag = f"mc_{model}_F0_{arm}_p{salt_idx}_s{seed}"
                        run_multiclass_fit(
                            tag, dataset, model, "F0", arm, salt_idx, seed,
                            df.loc[arms[arm]], e_df, h_df, all_feats, cat_feats, out_dir, jobs=jobs,
                        )

        gc.collect()

    del df
    gc.collect()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ton_iot", choices=["ton_iot", "unsw", "cic17_full", "all"])
    p.add_argument("--blocks", default="core,dose,overlap,confound,scale,multiclass")
    p.add_argument("--salts", default="all", help="Salt list/ranges e.g. '1-5', '6-10', 'all'")
    p.add_argument("--prep-root", default="results_v2/prepared")
    p.add_argument("--out-root", default="results_v2/runs_v21")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    datasets = ["ton_iot", "unsw", "cic17_full"] if args.dataset == "all" else [args.dataset]
    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    salts_list = parse_salts_arg(args.salts)
    for ds in datasets:
        print(f"\n================ RUNNING v2.2 DATASET: {ds} | BLOCKS: {blocks} | SALTS: {salts_list} ================", flush=True)
        run_dataset(ds, blocks, Path(args.prep_root), Path(args.out_root), salts_list=salts_list, jobs=args.jobs, smoke=args.smoke)


if __name__ == "__main__":
    main()
