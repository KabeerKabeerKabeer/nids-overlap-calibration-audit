"""True External Cross-Testbed Calibration Transfer Benchmark (NetFlow-v3, v2.2).

Evaluates symmetric zero-shot cross-network generalization across two completely
independent network testbeds sharing the identical standardized 49/42-feature
NetFlow-v3 schema (Sarhan et al. / University of Queensland):
  - Direction A: NF-UNSW-NB15-v3 (DOI: 10.48610/6E0EDA1) -> NF-ToN-IoT-v3 (DOI: 10.48610/44D7C5E)
  - Direction B: NF-ToN-IoT-v3   (DOI: 10.48610/44D7C5E) -> NF-UNSW-NB15-v3 (DOI: 10.48610/6E0EDA1)

Upgrades v2.1 -> v2.2:
  - Unified global_conformal_tau across all modes
  - Evaluates BOTH Standard Composite-Mondrian AND Safety-Capped (Upper-Envelope) Composite-Mondrian
  - Exact-cap tie-broken deferral (guaranteed realized_defer_rate == 10.00%!)
  - Inductive Selection-First Selective Conformal Calibration (Jin & Ren 2025; Bao et al. 2025)
  - Logs full zero-deferral recall (`ref2k_safe_recall`, `ref2k_comp_recall`) transparently
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from v2.adapters.base import dump_json
from v2.conformal_v2 import (
    apply_mondrian_thresholds,
    eval_selective_conformal,
    eval_threshold_and_deferral,
    fit_hierarchical_mondrian,
    fit_selective_conformal,
    ks_drift_alarm,
)
from v2.models import build_estimator, profile_predict_proba
from v2.protocols import allocate_strata


SEEDS_5 = [11, 23, 37, 53, 71]
MODELS_5 = ["LR", "RF", "HGB", "LGBM", "MLP"]


def sample_stratified_train(u_df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    caps = {k: len(g) for k, g in u_df.groupby("_family", sort=True)}
    alloc = allocate_strata(caps, min(cap, len(u_df)))
    picked = []
    for k, g in u_df.groupby("_family", sort=True):
        idx = rng.permutation(g.index.to_numpy().copy())[: alloc[k]]
        picked.extend(idx.tolist())
    return u_df.loc[picked]


def sample_benign_warmup(q_target: pd.DataFrame, n_warm: int, seed: int) -> pd.DataFrame:
    ben = q_target.loc[q_target["_y"].eq(0)]
    if len(ben) <= n_warm:
        return ben
    return ben.sample(n=n_warm, random_state=seed)


def run_transfer_suite(prep_root: Path, out_root: Path, summary_dir: Path, jobs: int = 4) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    fits_dir = out_root / "fits"
    fits_dir.mkdir(parents=True, exist_ok=True)

    audits = {
        k: json.loads((prep_root / k / "data_audit.json").read_text(encoding="utf-8"))
        for k in ("nf_unsw_v3", "nf_ton_v3")
    }
    dfs = {k: pd.read_parquet(prep_root / k / "prepared.parquet") for k in ("nf_unsw_v3", "nf_ton_v3")}

    all_feats = audits["nf_unsw_v3"]["features"]
    red_feats = audits["nf_unsw_v3"]["reduced_features"]
    cat_feats = audits["nf_unsw_v3"]["categorical_features"]
    assert all_feats == audits["nf_ton_v3"]["features"]
    assert red_feats == audits["nf_ton_v3"]["reduced_features"]

    directions = [
        ("nf_unsw_v3", "nf_ton_v3", "UNSW->ToN"),
        ("nf_ton_v3", "nf_unsw_v3", "ToN->UNSW"),
    ]

    all_rows: list[dict] = []

    for src_key, tgt_key, dir_label in directions:
        src_df = dfs[src_key]
        tgt_df = dfs[tgt_key]

        u_src = src_df.loc[src_df["_role"].eq("U")]
        q_src = src_df.loc[src_df["_role"].eq("Q")]
        h_src = src_df.loc[src_df["_role"].eq("H")]

        q_tgt_pool = tgt_df.loc[tgt_df["_role"].eq("Q")]
        h_tgt = tgt_df.loc[tgt_df["_role"].eq("H")]
        assert not (set(q_tgt_pool["_group"]) & set(h_tgt["_group"])), "Target warm-up leaked into target test!"

        y_h_src = h_src["_y"].to_numpy(dtype=np.int8)
        g_h_src = h_src["_group"].to_numpy()
        y_h_tgt = h_tgt["_y"].to_numpy(dtype=np.int8)
        g_h_tgt = h_tgt["_group"].to_numpy()

        for rep, feats in (("F0", all_feats), ("FR", red_feats)):
            for model in MODELS_5:
                for seed in SEEDS_5:
                    tag = f"nf22_{src_key}_to_{tgt_key}_{model}_{rep}_s{seed}"
                    fit_path = fits_dir / f"fit_{tag}.json"
                    if fit_path.exists():
                        row = json.loads(fit_path.read_text(encoding="utf-8"))
                        all_rows.append(row)
                        continue

                    train_df = sample_stratified_train(u_src, cap=40000, seed=seed)
                    pipe = build_estimator(model, feats, cat_feats, seed=seed, jobs=jobs)
                    t0 = time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pipe.fit(train_df[feats], train_df["_y"].to_numpy())
                    fit_sec = time.perf_counter() - t0

                    s_q_src = profile_predict_proba(pipe, q_src[feats])[0][:, 1].astype(np.float64)
                    s_h_src = profile_predict_proba(pipe, h_src[feats])[0][:, 1].astype(np.float64)
                    s_h_tgt, prof_tgt = profile_predict_proba(pipe, h_tgt[feats])
                    s_h_tgt = s_h_tgt[:, 1].astype(np.float64)

                    m_src = fit_hierarchical_mondrian(q_src, s_q_src, dataset=src_key, alpha=0.01, min_group_n=100)

                    # 1. Source in-domain baseline
                    tau_src_glob_in, _ = apply_mondrian_thresholds(h_src, src_key, m_src, mode="global")
                    ev_in = eval_threshold_and_deferral(y_h_src, s_h_src, g_h_src, tau_src_glob_in, budget=0.0, tie_seed=seed)
                    src_ap = float(average_precision_score(y_h_src, s_h_src))
                    src_auc = float(roc_auc_score(y_h_src, s_h_src))

                    # 2. Zero-shot external transfer (Source thresholds)
                    tau_zs_glob, _ = apply_mondrian_thresholds(h_tgt, tgt_key, m_src, mode="global")
                    tau_zs_proto, _ = apply_mondrian_thresholds(h_tgt, tgt_key, m_src, mode="proto")
                    ev_zs_glob = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_zs_glob, budget=0.0, tie_seed=seed)
                    ev_zs_proto = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_zs_proto, budget=0.0, tie_seed=seed)
                    tgt_ap = float(average_precision_score(y_h_tgt, s_h_tgt))
                    tgt_auc = float(roc_auc_score(y_h_tgt, s_h_tgt))

                    # 3. Unsupervised KS score-drift alarm
                    ks_ext = ks_drift_alarm(s_q_src, s_h_tgt, d_thresh=0.10, p_thresh=1e-3)

                    # 4. Zero-retraining target-benign refresh (n=500 & n=2000 benign warm-up flows)
                    warm500 = sample_benign_warmup(q_tgt_pool, 500, seed=seed)
                    s_w500 = profile_predict_proba(pipe, warm500[feats])[0][:, 1].astype(np.float64)
                    m_w500 = fit_hierarchical_mondrian(warm500, s_w500, dataset=tgt_key, alpha=0.01, min_group_n=100)
                    tau_w500_glob, _ = apply_mondrian_thresholds(h_tgt, tgt_key, m_w500, mode="global")
                    ev_w500_glob = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_w500_glob, budget=0.0, tie_seed=seed)

                    warm2k = sample_benign_warmup(q_tgt_pool, 2000, seed=seed)
                    s_w2k = profile_predict_proba(pipe, warm2k[feats])[0][:, 1].astype(np.float64)
                    m_w2k = fit_hierarchical_mondrian(warm2k, s_w2k, dataset=tgt_key, alpha=0.01, min_group_n=100)
                    tau_w2k_glob, _ = apply_mondrian_thresholds(h_tgt, tgt_key, m_w2k, mode="global")
                    tau_w2k_proto, _ = apply_mondrian_thresholds(h_tgt, tgt_key, m_w2k, mode="proto")
                    tau_w2k_comp, _ = apply_mondrian_thresholds(h_tgt, tgt_key, m_w2k, mode="composite")
                    tau_w2k_safe, _ = apply_mondrian_thresholds(h_tgt, tgt_key, m_w2k, mode="composite_safe")

                    ev_w2k_glob = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_w2k_glob, budget=0.0, tie_seed=seed)
                    ev_w2k_proto = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_w2k_proto, budget=0.0, tie_seed=seed)
                    ev_w2k_comp = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_w2k_comp, budget=0.0, tie_seed=seed)
                    ev_w2k_safe = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_w2k_safe, budget=0.0, tie_seed=seed)
                    ev_w2k_stack5 = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_w2k_safe, budget=0.05, tie_seed=seed)
                    ev_w2k_stack10 = eval_threshold_and_deferral(y_h_tgt, s_h_tgt, g_h_tgt, tau_w2k_safe, budget=0.10, tie_seed=seed)

                    # 5. Inductive Selection-First Selective Conformal on 2,000 target warm-up flows
                    sel_m = fit_selective_conformal(warm2k, s_w2k, dataset=tgt_key, alpha=0.01, budget=0.10, min_group_n=100, seed=seed)
                    ev_w2k_sel10 = eval_selective_conformal(h_tgt, y_h_tgt, s_h_tgt, g_h_tgt, dataset=tgt_key, sel_model=sel_m, seed=seed)

                    row = dict(
                        tag=tag,
                        direction=dir_label,
                        source=src_key,
                        target=tgt_key,
                        model=model,
                        representation=rep,
                        seed=seed,
                        fit_seconds=float(fit_sec),
                        src_in_ap=src_ap,
                        src_in_auc=src_auc,
                        src_in_fpr_row=ev_in["auto_fpr_row"],
                        src_in_recall=ev_in["auto_recall"],
                        src_in_macro_f1=ev_in["auto_macro_f1"],
                        ext_ap=tgt_ap,
                        ext_auc=tgt_auc,
                        ext_ks_stat=ks_ext["ks_stat"],
                        ext_ks_pval=ks_ext["ks_pvalue"],
                        ext_ks_alarm=float(ks_ext["alarm_triggered"]),
                        zs_glob_fpr_row=ev_zs_glob["auto_fpr_row"],
                        zs_glob_fpr_group=ev_zs_glob["auto_fpr_group"],
                        zs_glob_recall=ev_zs_glob["auto_recall"],
                        zs_glob_macro_f1=ev_zs_glob["auto_macro_f1"],
                        zs_proto_fpr_row=ev_zs_proto["auto_fpr_row"],
                        zs_proto_recall=ev_zs_proto["auto_recall"],
                        ref500_glob_fpr_row=ev_w500_glob["auto_fpr_row"],
                        ref500_glob_recall=ev_w500_glob["auto_recall"],
                        ref2k_glob_fpr_row=ev_w2k_glob["auto_fpr_row"],
                        ref2k_glob_fpr_group=ev_w2k_glob["auto_fpr_group"],
                        ref2k_glob_recall=ev_w2k_glob["auto_recall"],
                        ref2k_proto_fpr_row=ev_w2k_proto["auto_fpr_row"],
                        ref2k_proto_recall=ev_w2k_proto["auto_recall"],
                        ref2k_comp_fpr_row=ev_w2k_comp["auto_fpr_row"],
                        ref2k_comp_fpr_group=ev_w2k_comp["auto_fpr_group"],
                        ref2k_comp_recall=ev_w2k_comp["auto_recall"],
                        ref2k_safe_fpr_row=ev_w2k_safe["auto_fpr_row"],
                        ref2k_safe_fpr_group=ev_w2k_safe["auto_fpr_group"],
                        ref2k_safe_recall=ev_w2k_safe["auto_recall"],
                        ref2k_stack5_defer_rate=ev_w2k_stack5["realized_defer_rate"],
                        ref2k_stack5_fpr_row=ev_w2k_stack5["auto_fpr_row"],
                        ref2k_stack5_capture=ev_w2k_stack5["triage_attack_capture"],
                        ref2k_stack10_defer_rate=ev_w2k_stack10["realized_defer_rate"],
                        ref2k_stack10_fpr_row=ev_w2k_stack10["auto_fpr_row"],
                        ref2k_stack10_capture=ev_w2k_stack10["triage_attack_capture"],
                        ref2k_sel10_defer_rate=ev_w2k_sel10["realized_defer_rate"],
                        ref2k_sel10_fpr_row=ev_w2k_sel10["auto_fpr_row"],
                        ref2k_sel10_capture=ev_w2k_sel10["triage_attack_capture"],
                        throughput_flows_per_sec=prof_tgt["throughput_flows_per_sec"],
                    )
                    dump_json(fit_path, row)
                    all_rows.append(row)
                    print(
                        f"[NF-XFER22] {dir_label:9s} {model:4s}/{rep} s{seed} | "
                        f"ext_AUC={tgt_auc:.3f} KS={ks_ext['ks_stat']:.2f} | "
                        f"ZS={ev_zs_glob['auto_fpr_row']*100:5.2f}% -> Safe2k={ev_w2k_safe['auto_fpr_row']*100:5.2f}% "
                        f"(Rec={ev_w2k_safe['auto_recall']*100:4.1f}%) -> Safe+10%={ev_w2k_stack10['auto_fpr_row']*100:4.2f}% "
                        f"(def={ev_w2k_stack10['realized_defer_rate']*100:4.1f}%, Cap={ev_w2k_stack10['triage_attack_capture']*100:4.1f}%)",
                        flush=True,
                    )

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(summary_dir / "netflow_v3_transfer_per_seed.csv", index=False)
    df_sum = df_all.groupby(["direction", "model", "representation"], as_index=False).mean(numeric_only=True)
    df_sum.to_csv(summary_dir / "netflow_v3_transfer_summary.csv", index=False)
    print(f"[transfer_nf] Saved {len(df_all)} v2.2 transfer fits to {summary_dir / 'netflow_v3_transfer_summary.csv'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prep-root", default="results_v2/prepared")
    p.add_argument("--out-root", default="results_v2/runs_v21/netflow_v3_transfer_v22")
    p.add_argument("--summary-dir", default="results_v2/summary_v21")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    run_transfer_suite(Path(args.prep_root), Path(args.out_root), Path(args.summary_dir), jobs=args.jobs)


if __name__ == "__main__":
    main()
