"""Master v2.2 Analysis Engine: 10-Salt Nested Hierarchical Bootstrap + Cameron Cluster-t &
Wild Bootstrap-t + Holm-Bonferroni & BH-FDR + Upper-Envelope & Selection-First Selective Conformal
+ Multi-Monolith Autopsy + Exact-Cap Deferral & Per-Family Recovery.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from v2.conformal_v2 import (
    apply_mondrian_thresholds,
    assign_roles_for_salt,
    eval_threshold_and_deferral,
    extract_mondrian_strata,
    group_weighted_fpr,
    _logit,
)
from v2.decompose import confusion_and_metrics
from v2.stats import (
    benjamini_hochberg,
    build_stratified_group_counts,
    holm_bonferroni,
    v21_nested_hierarchical_ci,
)

ALPHAS_STR = ["0.001", "0.005", "0.01", "0.02", "0.05"]
TON_MONOLITHS = {
    "modbus_tcp_oth": "b7a096804c007a477799057c4389821c",
    "udp_s0_burst": "b1e2c1e0b8b26e38811fe210e00ec9ae",
    "udp_oth_burst": "81600756dfd83483bb13afb318fce906",
}


def load_all_fits(run_dir: Path) -> list[dict]:
    fits_dir = run_dir / "fits"
    if not fits_dir.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(fits_dir.glob("fit_*.json"))]


def analyze_core_v22(
    dataset: str, df: pd.DataFrame, run_dir: Path, fits: list[dict], draws: int = 10000
) -> dict[str, list[dict]]:
    core_fits = [f for f in fits if f.get("block") == "core"]
    empty = dict(decomp=[], multi_alpha=[], boot=[], boot_sens=[], conformal=[], monolith=[], per_family=[])
    if not core_fits:
        return empty

    by_key = {
        (f["model"], f["representation"], f["arm"], int(f["partition_salt"]), int(f["seed"])): f
        for f in core_fits
    }
    models = sorted({f["model"] for f in core_fits})
    reps = sorted({f["representation"] for f in core_fits})
    salts = sorted({int(f["partition_salt"]) for f in core_fits})
    seeds = sorted({int(f["seed"]) for f in core_fits})

    # Keep ONLY lightweight metadata columns per salt + precompute Mondrian strata & factorized group codes ONCE!
    keep_cols = [
        c for c in (
            "_group", "_family", "_episode", "_host_pair", "_file",
            "proto", "conn_state", "state", "service", "Protocol",
            "SYN Flag Count", "ACK Flag Count", "FIN Flag Count", "RST Flag Count", "PSH Flag Count",
        )
        if c in df.columns
    ]
    meta_df = df[keep_cols]
    salt_views: dict[int, dict[str, dict]] = {}
    for salt_idx in salts:
        roles = assign_roles_for_salt(df, dataset, salt_idx)
        e_sub = meta_df.loc[roles == "E"]
        h_sub = meta_df.loc[roles == "H"]
        e_codes, _ = pd.factorize(e_sub["_group"].to_numpy(), sort=False)
        h_codes, _ = pd.factorize(h_sub["_group"].to_numpy(), sort=False)
        ep_col = "_episode" if "_episode" in meta_df.columns else ("_host_pair" if "_host_pair" in meta_df.columns else "_group")
        h_strata = extract_mondrian_strata(h_sub, dataset)
        salt_views[salt_idx] = {
            "E": dict(
                df=e_sub,
                groups=e_sub["_group"].to_numpy(),
                group_codes=e_codes.astype(np.int32),
                families=e_sub["_family"].to_numpy(),
                ep=e_sub[ep_col].to_numpy(),
            ),
            "H": dict(
                df=h_sub,
                groups=h_sub["_group"].to_numpy(),
                group_codes=h_codes.astype(np.int32),
                families=h_sub["_family"].to_numpy(),
                ep=h_sub[ep_col].to_numpy(),
                strata=h_strata,
            ),
        }

    pred_dir = run_dir / "predictions"
    out = dict(decomp=[], multi_alpha=[], boot=[], boot_sens=[], conformal=[], monolith=[], per_family=[])

    for model in models:
        for rep in reps:
            print(f"  [analyze_v2.2] {dataset} {model}/{rep}...", flush=True)
            # --- 1. Exact Decomposition, Multi-Alpha Curve & 10-Salt Nested Bootstrap + Cluster-t ---
            for role in ("E", "H"):
                replicates_strat: list[dict] = []
                replicates_ep: list[dict] = []

                for salt_idx in salts:
                    rview = salt_views[salt_idx][role]
                    r_groups = rview["groups"]
                    r_gcodes = rview["group_codes"]
                    r_fams = rview["families"]
                    r_ep = rview["ep"]

                    for seed in seeds:
                        if not all((model, rep, a, salt_idx, seed) in by_key for a in ("C", "P", "O")):
                            continue
                        loaded = {}
                        arm_preds_01 = {}
                        for arm in ("C", "P", "O"):
                            tag = f"core_{model}_{rep}_{arm}_p{salt_idx}_s{seed}"
                            z = np.load(pred_dir / f"{tag}_{role}.npz")
                            y = z["y"]
                            s = z["score"].astype(np.float64)
                            tau = float(z["threshold"])
                            fmeta = by_key[(model, rep, arm, salt_idx, seed)]
                            loaded[arm] = (y, s, tau, fmeta)
                            arm_preds_01[arm] = (s > tau).astype(np.int8)

                        y_ref = loaded["P"][0]
                        assert len(y_ref) == len(r_groups), f"Length mismatch {dataset} {role} p{salt_idx}"

                        strata_counts = build_stratified_group_counts(y_ref, arm_preds_01, r_gcodes, families=r_fams)
                        replicates_strat.append(dict(salt=salt_idx, seed=seed, strata=strata_counts))

                        if model in ("RF", "LGBM") and rep == "FR" and role == "E":
                            ep_counts = build_stratified_group_counts(y_ref, arm_preds_01, r_ep, families=None)
                            replicates_ep.append(dict(salt=salt_idx, seed=seed, strata=ep_counts))

                        for contrast_arm in ("O", "C"):
                            s_a, tau_a, fa = loaded[contrast_arm][1], loaded[contrast_arm][2], loaded[contrast_arm][3]
                            s_p, tau_p, fp = loaded["P"][1], loaded["P"][2], loaded["P"][3]

                            m_a_ta = confusion_and_metrics(y_ref, s_a, tau_a)
                            m_a_tp = confusion_and_metrics(y_ref, s_a, tau_p)
                            m_p_tp = confusion_and_metrics(y_ref, s_p, tau_p)
                            d_tot = m_a_ta["macro_f1"] - m_p_tp["macro_f1"]
                            d_scr = m_a_tp["macro_f1"] - m_p_tp["macro_f1"]
                            d_thr = m_a_ta["macro_f1"] - m_a_tp["macro_f1"]
                            assert abs(d_tot - (d_scr + d_thr)) < 1e-12

                            d_def = fa["evaluations"][role]["default_50"]["macro_f1"] - fp["evaluations"][role]["default_50"]["macro_f1"]
                            d_vf1 = fa["evaluations"][role]["val_f1_opt"]["macro_f1"] - fp["evaluations"][role]["val_f1_opt"]["macro_f1"]
                            d_ap = fa["evaluations"][role]["ap"] - fp["evaluations"][role]["ap"]
                            d_pauc = fa["evaluations"][role]["pauc_1pct"] - fp["evaluations"][role]["pauc_1pct"]

                            out["decomp"].append(
                                dict(
                                    dataset=dataset,
                                    model=model,
                                    representation=rep,
                                    role=role,
                                    partition_salt=salt_idx,
                                    seed=seed,
                                    contrast=f"{contrast_arm}-P",
                                    tau_P=tau_p,
                                    tau_A=tau_a,
                                    cal_f1_P=m_p_tp["macro_f1"],
                                    cal_f1_A=m_a_ta["macro_f1"],
                                    cal_fpr_row_P=m_p_tp["fpr"],
                                    cal_fpr_group_P=group_weighted_fpr(y_ref, s_p > tau_p, r_gcodes),
                                    cal_fpr_row_A=m_a_ta["fpr"],
                                    def_fpr_P=fp["evaluations"][role]["default_50"]["fpr"],
                                    delta_default_f1=d_def,
                                    delta_val_f1=d_vf1,
                                    delta_cal_total=d_tot,
                                    delta_cal_score=d_scr,
                                    delta_cal_threshold=d_thr,
                                    delta_ap=d_ap,
                                    delta_pauc_1pct=d_pauc,
                                    realized_train_ov=fa.get("realized_train_ov", 0.0),
                                )
                            )

                            if contrast_arm == "O" and role == "E":
                                for a_str in ALPHAS_STR:
                                    ta_a = float(fa["q_thresholds"][a_str])
                                    tp_a = float(fp["q_thresholds"][a_str])
                                    ma_ta = confusion_and_metrics(y_ref, s_a, ta_a)
                                    ma_tp = confusion_and_metrics(y_ref, s_a, tp_a)
                                    mp_tp = confusion_and_metrics(y_ref, s_p, tp_a)
                                    out["multi_alpha"].append(
                                        dict(
                                            dataset=dataset,
                                            model=model,
                                            representation=rep,
                                            partition_salt=salt_idx,
                                            seed=seed,
                                            alpha=float(a_str),
                                            delta_total=ma_ta["macro_f1"] - mp_tp["macro_f1"],
                                            delta_score=ma_tp["macro_f1"] - mp_tp["macro_f1"],
                                            delta_threshold=ma_ta["macro_f1"] - ma_tp["macro_f1"],
                                            fpr_P=mp_tp["fpr"],
                                            fpr_O=ma_ta["fpr"],
                                        )
                                    )

                if len(replicates_strat) >= 2:
                    for contrast, (ia, ib) in (("O-P", (2, 1)), ("C-P", (0, 1))):
                        b = v21_nested_hierarchical_ci(replicates_strat, ia, ib, draws=draws, seed=2026)
                        out["boot"].append(
                            dict(dataset=dataset, model=model, representation=rep, role=role, contrast=contrast, **b)
                        )
                if len(replicates_ep) >= 2:
                    for contrast, (ia, ib) in (("O-P", (2, 1)), ("C-P", (0, 1))):
                        be = v21_nested_hierarchical_ci(replicates_ep, ia, ib, draws=draws, seed=2027)
                        out["boot_sens"].append(
                            dict(
                                dataset=dataset, model=model, representation=rep, role=role,
                                contrast=contrast, cluster_unit="episode_unstratified", **be,
                            )
                        )

            # --- 2. Conformal (Global, Proto, Comp Std, Comp Safe Upper-Envelope, Selective) + Exact-Cap Deferral ---
            for salt_idx in salts:
                hview = salt_views[salt_idx]["H"]
                h_sub = hview["df"]
                h_groups = hview["groups"]
                h_gcodes = hview["group_codes"]
                h_fams = hview["families"]
                h_strata = hview["strata"]
                has_modbus = bool(dataset == "ton_iot" and np.any(h_groups == TON_MONOLITHS["modbus_tcp_oth"]))
                has_udp_s0 = bool(dataset == "ton_iot" and np.any(h_groups == TON_MONOLITHS["udp_s0_burst"]))
                has_udp_oth = bool(dataset == "ton_iot" and np.any(h_groups == TON_MONOLITHS["udp_oth_burst"]))

                for seed in seeds:
                    if (model, rep, "P", salt_idx, seed) not in by_key:
                        continue
                    fp = by_key[(model, rep, "P", salt_idx, seed)]
                    tag = f"core_{model}_{rep}_P_p{salt_idx}_s{seed}"
                    zh = np.load(pred_dir / f"{tag}_H.npz")
                    y_h = zh["y"].astype(np.int8)
                    s_h = zh["score"].astype(np.float64)
                    m_obj = fp["mondrian_01"]
                    ks_h = fp.get("ks_drift", {}).get("H", {"ks_stat": np.nan, "ks_pvalue": np.nan, "alarm_triggered": False})
                    tie_seed = 1000 * salt_idx + seed

                    mode_taus = {}
                    for mode in ("global", "proto", "composite", "composite_safe"):
                        # Measure real lookup overhead on Salt 1, Seed 11; use precomputed strata elsewhere for speed
                        pre_s = None if (salt_idx == 1 and seed == 11) else h_strata
                        tau_vec, m_ms = apply_mondrian_thresholds(h_sub, dataset, m_obj, mode=mode, precomputed_strata=pre_s)
                        mode_taus[mode] = (tau_vec, m_ms)
                        for budget in (0.0, 0.05, 0.10):
                            ev = eval_threshold_and_deferral(y_h, s_h, h_gcodes, tau_vec, budget=budget, tie_seed=tie_seed)
                            out["conformal"].append(
                                dict(
                                    dataset=dataset,
                                    model=model,
                                    representation=rep,
                                    partition_salt=salt_idx,
                                    seed=seed,
                                    mode=mode,
                                    budget=budget,
                                    mondrian_lookup_ms_1k=m_ms,
                                    total_defense_ms_1k=m_ms + ev["overhead_ms_per_1k"],
                                    ks_stat=float(ks_h["ks_stat"]),
                                    ks_alarm=float(bool(ks_h["alarm_triggered"])),
                                    has_ton_monolith=int(has_modbus),
                                    **{k: v for k, v in ev.items() if k != "budget"},
                                )
                            )

                    sel_h = fp.get("selective_conformal_H", {})
                    for b_str, ev_sel in sel_h.items():
                        out["conformal"].append(
                            dict(
                                dataset=dataset,
                                model=model,
                                representation=rep,
                                partition_salt=salt_idx,
                                seed=seed,
                                mode="selective_conformal",
                                budget=float(b_str),
                                mondrian_lookup_ms_1k=float(ev_sel["overhead_ms_per_1k"]),
                                total_defense_ms_1k=float(ev_sel["overhead_ms_per_1k"]),
                                ks_stat=float(ks_h["ks_stat"]),
                                ks_alarm=float(bool(ks_h["alarm_triggered"])),
                                has_ton_monolith=int(has_modbus),
                                **{k: v for k, v in ev_sel.items() if k != "budget"},
                            )
                        )

                    if dataset == "ton_iot":
                        ben_mask = y_h == 0
                        m_mod = ben_mask & (h_groups == TON_MONOLITHS["modbus_tcp_oth"])
                        m_us0 = ben_mask & (h_groups == TON_MONOLITHS["udp_s0_burst"])
                        m_uoth = ben_mask & (h_groups == TON_MONOLITHS["udp_oth_burst"])
                        non_any_mono = ben_mask & (~(m_mod | m_us0 | m_uoth))
                        for mode in ("global", "proto", "composite", "composite_safe"):
                            tau_vec, _ = mode_taus[mode]
                            pred_0 = s_h > tau_vec
                            ev0 = eval_threshold_and_deferral(y_h, s_h, h_gcodes, tau_vec, budget=0.0, tie_seed=tie_seed)
                            out["monolith"].append(
                                dict(
                                    model=model,
                                    representation=rep,
                                    partition_salt=salt_idx,
                                    seed=seed,
                                    mode=mode,
                                    monolith_in_H=int(has_modbus),
                                    udp_s0_in_H=int(has_udp_s0),
                                    udp_oth_in_H=int(has_udp_oth),
                                    n_H_benign=int(ben_mask.sum()),
                                    n_monolith_in_H=int(m_mod.sum()),
                                    n_udp_s0_in_H=int(m_us0.sum()),
                                    n_udp_oth_in_H=int(m_uoth.sum()),
                                    fpr_row=ev0["auto_fpr_row"],
                                    fpr_group=ev0["auto_fpr_group"],
                                    monolith_only_fpr=float(np.mean(pred_0[m_mod])) if np.any(m_mod) else np.nan,
                                    udp_s0_fpr=float(np.mean(pred_0[m_us0])) if np.any(m_us0) else np.nan,
                                    udp_oth_fpr=float(np.mean(pred_0[m_uoth])) if np.any(m_uoth) else np.nan,
                                    non_monolith_fpr=float(np.mean(pred_0[non_any_mono])) if np.any(non_any_mono) else np.nan,
                                    recall=ev0["auto_recall"],
                                )
                            )

                    # Per-Attack-Family Holdout Recall & Exact-Cap Stacked Recovery (both std & safe!)
                    if model in ("RF", "LGBM", "HGB"):
                        tau_glob, _ = mode_taus["global"]
                        tau_comp, _ = mode_taus["composite"]
                        tau_safe, _ = mode_taus["composite_safe"]

                        def exact_defer_mask(tv: np.ndarray, bud: float) -> np.ndarray:
                            margin = np.abs(_logit(s_h) - _logit(tv))
                            k_d = int(round(bud * len(s_h)))
                            tb = np.random.default_rng(tie_seed).random(len(s_h))
                            order = np.lexsort((tb, margin))
                            dm = np.zeros(len(s_h), dtype=bool)
                            dm[order[:k_d]] = True
                            return dm

                        def5_c = exact_defer_mask(tau_comp, 0.05)
                        def10_c = exact_defer_mask(tau_comp, 0.10)
                        def5_s = exact_defer_mask(tau_safe, 0.05)
                        def10_s = exact_defer_mask(tau_safe, 0.10)
                        pred_g = s_h > tau_glob
                        pred_c = s_h > tau_comp
                        pred_s = s_h > tau_safe

                        for fam in np.unique(h_fams):
                            if fam == "BENIGN":
                                continue
                            fm = h_fams == fam
                            n_f = int(fm.sum())
                            if n_f == 0:
                                continue
                            out["per_family"].append(
                                dict(
                                    dataset=dataset,
                                    model=model,
                                    representation=rep,
                                    partition_salt=salt_idx,
                                    seed=seed,
                                    family=str(fam),
                                    n_rows=n_f,
                                    global_recall=float(np.mean(pred_g[fm])),
                                    composite_recall=float(np.mean(pred_c[fm])),
                                    safe_recall=float(np.mean(pred_s[fm])),
                                    stacked_d05_capture=float(np.mean((pred_c | def5_c)[fm])),
                                    stacked_d10_capture=float(np.mean((pred_c | def10_c)[fm])),
                                    safe_d05_capture=float(np.mean((pred_s | def5_s)[fm])),
                                    safe_d10_capture=float(np.mean((pred_s | def10_s)[fm])),
                                )
                            )

    return out


def extract_block_summaries_v22(dataset: str, run_dir: Path, fits: list[dict]) -> dict[str, list[dict]]:
    out = {"dose": [], "overlap": [], "overlap_ledger": [], "confound": [], "scale": [], "multiclass": [], "systems": []}

    for f in fits:
        if f.get("block") == "core" and f.get("arm") == "P":
            for role in ("E", "H"):
                prof = f["evaluations"][role]["profile"]
                out["systems"].append(
                    dict(
                        dataset=dataset,
                        model=f["model"],
                        representation=f["representation"],
                        role=role,
                        partition_salt=int(f["partition_salt"]),
                        seed=int(f["seed"]),
                        fit_seconds=f["fit_seconds"],
                        **prof,
                    )
                )

    def pair_block(block_name: str, group_keys: list[str]) -> list[dict]:
        bf = [f for f in fits if f.get("block") == block_name]
        if block_name == "dose":
            bf = bf + [
                f for f in fits
                if f.get("block") == "core" and f["model"] in ("RF", "LGBM") and f["representation"] == "F0"
                and f["arm"] in ("P", "O") and int(f["seed"]) == 11 and int(f["partition_salt"]) <= 5
            ]
        if block_name == "overlap":
            bf = bf + [
                f for f in fits
                if f.get("block") == "core" and f["model"] in ("LR", "RF", "LGBM") and f["representation"] == "FR"
                and f["arm"] in ("P", "O") and int(f["seed"]) == 11
            ]
        if block_name == "scale" and dataset == "cic17_full":
            bf = bf + [
                dict(f, train_cap=40000) for f in fits
                if f.get("block") == "core" and f["model"] in ("RF", "LGBM") and f["representation"] == "F0"
                and f["arm"] in ("P", "O") and int(f["seed"]) == 11 and int(f["partition_salt"]) <= 5
            ]

        idx = {}
        for f in bf:
            k = tuple(f.get(g) for g in group_keys) + (int(f["partition_salt"]), int(f["seed"]))
            idx.setdefault(k, {})[f["arm"]] = f

        rows = []
        for k, pair in idx.items():
            if "P" not in pair or "O" not in pair:
                continue
            fp, fo = pair["P"], pair["O"]
            base = {g: val for g, val in zip(group_keys, k[:-2])}
            base["dataset"] = dataset
            base["partition_salt"] = k[-2]
            base["seed"] = k[-1]
            base["realized_train_ov"] = fo.get("realized_train_ov", 0.0)
            for role in ("E", "H"):
                r = dict(base, role=role)
                r["delta_cal_f1"] = fo["evaluations"][role]["calibrated_01"]["macro_f1"] - fp["evaluations"][role]["calibrated_01"]["macro_f1"]
                r["delta_def_f1"] = fo["evaluations"][role]["default_50"]["macro_f1"] - fp["evaluations"][role]["default_50"]["macro_f1"]
                r["delta_ap"] = fo["evaluations"][role]["ap"] - fp["evaluations"][role]["ap"]
                r["cal_f1_P"] = fp["evaluations"][role]["calibrated_01"]["macro_f1"]
                r["cal_fpr_row_P"] = fp["evaluations"][role]["calibrated_01"]["fpr"]
                r["cal_fpr_group_P"] = fp["evaluations"][role]["calibrated_01"].get("fpr_group", np.nan)
                rows.append(r)
        return rows

    out["dose"] = pair_block("dose", ["model", "dose"])
    out["overlap"] = pair_block("overlap", ["overlap_level", "dose", "model"])
    if dataset == "cic17_full":
        out["scale"] = pair_block("scale", ["train_cap", "model"])

    ledger_dir = run_dir / "ledgers"
    if ledger_dir.exists():
        for lp in sorted(ledger_dir.glob("*.json")):
            obj = json.loads(lp.read_text(encoding="utf-8"))
            stem = lp.stem
            lvl = stem.rsplit("_p", 1)[0]
            ld = pd.DataFrame(obj["ledger"])
            fam_agg = ld.groupby("family")[["clean_available", "overlap_available", "n", "k"]].sum()
            diag = obj.get("dist_diag", {})
            out["overlap_ledger"].append(
                dict(
                    dataset=dataset,
                    overlap_level=lvl,
                    partition_salt=int(obj["salt"]),
                    total_families=len(fam_agg),
                    surviving_families_n_gt_0=int((fam_agg["n"] > 0).sum()),
                    families_with_overlap_k_gt_0=int((fam_agg["k"] > 0).sum()),
                    total_n=int(fam_agg["n"].sum()),
                    total_k=int(fam_agg["k"].sum()),
                    realized_k_pct=float(100.0 * fam_agg["k"].sum() / max(1, fam_agg["n"].sum())),
                    dist_frac_zero=diag.get("frac_zero", np.nan),
                    dist_t_q02=diag.get("t_q02", np.nan),
                    dist_t_q05=diag.get("t_q05", np.nan),
                    dist_t_q15=diag.get("t_q15", np.nan),
                    dist_t_q50=diag.get("t_q50", np.nan),
                )
            )

    conf_fits = [f for f in fits if f.get("block") == "confound"] + [
        f for f in fits
        if f.get("block") == "core" and f["model"] in ("LR", "RF", "LGBM") and f["representation"] == "F0"
        and f["arm"] in ("P", "O") and int(f["partition_salt"]) <= 5
    ]
    for f in conf_fits:
        for role in ("E", "H"):
            out["confound"].append(
                dict(
                    dataset=dataset,
                    model=f["model"],
                    protocol=f["arm"],
                    partition_salt=int(f["partition_salt"]),
                    seed=int(f["seed"]),
                    role=role,
                    realized_train_ov=f.get("realized_train_ov", 0.0),
                    cal_macro_f1=f["evaluations"][role]["calibrated_01"]["macro_f1"],
                    def_macro_f1=f["evaluations"][role]["default_50"]["macro_f1"],
                    cal_fpr_row=f["evaluations"][role]["calibrated_01"]["fpr"],
                    cal_fpr_group=f["evaluations"][role]["calibrated_01"].get("fpr_group", np.nan),
                    def_fpr=f["evaluations"][role]["default_50"]["fpr"],
                    ap=f["evaluations"][role]["ap"],
                )
            )

    mc_fits = [f for f in fits if f.get("block") == "multiclass"]
    mc_idx = {}
    for f in mc_fits:
        mc_idx.setdefault((f["model"], int(f["partition_salt"]), int(f["seed"])), {})[f["arm"]] = f
    for (model, salt_idx, seed), pair in mc_idx.items():
        if "P" not in pair or "O" not in pair:
            continue
        fp, fo = pair["P"], pair["O"]
        for role in ("E", "H"):
            ep = fp["evaluations"][role]
            eo = fo["evaluations"][role]
            out["multiclass"].append(
                dict(
                    dataset=dataset,
                    model=model,
                    partition_salt=salt_idx,
                    seed=seed,
                    role=role,
                    mc_f1_P=ep["macro_f1"],
                    mc_f1_O=eo["macro_f1"],
                    delta_mc_f1=eo["macro_f1"] - ep["macro_f1"],
                )
            )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prep-root", default="results_v2/prepared")
    p.add_argument("--runs-root", default="results_v2/runs_v21")
    p.add_argument("--out", default="results_v2/summary_v21")
    p.add_argument("--draws", type=int, default=10000)
    args = p.parse_args()

    prep_root = Path(args.prep_root)
    runs_root = Path(args.runs_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    buckets = dict(
        decomp=[], multi_alpha=[], boot=[], boot_sens=[], conformal=[], monolith=[], per_family=[],
        dose=[], overlap=[], overlap_ledger=[], confound=[], scale=[], multiclass=[], systems=[],
    )

    for ds in ("ton_iot", "unsw", "cic17_full"):
        run_dir = runs_root / ds
        if not run_dir.exists():
            continue
        fits = load_all_fits(run_dir)
        if not fits:
            continue
        print(f"[analyze_v2.2] Processing {ds}: {len(fits)} cached fits...", flush=True)
        t0 = time.perf_counter()
        import gc
        import pyarrow.parquet as pq
        pq_path = prep_root / ds / "prepared.parquet"
        avail = set(pq.ParquetFile(pq_path).schema_arrow.names)
        need_cols = [
            c for c in (
                "_id", "_group", "_family", "_source", "_episode", "_host_pair", "_file",
                "proto", "conn_state", "state", "service", "Protocol",
                "SYN Flag Count", "ACK Flag Count", "FIN Flag Count", "RST Flag Count", "PSH Flag Count",
            )
            if c in avail
        ]
        df = pd.read_parquet(pq_path, columns=need_cols)
        core_res = analyze_core_v22(ds, df, run_dir, fits, draws=args.draws)
        blk_res = extract_block_summaries_v22(ds, run_dir, fits)
        for k, v in core_res.items():
            buckets[k].extend(v)
        for k, v in blk_res.items():
            buckets[k].extend(v)
        del df
        gc.collect()
        print(f"[analyze_v2.2] Done {ds} in {time.perf_counter()-t0:.1f}s", flush=True)

    if buckets["decomp"]:
        d_df = pd.DataFrame(buckets["decomp"])
        d_df.to_csv(out / "core_decomposition_per_rep.csv", index=False)
        d_df.groupby(["dataset", "model", "representation", "role", "contrast"], as_index=False).mean(numeric_only=True).to_csv(
            out / "core_decomposition_summary.csv", index=False
        )

    if buckets["multi_alpha"]:
        ma_df = pd.DataFrame(buckets["multi_alpha"])
        ma_df.groupby(["dataset", "model", "representation", "alpha"], as_index=False).mean(numeric_only=True).to_csv(
            out / "multi_alpha_decomposition_summary.csv", index=False
        )

    if buckets["boot"]:
        b_df = pd.DataFrame(buckets["boot"])
        # Multiple testing on BOTH Cameron cluster-t p-values (primary continuous analytical) AND nested bootstrap p-values
        b_df["bh_fdr_q"] = benjamini_hochberg(b_df["t_pval"].to_numpy())
        b_df["boot_bh_fdr_q"] = benjamini_hochberg(b_df["boot_pval"].to_numpy())
        b_df["holm_primary_p"] = np.nan
        b_df["boot_holm_primary_p"] = np.nan
        prim_mask = (b_df["contrast"] == "O-P") & (b_df["role"] == "E")
        if prim_mask.any():
            b_df.loc[prim_mask, "holm_primary_p"] = holm_bonferroni(b_df.loc[prim_mask, "t_pval"].to_numpy())
            b_df.loc[prim_mask, "boot_holm_primary_p"] = holm_bonferroni(b_df.loc[prim_mask, "boot_pval"].to_numpy())
        b_df.to_csv(out / "core_hierarchical_bootstrap.csv", index=False)

    if buckets["boot_sens"]:
        pd.DataFrame(buckets["boot_sens"]).to_csv(out / "core_bootstrap_episode_sensitivity.csv", index=False)

    if buckets["conformal"]:
        c_df = pd.DataFrame(buckets["conformal"])
        c_df.to_csv(out / "conformal_per_rep.csv", index=False)
        c_df.groupby(["dataset", "model", "representation", "mode", "budget"], as_index=False).mean(numeric_only=True).to_csv(
            out / "conformal_stacked_summary.csv", index=False
        )

    if buckets["monolith"]:
        m_df = pd.DataFrame(buckets["monolith"])
        m_df.groupby(["model", "representation", "partition_salt", "mode"], as_index=False).mean(numeric_only=True).to_csv(
            out / "ton_iot_monolith_autopsy.csv", index=False
        )

    if buckets["per_family"]:
        pf_df = pd.DataFrame(buckets["per_family"])
        pf_df.groupby(["dataset", "model", "representation", "family"], as_index=False).mean(numeric_only=True).to_csv(
            out / "per_family_holdout_recovery.csv", index=False
        )

    for k in ("dose", "overlap", "overlap_ledger", "confound", "scale", "multiclass", "systems"):
        rows = buckets[k]
        if not rows:
            continue
        rdf = pd.DataFrame(rows)
        rdf.to_csv(out / f"{k}_per_rep.csv", index=False)
        gcols = [c for c in rdf.columns if c in ("dataset", "model", "representation", "role", "dose", "overlap_level", "protocol", "train_cap")]
        if gcols:
            agg_mean = rdf.groupby(gcols, as_index=False).mean(numeric_only=True)
            if "delta_cal_f1" in rdf.columns:
                grp = rdf.groupby(gcols)["delta_cal_f1"]
                extra = pd.DataFrame(
                    {
                        "delta_cal_f1_sd": grp.std(ddof=1),
                        "delta_cal_f1_median": grp.median(),
                        "delta_cal_f1_q25": grp.quantile(0.25),
                        "delta_cal_f1_q75": grp.quantile(0.75),
                        "n_salts_obs": grp.count(),
                    }
                ).reset_index()
                agg_mean = agg_mean.merge(extra, on=gcols, how="left")
            agg_mean.to_csv(out / f"{k}_summary.csv", index=False)

    print(f"[analyze_v2.2] All summaries saved cleanly to {out}", flush=True)


if __name__ == "__main__":
    main()
