"""Multi-Salt Partitioning, Unified & Safety-Capped (Upper-Envelope) Composite-Mondrian Calibration,
Exact-Cap Tie-Broken Deferral, Inductive Selection-First Selective Conformal Calibration
(Jin & Ren 2025; Bao et al. 2025), Dual Row/Group FPR, and Unsupervised KS Drift Alarm for v2.2.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from v2.adapters.base import role_hash
from v2.models import calibrate_benign_threshold


def salt_string_for(dataset: str, salt_idx: int) -> str:
    """Deterministic partition salt matching v2.0/v2.1 for salts 1..5 and extending cleanly to 6..10."""
    if dataset == "cic17_full":
        return f"cnet-v2-salt-{salt_idx}"
    if dataset == "ton_iot":
        return f"cnet-v2-ton-salt-{salt_idx}"
    if dataset == "unsw":
        return f"cnet-v2-unsw-salt-{salt_idx}"
    return f"cnet-v2-{dataset}-salt-{salt_idx}"


def assign_roles_for_salt(df: pd.DataFrame, dataset: str, salt_idx: int) -> np.ndarray:
    """Compute disjoint (H, Q, E, U) roles dynamically for partition salt `salt_idx`."""
    salt = salt_string_for(dataset, salt_idx)
    if dataset == "unsw":
        is_test = df["_source"].eq("testing").to_numpy(dtype=bool)
        roles = np.full(len(df), "H", dtype=object)
        train_idx = np.flatnonzero(~is_test)
        train_groups = df["_group"].iloc[train_idx].to_numpy()
        train_ids = df["_id"].iloc[train_idx].to_numpy()
        q = np.fromiter((role_hash(g, salt + "|Q") % 10 == 0 for g in train_groups), dtype=bool, count=len(train_idx))
        e = np.fromiter((role_hash(i, salt + "|E") % 5 == 0 for i in train_ids), dtype=bool, count=len(train_idx))
        roles[train_idx] = np.where(q, "Q", np.where(e, "E", "U"))
    else:
        groups = df["_group"].to_numpy()
        ids = df["_id"].to_numpy()
        gh = np.fromiter((role_hash(g, salt + "|role") % 10 for g in groups), dtype=np.int8, count=len(df))
        rh = np.fromiter((role_hash(i, salt + "|row") % 5 for i in ids), dtype=np.int8, count=len(df))
        roles = np.where(gh < 2, "H", np.where(gh == 2, "Q", np.where(rh == 0, "E", "U")))

    g_col = df["_group"].to_numpy()
    g_h = set(g_col[roles == "H"])
    g_q = set(g_col[roles == "Q"])
    g_eu = set(g_col[(roles == "E") | (roles == "U")])
    assert not (g_h & (g_q | g_eu)), f"Group leak into H for {dataset} salt {salt_idx}"
    assert not (g_q & g_eu), f"Group leak between Q and E/U for {dataset} salt {salt_idx}"
    return roles


def extract_mondrian_strata(df: pd.DataFrame, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (proto_strata, composite_strata) using strictly behavioral protocol/state metadata.

    Zero IP addresses and zero port numbers are used.
    """
    if dataset == "ton_iot" or ("proto" in df.columns and "conn_state" in df.columns):
        proto = df["proto"].astype(str).to_numpy()
        state = df["conn_state"].astype(str).to_numpy()
        comp = np.array([f"{p}|{s}" for p, s in zip(proto, state)], dtype=object)
        return proto, comp

    if dataset == "unsw" or ("proto" in df.columns and "state" in df.columns):
        proto = df["proto"].astype(str).to_numpy()
        state = df["state"].astype(str).to_numpy()
        service = df["service"].astype(str).to_numpy() if "service" in df.columns else np.full(len(df), "-")
        comp = np.array([f"{p}|{st}|{sv}" for p, st, sv in zip(proto, state, service)], dtype=object)
        return proto, comp

    if dataset == "cic17_full" or "Protocol" in df.columns:
        proto = np.nan_to_num(df["Protocol"].to_numpy(dtype=np.float32), nan=-1.0).astype(np.int32).astype(str)
        flag_cols = ["SYN Flag Count", "ACK Flag Count", "FIN Flag Count", "RST Flag Count", "PSH Flag Count"]
        if all(c in df.columns for c in flag_cols):
            bits = np.column_stack([(df[c].to_numpy(dtype=np.float32) > 0).astype(np.int8) for c in flag_cols])
            comp = np.array(
                [f"{p}|{b[0]}{b[1]}{b[2]}{b[3]}{b[4]}" for p, b in zip(proto, bits)],
                dtype=object,
            )
        else:
            comp = proto.copy()
        return proto, comp

    if "PROTOCOL" in df.columns:
        proto = np.nan_to_num(df["PROTOCOL"].to_numpy(dtype=np.float32), nan=-1.0).astype(np.int32).astype(str)
        if "TCP_FLAGS" in df.columns:
            tf = np.nan_to_num(df["TCP_FLAGS"].to_numpy(dtype=np.float32), nan=0.0).astype(np.int32)
            syn = (tf & 0x02) > 0
            ack = (tf & 0x10) > 0
            fin = (tf & 0x01) > 0
            rst = (tf & 0x04) > 0
            psh = (tf & 0x08) > 0
            comp = np.array(
                [f"{p}|{int(s)}{int(a)}{int(f)}{int(r)}{int(ps)}" for p, s, a, f, r, ps in zip(proto, syn, ack, fin, rst, psh)],
                dtype=object,
            )
        else:
            comp = proto.copy()
        return proto, comp

    fallback = df["_file"].astype(str).to_numpy() if "_file" in df.columns else np.full(len(df), "all", dtype=object)
    return fallback, fallback


def _conformal_quantile(benign_scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal upper quantile: ceil((n+1)*(1-alpha))/n."""
    s = np.sort(np.asarray(benign_scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    idx = min(n - 1, max(0, k - 1))
    return float(s[idx])


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def fit_hierarchical_mondrian(
    q_df: pd.DataFrame,
    q_scores: np.ndarray,
    dataset: str,
    alpha: float = 0.01,
    min_group_n: int = 100,
) -> dict:
    """Fit unified conformal global, protocol-Mondrian, composite-Mondrian, and
    upper-envelope (safety-capped) composite-Mondrian quantiles on benign Q0.
    """
    ben_mask = q_df["_y"].to_numpy() == 0
    bscores = np.asarray(q_scores, dtype=np.float64)[ben_mask]
    global_tau_emp = calibrate_benign_threshold(bscores, alpha=alpha)
    global_conf = _conformal_quantile(bscores, alpha=alpha)

    proto_all, comp_all = extract_mondrian_strata(q_df, dataset)
    proto_b = proto_all[ben_mask]
    comp_b = comp_all[ben_mask]

    proto_taus: dict[str, float] = {"__GLOBAL__": global_conf}
    for g in np.unique(proto_b):
        sub = bscores[proto_b == g]
        if len(sub) >= min_group_n:
            proto_taus[str(g)] = _conformal_quantile(sub, alpha=alpha)

    comp_taus: dict[str, float] = {"__GLOBAL__": global_conf}
    for c in np.unique(comp_b):
        sub = bscores[comp_b == c]
        if len(sub) >= min_group_n:
            comp_taus[str(c)] = _conformal_quantile(sub, alpha=alpha)

    return dict(
        alpha=float(alpha),
        min_group_n=int(min_group_n),
        global_tau=float(global_tau_emp),
        global_conformal_tau=float(global_conf),
        proto_taus=proto_taus,
        composite_taus=comp_taus,
        n_q_benign=int(len(bscores)),
        n_active_proto_strata=len(proto_taus) - 1,
        n_active_composite_strata=len(comp_taus) - 1,
    )


def apply_mondrian_thresholds(
    df: pd.DataFrame,
    dataset: str,
    mondrian_model: dict,
    mode: str = "composite_safe",
    precomputed_strata: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Return per-flow threshold vector tau(x_i) and overhead runtime in ms per 1k flows.

    mode in {'global', 'proto', 'composite', 'composite_safe'}:
      - 'global':         uses unified finite-sample conformal global_conformal_tau
      - 'proto':          uses proto_taus[proto], falling back to __GLOBAL__
      - 'composite':      uses composite_taus[comp], falling back to proto_taus[proto], then __GLOBAL__
      - 'composite_safe': Upper-Envelope Safety-Capped Composite-Mondrian:
                          tau_safe(x) = max(global_conformal_tau, tau_composite(x))
                          Guarantees both stratum-conditional coverage <= alpha AND prevents skewed
                          small strata in Q from loosening thresholds below the global safe floor.
    """
    t0 = time.perf_counter()
    n = len(df)
    g_conf = float(mondrian_model.get("global_conformal_tau", mondrian_model["global_tau"]))
    if mode == "global":
        tau = np.full(n, g_conf, dtype=np.float64)
    else:
        proto, comp = precomputed_strata if precomputed_strata is not None else extract_mondrian_strata(df, dataset)
        p_map = mondrian_model["proto_taus"]
        if mode == "proto":
            tau = np.fromiter((p_map.get(str(p), g_conf) for p in proto), dtype=np.float64, count=n)
        elif mode == "composite":
            c_map = mondrian_model["composite_taus"]
            tau = np.fromiter(
                (c_map.get(str(c), p_map.get(str(p), g_conf)) for c, p in zip(comp, proto)),
                dtype=np.float64,
                count=n,
            )
        elif mode == "composite_safe":
            c_map = mondrian_model["composite_taus"]
            tau = np.fromiter(
                (max(g_conf, c_map.get(str(c), p_map.get(str(p), g_conf))) for c, p in zip(comp, proto)),
                dtype=np.float64,
                count=n,
            )
        else:
            raise ValueError(f"Unknown Mondrian mode: {mode}")
    ms_per_1k = 1000.0 * (time.perf_counter() - t0) / max(1.0, n / 1000.0)
    return tau, float(ms_per_1k)


def fit_selective_conformal(
    q_df: pd.DataFrame,
    q_scores: np.ndarray,
    dataset: str,
    alpha: float = 0.01,
    budget: float = 0.10,
    min_group_n: int = 100,
    seed: int = 2026,
) -> dict:
    """Inductive Selection-First Selective Conformal Calibration (Jin & Ren 2025; Bao et al. 2025).

    Splits Q deterministically 50/50 by group hash into Q1 (selection-rule calibration)
    and Q2 (selection-conditional conformal calibration):
      1. Fit Upper-Envelope Mondrian tau_1 on Q1_0; freeze inductive margin cutoff gamma_r
         as the r-quantile of unlabeled margins |logit(s) - logit(tau_1)| on ALL of Q1
         (using deterministic tie jitter so streaming single-flow deferral matches budget r).
      2. Restrict Q2 benign flows strictly to the ACCEPTED subset Q2_0^{acc} = {i in Q2_0 : m_i > gamma_r}.
      3. Fit Upper-Envelope Composite-Mondrian tau_sel strictly on Q2_0^{acc}.
    Because gamma_r is fixed prior to inspecting Q2 and H, accepted benign flows in Q2_0^{acc}
    and H_0^{acc} remain exchangeable -> provable E[FPR_g | accepted] <= alpha!
    """
    q_scores_arr = np.asarray(q_scores, dtype=np.float64)
    if "_group" in q_df.columns:
        g_split = np.fromiter((role_hash(str(g), f"sel-q|{seed}") % 2 for g in q_df["_group"]), dtype=np.int8, count=len(q_df))
    else:
        rng = np.random.default_rng(seed)
        g_split = rng.integers(0, 2, size=len(q_df), dtype=np.int8)

    m1 = g_split == 0
    m2 = ~m1
    # Guard against degenerate split on tiny synthetic inputs
    if int((q_df.loc[m1, "_y"] == 0).sum()) < 20 or int((q_df.loc[m2, "_y"] == 0).sum()) < 20:
        half = len(q_df) // 2
        m1 = np.zeros(len(q_df), dtype=bool)
        m1[:half] = True
        m2 = ~m1

    q1_df, q1_s = q_df.loc[m1], q_scores_arr[m1]
    q2_df, q2_s = q_df.loc[m2], q_scores_arr[m2]

    # Stage 1: Fit initial Upper-Envelope Mondrian on Q1 and freeze inductive margin cutoff gamma_r
    stage1_model = fit_hierarchical_mondrian(q1_df, q1_s, dataset=dataset, alpha=alpha, min_group_n=min_group_n)
    tau1_q1, _ = apply_mondrian_thresholds(q1_df, dataset, stage1_model, mode="composite_safe")
    rng_j = np.random.default_rng(seed + 17)
    margin_q1 = np.abs(_logit(q1_s) - _logit(tau1_q1))
    # Tiny deterministic tie-breaking jitter (1e-9) makes inductive cutoff continuous under exact probability ties
    margin_q1_j = margin_q1 + rng_j.uniform(0.0, 1e-9, size=len(margin_q1))
    gamma_r = float(np.quantile(margin_q1_j, budget)) if budget > 0.0 else -1.0

    # Stage 2: Calibrate Upper-Envelope Mondrian strictly on ACCEPTED subset of Q2
    tau1_q2, _ = apply_mondrian_thresholds(q2_df, dataset, stage1_model, mode="composite_safe")
    margin_q2 = np.abs(_logit(q2_s) - _logit(tau1_q2))
    margin_q2_j = margin_q2 + rng_j.uniform(0.0, 1e-9, size=len(margin_q2))
    acc_q2 = margin_q2_j > gamma_r
    if int((q2_df.loc[acc_q2, "_y"] == 0).sum()) >= 20:
        stage2_model = fit_hierarchical_mondrian(
            q2_df.loc[acc_q2], q2_s[acc_q2], dataset=dataset, alpha=alpha, min_group_n=min_group_n
        )
    else:
        stage2_model = stage1_model

    return dict(
        alpha=float(alpha),
        budget=float(budget),
        gamma_r=gamma_r,
        stage1_model=stage1_model,
        stage2_model=stage2_model,
        n_q1=int(len(q1_df)),
        n_q2_accepted=int(acc_q2.sum()),
        n_q2_benign_accepted=int((q2_df.loc[acc_q2, "_y"] == 0).sum()),
    )


def eval_selective_conformal(
    df: pd.DataFrame,
    y: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    dataset: str,
    sel_model: dict,
    seed: int = 2026,
) -> dict[str, float]:
    """Streaming single-flow evaluation of Inductive Selection-First Selective Conformal Calibration."""
    t0 = time.perf_counter()
    y_b = np.asarray(y, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)

    tau1, _ = apply_mondrian_thresholds(df, dataset, sel_model["stage1_model"], mode="composite_safe")
    tau_sel, _ = apply_mondrian_thresholds(df, dataset, sel_model["stage2_model"], mode="composite_safe")

    rng_j = np.random.default_rng(seed + 99)
    margin = np.abs(_logit(s) - _logit(tau1)) + rng_j.uniform(0.0, 1e-9, size=len(s))
    deferred = margin <= float(sel_model["gamma_r"]) if sel_model["budget"] > 0.0 else np.zeros(len(s), dtype=bool)
    auto = ~deferred
    pred_all = s > tau_sel
    pred_auto = pred_all[auto]
    y_auto = y_b[auto]

    tp_a = int(np.sum((y_auto == 1) & pred_auto))
    fp_a = int(np.sum((y_auto == 0) & pred_auto))
    tn_a = int(np.sum((y_auto == 0) & (~pred_auto)))
    fn_a = int(np.sum((y_auto == 1) & (~pred_auto)))

    fpr_row = fp_a / (fp_a + tn_a) if (fp_a + tn_a) else 0.0
    fpr_group = group_weighted_fpr(y_auto, pred_auto, groups[auto]) if np.any(auto) else 0.0
    recall_auto = tp_a / (tp_a + fn_a) if (tp_a + fn_a) else 0.0
    d0, d1 = 2 * tn_a + fp_a + fn_a, 2 * tp_a + fp_a + fn_a
    macro_f1_auto = 0.5 * ((2 * tn_a / d0 if d0 else 0.0) + (2 * tp_a / d1 if d1 else 0.0))

    total_attacks = int(np.sum(y_b == 1))
    captured_attacks = int(np.sum((y_b == 1) & (pred_all | deferred)))
    attack_capture = captured_attacks / total_attacks if total_attacks else 0.0
    deferred_attack_share = float(np.mean(y_b[deferred] == 1)) if np.any(deferred) else 0.0
    ms_per_1k = 1000.0 * (time.perf_counter() - t0) / max(1.0, len(y_b) / 1000.0)

    return dict(
        budget=float(sel_model["budget"]),
        realized_defer_rate=float(deferred.mean()),
        auto_fpr_row=float(fpr_row),
        auto_fpr_group=float(fpr_group),
        auto_recall=float(recall_auto),
        auto_macro_f1=float(macro_f1_auto),
        triage_attack_capture=float(attack_capture),
        deferred_attack_share=float(deferred_attack_share),
        overhead_ms_per_1k=float(ms_per_1k),
        n_total=int(len(y_b)),
        n_auto=int(auto.sum()),
        n_deferred=int(deferred.sum()),
    )


def group_weighted_fpr(y: np.ndarray, pred_alert: np.ndarray, groups: np.ndarray) -> float:
    """Unique-vector (group-weighted) benign FPR: every distinct FR group in H0 gets equal weight 1/|G(H0)|.

    Accepts either raw string group keys OR pre-factorized integer codes (fast O(n) bincount path).
    """
    ben = y == 0
    if not np.any(ben):
        return 0.0
    g_ben = groups[ben]
    fp_ben = pred_alert[ben].astype(np.float64)
    if np.issubdtype(g_ben.dtype, np.integer):
        tot = np.bincount(g_ben)
        fp_c = np.bincount(g_ben, weights=fp_ben, minlength=len(tot))
        valid = tot > 0
        return float((fp_c[valid] / tot[valid]).mean())
    codes, _ = pd.factorize(g_ben, sort=False)
    tot = np.bincount(codes)
    fp_c = np.bincount(codes, weights=fp_ben, minlength=len(tot))
    return float((fp_c / tot).mean())


def eval_threshold_and_deferral(
    y: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    tau_vec: np.ndarray,
    budget: float = 0.0,
    tie_seed: int = 2026,
) -> dict[str, float]:
    """Evaluate automated decision performance + exact-cap deterministic tie-broken deferral.

    If budget > 0, defers EXACTLY `round(budget * n)` flows with smallest |logit(score) - logit(tau_i)|,
    breaking exact probability ties deterministically via seeded uniform tie-breakers (zero data-order
    bias, zero test labels accessed, guaranteed |realized_defer_rate - budget| <= 1/n).
    """
    t0 = time.perf_counter()
    y_b = np.asarray(y, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    tau = np.asarray(tau_vec, dtype=np.float64)
    n = len(y_b)

    if budget > 0.0 and n > 0:
        margin = np.abs(_logit(s) - _logit(tau))
        k_def = min(n, max(0, int(round(budget * n))))
        rng = np.random.default_rng(tie_seed)
        tie_break = rng.random(n)
        order = np.lexsort((tie_break, margin))
        deferred = np.zeros(n, dtype=bool)
        deferred[order[:k_def]] = True
        assert abs(deferred.mean() - budget) <= (1.0 / n) + 1e-6, "Exact-cap deferral invariant violated"
    else:
        deferred = np.zeros(n, dtype=bool)

    auto = ~deferred
    pred_all = s > tau
    pred_auto = pred_all[auto]
    y_auto = y_b[auto]

    tp_a = int(np.sum((y_auto == 1) & pred_auto))
    fp_a = int(np.sum((y_auto == 0) & pred_auto))
    tn_a = int(np.sum((y_auto == 0) & (~pred_auto)))
    fn_a = int(np.sum((y_auto == 1) & (~pred_auto)))

    fpr_row = fp_a / (fp_a + tn_a) if (fp_a + tn_a) else 0.0
    fpr_group = group_weighted_fpr(y_auto, pred_auto, groups[auto]) if np.any(auto) else 0.0
    recall_auto = tp_a / (tp_a + fn_a) if (tp_a + fn_a) else 0.0
    d0, d1 = 2 * tn_a + fp_a + fn_a, 2 * tp_a + fp_a + fn_a
    macro_f1_auto = 0.5 * ((2 * tn_a / d0 if d0 else 0.0) + (2 * tp_a / d1 if d1 else 0.0))

    total_attacks = int(np.sum(y_b == 1))
    captured_attacks = int(np.sum((y_b == 1) & (pred_all | deferred)))
    attack_capture = captured_attacks / total_attacks if total_attacks else 0.0
    deferred_attack_share = float(np.mean(y_b[deferred] == 1)) if np.any(deferred) else 0.0

    ms_per_1k = 1000.0 * (time.perf_counter() - t0) / max(1.0, n / 1000.0)

    return dict(
        budget=float(budget),
        realized_defer_rate=float(deferred.mean()),
        auto_fpr_row=float(fpr_row),
        auto_fpr_group=float(fpr_group),
        auto_recall=float(recall_auto),
        auto_macro_f1=float(macro_f1_auto),
        triage_attack_capture=float(attack_capture),
        deferred_attack_share=float(deferred_attack_share),
        overhead_ms_per_1k=float(ms_per_1k),
        n_total=int(n),
        n_auto=int(auto.sum()),
        n_deferred=int(deferred.sum()),
    )


def ks_drift_alarm(q_scores: np.ndarray, target_scores: np.ndarray, d_thresh: float = 0.10, p_thresh: float = 1e-3) -> dict:
    """Unsupervised two-sample KS score-distribution drift alarm (uses ZERO target labels)."""
    res = ks_2samp(np.asarray(q_scores, dtype=np.float64), np.asarray(target_scores, dtype=np.float64))
    d_stat = float(res.statistic)
    p_val = float(res.pvalue)
    return dict(
        ks_stat=d_stat,
        ks_pvalue=p_val,
        alarm_triggered=bool((d_stat >= d_thresh) and (p_val < p_thresh)),
    )
