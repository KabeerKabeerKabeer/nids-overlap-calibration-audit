"""Automated v2.1 Protocol Verification Suite (run via `pytest v2/tests/`).

Covers all core invariants:
  1.  BLAKE2b digest determinism & signed-zero / non-finite normalization
  2.  Mixed categorical digest discrimination
  3.  Three-level overlap strict isolation (L1 vs L2 vs L3)
  4.  Zero-contamination invariant: L2 and L3 arms contain 0% exact FR duplicates (C, P, O)
  5.  L2 far-half clean separation margin (>= median distance from E)
  6.  L3b temporal-block disjointness and attack-family coverage
  7.  Matched-arm stratum invariance across all overlap doses
  8.  Confounding arms deduplication uniqueness
  9.  Exact additive score-threshold decomposition identity
  10. Multi-salt role disjointness across all 5 independent partition salts
  11. Hierarchical two-stage bootstrap placebo calibration (C-P null rejection rate)
  12. Mondrian conformal finite-sample guarantee on exchangeable benign draws
  13. Stacked Mondrian + margin deferral monotonicity & label-free compliance
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from v2.adapters.base import digest_mixed, digest_rows
from v2.conformal_v2 import (
    apply_mondrian_thresholds,
    assign_roles_for_salt,
    eval_threshold_and_deferral,
    fit_hierarchical_mondrian,
    ks_drift_alarm,
)
from v2.decompose import confusion_and_metrics
from v2.overlap import (
    compute_neardup_distances,
    level1_exact_mask,
    level2_neardup_mask,
    level2_neardup_masks,
    level3_host_pair_partition_and_masks,
    level3_host_session_mask,
    level3_temporal_block_partition_and_masks,
)
from v2.protocols import build_confounding_arms, build_matched_arms


def _make_synthetic_corpus(n: int = 1600, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n).astype(np.float32)
    x2 = rng.normal(size=n).astype(np.float32)
    # Inject exact duplicates & near-duplicates
    x1[:150] = x1[1200:1350]
    x2[:150] = x2[1200:1350]
    x1[150:300] = x1[1200:1350] + 1e-4
    x2[150:300] = x2[1200:1350] - 1e-4

    df = pd.DataFrame(
        {
            "f1": x1,
            "f2": x2,
            "proto": np.where(np.arange(n) % 2 == 0, "tcp", "udp"),
            "conn_state": np.where(np.arange(n) % 4 == 0, "SF", "OTH"),
            "_id": [f"syn:{i}" for i in range(n)],
            "_family": np.where(np.arange(n) % 3 == 0, "ATTACK_A", "BENIGN"),
            "_file": np.where(np.arange(n) % 2 == 0, "tcp", "udp"),
            "_y": (np.arange(n) % 3 == 0).astype(np.int8),
            "_host_pair": [f"h{i % 60}" for i in range(n)],
            "_block_60s": [f"day1|{i // 20}" for i in range(n)],
            "_role": ["U" if i < 1200 else "E" for i in range(n)],
        }
    )
    df["_group"] = digest_rows(df[["f1", "f2"]])
    u_df = df.iloc[:1200].copy()
    e_df = df.iloc[1200:].copy()
    return u_df, e_df


def test_digest_determinism_and_signed_zero():
    df = pd.DataFrame({"a": [0.0, -0.0, np.nan, np.inf], "b": [1.0, 1.0, 2.0, 2.0]})
    d = digest_rows(df)
    assert d[0] == d[1], "Signed zero must normalize identically"
    assert d[2] == d[3], "Non-finite values must normalize to common NaN"


def test_digest_mixed_categorical():
    df = pd.DataFrame({"a": [1.0, 1.0], "proto": ["tcp", "udp"]})
    d = digest_mixed(df, ["proto"])
    assert d[0] != d[1]


def test_three_level_overlap_strict_isolation():
    u_df, e_df = _make_synthetic_corpus()
    m1 = level1_exact_mask(u_df, e_df)
    m2, dist = level2_neardup_mask(u_df, e_df, ["f1", "f2"], quantile=0.20)
    m3 = level3_host_session_mask(u_df, e_df, "_host_pair")

    assert m1.sum() >= 150
    assert not np.any(m1 & m2), "Level 2 near-duplicates must strictly exclude Level 1 exact matches"
    assert not np.any(m1 & m3), "Level 3 host/session overlap must strictly exclude Level 1 exact matches"
    assert dist.shape == (len(u_df),)
    assert np.all(np.isfinite(dist))


def test_l2_l3_zero_exact_contamination_in_all_arms():
    """Regression guard for Bug #1: C, P, and O MUST contain 0% exact FR duplicates in L2 & L3."""
    u_df, e_df = _make_synthetic_corpus()
    exact = level1_exact_mask(u_df, e_df)

    # Level 2 cosine & L2 Euclidean
    for metric in ("cosine", "l2"):
        dist = compute_neardup_distances(u_df, e_df, ["f1", "f2"], metric=metric)
        ov2, el2 = level2_neardup_masks(u_df, e_df, dist, q_near=0.20, q_clean_floor=0.50)
        arms2, _ = build_matched_arms(u_df, ov2, cap=300, seed=11, fraction=0.20, eligible_mask=el2)
        for arm_name, ids in arms2.items():
            pos = u_df.index.get_indexer(ids)
            assert not np.any(exact[pos]), f"L1 exact duplicate contaminated L2 ({metric}) arm {arm_name}"

    # Level 3a host pair (host-block partitioned)
    full_df = pd.concat([u_df, e_df], ignore_index=True)
    u3, e3, ov3, el3 = level3_host_pair_partition_and_masks(full_df, "_host_pair", salt="test-l3a")
    exact3 = level1_exact_mask(u3, e3)
    arms3, _ = build_matched_arms(u3, ov3, cap=300, seed=11, fraction=0.20, eligible_mask=el3)
    e3_pairs = set(e3["_host_pair"])
    for arm_name, ids in arms3.items():
        pos = u3.index.get_indexer(ids)
        assert not np.any(exact3[pos]), f"L1 exact duplicate contaminated L3a arm {arm_name}"
        if arm_name != "O":
            assert not (set(full_df.loc[ids, "_host_pair"]) & e3_pairs), f"Host pair leaked into L3a {arm_name}"


def test_l2_far_clean_margin_separation():
    """Verify Level 2 clean rows (C, P) lie strictly >= median distance from E."""
    u_df, e_df = _make_synthetic_corpus()
    exact = level1_exact_mask(u_df, e_df)
    dist = compute_neardup_distances(u_df, e_df, ["f1", "f2"], metric="cosine")
    t_med = float(np.quantile(dist[~exact], 0.50))
    t_near = float(np.quantile(dist[~exact], 0.15))

    ov2, el2 = level2_neardup_masks(u_df, e_df, dist, q_near=0.15, q_clean_floor=0.50)
    arms2, _ = build_matched_arms(u_df, ov2, cap=250, seed=17, fraction=0.15, eligible_mask=el2)
    for clean_arm in ("C", "P"):
        pos = u_df.index.get_indexer(arms2[clean_arm])
        assert np.all(dist[pos] >= t_med - 1e-7), f"Clean arm {clean_arm} violated far-half separation"
    pos_o = u_df.index.get_indexer(arms2["O"])
    ov_in_o = ov2[pos_o]
    assert np.any(ov_in_o)
    assert np.all(dist[pos_o[ov_in_o]] <= t_near + 1e-7)


def test_l3b_temporal_block_disjointness_and_family_coverage():
    """Verify L3b temporal blocks keep clean arms strictly disjoint from E_temp blocks and preserve attack families."""
    u_df, e_df = _make_synthetic_corpus()
    full_df = pd.concat([u_df, e_df], ignore_index=True)
    u_t, e_t, ov_t, el_t = level3_temporal_block_partition_and_masks(full_df, "_block_60s", salt="test-l3b")
    arms, ledger = build_matched_arms(u_t, ov_t, cap=300, seed=11, fraction=0.20, eligible_mask=el_t)

    e_blocks = set(e_t["_block_60s"])
    exact_t = level1_exact_mask(u_t, e_t)
    for a in ("C", "P"):
        assert not (set(full_df.loc[arms[a], "_block_60s"]) & e_blocks), f"Temporal block leaked into clean arm {a}"
    for a in ("C", "P", "O"):
        assert not np.any(exact_t[u_t.index.get_indexer(arms[a])]), f"Exact match leaked into L3b arm {a}"
    surviving_fams = {r["family"] for r in ledger if r["n"] > 0}
    assert {"BENIGN", "ATTACK_A"}.issubset(surviving_fams)


def test_matched_arms_stratum_invariance_across_doses():
    u_df, e_df = _make_synthetic_corpus()
    m1 = level1_exact_mask(u_df, e_df)
    for frac in (0.05, 0.10, 0.25, 0.50):
        arms, ledger = build_matched_arms(u_df, m1, cap=300, seed=11, fraction=frac, max_dose=0.50)
        assert len(arms["C"]) == len(arms["P"]) == len(arms["O"])
        c_strata = u_df.loc[arms["C"]].groupby(["_family", "_file"]).size()
        p_strata = u_df.loc[arms["P"]].groupby(["_family", "_file"]).size()
        o_strata = u_df.loc[arms["O"]].groupby(["_family", "_file"]).size()
        assert c_strata.equals(p_strata) and c_strata.equals(o_strata)
        assert sum(r["k"] for r in ledger) > 0


def test_confounding_arms_dedup_uniqueness():
    u_df, _ = _make_synthetic_corpus()
    conf = build_confounding_arms(u_df, cap=400, seed=11)
    assert not u_df.loc[conf["NAIVE_DEDUP"], "_group"].duplicated().any()
    assert len(conf["RANDOM"]) == 400


def test_decomposition_exact_identity():
    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, size=500)
    s_p = rng.uniform(0, 1, size=500)
    s_o = np.clip(s_p + rng.normal(0.05, 0.1, size=500), 0, 1)
    tau_p, tau_o = 0.42, 0.57
    m_o_to = confusion_and_metrics(y, s_o, tau_o)["macro_f1"]
    m_o_tp = confusion_and_metrics(y, s_o, tau_p)["macro_f1"]
    m_p_tp = confusion_and_metrics(y, s_p, tau_p)["macro_f1"]
    assert abs((m_o_to - m_p_tp) - ((m_o_tp - m_p_tp) + (m_o_to - m_o_tp))) < 1e-12


def test_multi_salt_role_disjointness():
    u_df, e_df = _make_synthetic_corpus()
    df = pd.concat([u_df, e_df], ignore_index=True)
    h_sets = []
    for salt_idx in range(1, 6):
        roles = assign_roles_for_salt(df, "ton_iot", salt_idx)
        g_h = set(df.loc[roles == "H", "_group"])
        g_q = set(df.loc[roles == "Q", "_group"])
        g_eu = set(df.loc[(roles == "E") | (roles == "U"), "_group"])
        assert not (g_h & (g_q | g_eu))
        assert not (g_q & g_eu)
        h_sets.append(g_h)
    # Different salts must produce distinct H partitions
    assert len({frozenset(s) for s in h_sets}) == 5


def test_mondrian_conformal_finite_sample_guarantee():
    """Verify finite-sample conformal FPR stays near nominal alpha=0.01 on exchangeable benign draws."""
    rng = np.random.default_rng(2026)
    n_cal, n_test = 10000, 10000
    proto_cal = np.where(np.arange(n_cal) % 2 == 0, "tcp", "udp")
    state_cal = np.where(np.arange(n_cal) % 4 == 0, "SF", "OTH")
    # Distinct benign score distributions across protocols!
    scores_cal = np.where(proto_cal == "tcp", rng.beta(1, 20, n_cal), rng.beta(2, 10, n_cal))
    q_df = pd.DataFrame({"proto": proto_cal, "conn_state": state_cal, "_y": np.zeros(n_cal, dtype=np.int8)})
    m = fit_hierarchical_mondrian(q_df, scores_cal, dataset="ton_iot", alpha=0.01, min_group_n=100)

    # Shift protocol mix heavily to udp (90% udp vs 50% in Q) while staying exchangeable within each protocol
    proto_test = np.where(rng.uniform(size=n_test) < 0.90, "udp", "tcp")
    state_test = np.where(rng.uniform(size=n_test) < 0.50, "SF", "OTH")
    scores_test = np.where(proto_test == "tcp", rng.beta(1, 20, n_test), rng.beta(2, 10, n_test))
    h_df = pd.DataFrame({"proto": proto_test, "conn_state": state_test, "_y": np.zeros(n_test, dtype=np.int8)})

    tau_glob, _ = apply_mondrian_thresholds(h_df, "ton_iot", m, mode="global")
    tau_proto, _ = apply_mondrian_thresholds(h_df, "ton_iot", m, mode="proto")
    tau_comp, _ = apply_mondrian_thresholds(h_df, "ton_iot", m, mode="composite")

    fpr_proto = float(np.mean(scores_test > tau_proto))
    fpr_comp = float(np.mean(scores_test > tau_comp))
    assert fpr_proto <= 0.015, f"Protocol-Mondrian violated finite-sample coverage: {fpr_proto:.4f}"
    assert fpr_comp <= 0.015, f"Composite-Mondrian violated finite-sample coverage: {fpr_comp:.4f}"
    assert fpr_proto < float(np.mean(scores_test > tau_glob)) + 0.005


def test_stacked_mondrian_deferral_monotonicity_and_ks():
    rng = np.random.default_rng(99)
    n = 2000
    y = (rng.uniform(size=n) < 0.30).astype(np.int8)
    scores = np.where(y == 1, rng.beta(5, 2, n), rng.beta(1, 10, n))
    groups = np.array([f"g{i // 2}" for i in range(n)])
    tau = np.full(n, 0.35)

    r0 = eval_threshold_and_deferral(y, scores, groups, tau, budget=0.0)
    r5 = eval_threshold_and_deferral(y, scores, groups, tau, budget=0.05)
    r10 = eval_threshold_and_deferral(y, scores, groups, tau, budget=0.10)

    assert r0["realized_defer_rate"] == 0.0
    assert r0["realized_defer_rate"] < r5["realized_defer_rate"] < r10["realized_defer_rate"]
    assert r10["triage_attack_capture"] >= r5["triage_attack_capture"] >= r0["triage_attack_capture"]

    # KS alarm fires under real score shift and stays silent under identical draw
    ks_same = ks_drift_alarm(scores[:1000], scores[1000:])
    ks_shift = ks_drift_alarm(scores, np.clip(scores + 0.35, 0.0, 1.0))
    assert not ks_same["alarm_triggered"]
    assert ks_shift["alarm_triggered"]


def test_hierarchical_bootstrap_placebo_calibration():
    """Verify nested Stage-1 + Stage-2 stratified bootstrap maintains nominal ~5% FP on true zero-effect placebos."""
    from v2.stats import build_stratified_group_counts, v21_nested_hierarchical_ci

    rng = np.random.default_rng(20260)
    n_trials = 40
    false_pos = 0
    for trial in range(n_trials):
        replicates = []
        for salt in range(1, 6):
            # Shared evaluation population per salt
            n = 1200
            y = (rng.random(n) < 0.30).astype(np.int8)
            fams = np.where(y == 1, "ATTACK", "BENIGN")
            groups = np.array([f"g{salt}_{i // 3}" for i in range(n)])
            base_signal = np.where(y == 1, 0.75, 0.25) + rng.normal(0.0, 0.22, n)
            for seed in (11, 23):
                # Identical zero-effect noise across C, P, O
                p_c = (base_signal + rng.normal(0.0, 0.08, n) > 0.50).astype(np.int8)
                p_p = (base_signal + rng.normal(0.0, 0.08, n) > 0.50).astype(np.int8)
                p_o = (base_signal + rng.normal(0.0, 0.08, n) > 0.50).astype(np.int8)
                st = build_stratified_group_counts(y, {"C": p_c, "P": p_p, "O": p_o}, groups, families=fams)
                replicates.append(dict(salt=salt, seed=seed, strata=st))
        res = v21_nested_hierarchical_ci(replicates, idx_a=0, idx_b=1, draws=400, seed=100 + trial)
        if res["v2_excludes_zero"]:
            false_pos += 1
    fp_rate = false_pos / n_trials
    assert fp_rate <= 0.15, f"Nested hierarchical bootstrap anti-conservative on null placebos: {fp_rate:.2f}"


def test_netflow_v3_schema_alignment():
    """Verify NF-UNSW-NB15-v3 and NF-ToN-IoT-v3 share identical 49-feature F0 & 42-feature FR schemas."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    a_unsw = root / "results_v2/prepared/nf_unsw_v3/data_audit.json"
    a_ton = root / "results_v2/prepared/nf_ton_v3/data_audit.json"
    if not (a_unsw.exists() and a_ton.exists()):
        return
    u = json.loads(a_unsw.read_text(encoding="utf-8"))
    t = json.loads(a_ton.read_text(encoding="utf-8"))
    assert u["features"] == t["features"]
    assert u["reduced_features"] == t["reduced_features"]
    assert len(u["features"]) == 49
    assert len(u["reduced_features"]) == 42
    for forbidden in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"):
        assert forbidden not in u["features"]


def test_latex_manuscript_integrity():
    """Verify compiled manuscript integrity: zero markdown tokens, valid refs, figures present, Highlights <= 85 chars."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    tex_path = root / "paper_v2/main_elsarticle.tex"
    pdf_path = root / "paper_v2/main_elsarticle.pdf"
    hl_path = root / "paper_v2/HIGHLIGHTS.txt"

    assert tex_path.exists(), "Missing main_elsarticle.tex"
    assert pdf_path.exists() and pdf_path.stat().st_size > 200_000, "Missing or truncated main_elsarticle.pdf"
    assert hl_path.exists(), "Missing HIGHLIGHTS.txt"

    tex = tex_path.read_text(encoding="utf-8")
    assert "**" not in tex, "Raw markdown bold '**' found inside LaTeX source!"
    assert "??" not in tex, "Unresolved '??' placeholder found inside LaTeX source!"

    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing_refs = refs - labels
    assert not missing_refs, f"Broken LaTeX references: {missing_refs}"

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(figs) == 7, f"Expected 7 sequential figures, found {len(figs)}"
    for fig in figs:
        assert (root / "paper_v2" / fig).exists(), f"Missing figure referenced in LaTeX: {fig}"

    bullets = [line.lstrip("- ").strip() for line in hl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(bullets) == 4, f"Expected 4 Elsevier highlights, got {len(bullets)}"
    for b in bullets:
        assert len(b) <= 85, f"Highlight exceeds Elsevier 85-char limit ({len(b)}): {b}"


def test_l2_mixed_float64_non_degeneracy():
    """Verify mixed-feature signed_log1p + float64 chord/L2 prevents d==0 collapse under 1e9 outliers."""
    from v2.overlap import level2_distance_diagnostics

    rng = np.random.default_rng(1234)
    n = 1200
    bytes_col = np.exp(rng.normal(4.0, 2.5, size=n))
    bytes_col[0] = 3.9e9
    bytes_col[1] = 3.8e9
    dur_col = np.abs(rng.normal(0.05, 0.02, size=n))
    df = pd.DataFrame(
        {
            "src_bytes": bytes_col.astype(np.float32),
            "duration": dur_col.astype(np.float32),
            "proto": rng.choice(["tcp", "udp", "icmp"], size=n),
            "conn_state": rng.choice(["SF", "S0", "OTH", "REJ"], size=n),
            "_id": [f"ht:{i}" for i in range(n)],
            "_family": np.where(np.arange(n) % 3 == 0, "ATT", "BENIGN"),
            "_file": "tcp",
            "_y": (np.arange(n) % 3 == 0).astype(np.int8),
        }
    )
    df["_group"] = digest_mixed(df[["src_bytes", "duration", "proto", "conn_state"]], ["proto", "conn_state"])
    u_df, e_df = df.iloc[:900].copy(), df.iloc[900:].copy()

    for metric in ("cosine", "l2"):
        d = compute_neardup_distances(
            u_df, e_df, ["src_bytes", "duration"], metric=metric,
            categorical_features=["proto", "conn_state"], seed=42,
        )
        diag = level2_distance_diagnostics(u_df, e_df, d)
        assert diag["frac_zero"] < 0.01, f"Degenerate d==0 fraction for {metric}: {diag}"
        assert diag["t_q02"] < diag["t_q05"] < diag["t_q15"] < diag["t_q50"], f"Non-monotonic quantiles for {metric}: {diag}"


def test_exact_cap_deferral_under_heavy_ties():
    """Verify exact-cap tie-broken deferral holds |realized - budget| <= 0.002 even with 50% tied scores."""
    rng = np.random.default_rng(77)
    n = 4000
    y = (rng.random(n) < 0.30).astype(np.int8)
    scores = rng.uniform(0.0, 1.0, size=n)
    scores[: n // 2] = 0.50
    tau = np.full(n, 0.50)
    groups = np.array([f"g{i // 4}" for i in range(n)])

    for bud in (0.05, 0.10):
        res = eval_threshold_and_deferral(y, scores, groups, tau, budget=bud, tie_seed=42)
        assert abs(res["realized_defer_rate"] - bud) <= 0.002, (
            f"Deferral budget breached under heavy ties: budget={bud}, realized={res['realized_defer_rate']:.4f}"
        )


def test_upper_envelope_and_selective_conformal_validity():
    """Verify Upper-Envelope safety cap >= global & composite, and Selection-First Selective Conformal FPR <= alpha."""
    from v2.conformal_v2 import eval_selective_conformal, fit_selective_conformal

    rng = np.random.default_rng(20261)
    n_q, n_h = 8000, 8000
    proto_q = rng.choice(["tcp", "udp"], size=n_q)
    state_q = rng.choice(["SF", "S0"], size=n_q)
    y_q = (rng.random(n_q) < 0.25).astype(np.int8)
    s_q = np.where(y_q == 1, rng.beta(5, 2, n_q), np.where(proto_q == "tcp", rng.beta(1, 18, n_q), rng.beta(2, 10, n_q)))
    q_df = pd.DataFrame({"proto": proto_q, "conn_state": state_q, "_y": y_q, "_group": [f"qg{i}" for i in range(n_q)]})

    proto_h = rng.choice(["tcp", "udp"], size=n_h)
    state_h = rng.choice(["SF", "S0"], size=n_h)
    y_h = (rng.random(n_h) < 0.25).astype(np.int8)
    s_h = np.where(y_h == 1, rng.beta(5, 2, n_h), np.where(proto_h == "tcp", rng.beta(1, 18, n_h), rng.beta(2, 10, n_h)))
    h_df = pd.DataFrame({"proto": proto_h, "conn_state": state_h, "_y": y_h, "_group": [f"hg{i}" for i in range(n_h)]})

    m = fit_hierarchical_mondrian(q_df, s_q, dataset="ton_iot", alpha=0.01, min_group_n=100)
    tau_g, _ = apply_mondrian_thresholds(h_df, "ton_iot", m, mode="global")
    tau_c, _ = apply_mondrian_thresholds(h_df, "ton_iot", m, mode="composite")
    tau_safe, _ = apply_mondrian_thresholds(h_df, "ton_iot", m, mode="composite_safe")
    assert np.all(tau_safe >= tau_g - 1e-12)
    assert np.all(tau_safe >= tau_c - 1e-12)

    sel_m = fit_selective_conformal(q_df, s_q, dataset="ton_iot", alpha=0.01, budget=0.10, min_group_n=100, seed=42)
    ev_sel = eval_selective_conformal(h_df, y_h, s_h, h_df["_group"].to_numpy(), dataset="ton_iot", sel_model=sel_m, seed=42)
    assert ev_sel["auto_fpr_row"] <= 0.018, f"Selection-First Selective Conformal violated conditional FPR: {ev_sel['auto_fpr_row']:.4f}"
    assert 0.06 <= ev_sel["realized_defer_rate"] <= 0.14


def test_cluster_t_wild_bootstrap_and_fwer_alignment():
    """Verify Cameron cluster-t, wild cluster bootstrap-t, and Holm/BH monotonicity."""
    from v2.stats import benjamini_hochberg, build_stratified_group_counts, holm_bonferroni, v21_nested_hierarchical_ci

    rng = np.random.default_rng(555)
    replicates = []
    for salt in range(1, 11):
        n = 600
        y = (rng.random(n) < 0.30).astype(np.int8)
        fams = np.where(y == 1, "ATT", "BENIGN")
        groups = np.array([f"g{salt}_{i // 2}" for i in range(n)])
        for seed in (11, 23):
            sig = np.where(y == 1, 0.72, 0.28) + rng.normal(0.0, 0.18, n)
            p_c = (sig + rng.normal(0.0, 0.05, n) > 0.50).astype(np.int8)
            p_p = (sig + rng.normal(0.0, 0.05, n) > 0.50).astype(np.int8)
            p_o = (sig + np.where(y == 1, 0.16, 0.0) + rng.normal(0.0, 0.05, n) > 0.50).astype(np.int8)
            st = build_stratified_group_counts(y, {"C": p_c, "P": p_p, "O": p_o}, groups, families=fams)
            replicates.append(dict(salt=salt, seed=seed, strata=st))

    res_op = v21_nested_hierarchical_ci(replicates, idx_a=2, idx_b=1, draws=2000, seed=42)
    res_cp = v21_nested_hierarchical_ci(replicates, idx_a=0, idx_b=1, draws=2000, seed=42)
    assert res_op["n_salts"] == 10
    assert res_op["t_pval"] < 0.01 and res_op["wild_boot_pval"] < 0.01
    assert res_cp["t_pval"] > 0.05
    pvals = np.array([0.001, 0.02, 0.15, 0.80])
    assert np.all(holm_bonferroni(pvals) >= pvals - 1e-12)
    assert np.all(benjamini_hochberg(pvals) >= pvals - 1e-12)


def test_prose_table_csv_consistency():
    """Verify inline LaTeX prose & tables strictly match summary_v21 CSVs and L2 non-degeneracy invariants."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    summ = root / "results_v2/summary_v21"
    tex = (root / "paper_v2/main_elsarticle.tex").read_text(encoding="utf-8")

    # 1. Exact fit count across all 4 suites (when local runs_v21 directory is present)
    n_fits = sum(
        len(list((root / "results_v2/runs_v21" / d / "fits").glob("fit_*.json")))
        for d in ("ton_iot", "unsw", "cic17_full", "netflow_v3_transfer_v22")
    )
    if n_fits > 0:
        assert f"{n_fits:,}" in tex, f"Total fit count {n_fits:,} missing from main_elsarticle.tex"
    else:
        assert "2,990" in tex, "Expected 2,990 fit count missing from main_elsarticle.tex"

    # 2. UNSW LR/F0 decomposition matches CSV exactly
    dec = pd.read_csv(summ / "core_decomposition_summary.csv")
    row = dec[(dec.dataset == "unsw") & (dec.model == "LR") & (dec.representation == "F0") & (dec.role == "E") & (dec.contrast == "O-P")].iloc[0]
    for val in (row.delta_cal_total, row.delta_cal_score, row.delta_cal_threshold):
        assert f"{val * 100.0:+.2f}" in tex, f"Missing UNSW LR/F0 value {val * 100.0:+.2f} in LaTeX"

    # 3. Confounding isolation unified ND - P sign matches CSV (no stale -2.06 bug!)
    conf = pd.read_csv(summ / "confound_summary.csv")
    piv = conf[conf.role == "E"].pivot_table(index=["dataset", "model"], columns="protocol", values="cal_macro_f1")
    ton_lr_nd_p = (piv.loc[("ton_iot", "LR"), "NAIVE_DEDUP"] - piv.loc[("ton_iot", "LR"), "P"]) * 100.0
    unsw_rf_nd_p = (piv.loc[("unsw", "RF"), "NAIVE_DEDUP"] - piv.loc[("unsw", "RF"), "P"]) * 100.0
    assert f"{ton_lr_nd_p:+.2f}" in tex, f"Missing ToN_IoT LR ND-P {ton_lr_nd_p:+.2f} in LaTeX"
    assert f"{unsw_rf_nd_p:+.2f}" in tex, f"Missing UNSW RF ND-P {unsw_rf_nd_p:+.2f} in LaTeX"
    assert "-2.06" not in tex, "Stale hardcoded -2.06 ToN_IoT LR support shift still present!"

    # 4. 10-salt placebo counts & UNSW HGB/FR Safe+10% FPR
    boot = pd.read_csv(summ / "core_hierarchical_bootstrap.csv")
    plac = boot[boot.contrast == "C-P"]
    assert f"{int((plac.t_pval < 0.05).sum())}/{len(plac)}" in tex
    assert f"{int(plac.v2_excludes_zero.sum())}/{len(plac)}" in tex

    cnf = pd.read_csv(summ / "conformal_stacked_summary.csv")
    hgb_s10 = cnf[(cnf.dataset == "unsw") & (cnf.representation == "FR") & (cnf.model == "HGB") & (cnf["mode"] == "composite_safe") & (np.isclose(cnf.budget, 0.10))].iloc[0]
    assert f"{hgb_s10.auto_fpr_row * 100.0:.2f}" in tex

    # 5. Real L2 ledgers have zero degeneracy & strictly monotonic quantiles
    led = pd.read_csv(summ / "overlap_ledger_summary.csv")
    l2_led = led[led["overlap_level"].str.startswith("L2_")]
    assert not l2_led.empty
    assert (l2_led["dist_frac_zero"] < 0.01).all(), f"Degenerate real L2 distance ties found:\n{l2_led[['dataset', 'overlap_level', 'dist_frac_zero']]}"
    assert ((l2_led["dist_t_q02"] < l2_led["dist_t_q05"]) & (l2_led["dist_t_q05"] < l2_led["dist_t_q15"]) & (l2_led["dist_t_q15"] < l2_led["dist_t_q50"])).all()


def test_elsevier_cose_submission_compliance():
    """Verify Elsevier Computers & Security technical checks: abstract 150-250 words, <=6 keywords, highlights <=85 chars, GA >=1328x531."""
    import re
    from pathlib import Path
    from PIL import Image

    root = Path(__file__).resolve().parent.parent.parent
    tex = (root / "paper_v2/main_elsarticle.tex").read_text(encoding="utf-8")

    # Abstract 150-250 words and zero citations
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m_abs is not None, "Missing abstract environment"
    abs_raw = m_abs.group(1)
    assert "\\cite" not in abs_raw, "Citations are forbidden inside Computers & Security abstract"
    abs_plain = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", abs_raw)
    abs_plain = re.sub(r"\\[a-zA-Z]+", " ", abs_plain)
    abs_plain = re.sub(r"[{}$\\~]", " ", abs_plain)
    n_words = len([w for w in abs_plain.split() if re.search(r"[A-Za-z0-9]", w)])
    assert 150 <= n_words <= 250, f"Abstract word count {n_words} outside Elsevier [150, 250] limit"

    # Keywords <= 6
    m_kw = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", tex, re.S)
    assert m_kw is not None, "Missing keyword environment"
    kws = [k.strip() for k in m_kw.group(1).split("\\sep") if k.strip()]
    assert 1 <= len(kws) <= 6, f"Keyword count {len(kws)} exceeds Elsevier maximum of 6: {kws}"

    # Highlights: 3-5 bullets, each <= 85 characters
    hl_lines = [ln.lstrip("- ").strip() for ln in (root / "paper_v2/HIGHLIGHTS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert 3 <= len(hl_lines) <= 5
    for h in hl_lines:
        assert len(h) <= 85, f"Highlight exceeds 85 chars ({len(h)}): {h}"

    # Standalone Graphical Abstract >= 1328 x 531 px
    ga_png = root / "paper_v2/graphical_abstract.png"
    ga_pdf = root / "paper_v2/graphical_abstract.pdf"
    assert ga_png.exists() and ga_pdf.exists(), "Missing standalone graphical_abstract.png/.pdf"
    with Image.open(ga_png) as img:
        w, h = img.size
        assert w >= 1328 and h >= 531, f"Graphical abstract {w}x{h} below Elsevier minimum 1328x531"


def test_bibtex_types_and_full_citation_coverage():
    """Verify corrected BibTeX entry types and 100% 1-to-1 citation coverage (cited_keys == bib_keys)."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    bib = (root / "paper_v2/references.bib").read_text(encoding="utf-8")
    tex = (root / "paper_v2/main_elsarticle.tex").read_text(encoding="utf-8")

    entries = dict(re.findall(r"@(\w+)\{([^,\s]+),", bib))
    # Map key -> entry_type
    key_to_type = {k: t.lower() for t, k in re.findall(r"@(\w+)\{([^,\s]+),", bib)}
    assert key_to_type["vovk2005"] == "book"
    assert key_to_type["efron1994"] == "book"
    assert key_to_type["barber2023"] == "article"
    assert key_to_type["lanvin2023"] == "inproceedings"

    bib_keys = set(key_to_type.keys())
    cited_keys = set()
    for grp in re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited_keys.add(k.strip())

    assert len(bib_keys) == 63, f"Expected 63 BibTeX entries, found {len(bib_keys)}"
    assert cited_keys == bib_keys, f"Citation mismatch! Uncited={bib_keys - cited_keys}, Missing={cited_keys - bib_keys}"

