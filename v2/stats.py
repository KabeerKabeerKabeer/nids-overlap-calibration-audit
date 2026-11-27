"""Hierarchical Block Bootstrap, Cameron-Gelbach-Miller (2008) Studentized Cluster-t &
Rademacher Wild Cluster Bootstrap-t, Three-Level ANOVA Variance Decomposition,
Strict TOST Practical Equivalence, Holm-Bonferroni FWER, and BH-FDR for v2.2.
"""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


NPZ_RE = re.compile(r"^(?P<model>[A-Z0-9]+)_(?P<rep>[A-Z0-9]+)_(?P<arm>[CPO])_(?P<seed>\d+)_(?P<role>[EH])\.npz$")


def f1_from_counts(c: np.ndarray) -> np.ndarray:
    tn, fp, fn, tp = np.moveaxis(c, -1, 0)
    d0 = 2 * tn + fp + fn
    d1 = 2 * tp + fp + fn
    f0 = np.divide(2 * tn, d0, out=np.zeros_like(tn, dtype=float), where=d0 != 0)
    f1 = np.divide(2 * tp, d1, out=np.zeros_like(tp, dtype=float), where=d1 != 0)
    return 0.5 * (f0 + f1)


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(n, dtype=float)
    out[order] = q
    return np.clip(out, 0.0, 1.0)


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    prev = 0.0
    for i in range(n):
        val = max(prev, ranked[i] * (n - i))
        adj[i] = val
        prev = val
    out = np.empty(n, dtype=float)
    out[order] = adj
    return np.clip(out, 0.0, 1.0)


def build_stratified_group_counts(
    y: np.ndarray,
    arm_preds: dict[str, np.ndarray],
    groups: np.ndarray,
    families: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Build list of per-stratum count arrays, each of shape (n_groups_in_stratum, 3_arms[C,P,O], 4_cells)."""
    arms = ("C", "P", "O")
    y_i = np.asarray(y, dtype=np.int8)
    g_arr = np.asarray(groups)
    f_arr = np.full(len(y_i), "__ALL__", dtype=object) if families is None else np.asarray(families)

    strata: list[np.ndarray] = []
    for fam in np.unique(f_arr):
        mask = f_arr == fam
        sub_g = g_arr[mask]
        gidx, uniq = pd.factorize(sub_g, sort=True)
        n_g = len(uniq)
        if n_g == 0:
            continue
        sub_y = y_i[mask].astype(int)
        arm_cnts = []
        for a in arms:
            pred = np.asarray(arm_preds[a][mask], dtype=int)
            cell = sub_y * 2 + pred
            cnt = np.zeros((n_g, 4), dtype=np.int64)
            np.add.at(cnt, (gidx, cell), 1)
            arm_cnts.append(cnt)
        strata.append(np.stack(arm_cnts, axis=1))
    return strata


def v21_nested_hierarchical_ci(
    replicates: list[dict],
    idx_a: int,
    idx_b: int,
    draws: int = 10000,
    seed: int = 2026,
) -> dict[str, float]:
    """Variance-decomposed two-stage hierarchical block bootstrap + Cameron-Gelbach-Miller (2008)
    studentized cluster-t (df = S - 1) & Rademacher wild cluster bootstrap-t across (salt, seed) replicates.
    """
    m_reps = len(replicates)
    rng = np.random.default_rng(seed)

    per_rep_draws = np.empty((m_reps, draws), dtype=float)
    point_deltas = np.empty(m_reps, dtype=float)
    eval_vars = np.empty(m_reps, dtype=float)

    for r, rep in enumerate(replicates):
        strata = rep["strata"]
        tot = np.zeros((2, 4), dtype=np.float64)
        for st in strata:
            tot += st[:, [idx_a, idx_b], :].sum(axis=0)
        f1_pt = f1_from_counts(tot)
        point_deltas[r] = float(f1_pt[0] - f1_pt[1])

        boot_totals = np.zeros((draws, 2, 4), dtype=np.float64)
        for st in strata:
            pair = st[:, [idx_a, idx_b], :]
            g = pair.shape[0]
            flat, mult = np.unique(pair.reshape(g, -1), axis=0, return_counts=True)
            flat = flat.astype(np.float64)
            prob = mult / g
            for start in range(0, draws, 1000):
                k = min(1000, draws - start)
                w = rng.multinomial(g, prob, size=k)
                boot_totals[start : start + k] += (w @ flat).reshape(k, 2, 4)

        f1_b = f1_from_counts(boot_totals)
        d_b = f1_b[:, 0] - f1_b[:, 1]
        per_rep_draws[r] = d_b
        eval_vars[r] = float(np.var(d_b, ddof=1))

    salt_to_indices: dict[int, list[int]] = {}
    for r, rep in enumerate(replicates):
        salt_to_indices.setdefault(int(rep["salt"]), []).append(r)
    unique_salts = sorted(salt_to_indices.keys())
    n_salts = len(unique_salts)

    draw_idx = np.arange(draws)
    if n_salts >= 2:
        k_sizes = [len(salt_to_indices[s]) for s in unique_salts]
        if len(set(k_sizes)) == 1:
            k_m = k_sizes[0]
            grid = np.empty((n_salts, k_m, draws), dtype=float)
            for si, s in enumerate(unique_salts):
                for ki, r_idx in enumerate(salt_to_indices[s]):
                    grid[si, ki] = per_rep_draws[r_idx]
            salt_pick = rng.integers(0, n_salts, size=(draws, n_salts, 1))
            seed_pick = rng.integers(0, k_m, size=(draws, n_salts, k_m)) if k_m > 1 else np.zeros((draws, n_salts, 1), dtype=int)
            boot_means = grid[salt_pick, seed_pick, draw_idx[:, None, None]].mean(axis=(1, 2))
        else:
            boot_means = np.zeros(draws, dtype=float)
            salt_pick = rng.integers(0, n_salts, size=(draws, n_salts))
            for b in range(draws):
                acc = 0.0
                cnt = 0
                for s_pos in salt_pick[b]:
                    members = salt_to_indices[unique_salts[s_pos]]
                    k_m = len(members)
                    picked = rng.integers(0, k_m, size=k_m) if k_m > 1 else [0]
                    for idx_m in picked:
                        acc += per_rep_draws[members[idx_m], b]
                    cnt += k_m
                boot_means[b] = acc / max(1, cnt)
    else:
        rep_idx = rng.integers(0, m_reps, size=(draws, m_reps))
        boot_means = per_rep_draws[rep_idx, draw_idx[:, None]].mean(axis=1)

    ci95_lo, ci95_hi = np.quantile(boot_means, [0.025, 0.975])
    ci90_lo, ci90_hi = np.quantile(boot_means, [0.05, 0.95])
    point_mean = float(point_deltas.mean())

    p_le = (int(np.sum(boot_means <= 0.0)) + 1) / (draws + 1)
    p_ge = (int(np.sum(boot_means >= 0.0)) + 1) / (draws + 1)
    boot_pval = float(min(1.0, 2.0 * min(p_le, p_ge)))

    # Three-level ANOVA SD decomposition + salt-level robust summaries
    sigma_eval = float(np.sqrt(np.mean(eval_vars)))
    within_vars = []
    salt_means_list = []
    k_per_salt = []
    for s in unique_salts:
        vals = point_deltas[salt_to_indices[s]]
        salt_means_list.append(float(np.mean(vals)))
        k_per_salt.append(len(vals))
        if len(vals) >= 2:
            within_vars.append(float(np.var(vals, ddof=1)))
    salt_means = np.asarray(salt_means_list, dtype=np.float64)
    delta_median = float(np.median(salt_means))
    delta_iqr_lo, delta_iqr_hi = [float(x) for x in np.quantile(salt_means, [0.25, 0.75])]

    var_seed = float(np.mean(within_vars)) if within_vars else 0.0
    sigma_seed = float(np.sqrt(max(0.0, var_seed)))

    # Small-sample cluster-t (Cameron, Gelbach & Miller, 2008) & Rademacher wild cluster bootstrap-t
    if n_salts >= 2:
        k_bar = float(np.mean(k_per_salt))
        var_salt_raw = float(np.var(salt_means, ddof=1))
        sigma_salt = float(np.sqrt(max(0.0, var_salt_raw - var_seed / max(1.0, k_bar))))
        df_t = n_salts - 1
        # Total variance of grand mean includes between-salt variance/S plus small evaluation floor
        se_cluster = float(np.sqrt(max(var_salt_raw / n_salts, 0.0) + (sigma_eval ** 2) / max(1.0, m_reps)))
        t_crit_95 = float(student_t.ppf(0.975, df=df_t))
        t_crit_90 = float(student_t.ppf(0.950, df=df_t))
        t_ci95_lo = point_mean - t_crit_95 * se_cluster
        t_ci95_hi = point_mean + t_crit_95 * se_cluster
        t_ci90_lo = point_mean - t_crit_90 * se_cluster
        t_ci90_hi = point_mean + t_crit_90 * se_cluster
        if se_cluster > 1e-15:
            t_obs = abs(point_mean) / se_cluster
            t_pval = float(2.0 * student_t.sf(t_obs, df=df_t))
            # Rademacher wild cluster bootstrap-t over centered salt residuals
            resid = salt_means - point_mean
            signs = rng.choice(np.array([-1.0, 1.0]), size=(draws, n_salts))
            w_samp = signs * resid[None, :]
            w_mean = w_samp.mean(axis=1)
            w_var = np.var(w_samp, axis=1, ddof=1)
            w_se = np.sqrt(w_var / n_salts + (sigma_eval ** 2) / max(1.0, m_reps))
            w_t = np.divide(np.abs(w_mean), w_se, out=np.zeros(draws), where=w_se > 1e-15)
            wild_boot_pval = float((int(np.sum(w_t >= t_obs)) + 1) / (draws + 1))
        else:
            t_obs = 0.0
            t_pval = 1.0
            wild_boot_pval = 1.0
    else:
        sigma_salt = 0.0
        se_cluster = float(np.std(boot_means, ddof=1))
        t_ci95_lo, t_ci95_hi = float(ci95_lo), float(ci95_hi)
        t_ci90_lo, t_ci90_hi = float(ci90_lo), float(ci90_hi)
        t_pval = boot_pval
        wild_boot_pval = boot_pval

    # Strict TOST requires BOTH nested bootstrap 90% CI AND small-sample cluster-t 90% CI inside [-delta, +delta]
    tost_050 = bool((ci90_lo > -0.005) and (ci90_hi < 0.005) and (t_ci90_lo > -0.005) and (t_ci90_hi < 0.005))
    tost_100 = bool((ci90_lo > -0.010) and (ci90_hi < 0.010) and (t_ci90_lo > -0.010) and (t_ci90_hi < 0.010))
    tost_025 = bool((ci90_lo > -0.0025) and (ci90_hi < 0.0025) and (t_ci90_lo > -0.0025) and (t_ci90_hi < 0.0025))

    return dict(
        n_replicates=m_reps,
        n_salts=n_salts,
        delta_mean=point_mean,
        delta_median=delta_median,
        delta_iqr_low=delta_iqr_lo,
        delta_iqr_high=delta_iqr_hi,
        rep_min=float(point_deltas.min()),
        rep_max=float(point_deltas.max()),
        rep_sd=float(point_deltas.std(ddof=1)) if m_reps > 1 else 0.0,
        sigma_salt=sigma_salt,
        sigma_seed=sigma_seed,
        sigma_eval=sigma_eval,
        boot_se=float(np.std(boot_means, ddof=1)),
        cluster_se=se_cluster,
        v2_ci95_low=float(ci95_lo),
        v2_ci95_high=float(ci95_hi),
        v2_ci90_low=float(ci90_lo),
        v2_ci90_high=float(ci90_hi),
        t_ci95_low=float(t_ci95_lo),
        t_ci95_high=float(t_ci95_hi),
        t_ci90_low=float(t_ci90_lo),
        t_ci90_high=float(t_ci90_hi),
        boot_pval=boot_pval,
        t_pval=t_pval,
        wild_boot_pval=wild_boot_pval,
        v2_excludes_zero=bool((ci95_lo > 0.0) or (ci95_hi < 0.0)),
        t_excludes_zero=bool((t_ci95_lo > 0.0) or (t_ci95_hi < 0.0)),
        tost_equiv_050pp=tost_050,
        tost_equiv_100pp=tost_100,
        tost_equiv_025pp=tost_025,
    )


# Alias for v2.2
v22_cluster_hierarchical_ci = v21_nested_hierarchical_ci


# --- Backward-compatible v1/v2.0 helpers ---
def load_split_group_counts(split_dir: Path, model: str, rep: str, role: str) -> list[tuple[int, np.ndarray, np.ndarray]]:
    manifest = pd.read_csv(split_dir / "partition_manifest.csv.gz", keep_default_na=False)
    sub = manifest.loc[manifest["_role"].eq(role)]
    group_index, unique = pd.factorize(sub["_group"], sort=True)
    n_groups = len(unique)
    pred_dir = split_dir / "predictions"
    seeds = sorted({int(m.group("seed")) for p in pred_dir.glob(f"{model}_{rep}_P_*_{role}.npz") if (m := NPZ_RE.match(p.name))})
    out = []
    for seed in seeds:
        arm_arrays = []
        for arm in ("C", "P", "O"):
            z = np.load(pred_dir / f"{model}_{rep}_{arm}_{seed}_{role}.npz")
            assert np.array_equal(z["row_index"], sub.index.to_numpy())
            cell = z["y"].astype(int) * 2 + (z["score"] > float(z["threshold"])).astype(int)
            counts = np.zeros((n_groups, 4), dtype=np.int64)
            np.add.at(counts, (group_index, cell), 1)
            arm_arrays.append(counts)
        out.append((seed, np.stack(arm_arrays, axis=1), n_groups))
    return out


def v1_single_stage_ci(rep_counts: list[np.ndarray], idx_a: int, idx_b: int, draws: int = 5000, seed: int = 718) -> tuple[float, float]:
    stacked = np.stack([rc[:, [idx_a, idx_b], :] for rc in rep_counts], axis=2)
    g = stacked.shape[0]
    flat, mult = np.unique(stacked.reshape(g, -1), axis=0, return_counts=True)
    flat = flat.astype(float)
    prob = mult / g
    rng = np.random.default_rng(seed)
    vals = np.empty(draws, dtype=float)
    for start in range(0, draws, 250):
        m = min(250, draws - start)
        w = rng.multinomial(g, prob, size=m)
        summed = (w @ flat).reshape(m, 2, len(rep_counts), 4)
        f1 = f1_from_counts(summed)
        vals[start : start + m] = (f1[:, 0, :] - f1[:, 1, :]).mean(axis=1)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def v2_two_stage_hierarchical_ci(rep_list: list[np.ndarray], idx_a: int, idx_b: int, draws: int = 5000, seed: int = 2026) -> dict[str, float]:
    replicates = [{"salt": 1, "seed": i, "strata": [rc]} for i, rc in enumerate(rep_list)]
    return v21_nested_hierarchical_ci(replicates, idx_a, idx_b, draws=draws, seed=seed)
