"""Three-Level Overlap Hierarchy for v2.2 NIDS Audits (Zero-Contamination & Cancellation-Free).

Upgrades v2.1 -> v2.2:
  - Level 2 (L2_neardup): Mixed-feature variance-stabilized float64 distance engine:
      * Applies signed_log1p(x) = sign(x)*log1p(|x|) + median imputation + StandardScaler
        to numeric FR columns, concatenated with OneHotEncoder(max_categories=32) on
        categorical FR columns (fit on a deterministic random sample of U + E anchors —
        zero file-order prefix bias, zero evaluation labels accessed).
      * Computes fast float64 BLAS DGEMM candidate shortlist + exact top-k (k=8) float64
        refinement using exact ||u - e||_2 (Euclidean) and exact chord distance
        1 - cos(u, e) = 0.5 * ||u_unit - e_unit||_2^2 (Cosine), eliminating catastrophic
        float32 cancellation down to 1e-16!
      * Asserts strict non-degeneracy (t_far > t_near) on every call to level2_neardup_masks.
  - Level 1 (L1_exact):      Exact BLAKE2b-128 canonical FR hash match.
  - Level 3a (L3a_host):     Strictly non-exact shared (Src IP, Dst IP) host-pair block.
  - Level 3b (L3b_temporal): Strictly non-exact shared 60-second capture time-block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Variance-stabilizing heavy-tail transform preserving sign and zero."""
    return np.sign(x) * np.log1p(np.abs(x))


def level1_exact_mask(u_df: pd.DataFrame, e_df: pd.DataFrame) -> np.ndarray:
    """Boolean mask on u_df: True iff row shares exact FR canonical hash with e_df."""
    e_groups = set(e_df["_group"])
    return u_df["_group"].isin(e_groups).to_numpy(dtype=bool)


def compute_neardup_distances(
    u_df: pd.DataFrame,
    e_df: pd.DataFrame,
    numeric_features: list[str],
    metric: str = "cosine",
    max_e_anchors: int = 15000,
    chunk_size: int = 2048,
    seed: int = 42,
    categorical_features: list[str] | None = None,
    k_refine: int = 8,
) -> np.ndarray:
    """Compute cancellation-free float64 nearest-neighbor distance from every row in u_df to unique e_df anchors.

    Supports metric='cosine' (exact chord distance 0.5*||u_unit - e_unit||^2 in [0, 2])
    and metric='l2' (exact standardized mixed-feature Euclidean ||u - e||_2).
    Transductive feature-only design: ZERO evaluation labels are accessed.
    """
    if metric not in ("cosine", "l2"):
        raise ValueError(f"Unsupported distance metric: {metric}")

    num_cols = [c for c in numeric_features if c in u_df.columns and c in e_df.columns]
    cat_cols = (
        [c for c in categorical_features if c in u_df.columns and c in e_df.columns]
        if categorical_features
        else []
    )
    if not num_cols and not cat_cols:
        raise ValueError("No valid numeric or categorical features available for distance computation.")

    rng = np.random.default_rng(seed)

    # Unique E anchors (deduped by canonical FR hash _group)
    e_unique_mask = ~e_df["_group"].duplicated().to_numpy()
    e_anc_df = e_df.loc[e_unique_mask]
    if len(e_anc_df) > max_e_anchors:
        pick = rng.choice(len(e_anc_df), size=max_e_anchors, replace=False)
        e_anc_df = e_anc_df.iloc[pick]

    # Random (unbiased) fit sample from U + E anchors (ZERO file-order prefix bias, ZERO labels)
    u_fit_n = min(len(u_df), 40000)
    u_fit_idx = rng.choice(len(u_df), size=u_fit_n, replace=False) if len(u_df) > u_fit_n else np.arange(len(u_df))
    fit_df = pd.concat([u_df.iloc[u_fit_idx], e_anc_df], ignore_index=True)

    imp = SimpleImputer(strategy="median") if num_cols else None
    scaler = StandardScaler() if num_cols else None
    if num_cols:
        fit_num = signed_log1p(fit_df[num_cols].to_numpy(dtype=np.float64, copy=True))
        scaler.fit(imp.fit_transform(fit_num))

    ohe = None
    if cat_cols:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=32)
        ohe.fit(fit_df[cat_cols].fillna("-").astype(str))

    def _transform(sub: pd.DataFrame) -> np.ndarray:
        parts = []
        if num_cols:
            xn = scaler.transform(imp.transform(signed_log1p(sub[num_cols].to_numpy(dtype=np.float64, copy=True))))
            parts.append(xn)
        if ohe is not None:
            xc = ohe.transform(sub[cat_cols].fillna("-").astype(str)).astype(np.float64)
            parts.append(xc)
        return np.ascontiguousarray(np.hstack(parts) if len(parts) > 1 else parts[0], dtype=np.float64)

    e_mat = _transform(e_anc_df)
    k_eff = min(k_refine, len(e_mat))
    min_dist = np.empty(len(u_df), dtype=np.float64)

    if metric == "cosine":
        e_norm = np.linalg.norm(e_mat, axis=1, keepdims=True)
        e_unit = np.ascontiguousarray(np.divide(e_mat, np.maximum(e_norm, 1e-12)), dtype=np.float64)
        e_uT = np.ascontiguousarray(e_unit.T)
        for start in range(0, len(u_df), chunk_size):
            end = min(start + chunk_size, len(u_df))
            uc = _transform(u_df.iloc[start:end])
            un = np.linalg.norm(uc, axis=1, keepdims=True)
            uu = np.divide(uc, np.maximum(un, 1e-12))
            sim_approx = uu @ e_uT
            if k_eff < len(e_mat):
                top_idx = np.argpartition(-sim_approx, k_eff - 1, axis=1)[:, :k_eff]
            else:
                top_idx = np.broadcast_to(np.arange(len(e_mat)), (len(uu), len(e_mat)))
            cand_u = e_unit[top_idx]  # (batch, k_eff, dim)
            # Exact chord identity: 1 - cos(u, e) = 0.5 * ||u_unit - e_unit||^2 (ZERO cancellation!)
            chord_d2 = np.sum((uu[:, None, :] - cand_u) ** 2, axis=2)
            min_dist[start:end] = np.clip(0.5 * chord_d2.min(axis=1), 0.0, 2.0)
        return min_dist

    # metric == "l2"
    e_sq = np.sum(e_mat * e_mat, axis=1)[None, :]
    e_T = np.ascontiguousarray(e_mat.T)
    for start in range(0, len(u_df), chunk_size):
        end = min(start + chunk_size, len(u_df))
        uc = _transform(u_df.iloc[start:end])
        u_sq = np.sum(uc * uc, axis=1)[:, None]
        d2_approx = u_sq + e_sq - 2.0 * (uc @ e_T)
        if k_eff < len(e_mat):
            top_idx = np.argpartition(d2_approx, k_eff - 1, axis=1)[:, :k_eff]
        else:
            top_idx = np.broadcast_to(np.arange(len(e_mat)), (len(uc), len(e_mat)))
        cand = e_mat[top_idx]
        # Exact float64 Euclidean norm on top-k candidates (ZERO catastrophic cancellation!)
        exact_l2 = np.linalg.norm(uc[:, None, :] - cand, axis=2)
        min_dist[start:end] = exact_l2.min(axis=1)
    return min_dist


def level2_distance_diagnostics(u_df: pd.DataFrame, e_df: pd.DataFrame, min_dist: np.ndarray) -> dict[str, float]:
    """Return quantile separation diagnostics on strictly non-exact rows."""
    exact = level1_exact_mask(u_df, e_df)
    ne = np.asarray(min_dist, dtype=np.float64)[~exact]
    if len(ne) == 0:
        return dict(n_non_exact=0, frac_zero=0.0, t_q02=0.0, t_q05=0.0, t_q15=0.0, t_q50=0.0, t_q75=0.0)
    qs = np.quantile(ne, [0.02, 0.05, 0.15, 0.50, 0.75])
    return dict(
        n_non_exact=int(len(ne)),
        frac_zero=float((ne == 0.0).mean()),
        t_q02=float(qs[0]),
        t_q05=float(qs[1]),
        t_q15=float(qs[2]),
        t_q50=float(qs[3]),
        t_q75=float(qs[4]),
    )


def level2_neardup_masks(
    u_df: pd.DataFrame,
    e_df: pd.DataFrame,
    min_dist: np.ndarray,
    q_near: float = 0.15,
    q_clean_floor: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (overlap_mask, eligible_mask) for strictly non-exact Level 2 near-duplicates.

    - Exact FR matches are EXCLUDED from eligible_mask (0% exact duplicates in C, P, O).
    - Overlap donors lie strictly in the closest `q_near` quantile of non-exact distances.
    - Clean rows lie strictly in the far band `>= q_clean_floor` (median) of non-exact distances.
    - Enforces strict non-degeneracy: `t_far > t_near`.
    """
    exact = level1_exact_mask(u_df, e_df)
    non_exact = ~exact
    if not np.any(non_exact):
        zeros = np.zeros(len(u_df), dtype=bool)
        return zeros, zeros

    ne_dist = np.asarray(min_dist, dtype=np.float64)[non_exact]
    t_near = float(np.quantile(ne_dist, q_near))
    t_far = float(np.quantile(ne_dist, q_clean_floor))
    assert t_far > t_near, (
        f"Degenerate Level-2 distance distribution: t_far ({t_far:.3e}) <= t_near ({t_near:.3e}) "
        f"at q_near={q_near}, q_clean_floor={q_clean_floor}"
    )

    overlap_mask = non_exact & (min_dist <= t_near)
    clean_far = non_exact & (min_dist >= t_far) & (~overlap_mask)
    eligible_mask = overlap_mask | clean_far
    assert not np.any(exact & eligible_mask)
    return overlap_mask, eligible_mask


def level3_host_session_masks(
    u_df: pd.DataFrame, e_df: pd.DataFrame, key_col: str = "_host_pair"
) -> tuple[np.ndarray, np.ndarray]:
    """Return (overlap_mask, eligible_mask) for strictly non-exact Level 3 host/temporal overlap."""
    if key_col not in u_df.columns or key_col not in e_df.columns:
        raise ValueError(f"Column {key_col} not available in this dataset.")
    exact = level1_exact_mask(u_df, e_df)
    non_exact = ~exact
    e_keys = set(e_df[key_col])
    overlap_mask = non_exact & u_df[key_col].isin(e_keys).to_numpy(dtype=bool)
    return overlap_mask, non_exact


def level3_host_pair_partition_and_masks(
    df: pd.DataFrame,
    key_col: str = "_host_pair",
    salt: str = "l3a-host",
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Construct a host-pair-block audit split on non-H/Q rows for Level 3a host/endpoint overlap."""
    from v2.adapters.base import role_hash

    if key_col not in df.columns:
        raise ValueError(f"Column {key_col} not available in this dataset.")
    pool = df.loc[df["_role"].isin(["U", "E"])].copy()
    hh = np.fromiter((role_hash(str(h), salt + "|hp") % 5 for h in pool[key_col]), dtype=np.int8, count=len(pool))
    rh = np.fromiter((role_hash(str(i), salt + "|row") % 2 for i in pool["_id"]), dtype=np.int8, count=len(pool))

    is_e = (hh == 0) & (rh == 0)
    e_host = pool.loc[is_e]
    u_host = pool.loc[~is_e]

    exact = level1_exact_mask(u_host, e_host)
    non_exact = ~exact
    e_keys = set(e_host[key_col])
    overlap_mask = non_exact & u_host[key_col].isin(e_keys).to_numpy(dtype=bool)
    return u_host, e_host, overlap_mask, non_exact


def level3_temporal_block_partition_and_masks(
    df: pd.DataFrame,
    block_col: str = "_block_60s",
    salt: str = "l3b-temp",
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Construct a clean temporal-block audit split on non-H/Q rows for Level 3b temporal burst overlap."""
    from v2.adapters.base import role_hash

    pool = df.loc[df["_role"].isin(["U", "E"])].copy()
    bh = np.fromiter((role_hash(str(b), salt + "|blk") % 5 for b in pool[block_col]), dtype=np.int8, count=len(pool))
    rh = np.fromiter((role_hash(str(i), salt + "|row") % 2 for i in pool["_id"]), dtype=np.int8, count=len(pool))

    is_e = (bh == 0) & (rh == 0)
    e_temp = pool.loc[is_e]
    u_temp = pool.loc[~is_e]

    exact = level1_exact_mask(u_temp, e_temp)
    non_exact = ~exact
    e_blocks = set(e_temp[block_col])
    overlap_mask = non_exact & u_temp[block_col].isin(e_blocks).to_numpy(dtype=bool)
    return u_temp, e_temp, overlap_mask, non_exact


# Backward-compatible wrappers
def level2_neardup_mask(
    u_df: pd.DataFrame,
    e_df: pd.DataFrame,
    numeric_features: list[str],
    quantile: float = 0.15,
    max_e_anchors: int = 15000,
    chunk_size: int = 2048,
    seed: int = 42,
    categorical_features: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    d = compute_neardup_distances(
        u_df,
        e_df,
        numeric_features,
        metric="cosine",
        max_e_anchors=max_e_anchors,
        chunk_size=chunk_size,
        seed=seed,
        categorical_features=categorical_features,
    )
    ov, _ = level2_neardup_masks(u_df, e_df, d, q_near=quantile, q_clean_floor=0.50)
    return ov, d


def level3_host_session_mask(
    u_df: pd.DataFrame, e_df: pd.DataFrame, key_col: str = "_host_pair"
) -> np.ndarray:
    ov, _ = level3_host_session_masks(u_df, e_df, key_col=key_col)
    return ov
