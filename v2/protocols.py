"""Matched Dose-Response & Confounding Isolation Protocols for v2.1 (Zero-Contamination Verified)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def allocate_strata(capacities: dict[tuple, int], cap: int) -> dict[tuple, int]:
    """Largest-remainder proportional allocation preserving every non-empty stratum."""
    names = list(capacities)
    c = np.array([capacities[k] for k in names], dtype=int)
    if c.sum() <= cap:
        return dict(zip(names, c.tolist()))
    non_empty = int((c > 0).sum())
    assert cap >= non_empty, f"Cap {cap} cannot retain {non_empty} non-empty strata"
    n = (c > 0).astype(int)
    room = c - n
    if room.sum() == 0:
        return dict(zip(names, n.tolist()))
    quota = room * (cap - n.sum()) / room.sum()
    n += np.floor(quota).astype(int)
    order = np.argsort(-(quota - np.floor(quota)), kind="stable")
    n[order[: cap - n.sum()]] += 1
    return dict(zip(names, n.tolist()))


def build_matched_arms(
    reservoir: pd.DataFrame,
    overlap_mask: np.ndarray,
    cap: int,
    seed: int,
    fraction: float,
    max_dose: float = 0.50,
    eligible_mask: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Build exact stratum-matched C (clean control), P (clean baseline), and O (overlap) arms.

    CRITICAL INVARIANT (v2.1):
      When auditing Level 2 (near-duplicates) or Level 3 (host/temporal session overlap),
      callers MUST pass `eligible_mask = ~exact_mask` (or a stricter clean-margin eligible
      mask) so that Level 1 exact FR duplicates are STRICTLY EXCLUDED from BOTH clean
      arms (C, P) AND the overlap arm (O).

    Accepts reservoir rows and boolean feature/metadata-only masks (ZERO evaluation labels).
    """
    assert len(reservoir) == len(overlap_mask), "overlap_mask length mismatch"
    if eligible_mask is None:
        elig_arr = np.ones(len(reservoir), dtype=bool)
    else:
        assert len(reservoir) == len(eligible_mask), "eligible_mask length mismatch"
        elig_arr = np.asarray(eligible_mask, dtype=bool)

    ov_series = pd.Series(np.asarray(overlap_mask, dtype=bool), index=reservoir.index)
    elig_series = pd.Series(elig_arr, index=reservoir.index)

    pools: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    for key, s in reservoir.groupby(["_family", "_file"], sort=True):
        e_ok = elig_series.loc[s.index].to_numpy(dtype=bool)
        s_elig = s.index[e_ok]
        m = ov_series.loc[s_elig].to_numpy(dtype=bool)
        pools[key] = (s_elig[~m].to_numpy(), s_elig[m].to_numpy())

    denom = 1.0 + max_dose
    capacities = {
        k: (0 if len(clean) == 0 else (len(clean) if len(clean) < 2 else max(1, int(np.floor(len(clean) / denom)))))
        for k, (clean, _) in pools.items()
    }
    total_cap = sum(capacities.values())
    if total_cap == 0:
        raise ValueError("No eligible clean rows remain in any stratum under the supplied masks.")
    sizes = allocate_strata(capacities, min(cap, total_cap))

    rng = np.random.default_rng(seed)
    output: dict[str, list[int]] = {"C": [], "P": [], "O": []}
    ledger: list[dict] = []

    for key, (clean_raw, ov_raw) in pools.items():
        clean = rng.permutation(clean_raw.copy())
        ov = rng.permutation(ov_raw.copy())
        n = sizes[key]
        k = min(int(np.floor(fraction * n)), len(ov), max(0, len(clean) - n)) if n > 0 else 0
        core = clean[: n - k]
        pieces = {
            "C": clean[n - k : n],
            "P": clean[n : n + k],
            "O": ov[:k],
        }
        for arm in ("C", "P", "O"):
            output[arm].extend(np.concatenate([core, pieces[arm]]).tolist())
        ledger.append(
            dict(
                family=str(key[0]),
                file=str(key[1]),
                clean_available=len(clean),
                overlap_available=len(ov),
                n=n,
                k=k,
            )
        )

    out_arr = {a: np.asarray(ids, dtype=int) for a, ids in output.items()}
    assert len({len(ids) for ids in out_arr.values()}) == 1, "Arm sizes diverged"
    for a, ids in out_arr.items():
        assert len(set(ids.tolist())) == len(ids), f"Duplicate training index in arm {a}"
        assert np.all(elig_series.loc[ids].to_numpy(dtype=bool)), f"Ineligible row leaked into arm {a}"
        if a != "O":
            assert not np.any(ov_series.loc[ids].to_numpy(dtype=bool)), f"Overlap leaked into clean arm {a}"
    return out_arr, ledger


def build_confounding_arms(
    reservoir: pd.DataFrame,
    cap: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Build uncontrolled comparison arms on reservoir U to isolate support-collapse confounding.

    - 'RANDOM': stratified-by-family random sample of size <= cap from full U (keeps natural overlap).
    - 'NAIVE_DEDUP': drops all exact FR duplicates within U first, then samples <= cap (mimics
      standard 'deduplicate-before-splitting' literature, exposing stratum-support collapse!).
    """
    rng = np.random.default_rng(seed)

    fam_caps_rand = {k: len(g) for k, g in reservoir.groupby("_family", sort=True)}
    rand_sizes = allocate_strata(fam_caps_rand, min(cap, len(reservoir)))
    rand_ids = []
    for k, g in reservoir.groupby("_family", sort=True):
        idx = rng.permutation(g.index.to_numpy().copy())
        rand_ids.extend(idx[: rand_sizes[k]].tolist())

    dedup = reservoir.drop_duplicates(subset=["_group"], keep="first")
    fam_caps_dedup = {k: len(g) for k, g in dedup.groupby("_family", sort=True)}
    dedup_sizes = allocate_strata(fam_caps_dedup, min(cap, len(dedup)))
    dedup_ids = []
    for k, g in dedup.groupby("_family", sort=True):
        idx = rng.permutation(g.index.to_numpy().copy())
        dedup_ids.extend(idx[: dedup_sizes[k]].tolist())

    return {
        "RANDOM": np.asarray(rand_ids, dtype=int),
        "NAIVE_DEDUP": np.asarray(dedup_ids, dtype=int),
    }
