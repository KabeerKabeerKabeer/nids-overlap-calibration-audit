"""Shared deterministic hashing, provenance, and common-support diagnostics for v2."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=lambda z: z.item() if isinstance(z, np.generic) else str(z)),
        encoding="utf-8",
    )


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def short_hash(value: str, salt: str = "v2-id") -> str:
    return hashlib.blake2b(f"{salt}|{value}".encode("utf-8"), digest_size=8).hexdigest()


def role_hash(value: str, salt: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{salt}|{value}".encode("utf-8"), digest_size=8).digest(), "little")


def digest_rows(frame: pd.DataFrame) -> np.ndarray:
    """Canonical little-endian float64 BLAKE2b-128 digest (identical semantics to v1)."""
    a = np.asarray(frame, dtype="<f8", order="C").copy()
    a[a == 0] = 0.0
    a[~np.isfinite(a)] = np.nan
    return np.array([hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest() for row in a], dtype=object)


def digest_mixed(frame: pd.DataFrame, cat_cols: list[str]) -> np.ndarray:
    """Canonical BLAKE2b-128 digest for mixed numeric + string categorical columns."""
    cats = [c for c in cat_cols if c in frame.columns]
    nums = [c for c in frame.columns if c not in cats]
    num_digests = digest_rows(frame[nums]) if nums else np.full(len(frame), "", dtype=object)
    if not cats:
        return num_digests
    cat_arr = frame[cats].fillna("<MISSING>").astype(str).to_numpy()
    return np.array(
        [
            hashlib.blake2b(
                (n + json.dumps(s.tolist(), ensure_ascii=True, separators=(",", ":"))).encode("utf-8"),
                digest_size=16,
            ).hexdigest()
            for n, s in zip(num_digests, cat_arr)
        ],
        dtype=object,
    )


def compute_common_support_table(df: pd.DataFrame) -> pd.DataFrame:
    """Quantify exact FR overlap and common-support collapse per attack family on reservoir U vs audit E."""
    u = df.loc[df["_role"].eq("U")]
    e_groups = set(df.loc[df["_role"].eq("E"), "_group"])
    e_hosts = set(df.loc[df["_role"].eq("E"), "_host_pair"]) if "_host_pair" in df.columns else set()

    rows = []
    for fam, g in u.groupby("_family", sort=True):
        ov_fr = g["_group"].isin(e_groups)
        n_total = len(g)
        n_ov = int(ov_fr.sum())
        n_clean = n_total - n_ov
        row = dict(
            family=fam,
            u_rows=n_total,
            u_exact_fr_overlap_rows=n_ov,
            u_exact_fr_clean_rows=n_clean,
            u_exact_fr_overlap_pct=round(100.0 * n_ov / max(1, n_total), 3),
        )
        if e_hosts:
            ov_host = g["_host_pair"].isin(e_hosts)
            ov_host_only = ov_host & (~ov_fr)
            row["u_host_overlap_pct"] = round(100.0 * float(ov_host.mean()), 3)
            row["u_host_only_non_exact_pct"] = round(100.0 * float(ov_host_only.mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("u_exact_fr_overlap_pct", ascending=False)
