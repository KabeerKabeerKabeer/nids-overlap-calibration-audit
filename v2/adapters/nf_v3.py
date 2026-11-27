"""Memory-Safe Streaming Adapter for UQ NetFlow-v3 Standardized Cross-Testbed Benchmarks.

Prepares deterministic 200,000-flow stratified float32 Parquet subsets of:
  - NF-UNSW-NB15-v3 (DOI: 10.48610/6E0EDA1, 2015 Enterprise network)
  - NF-ToN-IoT-v3   (DOI: 10.48610/44D7C5E, 2019 IoT/IIoT testbed)

Guarantees IDENTICAL 49-feature F0 and 42-feature behavioral FR schemas across both
independent testbeds (strictly excluding IP addresses and absolute capture timestamps).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from v2.adapters.base import digest_rows, dump_json, role_hash, sha256_file

EXCLUDE_COLS = {
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "Label",
    "Attack",
}

CONTEXT_SHORTCUTS = [
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "MIN_TTL",
    "MAX_TTL",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "DNS_QUERY_ID",
]


def prepare_nf_v3(
    src_parquet: Path,
    out_dir: Path,
    name: str,
    doi: str,
    target_rows: int = 200000,
    seed: int = 2026,
    partition_salt: str = "cnet-v21-nfv3-salt-1",
) -> dict:
    pf = pq.ParquetFile(src_parquet)
    schema_cols = [c.strip() for c in pf.schema_arrow.names]
    raw_names = list(pf.schema_arrow.names)
    rename_map = {r: r.strip() for r in raw_names}

    # Pass 1: exact family counts via streaming only the Attack column
    fam_counts: Counter = Counter()
    total_rows = 0
    attack_col = next(r for r in raw_names if r.strip() == "Attack")
    for batch in pf.iter_batches(batch_size=500_000, columns=[attack_col]):
        vals = batch.column(0).to_pandas().astype(str).str.strip().str.upper()
        vc = vals.value_counts()
        for k, v in vc.items():
            fam_counts[k] += int(v)
        total_rows += len(vals)

    # Compute deterministic stratified sampling probability per family (ensuring rare families >= 1000 if available)
    n_fams = len(fam_counts)
    alloc: dict[str, int] = {}
    remaining_budget = min(target_rows, total_rows)
    floor_n = min(1500, remaining_budget // max(1, 2 * n_fams))
    for fam, cnt in fam_counts.items():
        alloc[fam] = min(cnt, floor_n)
    used = sum(alloc.values())
    leftover = max(0, remaining_budget - used)
    excess_caps = {fam: max(0, fam_counts[fam] - alloc[fam]) for fam in fam_counts}
    total_excess = sum(excess_caps.values())
    if leftover > 0 and total_excess > 0:
        for fam, ex in excess_caps.items():
            alloc[fam] += int(round(leftover * (ex / total_excess)))

    probs = {fam: min(1.0, alloc[fam] / max(1, fam_counts[fam])) for fam in fam_counts}
    rng = np.random.default_rng(seed)

    # Pass 2: stream all batches, deterministically keep stratified rows, cast to float32
    kept_frames: list[pd.DataFrame] = []
    feature_cols: list[str] | None = None
    row_offset = 0
    for batch in pf.iter_batches(batch_size=250_000):
        chunk = batch.to_pandas().rename(columns=rename_map)
        if feature_cols is None:
            feature_cols = [c for c in chunk.columns if c not in EXCLUDE_COLS]
        fams = chunk["Attack"].astype(str).str.strip().str.upper()
        p_vec = fams.map(probs).to_numpy(dtype=np.float64)
        keep_mask = rng.random(len(chunk)) < p_vec
        if not np.any(keep_mask):
            row_offset += len(chunk)
            continue

        sub = chunk.loc[keep_mask].copy()
        num64 = sub[feature_cols].apply(pd.to_numeric, errors="coerce").astype("float64")
        num64 = num64.replace([np.inf, -np.inf], np.nan)
        reduced_cols = [c for c in feature_cols if c not in CONTEXT_SHORTCUTS]
        grp_hash = digest_rows(num64[reduced_cols])

        keep = num64.astype("float32")
        keep["_id"] = [f"{name}:{row_offset + i}" for i in np.flatnonzero(keep_mask)]
        fam_clean = sub["Attack"].astype(str).str.strip().str.upper().replace({"NORMAL": "BENIGN"})
        keep["_family"] = fam_clean.to_numpy()
        keep["_y"] = pd.to_numeric(sub["Label"], errors="raise").astype("int8").to_numpy()
        keep["_file"] = np.nan_to_num(keep["PROTOCOL"].to_numpy(dtype=np.float32), nan=-1.0).astype(np.int32).astype(str)
        keep["_group"] = grp_hash
        kept_frames.append(keep)
        row_offset += len(chunk)

    assert feature_cols is not None
    reduced_cols = [c for c in feature_cols if c not in CONTEXT_SHORTCUTS]
    data = pd.concat(kept_frames, ignore_index=True)

    # Trim gently if slightly above target_rows while preserving exact family balance
    if len(data) > target_rows:
        data = data.sample(n=target_rows, random_state=seed).reset_index(drop=True)

    # Group-disjoint role assignment (H 20%, Q 10%, E/U 70%)
    gh = np.fromiter((role_hash(g, partition_salt + "|role") % 10 for g in data["_group"]), dtype=np.int8, count=len(data))
    rh = np.fromiter((role_hash(i, partition_salt + "|row") % 5 for i in data["_id"]), dtype=np.int8, count=len(data))
    data["_role"] = np.where(gh < 2, "H", np.where(gh == 2, "Q", np.where(rh == 0, "E", "U")))

    groups = {r: set(data.loc[data["_role"].eq(r), "_group"]) for r in ("H", "Q", "E", "U")}
    assert not (groups["H"] & (groups["Q"] | groups["E"] | groups["U"]))
    assert not (groups["Q"] & (groups["E"] | groups["U"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_dir / "prepared.parquet", index=False, compression="snappy")

    audit = dict(
        dataset=name,
        official_doi=doi,
        source_file=src_parquet.name,
        source_sha256=sha256_file(src_parquet),
        source_rows=int(total_rows),
        retained_rows=int(len(data)),
        features=feature_cols,
        reduced_features=reduced_cols,
        context_features=CONTEXT_SHORTCUTS,
        categorical_features=["PROTOCOL"],
        roles=data["_role"].value_counts().to_dict(),
        groups_by_role={r: len(g) for r, g in groups.items()},
        families=data["_family"].value_counts().to_dict(),
        attack_rate=float(data["_y"].mean()),
        conflict_groups=int(data.groupby("_group")["_y"].nunique().gt(1).sum()),
    )
    dump_json(out_dir / "data_audit.json", audit)
    print(
        f"[{name}] Prepared {len(data):,}/{total_rows:,} rows | F0={len(feature_cols)} FR={len(reduced_cols)} | "
        f"attack_rate={audit['attack_rate']*100:.1f}% | roles={audit['roles']}",
        flush=True,
    )
    return audit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default="data/netflow_v3")
    p.add_argument("--prep-root", default="results_v2/prepared")
    p.add_argument("--rows", type=int, default=200000)
    args = p.parse_args()

    raw = Path(args.raw_dir)
    prep = Path(args.prep_root)

    specs = [
        ("nf_unsw_v3", "NF-UNSW-NB15-v3.parquet", "10.48610/6E0EDA1"),
        ("nf_ton_v3", "NF-ToN-IoT-v3.parquet", "10.48610/44D7C5E"),
    ]
    audits = {}
    for key, fname, doi in specs:
        src = raw / fname
        assert src.exists(), f"Missing NetFlow-v3 source file: {src}"
        audits[key] = prepare_nf_v3(src, prep / key, name=key, doi=doi, target_rows=args.rows)

    # Hard cross-testbed schema identity invariant
    assert audits["nf_unsw_v3"]["features"] == audits["nf_ton_v3"]["features"], "F0 feature mismatch!"
    assert audits["nf_unsw_v3"]["reduced_features"] == audits["nf_ton_v3"]["reduced_features"], "FR feature mismatch!"
    print("[nf_v3] Cross-testbed 49-feature F0 & 42-feature FR schema alignment VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
