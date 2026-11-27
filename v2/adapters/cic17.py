"""100% Corrected CICIDS2017 (Liu et al., CNS 2022) float32 Parquet adapter.

Upgrades v1 in two key ways without touching any frozen v1 files:
  1. Defaults to modulus=1 (all 2,099,976 flows, ~680 MB RAM in float32).
  2. Retains hashed Src IP, Dst IP, host-pair, and 5-minute episode keys for
     Level 3 host/session overlap audits.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from v2.adapters.base import (
    compute_common_support_table,
    digest_rows,
    dump_json,
    role_hash,
    sha256_file,
    short_hash,
)

EXCLUDE = ["id", "Flow ID", "Src IP", "Dst IP", "Timestamp", "Label", "Attempted Category"]
CONTEXT = ["Src Port", "Dst Port", "FWD Init Win Bytes", "Bwd Init Win Bytes"]
BASE = Path(__file__).resolve().parent.parent.parent


def prepare_cic17(
    archive: Path,
    out: Path,
    partition_salt: str = "cnet-v2-salt-1",
    modulus: int = 1,
    remainder: int = 0,
) -> dict:
    expected = json.loads((Path(__file__).resolve().parent / "cic17_schema.json").read_text(encoding="utf-8"))
    frames: list[pd.DataFrame] = []
    file_stats: list[dict] = []
    feature_names: list[str] | None = None

    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".csv"):
                continue
            offset = 0
            selected_in_file = 0
            with z.open(name) as f:
                for chunk in pd.read_csv(f, chunksize=50000, low_memory=False):
                    chunk.columns = chunk.columns.str.strip()
                    assert list(chunk.columns) == expected, f"Schema mismatch in {name}"
                    features = [c for c in chunk.columns if c not in EXCLUDE]
                    if feature_names is None:
                        feature_names = features
                    reduced = [c for c in features if c not in CONTEXT]

                    raw64 = chunk[features].apply(pd.to_numeric, errors="raise").astype("float64")
                    raw64 = raw64.replace([np.inf, -np.inf], np.nan)
                    keys = digest_rows(raw64[reduced])

                    if modulus > 1:
                        select = np.array([int(k[:8], 16) % modulus == remainder for k in keys], dtype=bool)
                    else:
                        select = np.ones(len(chunk), dtype=bool)

                    if not np.any(select):
                        offset += len(chunk)
                        continue

                    keep = raw64.loc[select].astype("float32").copy()
                    labels = chunk.loc[select, "Label"].astype(str).str.strip()
                    attempted = pd.to_numeric(chunk.loc[select, "Attempted Category"], errors="raise").ne(-1)
                    family = labels.mask(attempted, "BENIGN").str.upper()

                    src_ip = chunk.loc[select, "Src IP"].astype(str).str.strip()
                    dst_ip = chunk.loc[select, "Dst IP"].astype(str).str.strip()
                    ts = pd.to_datetime(chunk.loc[select, "Timestamp"], errors="coerce", format="mixed")
                    ts_sec = ts.dt.as_unit("s").astype("int64").to_numpy(dtype=np.int64)
                    bucket_5m = (ts_sec // 300).astype(str)
                    bucket_60s = (ts_sec // 60).astype(str)

                    keep["_id"] = [f"{name}:{offset + i + 2}" for i in np.flatnonzero(select)]
                    keep["_family"] = family.to_numpy()
                    keep["_y"] = family.ne("BENIGN").astype("int8").to_numpy()
                    keep["_attempted"] = attempted.to_numpy()
                    keep["_file"] = name
                    keep["_group"] = keys[select]
                    keep["_ts_sec"] = ts_sec
                    keep["_block_60s"] = [f"{name}|{b}" for b in bucket_60s]
                    keep["_src_ip"] = [short_hash(s, "cic-ip") for s in src_ip]
                    keep["_dst_ip"] = [short_hash(d, "cic-ip") for d in dst_ip]
                    keep["_host_pair"] = [short_hash(f"{s}->{d}", "cic-pair") for s, d in zip(src_ip, dst_ip)]
                    keep["_episode"] = [
                        short_hash(f"{s}->{d}|{b}", "cic-ep5m") for s, d, b in zip(src_ip, dst_ip, bucket_5m)
                    ]

                    frames.append(keep)
                    selected_in_file += int(select.sum())
                    offset += len(chunk)
            file_stats.append(dict(file=name, source_rows=offset, retained_rows=selected_in_file))
            print(f"[CIC17] {name}: {offset:,} -> {selected_in_file:,} rows", flush=True)

    assert feature_names is not None
    reduced = [c for c in feature_names if c not in CONTEXT]
    data = pd.concat(frames, ignore_index=True)

    gh = np.array([role_hash(g, partition_salt + "|role") % 10 for g in data["_group"]])
    rh = np.array([role_hash(i, partition_salt + "|row") % 5 for i in data["_id"]])
    data["_role"] = np.where(gh < 2, "H", np.where(gh == 2, "Q", np.where(rh == 0, "E", "U")))

    groups = {r: set(data.loc[data["_role"].eq(r), "_group"]) for r in ("H", "Q", "E", "U")}
    assert not (groups["H"] & (groups["Q"] | groups["E"] | groups["U"]))
    assert not (groups["Q"] & (groups["E"] | groups["U"]))

    out.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out / "prepared.parquet", index=False, compression="snappy")

    cs_table = compute_common_support_table(data)
    cs_table.to_csv(out / "common_support_by_family.csv", index=False)

    audit = dict(
        dataset="CICIDS2017 improved (Liu et al., CNS 2022)",
        archive=str(archive.name),
        archive_sha256=sha256_file(archive),
        modulus=modulus,
        partition_salt=partition_salt,
        source_rows=sum(x["source_rows"] for x in file_stats),
        retained_rows=len(data),
        features=feature_names,
        reduced_features=reduced,
        context_features=CONTEXT,
        categorical_features=["Protocol"],
        roles=data["_role"].value_counts().to_dict(),
        groups_by_role={r: len(g) for r, g in groups.items()},
        unique_host_pairs=int(data["_host_pair"].nunique()),
        unique_episodes_5m=int(data["_episode"].nunique()),
        unique_blocks_60s=int(data["_block_60s"].nunique()),
        conflict_groups=int(data.groupby("_group")["_y"].nunique().gt(1).sum()),
        files=file_stats,
    )
    dump_json(out / "data_audit.json", audit)
    print(
        f"[CIC17] Saved {len(data):,} rows to {out / 'prepared.parquet'} | "
        f"roles={audit['roles']} | host_pairs={audit['unique_host_pairs']:,}",
        flush=True,
    )
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="data/CICIDS2017_improved.zip")
    p.add_argument("--out", default="results_v2/prepared/cic17_full")
    p.add_argument("--salt", default="cnet-v2-salt-1")
    p.add_argument("--modulus", type=int, default=1)
    args = p.parse_args()
    prepare_cic17(Path(args.archive), Path(args.out), partition_salt=args.salt, modulus=args.modulus)
