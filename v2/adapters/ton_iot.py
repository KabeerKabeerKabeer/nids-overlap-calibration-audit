"""ToN_IoT Network Dataset (train_test_network.csv) float32 Parquet adapter.

Modern IoT/IIoT Zeek/Argus flow benchmark (211,043 rows, 44 columns).
Retains hashed src_ip, dst_ip, and host-pair keys for Level 3 host-endpoint
overlap audits while cleanly separating F0 (40 features) and FR (31 behavioral
flow features, dropping ports and high-cardinality text shortcut fields).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from v2.adapters.base import (
    compute_common_support_table,
    digest_mixed,
    dump_json,
    role_hash,
    sha256_file,
    short_hash,
)

EXCLUDE = ["src_ip", "dst_ip", "label", "type"]
CONTEXT = [
    "src_port",
    "dst_port",
    "dns_query",
    "ssl_subject",
    "ssl_issuer",
    "http_uri",
    "http_user_agent",
    "weird_name",
    "weird_addl",
]
NUMERIC_FEATURES = [
    "src_port",
    "dst_port",
    "duration",
    "src_bytes",
    "dst_bytes",
    "missed_bytes",
    "src_pkts",
    "src_ip_bytes",
    "dst_pkts",
    "dst_ip_bytes",
    "dns_qclass",
    "dns_qtype",
    "dns_rcode",
    "http_request_body_len",
    "http_response_body_len",
    "http_status_code",
]


def prepare_ton_iot(csv_path: Path, out: Path, partition_salt: str = "cnet-v2-ton-salt-1") -> dict:
    df = pd.read_csv(csv_path, low_memory=False)
    assert len(df) == 211043, f"Expected 211,043 rows in ToN_IoT, got {len(df)}"
    assert set(EXCLUDE).issubset(df.columns)

    features = [c for c in df.columns if c not in EXCLUDE]
    reduced = [c for c in features if c not in CONTEXT]
    cat_features = [c for c in features if c not in NUMERIC_FEATURES]
    reduced_cats = [c for c in cat_features if c in reduced]

    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan)
    for c in cat_features:
        df[c] = df[c].fillna("-").astype(str)

    group_hash = digest_mixed(df[reduced], reduced_cats)

    keep = df[features].copy()
    for c in NUMERIC_FEATURES:
        keep[c] = keep[c].astype("float32")

    src_ip = df["src_ip"].astype(str).str.strip()
    dst_ip = df["dst_ip"].astype(str).str.strip()
    fam = df["type"].astype(str).str.strip().str.upper().replace({"NORMAL": "BENIGN"})

    keep["_id"] = [f"ton:{i}" for i in range(len(df))]
    keep["_family"] = fam.to_numpy()
    keep["_y"] = df["label"].astype("int8").to_numpy()
    keep["_file"] = df["proto"].astype(str).to_numpy()
    keep["_group"] = group_hash
    keep["_src_ip"] = [short_hash(s, "ton-ip") for s in src_ip]
    keep["_dst_ip"] = [short_hash(d, "ton-ip") for d in dst_ip]
    keep["_host_pair"] = [short_hash(f"{s}->{d}", "ton-pair") for s, d in zip(src_ip, dst_ip)]
    # ToN_IoT train_test_network.csv does not include timestamps; host_pair is the session unit
    keep["_episode"] = keep["_host_pair"]

    gh = np.array([role_hash(g, partition_salt + "|role") % 10 for g in keep["_group"]])
    rh = np.array([role_hash(i, partition_salt + "|row") % 5 for i in keep["_id"]])
    keep["_role"] = np.where(gh < 2, "H", np.where(gh == 2, "Q", np.where(rh == 0, "E", "U")))

    groups = {r: set(keep.loc[keep["_role"].eq(r), "_group"]) for r in ("H", "Q", "E", "U")}
    assert not (groups["H"] & (groups["Q"] | groups["E"] | groups["U"]))
    assert not (groups["Q"] & (groups["E"] | groups["U"]))

    out.mkdir(parents=True, exist_ok=True)
    keep.to_parquet(out / "prepared.parquet", index=False, compression="snappy")

    cs_table = compute_common_support_table(keep)
    cs_table.to_csv(out / "common_support_by_family.csv", index=False)

    audit = dict(
        dataset="ToN_IoT Network (Moustafa, IEEE 2021)",
        source_file=csv_path.name,
        source_sha256=sha256_file(csv_path),
        partition_salt=partition_salt,
        source_rows=len(df),
        retained_rows=len(keep),
        features=features,
        reduced_features=reduced,
        context_features=CONTEXT,
        categorical_features=cat_features,
        numeric_features=NUMERIC_FEATURES,
        roles=keep["_role"].value_counts().to_dict(),
        groups_by_role={r: len(g) for r, g in groups.items()},
        unique_src_ip=int(keep["_src_ip"].nunique()),
        unique_dst_ip=int(keep["_dst_ip"].nunique()),
        unique_host_pairs=int(keep["_host_pair"].nunique()),
        conflict_groups=int(keep.groupby("_group")["_y"].nunique().gt(1).sum()),
    )
    dump_json(out / "data_audit.json", audit)
    print(
        f"[ToN_IoT] Saved {len(keep):,} rows | roles={audit['roles']} | "
        f"host_pairs={audit['unique_host_pairs']:,} | conflict_groups={audit['conflict_groups']}",
        flush=True,
    )
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/ton_iot/train_test_network.csv")
    p.add_argument("--out", default="results_v2/prepared/ton_iot")
    p.add_argument("--salt", default="cnet-v2-ton-salt-1")
    args = p.parse_args()
    prepare_ton_iot(Path(args.csv), Path(args.out), partition_salt=args.salt)
