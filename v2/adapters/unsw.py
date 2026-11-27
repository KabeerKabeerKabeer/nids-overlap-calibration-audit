"""UNSW-NB15 float32 Parquet adapter with provenance verification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from v2.adapters.base import (
    compute_common_support_table,
    digest_mixed,
    dump_json,
    role_hash,
    sha256_file,
)

CATS = ["proto", "service", "state"]
CONTEXT = ["sttl", "dttl", "swin", "dwin"]
BASE = Path(__file__).resolve().parent.parent.parent


def prepare_unsw(data_dir: Path, out: Path, partition_salt: str = "cnet-v2-unsw-salt-1") -> dict:
    expected_schema = json.loads((Path(__file__).resolve().parent / "unsw_schema.json").read_text(encoding="utf-8"))
    frames = []
    sources = []

    for split, expected_rows in (("training", 175341), ("testing", 82332)):
        path = data_dir / f"UNSW_NB15_{split}-set.csv"
        df = pd.read_csv(path, keep_default_na=False)
        assert len(df) == expected_rows, f"Unexpected row count in {path}: {len(df)}"
        assert list(df.columns) == expected_schema, f"Schema mismatch in {path}"

        features = [c for c in df.columns if c not in ("id", "attack_cat", "label")]
        reduced = [c for c in features if c not in CONTEXT]

        num_cols = [c for c in features if c not in CATS]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="raise").astype("float64")
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)

        group_hash = digest_mixed(df[reduced], CATS)
        for c in num_cols:
            df[c] = df[c].astype("float32")
        for c in CATS:
            df[c] = df[c].astype(str)

        keep = df[features].copy()
        keep["_id"] = [f"{split}:{i}" for i in df["id"]]
        keep["_family"] = df["attack_cat"].str.upper().replace({"NORMAL": "BENIGN"}).to_numpy()
        keep["_y"] = df["label"].astype("int8").to_numpy()
        keep["_file"] = df["proto"].astype(str).to_numpy()
        keep["_group"] = group_hash
        keep["_source"] = split
        frames.append(keep)
        sources.append(dict(split=split, rows=len(df), sha256=sha256_file(path), bytes=path.stat().st_size))

    train, test = frames
    h_keys = set(test["_group"])
    excluded = train["_group"].isin(h_keys)
    dropped = int(excluded.sum())
    train = train.loc[~excluded].copy()

    q = np.array([role_hash(g, partition_salt + "|Q") % 10 == 0 for g in train["_group"]])
    e = np.array([role_hash(i, partition_salt + "|E") % 5 == 0 for i in train["_id"]])
    train["_role"] = np.where(q, "Q", np.where(e, "E", "U"))
    test["_role"] = "H"

    data = pd.concat([train, test], ignore_index=True)
    groups = {r: set(data.loc[data["_role"].eq(r), "_group"]) for r in ("H", "Q", "E", "U")}
    assert not (groups["H"] & (groups["Q"] | groups["E"] | groups["U"]))
    assert not (groups["Q"] & (groups["E"] | groups["U"]))

    out.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out / "prepared.parquet", index=False, compression="snappy")

    cs_table = compute_common_support_table(data)
    cs_table.to_csv(out / "common_support_by_family.csv", index=False)

    audit = dict(
        dataset="UNSW-NB15 (Moustafa & Slay, 2015)",
        partition_salt=partition_salt,
        sources=sources,
        source_rows=sum(s["rows"] for s in sources),
        retained_rows=len(data),
        excluded_training_rows_matching_H=dropped,
        features=features,
        reduced_features=reduced,
        context_features=CONTEXT,
        categorical_features=CATS,
        roles=data["_role"].value_counts().to_dict(),
        groups_by_role={r: len(g) for r, g in groups.items()},
        conflict_groups=int(data.groupby("_group")["_y"].nunique().gt(1).sum()),
    )
    dump_json(out / "data_audit.json", audit)
    print(f"[UNSW] Saved {len(data):,} rows (dropped {dropped} matching H) | roles={audit['roles']}", flush=True)
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/unsw")
    p.add_argument("--out", default="results_v2/prepared/unsw")
    p.add_argument("--salt", default="cnet-v2-unsw-salt-1")
    args = p.parse_args()
    prepare_unsw(Path(args.data_dir), Path(args.out), partition_salt=args.salt)
