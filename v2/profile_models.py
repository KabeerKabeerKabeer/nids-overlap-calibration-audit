"""Measure True Serialized Model Memory Footprint (KB/MB) Across All 5 Models & 3 Benchmarks.

Replaces misleading parent-process RSS (which reflected the 2.1M-row Parquet DataFrame in RAM)
with exact serialized pipeline sizes (`pickle.dumps(pipe)`) for SOC deployment budgeting.
"""
from __future__ import annotations

import argparse
import json
import pickle
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

from v2.conformal_v2 import assign_roles_for_salt
from v2.models import build_estimator
from v2.protocols import allocate_strata


MODELS_5 = ["LR", "RF", "HGB", "LGBM", "MLP"]


def sample_train(u_df: pd.DataFrame, cap: int = 40000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    caps = {k: len(g) for k, g in u_df.groupby("_family", sort=True)}
    alloc = allocate_strata(caps, min(cap, len(u_df)))
    ids = []
    for k, g in u_df.groupby("_family", sort=True):
        ids.extend(rng.permutation(g.index.to_numpy().copy())[: alloc[k]].tolist())
    return u_df.loc[ids]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prep-root", default="results_v2/prepared")
    p.add_argument("--out", default="results_v2/summary_v21/model_footprints.csv")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    prep_root = Path(args.prep_root)
    rows = []
    for ds in ("ton_iot", "unsw", "cic17_full"):
        audit = json.loads((prep_root / ds / "data_audit.json").read_text(encoding="utf-8"))
        df = pd.read_parquet(prep_root / ds / "prepared.parquet")
        roles = assign_roles_for_salt(df, ds, 1)
        u_df = df.loc[roles == "U"]
        tr = sample_train(u_df, cap=40000, seed=11)
        cat_feats = audit.get("categorical_features", [])
        for rep, feats in (("F0", audit["features"]), ("FR", audit["reduced_features"])):
            for m in MODELS_5:
                pipe = build_estimator(m, feats, cat_feats, seed=11, jobs=args.jobs)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(tr[feats], tr["_y"].to_numpy())
                n_bytes = len(pickle.dumps(pipe, protocol=pickle.HIGHEST_PROTOCOL))
                rows.append(
                    dict(
                        dataset=ds,
                        model=m,
                        representation=rep,
                        train_rows=len(tr),
                        serialized_bytes=int(n_bytes),
                        serialized_kb=float(n_bytes / 1024.0),
                        serialized_mb=float(n_bytes / (1024.0 * 1024.0)),
                    )
                )
                print(f"[footprint] {ds:10s} {m:4s}/{rep}: {n_bytes/1024.0:8.1f} KB", flush=True)
        del df

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"[profile_models] Saved {len(rows)} serialized model footprints to {out_path}", flush=True)


if __name__ == "__main__":
    main()
