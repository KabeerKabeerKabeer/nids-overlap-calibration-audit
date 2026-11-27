# `v2/` — Counterfactual NIDS Leakage Audit & Conformal Triage Pipeline

This directory contains the complete, self-contained v2.2 experimental pipeline backing the manuscript *"Why Do NIDS Overlap Audits Disagree? Disentangling Feature-Vector, Near-Duplicate, and Session Leakage from Operating-Point Calibration Across Flow Benchmarks"*.

## Modules
- `adapters/`: Deterministic float32/float64 Parquet loaders and schema validators for 100% corrected CICIDS2017 (`cic17.py`, `cic17_schema.json`), UNSW-NB15 (`unsw.py`, `unsw_schema.json`), ToN_IoT (`ton_iot.py`), and standardized UQ NetFlow-v3 (`nf_v3.py`).
- `overlap.py`: Zero-contamination Level 1 exact $F_R$, Level 2 mixed-feature `float64` cosine/$\ell_2$ near-duplicate, and 10-salt Level 3a host-block / Level 3b 60-second temporal-burst overlap builders.
- `protocols.py`: Stratum-matched counterfactual arm constructor (`C`, `P`, `O`) with runtime zero-leakage assertions.
- `conformal_v2.py`: Upper-Envelope Composite-Mondrian calibration, exact-cap deterministic tie-broken logit-margin deferral, inductive selection-first selective conformal calibration, and unsupervised two-sample KS drift alarms.
- `train.py` & `transfer_nf.py`: Resumable 10-salt multi-block audit runner (2,890 core/granularity/ablation fits) and symmetric 100-fit `NF-UNSW-NB15-v3 <-> NF-ToN-IoT-v3` cross-testbed transfer suite (2,990 total fits).
- `profile_models.py`: Isolated serialized model footprint profiler (KB/MB) and 4-core CPU inference latency benchmark.
- `stats.py` & `analyze_v2.py`: Cameron–Gelbach–Miller cluster-$t$, Rademacher wild cluster bootstrap-$t$, nested two-stage hierarchical block bootstrap, three-level ANOVA, Holm–Bonferroni/BH-FDR, and dual-CI TOST equivalence aggregator.
- `figures_v2.py`: Publication vector figure generator (`fig01`–`fig07`) and standalone `1600x640` Graphical Abstract.
- `reproduce_all.py`: One-command reproducibility orchestrator and SHA-256 manifest builder.
- `tests/test_v2_protocol.py`: 22 automated protocol, conformal, bootstrap, CSV-to-LaTeX consistency, and compliance invariants.
