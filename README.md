# Why Do NIDS Overlap Audits Disagree? Disentangling Feature-Vector, Near-Duplicate, and Session Leakage from Operating-Point Calibration Across Flow Benchmarks

[![Reproducibility](https://img.shields.io/badge/Reproducibility-Deterministic%20BLAKE2b%20%2B%20SHA256-blue)](#reproducing-all-results)
[![Tests](https://img.shields.io/badge/Protocol%20Tests-22%2F22%20Passing-brightgreen)](v2/tests/test_v2_protocol.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Manuscript](https://img.shields.io/badge/Manuscript-18--Page%20PDF-orange)](paper_v2/main_elsarticle.pdf)

**Authors:** Kabeer Ali (`kabeerali04@outlook.com`) & Muneeb Lone (`muneeblone0000@gmail.com`)  
**Affiliation:** Department of Computer Science, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan

---

## Overview

Machine learning-based Network Intrusion Detection Systems (NIDS) routinely report near-perfect benchmark scores, yet published data-leakage audits disagree by more than an order of magnitude on how severely train-test overlap inflates performance.

This repository provides our complete, reproducible **stratum-matched 10-salt counterfactual NIDS audit framework** (`C` clean placebo control, `P` clean baseline, `O` matched-overlap arm) under **independent benign target-FPR calibration** ($\alpha \in \{0.001, 0.005, 0.01, 0.02, 0.05\}$), together with our 18-page manuscript ([paper_v2/main_elsarticle.pdf](paper_v2/main_elsarticle.pdf)) and standalone Graphical Abstract ([paper_v2/graphical_abstract.png](paper_v2/graphical_abstract.png)) spanning **2,990 deterministic model fits across 2.96 million flows from four network domains** (100% corrected CICIDS2017, UNSW-NB15, ToN_IoT, and cross-testbed NetFlow-v3).

### Key Empirical Findings (2,990 Deterministic Fits, 10 Salts, 4 Domains)

1. **Common-Support Collapse & Confounding Isolation:** Naive global deduplication removes up to **99.0%** of CICIDS2017 `PORTSCAN` and **97.9%** of ToN_IoT `RANSOMWARE`, distorting UNSW-NB15 `RF/F0` by **`+4.51 pp`** (**14.7x** the `+0.31 pp` matched overlap effect).
2. **Zero-Contamination Overlap Granularity (`L1` / `L2` / `L3a` / `L3b`):** Enforcing `0.00%` exact-duplicate contamination and mixed-feature `float64` cosine/Euclidean distances (`<0.041%` distance ties), 10-salt non-exact host-block overlap (`L3a_host`) inflates ToN_IoT `LGBM/FR` by **`+6.79 pp`** (median `+2.91 pp`) and CICIDS2017 `RF/FR` by **`+4.06 pp`** (median `+1.11 pp`), while 60-second temporal bursts (`L3b_temporal`) add **`+0.01 pp`**.
3. **Exact Multi-$\alpha$ Score-vs-Threshold Decomposition & 10-Salt Inference:** Under 10 partition salts $\times$ 2 seeds ($M=20$), Cameron-Gelbach-Miller cluster-$t_9$ (`0/60` placebo false positives), and nested family-stratified block bootstrap (`2/60` placebo false positives), benign calibration-threshold shifts account for **$>100\%$** of UNSW-NB15 `LR/F0` calibrated gains (`+9.89 pp` threshold vs. `-0.75 pp` score) while canceling score shifts to certify strict dual-CI **$\pm 0.50\text{ pp}$ TOST practical equivalence** across all **6/6** CICIDS2017 tree-ensemble configurations.
4. **Multi-Monolith Autopsy & Upper-Envelope Safe Conformal Triage:** 10-salt replication uncovers three heavy-tailed benign monoliths in ToN_IoT (`tcp|OTH`: 6,750 Modbus flows; `udp|S0`: 1,390 flows; `udp|OTH`: 373 flows). **Upper-Envelope Composite-Mondrian + Exact-Cap 10% Deferral** (`0.92 ms / 1k` flows; isolated model sizes `6.5 KB-8.9 MB`) cuts holdout row and group FPR strictly below **1.0%** across all **15/15** behavioral $F_R$ configurations (and group FPR `<0.9%` across all 30 $F_0/F_R$ models) while lifting UNSW-NB15 `BACKDOOR` capture by **`+26.3 pp`** and `ANALYSIS` by **`+23.8 pp`**.
5. **External Cross-Testbed Transfer (`NF-UNSW-NB15-v3 <-> NF-ToN-IoT-v3`, 100 Fits):** Unsupervised KS drift triggers on **100%** of cross-testbed transfers ($D = 0.30$-$0.89$), and a zero-retraining 2,000-flow target-benign Upper-Envelope refresh restores automated FPR strictly below 1.0% on **19/20** zero-deferral (**20/20** stacked `<0.41%`) configurations while transparently bounding zero-deferral post-refresh recall (`0.0%-13.4%`) under cross-network ranking inversion.

---

## Repository Structure

```text
.
├── data/
│   └── README.md                               # Dataset download links, DOIs & SHA-256 verification
├── v2/                                         # Complete experimental & statistical pipeline (2,990 fits)
│   ├── adapters/                               # cic17.py, unsw.py, ton_iot.py, nf_v3.py + JSON schemas
│   ├── overlap.py                              # Mixed-feature float64 L2 (cos/L2), L1, 10-salt L3a/L3b
│   ├── protocols.py                            # Stratum-matched C/P/O arms with hard zero-leak assertions
│   ├── conformal_v2.py                         # Upper-Envelope Mondrian, Exact-Cap & Selective Conformal, KS
│   ├── train.py                                # 10-salt x 2-seed core + L3 + 5-salt L2/dose/conf/scale/mc
│   ├── transfer_nf.py                          # Symmetric NF-UNSW-v3 <-> NF-ToN-v3 external transfer (100 fits)
│   ├── profile_models.py                       # Isolated serialized model footprint profiler (KB/MB)
│   ├── stats.py                                # Cameron cluster-t, wild boot-t, nested boot, ANOVA, Holm/BH, TOST
│   ├── analyze_v2.py                           # Master aggregator -> 26 summary CSVs in results_v2/summary_v21/
│   ├── figures_v2.py                           # 7 Okabe-Ito vector figures + standalone 1600x640 Graphical Abstract
│   ├── reproduce_all.py                        # One-command pipeline orchestrator + SHA256SUMS_v2.json
│   └── tests/test_v2_protocol.py               # 22/22 automated protocol, conformal, bootstrap & compliance tests
├── results_v2/
│   ├── prepared/                               # data_audit.json & common_support_by_family.csv (5 datasets)
│   ├── summary_v21/                            # All 26 verified summary CSVs backing Tables 1-11 & Figs 1-7
│   └── SHA256SUMS_v2.json                      # Cryptographic SHA-256 integrity manifest
├── paper_v2/                                   # Programmatic LaTeX manuscript & publication figures
│   ├── build_paper_v2.py                       # Programmatic LaTeX generator (zero hand-typed numbers)
│   ├── main_elsarticle.tex                     # Two-column elsarticle LaTeX source
│   ├── main_elsarticle.pdf                     # Compiled 18-page PDF (1 Identity, 3 Props, 11 Tables, 7 Figs)
│   ├── graphical_abstract.{png,pdf}            # Standalone 1600x640 px (5:2, 300 dpi) Graphical Abstract
│   ├── references.bib                          # 63 DOI-verified BibTeX entries (100% cited)
│   ├── HIGHLIGHTS.txt                          # 4 manuscript highlights (<=85 characters each)
│   └── figures/                                # fig01_audit_pipeline .. fig07_netflow_transfer_and_systems
├── CITATION.cff                                # Standardized citation metadata
├── LICENSE                                     # MIT License
└── .gitignore
```

---

## Reproducing All Results

1. **Create environment & install dependencies:**
   ```bash
   python -m venv .venv-v2
   # Windows PowerShell:
   .\\.venv-v2\\Scripts\\Activate.ps1
   # Linux / macOS:
   # source .venv-v2/bin/activate
   pip install -r v2/requirements.txt
   ```
2. **Run all 22 automated verification tests (works immediately on a fresh clone):**
   ```bash
   python -m pytest -v v2/tests/test_v2_protocol.py
   ```
3. **Download raw public datasets (optional, only for re-running training from scratch):**
   Follow [data/README.md](data/README.md) to place CICIDS2017, UNSW-NB15, ToN_IoT, and the UQ NetFlow-v3 Parquet pair under `data/`.
4. **Reproduce end-to-end (or fast-regenerate figures, manuscript, and SHA-256 manifest):**
   ```bash
   # Full reproduction (prepare -> 2,990 fits -> footprints -> stats -> 7 figures + GA -> LaTeX -> SHA-256):
   python -m v2.reproduce_all

   # Fast verification of checksum manifest only:
   python -m v2.reproduce_all --checksums-only
   ```

---

## Citation

If you use this audit framework, counterfactual protocol, or empirical findings in your research, please cite:

```bibtex
@misc{ali2026nids_overlap_audit,
  author       = {Ali, Kabeer and Lone, Muneeb},
  title        = {Why Do NIDS Overlap Audits Disagree? Disentangling Feature-Vector, Near-Duplicate, and Session Leakage from Operating-Point Calibration Across Flow Benchmarks},
  year         = {2026},
  institution  = {National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad},
  url          = {https://github.com/KabeerKabeerKabeer/nids-overlap-calibration-audit}
}
```
