# Datasets & Provenance Guide

Raw datasets are intentionally excluded from Git version control via `.gitignore` (total size >1.0 GB). Download each dataset from its official source and place it in the paths below before running the pipeline.

## 1. Corrected CICIDS2017 (Engelen et al., 2021; Liu et al., IEEE CNS 2022)
- **Local path:** `data/CICIDS2017_improved.zip`
- **Rows / Features:** 2,099,976 flows, 91 columns (84 full features `F0` / 80 behavioral features `FR`; extracts epoch `_ts_sec` and 2,454 disjoint 60-second `_block_60s` temporal blocks)
- **Source:** Distrinet / Engelen et al. (2021) & Liu et al. (IEEE CNS 2022) corrected CICIDS2017 flow archive.
- **Schema validator:** `v2/adapters/cic17_schema.json`

## 2. UNSW-NB15 Official Train/Test Partitions (Moustafa & Slay, 2015)
- **Local paths:**
  - `data/unsw/UNSW_NB15_training-set.csv` (175,341 rows)
  - `data/unsw/UNSW_NB15_testing-set.csv` (82,332 rows)
- **Source:** UNSW Canberra Cyber Range Lab official UNSW-NB15 release.
- **Schema validator:** `v2/adapters/unsw_schema.json`

## 3. ToN_IoT Network Dataset (Moustafa, 2021)
- **Local path:** `data/ton_iot/train_test_network.csv` (~29.9 MB, 211,043 flows, 40 full features `F0` / 31 behavioral features `FR`)
- **Source:** UNSW Canberra ToN_IoT official portal (`Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv`).

## 4. UQ NetFlow-v3 Cross-Testbed Pair (Sarhan et al., 2025)
Identical 49-feature (`F0`) / 42-feature (`FR`) NetFlow-v3 schema across independent network testbeds:
- **`NF-UNSW-NB15-v3.parquet`**
  - **Local path:** `data/netflow_v3/NF-UNSW-NB15-v3.parquet` (~105.4 MB; 2,365,424 source rows -> 199,736 deterministic stratified rows, 10.55% attack)
  - **Official UQ DOI:** `10.48610/6E0EDA1`
  - **Verified SHA-256:** `780ae4846881a047d1c8ddb08cdbae17ab9dcb8acbbd42982e45bab07beb8d59`
- **`NF-ToN-IoT-v3.parquet`**
  - **Local path:** `data/netflow_v3/NF-ToN-IoT-v3.parquet` (~450.1 MB; 27,520,260 source rows -> 199,956 deterministic stratified rows, 42.83% attack)
  - **Official UQ DOI:** `10.48610/44D7C5E`
  - **Verified SHA-256:** `074edcc2cf1e75b7dc7098acd628525d4c0a23e9d60ed43ff379edddf31c8a21`

## Verification
All `v2.adapters.*` commands verify exact column schemas (`v2/adapters/cic17_schema.json`, `v2/adapters/unsw_schema.json`, and `v2/adapters/nf_v3.py`) and record SHA-256 hashes of every input file into `results_v2/prepared/*/data_audit.json`. End-to-end artifact checksums for the v2.2 manuscript, figures, Graphical Abstract, and summary CSVs are recorded in `results_v2/SHA256SUMS_v2.json`.
