# `paper_v2/` — Elsevier `elsarticle` Manuscript Artifacts

This directory contains the programmatically generated two-column Elsevier `elsarticle` manuscript and vector figures for:

> **Why Do NIDS Overlap Audits Disagree? Disentangling Feature-Vector, Near-Duplicate, and Session Leakage from Operating-Point Calibration Across Flow Benchmarks**  
> Kabeer Ali & Muneeb Lone (Department of Computer Science, FAST-NUCES, Islamabad, Pakistan)

## Contents
- `build_paper_v2.py`: Programmatic LaTeX generator reading directly from `results_v2/summary_v21/` (zero hand-typed numbers).
- `main_elsarticle.tex` / `main_elsarticle.pdf`: Compiled 18-page two-column manuscript (1 Identity, 3 Propositions, 11 Tables, 7 Figures, 63 References).
- `references.bib`: 63 CrossRef/DOI-verified BibTeX entries (100% cited).
- `figures/fig01_audit_pipeline.{pdf,png}` through `figures/fig07_netflow_transfer_and_systems.{pdf,png}`: Colorblind-safe vector figures.
- `graphical_abstract.{png,pdf}`: Standalone `1600 × 640` px (5:2, 300 dpi) Graphical Abstract.
- `HIGHLIGHTS.txt`: 4 submission highlights (strictly ≤85 characters each).
