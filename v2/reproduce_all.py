"""One-Command End-to-End v2.2 Reproducibility Orchestrator & Checksum Manifest Builder.

Executes (or selectively skips cached stages):
  1. Prepare all 4 corpora (ToN_IoT, UNSW-NB15, 100% CICIDS2017, NetFlow-v3)
  2. Run resumable 10-salt x 2-seed v2.2 multi-block training suite (2,890 fits)
  3. Run symmetric external cross-testbed NetFlow-v3 transfer benchmark (100 fits)
  4. Profile isolated serialized model footprints (KB/MB)
  5. Aggregate 10-salt cluster-t, nested hierarchical bootstrap, conformal/deferral & per-family summaries
  6. Render all 7 Okabe-Ito vector figures (fig01..fig07) + standalone 1600x640 Graphical Abstract
  7. Generate programmatic LaTeX manuscript, Highlights, Cover Letter & compile PDF
  8. Run 22-test automated pytest verification suite
  9. Emit cryptographic SHA-256 manifest (`results_v2/SHA256SUMS_v2.json`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(cmd: list[str], desc: str) -> None:
    print(f"\n=== [reproduce_all] {desc} ===", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def write_sha256_manifest() -> Path:
    targets: list[Path] = []
    for base in (
        ROOT / "results_v2/summary_v21",
        ROOT / "paper_v2/figures",
    ):
        if base.exists():
            targets.extend(sorted(p for p in base.rglob("*") if p.is_file()))
    for extra in (
        ROOT / "paper_v2/main_elsarticle.tex",
        ROOT / "paper_v2/main_elsarticle.pdf",
        ROOT / "paper_v2/references.bib",
        ROOT / "paper_v2/HIGHLIGHTS.txt",
        ROOT / "paper_v2/COVER_LETTER.md",
        ROOT / "paper_v2/graphical_abstract.png",
        ROOT / "paper_v2/graphical_abstract.pdf",
    ):
        if extra.exists():
            targets.append(extra)

    manifest = {}
    for p in targets:
        rel = p.relative_to(ROOT).as_posix()
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        manifest[rel] = dict(bytes=p.stat().st_size, sha256=h.hexdigest())

    out_path = ROOT / "results_v2/SHA256SUMS_v2.json"
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[reproduce_all] Wrote {len(manifest)} SHA-256 checksums to {out_path}", flush=True)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-prepare", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-transfer", action="store_true")
    p.add_argument("--checksums-only", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    if args.checksums_only:
        write_sha256_manifest()
        return

    py = sys.executable

    if not args.skip_prepare:
        run_step([py, "-m", "v2.adapters.ton_iot"], "Prepare ToN_IoT Parquet")
        run_step([py, "-m", "v2.adapters.unsw"], "Prepare UNSW-NB15 Parquet")
        run_step([py, "-m", "v2.adapters.cic17", "--modulus", "1"], "Prepare 100% CICIDS2017 Parquet")
        run_step([py, "-m", "v2.adapters.nf_v3"], "Prepare NetFlow-v3 Cross-Testbed Parquets")

    if not args.skip_train:
        for ds in ("ton_iot", "unsw", "cic17_full"):
            run_step(
                [py, "-W", "ignore::UserWarning", "-m", "v2.train", "--dataset", ds, "--out-root", "results_v2/runs_v21", "--jobs", str(args.jobs)],
                f"Run multi-salt v2.1 suite on {ds}",
            )

    if not args.skip_transfer:
        run_step(
            [py, "-W", "ignore::UserWarning", "-m", "v2.transfer_nf", "--jobs", str(args.jobs)],
            "Run NetFlow-v3 external cross-testbed transfer suite",
        )

    run_step([py, "-m", "v2.profile_models", "--jobs", str(args.jobs)], "Profile serialized model memory footprints")
    run_step([py, "-m", "v2.analyze_v2", "--runs-root", "results_v2/runs_v21", "--out", "results_v2/summary_v21"], "Aggregate v2.2 statistics & bootstrap")
    run_step([py, "-m", "v2.figures_v2", "--summary-dir", "results_v2/summary_v21", "--out", "paper_v2/figures"], "Render 7 publication figures & graphical abstract")
    run_step([py, "paper_v2/build_paper_v2.py"], "Generate programmatic Elsevier LaTeX manuscript")

    tectonic_bin = shutil.which("tectonic") or str(ROOT / "tmp/phase4_build/tectonic.exe")
    if Path(tectonic_bin).exists():
        run_step([tectonic_bin, "paper_v2/main_elsarticle.tex"], "Compile PDF via Tectonic")

    run_step([py, "-m", "pytest", "-v", "v2/tests/"], "Run full 22-test automated verification suite")
    write_sha256_manifest()


if __name__ == "__main__":
    main()
