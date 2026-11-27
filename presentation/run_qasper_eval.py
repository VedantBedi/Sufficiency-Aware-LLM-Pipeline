#!/usr/bin/env python3
"""
run_qasper_eval.py  –  End-to-end QASPER pre-processing + baseline evaluation.

Steps:
  1. Pre-process QASPER ground truth   (qasper_preprocess.py)
  2. Run all three baseline models     (baseline_models.py)
  3. Compute metrics + produce plots   (qasper_metrics.py)

Usage:
    # Full run (uses test split by default)
    python run_qasper_eval.py

    # Limit to N questions for a quick smoke-test
    python run_qasper_eval.py --max-questions 100

    # Run all splits
    python run_qasper_eval.py --split all

    # Skip preprocessing if you already have ground-truth files
    python run_qasper_eval.py --skip-preprocess

    # Open the results HTML in the browser when done
    python run_qasper_eval.py --open-report
"""

from __future__ import annotations

import argparse
import sys
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from qasper_preprocess import build_ground_truth                 # noqa: E402
from baseline_models import run_baselines_on_gt                  # noqa: E402
from qasper_metrics import run_metrics                           # noqa: E402

DEFAULT_SPLIT = "test"
GT_DIR = ROOT / "data" / "qasper_gt"
RESULTS_DIR = ROOT / "data" / "baseline_results"
FIG_DIR = HERE / "figs"


def banner(msg: str):
    bar = "=" * 60
    print(f"\n{bar}\n  {msg}\n{bar}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("train", "validation", "test", "all"), default=DEFAULT_SPLIT)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-questions", type=int, default=None,
                    help="Cap the number of questions per split (useful for quick tests)")
    ap.add_argument("--skip-preprocess", action="store_true",
                    help="Skip ground-truth building (use existing JSONL files)")
    ap.add_argument("--open-report", action="store_true",
                    help="Open the HTML report in the default browser when done")
    ap.add_argument("--verbose", action="store_true", default=True)
    args = ap.parse_args()

    splits = ("train", "validation", "test") if args.split == "all" else (args.split,)
    t_start = time.perf_counter()

    for split in splits:
        banner(f"QASPER {split.upper()} SPLIT")

        # ── Step 1: Pre-process ──────────────────────────────────────────
        gt_path = GT_DIR / f"{split}.jsonl"
        if args.skip_preprocess and gt_path.exists():
            print(f"[run] Skipping pre-processing; using existing {gt_path}", flush=True)
        else:
            banner("Step 1 / 3  –  Ground-Truth Pre-Processing")
            build_ground_truth(split, GT_DIR, verbose=args.verbose)

        if not gt_path.exists():
            print(f"[run] ERROR: ground-truth file not found at {gt_path}", flush=True)
            sys.exit(1)

        # ── Step 2: Baselines ────────────────────────────────────────────
        banner("Step 2 / 3  –  Running Baseline Models")
        split_results_dir = RESULTS_DIR / split
        run_baselines_on_gt(
            gt_path,
            split_results_dir,
            split=split,
            k=args.k,
            max_questions=args.max_questions,
            verbose=args.verbose,
        )

        # ── Step 3: Metrics + Plots ──────────────────────────────────────
        banner("Step 3 / 3  –  Computing Metrics & Generating Plots")
        fig_dir = FIG_DIR / split
        all_metrics = run_metrics(
            split_results_dir,
            fig_dir,
            k_values=(1, 3, args.k),
            verbose=args.verbose,
        )

        # Print a quick summary
        print(f"\n[run] {split.upper()} Results Summary:")
        for model, m in all_metrics.items():
            rk = m.get("recall_at_k", {})
            print(
                f"  {model:<14}  "
                f"F1={m['answerability_f1']:.3f}  "
                f"Recall@{args.k}={rk.get(args.k, 0):.3f}  "
                f"Latency={m['mean_latency_s']*1000:.1f}ms"
            )

    elapsed = time.perf_counter() - t_start
    banner(f"Done in {elapsed:.1f}s")

    print(f"\n[run] Outputs:")
    print(f"  Ground-truth JSONL : {GT_DIR}/")
    print(f"  Baseline results   : {RESULTS_DIR}/")
    print(f"  Figures & metrics  : {FIG_DIR}/")

    if args.open_report:
        html_path = FIG_DIR / DEFAULT_SPLIT / "metrics_summary.json"
        if html_path.exists():
            webbrowser.open(html_path.as_uri())

    sys.exit(0)


if __name__ == "__main__":
    main()
