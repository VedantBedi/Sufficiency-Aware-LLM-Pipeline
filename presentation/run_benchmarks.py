#!/usr/bin/env python3
"""One-command benchmark runner for the presentation (run on your Mac, from anywhere).

    python presentation/run_benchmarks.py                 # full run: retrieval on all test questions + 150-question QA benchmark
    python presentation/run_benchmarks.py --n 60          # smaller QA sample
    python presentation/run_benchmarks.py --quick         # 10-question smoke test (checks everything works, ~20 min)
    python presentation/run_benchmarks.py --skip-retrieval --systems self_rag,suff_context
    python presentation/run_benchmarks.py --summary       # just print the current results

What it does
  1. Checks Python packages, the data folders and the LLM settings in .env.
  2. Retrieval benchmark: BM25 vs BGE vs hybrid (ours) vs DPR on every answerable test question
     (downloads the three DPR checkpoints from HuggingFace the first time, ~1.3 GB).
  3. QA benchmark: ours, Simple RAG, Self-RAG, Sufficient Context and DPR on the same stratified questions,
     same corpus, same Qwen. Resumable: if it stops (Ctrl+C, sleep, crash), run the same command again.
  4. Writes presentation/figs/benchmark.json. The website (python presentation/serve.py) shows it in
     section "1 · Benchmark & Metrics"; reload the page. It also refreshes itself every ~45 s during a run.

On macOS the run is wrapped in `caffeinate` so the laptop does not sleep mid-run.
Do not run presentation/serve.py with --preload at the same time: that loads a second copy of Qwen.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "main.py").exists() else HERE
BENCH = HERE / "benchmark.py"
RESULT = HERE / "figs" / "benchmark.json"
SYSTEMS = "ours,simple_rag,self_rag,suff_context,dpr"
NAMES = {"ours": "Ours", "simple_rag": "Simple RAG", "self_rag": "Self-RAG", "suff_context": "Sufficient Context", "dpr": "DPR"}
SEC_PER_Q = {"ours": 25, "simple_rag": 12, "self_rag": 55, "suff_context": 18, "dpr": 1}   # rough, Qwen2.5-7B on an M3 Pro


def say(msg, c="36"):
    print(f"\033[{c}m{msg}\033[0m", flush=True)


def check() -> bool:
    ok = True
    say("== 1/4  Checking the setup")
    for mod in ("torch", "transformers", "sentence_transformers", "rank_bm25", "numpy"):
        found = importlib.util.find_spec(mod) is not None
        print(f"   {'✓' if found else '✗'} {mod}")
        ok &= found
    if not ok:
        say(f"   Missing packages. Activate the project venv, then: pip install -r {ROOT / 'requirements.txt'}", "31")
    for p in (ROOT / "data" / "papers_json" / "test", ROOT / "data" / "qasper_gt" / "test.jsonl", BENCH, HERE / "engine.py", HERE / "benchmark_metrics.py"):
        e = p.exists()
        print(f"   {'✓' if e else '✗'} {p.relative_to(ROOT)}")
        ok &= e
    env = {}
    try:
        for line in (ROOT / ".env").read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() in ("QWEN_MODEL", "CLASSIFIER_DEVICE", "QWEN_BACKEND"):
                    env[k.strip()] = v.strip()
    except OSError:
        pass
    print(f"   LLM: {os.environ.get('QWEN_MODEL', env.get('QWEN_MODEL', 'Qwen/Qwen2.5-7B-Instruct (default)'))}  "
          f"device: {os.environ.get('CLASSIFIER_DEVICE', env.get('CLASSIFIER_DEVICE', 'auto'))}  "
          f"backend: {os.environ.get('QWEN_BACKEND', env.get('QWEN_BACKEND', 'transformers'))}")
    try:
        import torch
        print(f"   Apple GPU (MPS) available: {torch.backends.mps.is_available()}")
    except Exception:
        pass
    return ok


def run(args: list[str]) -> int:
    cmd = [sys.executable, "-u", str(BENCH)] + args
    if platform.system() == "Darwin" and shutil.which("caffeinate"):
        cmd = ["caffeinate", "-i"] + cmd
    print("   $ " + " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


def summary():
    say("== Results (presentation/figs/benchmark.json)")
    try:
        d = json.loads(RESULT.read_text())
    except (OSError, ValueError):
        say("   No results yet.", "33")
        return
    for scope, r in (d.get("retrieval") or {}).items():
        print(f"\n   Retrieval ({'within the paper' if scope == 'paper' else 'all test papers'}), n = {next(iter(r.values()))['n']}")
        print(f"   {'retriever':<10}{'R@1':>8}{'R@5':>8}{'R@10':>8}{'R@15':>8}{'Compl@5':>9}{'MRR':>8}")
        for k, m in r.items():
            print(f"   {k:<10}{m['recall@1']:>8.3f}{m['recall@5']:>8.3f}{m['recall@10']:>8.3f}{m['recall@15']:>8.3f}{m['complete@5']:>9.3f}{m['mrr']:>8.3f}")
    for scope, b in (d.get("qa") or {}).items():
        print(f"\n   QA benchmark, n = {b['n']} {b['strata']}")
        print(f"   {'system':<20}{'AnsF1':>8}{'AbstRec':>9}{'FalseAbs':>9}{'DecAcc':>8}{'EvidRec':>9}{'Lat(s)':>8}")
        f = lambda v: f"{v:.3f}" if v is not None else "  –  "
        for s, m in b["systems"].items():
            print(f"   {NAMES.get(s, s):<20}{f(m['answer_f1']):>8}{f(m['abstention_recall']):>9}{f(m['false_abstention']):>9}"
                  f"{f(m['decision_accuracy']):>8}{f(m['evidence_recall']):>9}{f(m['latency_s']):>8}")
        for s, dl in (b.get("deltas") or {}).items():
            x = dl.get("answer_f1")
            if x:
                print(f"   ours − {NAMES.get(s, s):<18} Answer-F1 {x['diff']:+.3f}  95% CI [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]{'  significant' if x['significant'] else ''}")
    print(f"\n   Updated {d.get('generated')}. Open the site (python presentation/serve.py) → 1 · Benchmark & Metrics.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=150, help="questions in the QA benchmark (default 150)")
    ap.add_argument("--quick", action="store_true", help="10-question smoke test")
    ap.add_argument("--systems", default=SYSTEMS, help=f"comma list from {SYSTEMS}")
    ap.add_argument("--scope", choices=("paper", "split"), default="paper",
                    help="paper: search only the question's paper (QASPER setting, default); split: all test papers")
    ap.add_argument("--skip-retrieval", action="store_true")
    ap.add_argument("--skip-qa", action="store_true")
    ap.add_argument("--summary", action="store_true", help="only print the current results")
    ap.add_argument("--device", default=None, help="cpu | mps | cuda (default: CLASSIFIER_DEVICE from .env)")
    a = ap.parse_args()
    if a.summary:
        return summary()
    n = 10 if a.quick else a.n
    systems = [s for s in a.systems.split(",") if s in NAMES]
    if not check():
        sys.exit(1)
    est = n * sum(SEC_PER_Q[s] for s in systems) / 3600
    say(f"\n   Plan: retrieval on all test questions{' (skipped)' if a.skip_retrieval else ''}, then "
        f"{n} questions × {', '.join(NAMES[s] for s in systems)}  ≈ {est:.1f} h with Qwen-7B (resumable).")
    dev = ["--device", a.device] if a.device else []
    t0 = time.time()
    if not a.skip_retrieval:
        say("\n== 2/4  Retrieval benchmark (BM25 · BGE · hybrid · DPR)")
        rets = "bm25,bge,hybrid" + (",dpr" if "dpr" in systems else "")
        if run(["--retrieval-only", "--scope", a.scope, "--retrievers", rets] + dev) != 0:
            say("   Retrieval benchmark failed (see above). Continuing with the QA benchmark.", "33")
    if not a.skip_qa:
        say("\n== 3/4  QA benchmark (stop any time with Ctrl+C; re-run the same command to resume)")
        code = run(["--n", str(n), "--scope", a.scope, "--systems", ",".join(systems)] + dev)
        if code != 0:
            say(f"   QA run exited with code {code}. Finished questions are saved; re-run to resume.", "33")
    say("\n== 4/4  Writing presentation/figs/benchmark.json")
    run(["--metrics-only"])
    say(f"   Done in {(time.time() - t0) / 60:.1f} min.", "32")
    summary()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("\nStopped. Finished questions are saved; run the same command again to resume.", "33")
