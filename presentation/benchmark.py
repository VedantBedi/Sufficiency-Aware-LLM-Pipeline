#!/usr/bin/env python3
"""Comparative benchmark on QASPER: ours vs Simple RAG, Self-RAG, Sufficient Context and DPR.

All systems share the corpus, the hybrid index and the local Qwen (QWEN_MODEL / CLASSIFIER_DEVICE from .env);
see engine.py for what each system does. Run from the repository root:

    python presentation/benchmark.py --retrieval-only          # Recall@k / MRR for BM25, BGE, hybrid, DPR on all test questions (minutes)
    python presentation/benchmark.py --n 150                   # end-to-end QA benchmark on a stratified sample (hours with Qwen-7B)
    python presentation/benchmark.py --n 150 --systems ours,self_rag
    python presentation/benchmark.py --metrics-only            # just recompute presentation/figs/benchmark.json

The run is resumable: results are appended to data/benchmark/<scope>/<system>.jsonl and finished questions are
skipped. Systems are interleaved per question, so a partial run always compares every system on the same
questions. Metrics are refreshed every few questions, so the website shows the run as it progresses.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "main.py").exists() else HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

GT = ROOT / "data" / "qasper_gt"
OUT = ROOT / "data" / "benchmark"
STRATA_SHARE = {"unanswerable": 0.2, "single": 0.4, "multi": 0.4}


def stratum(g: dict) -> str | None:
    if g.get("unanimous_unanswerable"):
        return "unanswerable"
    if not g.get("unanimous_answerable"):
        return None                                   # annotators disagree on answerability: excluded
    n = len(g.get("gold_para_ids") or [])
    return None if n == 0 else ("single" if n == 1 else "multi")   # n == 0: evidence only in figures/tables


def load_gt(split: str) -> list[dict]:
    return [json.loads(l) for l in (GT / f"{split}.jsonl").read_text("utf-8").splitlines() if l.strip()]


def make_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Stratified sample, interleaved across strata so any prefix of the run stays balanced."""
    rng = random.Random(seed)
    by = {s: [g for g in rows if stratum(g) == s] for s in STRATA_SHARE}
    for v in by.values():
        rng.shuffle(v)
    want = {s: min(len(by[s]), round(n * f)) for s, f in STRATA_SHARE.items()}
    pools = {s: by[s][:want[s]] for s in by}
    out, i = [], 0
    while any(pools.values()):
        for s in ("single", "multi", "unanswerable", "single", "multi"):
            if pools[s]:
                out.append(pools[s].pop(0))
        i += 1
    return out


def done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {json.loads(l)["question_id"] for l in path.read_text("utf-8").splitlines() if l.strip()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=150, help="questions in the stratified QA sample (default 150)")
    ap.add_argument("--systems", default="ours,simple_rag,self_rag,suff_context,dpr")
    ap.add_argument("--scope", choices=("paper", "split"), default="paper",
                    help="paper: every system searches only the paper the question is about (the QASPER setting); "
                         "split: every system searches all test papers")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-new-tokens", type=int, default=160, help="answer length cap, identical for every system")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--retrievers", default="bm25,bge,hybrid,dpr")
    ap.add_argument("--metrics-only", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from benchmark_metrics import write_metrics
    out = OUT / args.scope
    out.mkdir(parents=True, exist_ok=True)
    if args.metrics_only:
        write_metrics()
        print("metrics written to presentation/figs/benchmark.json")
        return

    from engine import Engine, SYSTEMS
    rows = load_gt(args.split)
    eng = Engine(split=args.split, device=args.device, with_dpr="dpr" in args.systems or "dpr" in args.retrievers)

    if args.retrieval_only:
        path = OUT / f"retrieval_{args.scope}.jsonl"
        have = done_ids(path)
        qs = [g for g in rows if g.get("gold_para_ids") and g["question_id"] not in have]
        print(f"retrieval-only: {len(qs)} questions x {args.retrievers}")
        t0 = time.perf_counter()
        with path.open("a", encoding="utf-8") as f:
            for i, g in enumerate(qs, 1):
                pid = g["paper_id"] if args.scope == "paper" else None
                rec = {"question_id": g["question_id"], "rank": {}}
                for r in args.retrievers.split(","):
                    rec["rank"][r] = [int(x) for x in eng.ranking(r, g["question"], pid, 15)]
                f.write(json.dumps(rec) + "\n")
                if i % 100 == 0:
                    f.flush()
                    print(f"  {i}/{len(qs)}  {time.perf_counter() - t0:.0f}s", flush=True)
        if eng._dpr:
            eng._dpr.save()
        write_metrics()
        print(f"done -> {path}")
        return

    systems = [s for s in args.systems.split(",") if s in SYSTEMS]
    sample = make_sample(rows, args.n, args.seed)
    (OUT / "sample.json").write_text(json.dumps({"seed": args.seed, "n": len(sample), "split": args.split, "scope": args.scope,
                                                 "llm": eng.llm.name, "max_new_tokens": args.max_new_tokens,
                                                 "question_ids": [g["question_id"] for g in sample]}, indent=1), "utf-8")
    done = {s: done_ids(out / f"{s}.jsonl") for s in systems}
    print(f"QA benchmark: {len(sample)} questions x {systems}  (scope={args.scope}, llm={eng.llm.name})")
    t_start = time.perf_counter()
    for i, g in enumerate(sample, 1):
        pid = g["paper_id"] if args.scope == "paper" else None
        for s in systems:
            if g["question_id"] in done[s]:
                continue
            try:
                r = eng.run(s, g["question"], pid, max_new_tokens=args.max_new_tokens)
            except Exception as e:                    # keep going; the failure is recorded and visible in the metrics
                traceback.print_exc()
                r = {"system": s, "error": repr(e)[:300], "answer": "", "abstained": False, "retrieved": [[]], "latency_s": 0}
            r.pop("contexts", None)
            r["question_id"] = g["question_id"]
            with (out / f"{s}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            done[s].add(g["question_id"])
            print(f"[{i}/{len(sample)}] {s:<13} {'ABSTAIN' if r.get('abstained') else 'answer '} {r.get('latency_s', 0):6.1f}s  "
                  f"{g['question'][:70]}", flush=True)
        if eng._dpr and i % 10 == 0:
            eng._dpr.save()
        if i % 5 == 0 or i == len(sample):
            write_metrics()
            el = time.perf_counter() - t_start
            print(f"  -- metrics refreshed; {el / 60:.1f} min elapsed", flush=True)
    if eng._dpr:
        eng._dpr.save()
    write_metrics()


if __name__ == "__main__":
    main()
