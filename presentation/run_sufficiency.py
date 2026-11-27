#!/usr/bin/env python3
"""Run the sufficiency classifier over every QASPER test question and publish the three-class breakdown.

For each question this runs our pipeline's decision loop exactly as main.py does (hybrid retrieval k = 5 -> 10 -> 15,
Qwen sufficiency label each round, query expansion before round 3) but skips answer generation, so it is quick:
about 3-6 s per question with Qwen2.5-7B on an M3 Pro, roughly 1.5-2.5 hours for all 1,451 test questions.

    python presentation/run_sufficiency.py              # all test questions (resumable; Ctrl-C and rerun to continue)
    python presentation/run_sufficiency.py --limit 100  # first 100 questions only
    python presentation/run_sufficiency.py --summary    # rebuild presentation/figs/sufficiency.json from saved results

Results: data/benchmark/sufficiency_test.jsonl (one line per question) and presentation/figs/sufficiency.json,
which the website's pipeline walkthrough reads (reload the page). The summary also compares each label with the
ground-truth ("oracle") label of the same retrieved paragraphs, from presentation/figs/sufficiency_oracle.json logic.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import platform
import subprocess
import sys
import time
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

from suff_oracle import judge, rounds, stratum  # noqa: E402

GT = ROOT / "data" / "qasper_gt" / "test.jsonl"
OUT = ROOT / "data" / "benchmark" / "sufficiency_test.jsonl"
FIG = HERE / "figs" / "sufficiency.json"


def outcome(labels: list[str]) -> str:
    if not labels:
        return "no_text_evidence"
    if labels[-1] == "SUFFICIENT":
        return f"suff_r{len(labels)}"
    return "abstain_ns" if labels[-1] == "NOT SUFFICIENT" else "abstain_inc"


def decide(eng, q: str, pid: str, sets: list[set]) -> dict:
    """Our decision loop without generation; also records the ideal label of every round's context."""
    from main import expand_query_with_qwen
    labels, ideal, ctx, query, t0 = [], [], [], q, time.perf_counter()
    for rnd in (1, 2, 3):
        k = 5 + 5 * (rnd - 1)
        if rnd == 3 and ctx:
            query = expand_query_with_qwen(eng.clf, q, ctx)
        ctx = eng._hits(query, k, pid)
        ids = {int(h["para_id"]) for h in ctx}
        ideal.append(judge(ids, sets) if sets else None)
        try:
            lab = eng.clf.predict(q, ctx, target_paper_id=pid)["label"]
        except RuntimeError:
            from classifier import SYSTEM_PROMPT as CSYS, format_prompt
            pr = eng.llm.option_probs(CSYS, format_prompt(q, ctx, pid), ["SUFFICIENT", "INCOMPLETE", "NOT SUFFICIENT"])
            lab = max(pr, key=pr.get)
        labels.append(lab)
        if lab != "INCOMPLETE":
            break
    return {"labels": labels, "ideal": ideal, "outcome": outcome(labels), "latency_s": round(time.perf_counter() - t0, 2)}


def summarise(rows: list[dict], n_total: int) -> dict:
    C = collections.Counter
    by = collections.defaultdict(C)
    for r in rows:
        by[r["stratum"]][r["outcome"]] += 1
    agree = [r for r in rows if r["ideal"] and r["ideal"][0]]
    conf = collections.defaultdict(C)
    for r in agree:
        conf[r["ideal"][0]][r["labels"][0]] += 1
    ans = [r for r in rows if r["stratum"] in ("single", "multi")]
    una = [r for r in rows if r["stratum"] == "unanswerable"]
    answered = lambda r: r["outcome"].startswith("suff")
    suff_rows = [r for r in rows if answered(r) and r["ideal"] and r["ideal"][len(r["labels"]) - 1]]
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M"), "split": "test", "n": len(rows), "n_total": n_total,
        "outcome": dict(C(r["outcome"] for r in rows)), "first": dict(C(r["labels"][0] for r in rows if r["labels"])),
        "strata": dict(C(r["stratum"] for r in rows)), "by_stratum": {k: dict(v) for k, v in by.items()},
        "rounds": rounds(rows),
        "confusion_first": {k: dict(v) for k, v in conf.items()},
        "agreement_first": round(sum(r["labels"][0] == r["ideal"][0] for r in agree) / len(agree), 4) if agree else None,
        "answerable_answered": round(sum(map(answered, ans)) / len(ans), 4) if ans else None,
        "unanswerable_abstained": round(sum(not answered(r) for r in una) / len(una), 4) if una else None,
        "sufficient_precision": round(sum(r["ideal"][len(r["labels"]) - 1] == "SUFFICIENT" for r in suff_rows) / len(suff_rows), 4) if suff_rows else None,
        "mean_rounds": round(sum(len(r["labels"]) for r in rows) / len(rows), 3) if rows else None,
        "mean_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 2) if rows else None,
    }


def write(rows, n_total):
    FIG.parent.mkdir(parents=True, exist_ok=True)
    FIG.write_text(json.dumps(summarise(rows, n_total), indent=1), "utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many questions (0 = all)")
    ap.add_argument("--summary", action="store_true", help="only rebuild figs/sufficiency.json")
    ap.add_argument("--device", default=None, help="mps / cpu / cuda (default: .env CLASSIFIER_DEVICE)")
    a = ap.parse_args()

    gt = [json.loads(l) for l in GT.read_text("utf-8").splitlines() if l.strip()]
    done = {}
    if OUT.exists():
        for l in OUT.read_text("utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["qid"]] = r
    if a.summary:
        write(list(done.values()), len(gt))
        print(f"{len(done)} questions summarised -> {FIG.relative_to(ROOT)}")
        return

    if platform.system() == "Darwin" and not os.environ.get("_SUFF_CAFFEINATED"):
        os.environ["_SUFF_CAFFEINATED"] = "1"          # keep the Mac awake for the whole run
        sys.exit(subprocess.call(["caffeinate", "-i", sys.executable, *sys.argv]))

    from engine import Engine
    print("loading retriever and Qwen …", flush=True)
    eng = Engine("test", device=a.device, with_dpr=False)
    papers = set(eng.retriever.paper_indices)
    todo = [g for g in gt if g["question_id"] not in done and g["paper_id"] in papers]
    if a.limit:
        todo = todo[:max(0, a.limit - len(done))]
    print(f"{len(done)} already done · {len(todo)} to run · {len(gt)} test questions", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with OUT.open("a", encoding="utf-8") as fh:
        for i, g in enumerate(todo, 1):
            s = stratum(g)
            sets = [set(int(v) for v in e) for e in g.get("annotator_evidence_sets") or [] if e] if s != "unanswerable" else []
            try:
                r = decide(eng, g["question"], g["paper_id"], sets)
            except Exception as e:                       # keep going; the question is retried on the next run
                print(f"  ! {g['question_id']}: {e}", flush=True)
                continue
            if s == "unanswerable":
                r["ideal"] = ["NOT SUFFICIENT"] * len(r["labels"])
            r.update(qid=g["question_id"], stratum=s)
            done[r["qid"]] = r
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(todo):
                write(list(done.values()), len(gt))
                el = time.time() - t0
                print(f"  {i}/{len(todo)} · {r['outcome']:<11} · {el / i:.1f}s/q · ~{(len(todo) - i) * el / i / 60:.0f} min left", flush=True)
    write(list(done.values()), len(gt))
    S = summarise(list(done.values()), len(gt))
    print(json.dumps({k: S[k] for k in ("n", "outcome", "first", "agreement_first", "answerable_answered", "unanswerable_abstained")}, indent=1))
    print(f"-> {FIG.relative_to(ROOT)} (reload the page)")


if __name__ == "__main__":
    main()
