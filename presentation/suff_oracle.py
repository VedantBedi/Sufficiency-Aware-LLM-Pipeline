"""Ground-truth ('oracle') sufficiency of the hybrid retriever's evidence on every QASPER test question."""
from __future__ import annotations
import collections, json
from pathlib import Path

def stratum(g):
    if g.get("unanimous_unanswerable"): return "unanswerable"
    if not g.get("unanimous_answerable"): return "mixed"
    n = len(g.get("gold_para_ids") or [])
    return "figure" if n == 0 else ("single" if n == 1 else "multi")

def judge(ctx, sets):
    """Ideal sufficiency label of a context: complete gold set -> SUFFICIENT, some gold -> INCOMPLETE, none -> NOT SUFFICIENT."""
    if any(e <= ctx for e in sets): return "SUFFICIENT"
    if ctx & set().union(*sets): return "INCOMPLETE"
    return "NOT SUFFICIENT"

def oracle(gt_rows, ranks):
    """Simulate the pipeline with an ideal classifier on the hybrid ranking (k = 5, 10, 15).
    Round 3 uses the original query's top-15 (the expanded query is not simulated)."""
    out = []
    for g in gt_rows:
        s = stratum(g)
        sets = [set(int(v) for v in e) for e in g.get("annotator_evidence_sets") or [] if e]
        rk = ranks.get(g["question_id"])
        labels = []
        if s == "unanswerable":
            labels = ["NOT SUFFICIENT"]
        elif sets and rk is not None:
            for k in (5, 10, 15):
                labels.append(judge(set(rk[:k]), sets))
                if labels[-1] != "INCOMPLETE": break
        if not labels: o = "no_text_evidence"
        elif labels[-1] == "SUFFICIENT": o = f"suff_r{len(labels)}"
        elif labels[-1] == "NOT SUFFICIENT": o = "abstain_ns"
        else: o = "abstain_inc"
        out.append({"qid": g["question_id"], "stratum": s, "outcome": o, "first": labels[0] if labels else None, "labels": labels})
    return out

def summarise(rows):
    C = collections.Counter
    by = collections.defaultdict(C)
    for r in rows: by[r["stratum"]][r["outcome"]] += 1
    return {"n": len(rows), "outcome": dict(C(r["outcome"] for r in rows)), "first": dict(C(r["first"] for r in rows if r["first"])),
            "strata": dict(C(r["stratum"] for r in rows)), "by_stratum": {k: dict(v) for k, v in by.items()},
            "rounds": rounds(rows)}

def rounds(rows):
    """Label counts per retrieval round: {"1": {"SUFFICIENT": n, ...}, "2": {...}, "3": {...}}."""
    out = collections.defaultdict(collections.Counter)
    for r in rows:
        for i, lab in enumerate(r.get("labels") or []):
            out[str(i + 1)][lab] += 1
    return {k: dict(v) for k, v in sorted(out.items())}

if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1])
    gt = [json.loads(l) for l in (root / "data/qasper_gt/test.jsonl").open()]
    rk = {}
    for l in (root / "data/benchmark/retrieval_paper.jsonl").open():
        x = json.loads(l); rk[x["question_id"]] = x["rank"]["hybrid"]
    print(json.dumps(summarise(oracle(gt, rk)), indent=1))
