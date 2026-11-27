#!/usr/bin/env python3
"""Model-agnostic metrics for the comparative benchmark -> presentation/figs/benchmark.json (read by the website).

Every metric uses only what any QA system exposes: its final answer text, whether it abstained, the paragraphs it
retrieved, and its latency. Gold labels come from data/qasper_gt/<split>.jsonl.

Answer quality (official QASPER / SQuAD normalisation: lower-case, strip punctuation and a/an/the, collapse spaces):
  answer_f1         official QASPER Answer-F1 over ALL questions: best token-F1 against the annotators' answers;
                    an unanswerable question scores 1 if the system abstains and 0 otherwise.
  answerable_f1     token-F1 over answerable questions; an abstention scores 0.
  selective_f1      token-F1 over the answerable questions the system chose to answer.
  exact_match       best exact match against any reference (answerable questions, abstention = 0).
Abstention:
  coverage          share of questions answered.
  abstention_recall share of unanswerable questions on which the system abstains (higher = safer).
  hallucination_rate share of unanswerable questions answered anyway (= 1 - abstention_recall).
  false_abstention  share of answerable questions refused (lower = less over-cautious).
  decision_accuracy share of questions with the right decision (answer if answerable, abstain if not).
Evidence (final context the answer was generated from):
  evidence_recall   max over annotators of |retrieved ∩ gold| / |gold|, answerable questions.
  complete_evidence share of answerable questions whose context holds one annotator's complete evidence set.
Cost: mean latency (s), LLM calls, retrieval rounds.

95% confidence intervals: 2,000 bootstrap resamples of questions; differences vs ours use paired resampling.
Sufficient Context's selective generation (Joren et al., 2025) is fitted here: a logistic regression on
[autorater P(sufficient), self-rated P(True)] predicting whether the draft answer is correct (token-F1 >= 0.5 on an
answerable question), with 5-fold cross-fitting; the abstention threshold is chosen on the training folds to
maximise Answer-F1. Its accuracy-coverage curve is exported as well.
"""
from __future__ import annotations

import collections
import json
import math
import random
import re
import string
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "main.py").exists() else HERE.parent
GT = ROOT / "data" / "qasper_gt"
BENCH = ROOT / "data" / "benchmark"
FIG = (HERE if HERE.name == "presentation" else ROOT / "presentation") / "figs" / "benchmark.json"
SYSTEM_ORDER = ["ours", "simple_rag", "self_rag", "suff_context", "dpr"]
LABELS = {"ours": "Ours (sufficiency-aware)", "simple_rag": "Simple RAG", "self_rag": "Self-RAG",
          "suff_context": "Sufficient Context", "dpr": "DPR"}
HEADLINE = ["answer_f1", "answerable_f1", "selective_f1", "exact_match", "coverage", "abstention_recall", "hallucination_rate",
            "false_abstention", "decision_accuracy", "evidence_recall", "complete_evidence", "latency_s", "llm_calls", "rounds"]


# ---------------------------------------------------------------------------------------------------- text
def norm(s: str) -> str:
    s = str(s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def tok_f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def best_f1(pred: str, golds: list[str]) -> float:
    return max((tok_f1(pred, g) for g in golds if str(g).strip()), default=0.0)


def best_em(pred: str, golds: list[str]) -> float:
    return float(any(norm(pred) == norm(g) for g in golds if str(g).strip()))


def stratum(g: dict):
    if g.get("unanimous_unanswerable"):
        return "unanswerable"
    if not g.get("unanimous_answerable"):
        return None
    n = len(g.get("gold_para_ids") or [])
    return None if n == 0 else ("single" if n == 1 else "multi")


def evid(retrieved: list, g: dict) -> tuple[float, float]:
    sets = [set(int(x) for x in s) for s in g.get("annotator_evidence_sets") or [] if s]
    R = set(int(x) for x in retrieved or [])
    if not sets:
        return float("nan"), float("nan")
    return max(len(R & s) / len(s) for s in sets), float(any(s <= R for s in sets))


# ---------------------------------------------------------------------------------------------------- per question
def score_row(r: dict, g: dict) -> dict:
    unans = stratum(g) == "unanswerable"
    abst = bool(r.get("abstained"))
    golds = g.get("gold_answers") or []
    f1 = 0.0 if abst else best_f1(r.get("answer", ""), golds)
    final = (r.get("retrieved") or [[]])[-1]
    er, ce = (float("nan"), float("nan")) if unans else evid(final, g)
    return {"qid": g["question_id"], "stratum": stratum(g), "abst": abst, "unans": unans,
            "answer_f1": (1.0 if abst else 0.0) if unans else f1,
            "answerable_f1": None if unans else f1,
            "selective_f1": None if (unans or abst) else f1,
            "exact_match": None if unans else (0.0 if abst else best_em(r.get("answer", ""), golds)),
            "coverage": 0.0 if abst else 1.0,
            "abstention_recall": (1.0 if abst else 0.0) if unans else None,
            "hallucination_rate": (0.0 if abst else 1.0) if unans else None,
            "false_abstention": None if unans else (1.0 if abst else 0.0),
            "decision_accuracy": float(abst == unans),
            "evidence_recall": None if unans or er != er else er,
            "complete_evidence": None if unans or ce != ce else ce,
            "latency_s": float(r.get("latency_s") or 0), "llm_calls": float(r.get("llm_calls") or 0),
            "rounds": float(r.get("rounds") or 0), "error": bool(r.get("error"))}


def agg(rows: list[dict], key: str):
    v = [x[key] for x in rows if x.get(key) is not None]
    return (sum(v) / len(v)) if v else None


def bootstrap(rows: list[dict], key: str, B: int = 2000, seed: int = 7):
    v = [x[key] for x in rows if x.get(key) is not None]
    if len(v) < 5:
        return None
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(B))
    return [round(ms[int(.025 * B)], 4), round(ms[int(.975 * B) - 1], 4)]


def paired_delta(a: dict, b: dict, qids: list, key: str, B: int = 2000, seed: int = 11):
    pairs = [(a[q][key], b[q][key]) for q in qids if a[q].get(key) is not None and b[q].get(key) is not None]
    if len(pairs) < 5:
        return None
    d = [x - y for x, y in pairs]
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(B))
    lo, hi = ms[int(.025 * B)], ms[int(.975 * B) - 1]
    return {"diff": round(sum(d) / len(d), 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(d), "significant": lo > 0 or hi < 0}


# ---------------------------------------------------------------------------------------------------- Sufficient Context selective generation
def _lr_fit(X, y, iters=600, lr=0.5, l2=1e-3):
    w = [0.0] * (len(X[0]) + 1)
    for _ in range(iters):
        g = [0.0] * len(w)
        for xi, yi in zip(X, y):
            z = w[0] + sum(a * b for a, b in zip(w[1:], xi))
            p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            e = p - yi
            g[0] += e
            for j, a in enumerate(xi):
                g[j + 1] += e * a
        w = [wj - lr * (gj / len(X) + l2 * wj) for wj, gj in zip(w, g)]
    return w


def _lr_p(w, x):
    z = w[0] + sum(a * b for a, b in zip(w[1:], x))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def suff_context_selective(recs: list[dict], gt: dict) -> tuple[list[dict], dict]:
    """Cross-fitted selective generation; returns records with the fitted abstention decision and the curve."""
    rows = [r for r in recs if r.get("p_suff") is not None and r.get("p_true") is not None]
    if len(rows) < 20:
        return recs, {}
    def correct(r):
        g = gt[r["question_id"]]
        return 0 if stratum(g) == "unanswerable" else int(best_f1(r.get("draft", r.get("answer", "")), g.get("gold_answers") or []) >= 0.5)
    X = [[r["p_suff"], r["p_true"]] for r in rows]
    y = [correct(r) for r in rows]
    k = 5
    folds = [list(range(i, len(rows), k)) for i in range(k)]
    score = [0.0] * len(rows)
    thr_of = [0.5] * len(rows)
    weights = []
    for f in folds:
        tr = [i for i in range(len(rows)) if i not in set(f)]
        w = _lr_fit([X[i] for i in tr], [y[i] for i in tr])
        weights.append(w)
        # threshold maximising Answer-F1 on the training folds
        best = (-1, 0.5)
        for t in [i / 40 for i in range(41)]:
            tot = 0.0
            for i in tr:
                r, g = rows[i], gt[rows[i]["question_id"]]
                ans = _lr_p(w, X[i]) >= t
                if stratum(g) == "unanswerable":
                    tot += 0.0 if ans else 1.0
                else:
                    tot += best_f1(r.get("draft", ""), g.get("gold_answers") or []) if ans else 0.0
            if tot > best[0]:
                best = (tot, t)
        for i in f:
            score[i] = _lr_p(w, X[i])
            thr_of[i] = best[1]
    out = []
    for r, s, t in zip(rows, score, thr_of):
        r2 = dict(r)
        keep = s >= t and not re.search(r"not enough context", r.get("draft", ""), re.I)
        r2["abstained"] = not keep
        r2["answer"] = r.get("draft", r.get("answer", "")) if keep else "Not enough context to answer the question."
        r2["sel_score"] = round(s, 4)
        out.append(r2)
    # accuracy-coverage curve over the cross-fitted scores
    order = sorted(range(len(rows)), key=lambda i: -score[i])
    curve = []
    for c in range(1, len(order) + 1):
        ans_idx = order[:c]
        f1s = []
        for i in ans_idx:
            g = gt[rows[i]["question_id"]]
            f1s.append(0.0 if stratum(g) == "unanswerable" else best_f1(rows[i].get("draft", ""), g.get("gold_answers") or []))
        if c % max(1, len(order) // 25) == 0 or c == len(order):
            curve.append([round(c / len(order), 3), round(sum(f1s) / len(f1s), 4)])
    w_mean = [round(sum(w[j] for w in weights) / len(weights), 4) for j in range(3)]
    return out, {"curve": curve, "weights": {"bias": w_mean[0], "p_suff": w_mean[1], "p_true": w_mean[2]},
                 "thresholds": sorted(set(round(t, 3) for t in thr_of))}


# ---------------------------------------------------------------------------------------------------- retrieval-only
def retrieval_metrics(path: Path, gt: dict) -> dict:
    if not path.exists():
        return {}
    recs = [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]
    out = {}
    names = sorted({r for x in recs for r in x["rank"]})
    for name in names:
        rows = []
        for x in recs:
            g = gt.get(x["question_id"])
            rk = x["rank"].get(name)
            if not g or rk is None:
                continue
            sets = [set(int(v) for v in s) for s in g.get("annotator_evidence_sets") or [] if s]
            if not sets:
                continue
            gold = set().union(*sets)
            row = {"multi": len(g.get("gold_para_ids") or []) >= 2}
            for k in (1, 3, 5, 10, 15):
                R = set(rk[:k])
                row[f"recall@{k}"] = max(len(R & s) / len(s) for s in sets)
                row[f"complete@{k}"] = float(any(s <= R for s in sets))
            first = next((i for i, p in enumerate(rk, 1) if p in gold), None)
            row["mrr"] = 1 / first if first else 0.0
            rows.append(row)
        if not rows:
            continue
        keys = [k for k in rows[0] if k != "multi"]
        m = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}
        m["n"] = len(rows)
        for lab, sub in (("single", [r for r in rows if not r["multi"]]), ("multi", [r for r in rows if r["multi"]])):
            if sub:
                m[lab] = {k: round(sum(r[k] for r in sub) / len(sub), 4) for k in ("recall@5", "recall@15", "complete@5", "complete@15", "mrr")}
                m[lab]["n"] = len(sub)
        m["ci_recall@5"] = bootstrap(rows, "recall@5")
        out[name] = m
    return out


# ---------------------------------------------------------------------------------------------------- main entry
def write_metrics(split: str = "test") -> dict:
    gt = {}
    p = GT / f"{split}.jsonl"
    for line in p.read_text("utf-8").splitlines():
        if line.strip():
            g = json.loads(line)
            gt[g["question_id"]] = g
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "split": split, "labels": LABELS, "retrieval": {}, "qa": {}}
    for scope in ("paper", "split"):
        r = retrieval_metrics(BENCH / f"retrieval_{scope}.jsonl", gt)
        if r:
            res["retrieval"][scope] = r
    try:
        res["sample"] = json.loads((BENCH / "sample.json").read_text("utf-8"))
        res["sample"].pop("question_ids", None)
    except (OSError, ValueError):
        res["sample"] = {}
    # full-test stratum proportions, for population-weighted Answer-F1
    pop = collections.Counter(stratum(g) for g in gt.values() if stratum(g))
    for scope in ("paper", "split"):
        d = BENCH / scope
        if not d.exists():
            continue
        recs = {}
        for s in SYSTEM_ORDER:
            f = d / f"{s}.jsonl"
            if f.exists():
                rows = [json.loads(l) for l in f.read_text("utf-8").splitlines() if l.strip()]
                rows = [x for x in rows if x.get("question_id") in gt]
                if rows:
                    recs[s] = {x["question_id"]: x for x in rows}
        if not recs:
            continue
        extra = {}
        if "suff_context" in recs:
            fitted, info = suff_context_selective(list(recs["suff_context"].values()), gt)
            recs["suff_context"] = {x["question_id"]: x for x in fitted}
            extra["suff_context"] = info
        common = sorted(set.intersection(*(set(v) for v in recs.values())))
        if not common:
            continue
        scored = {s: {q: score_row(recs[s][q], gt[q]) for q in common} for s in recs}
        block = {"n": len(common), "strata": dict(collections.Counter(gt[q] and stratum(gt[q]) for q in common)),
                 "systems": {}, "deltas": {}, "by_stratum": {}, "extra": extra, "examples": []}
        for s, rows_by in scored.items():
            rows = list(rows_by.values())
            m = {k: (round(agg(rows, k), 4) if agg(rows, k) is not None else None) for k in HEADLINE}
            m["errors"] = sum(r["error"] for r in rows)
            m["ci"] = {k: bootstrap(rows, k) for k in ("answer_f1", "answerable_f1", "abstention_recall", "false_abstention",
                                                        "decision_accuracy", "evidence_recall", "complete_evidence")}
            # Answer-F1 re-weighted to the full test split's mix of single / multi / unanswerable questions
            num = den = 0.0
            for st, w in pop.items():
                sub = [r["answer_f1"] for r in rows if r["stratum"] == st]
                if sub:
                    num += w * sum(sub) / len(sub)
                    den += w
            m["answer_f1_pop"] = round(num / den, 4) if den else None
            block["systems"][s] = m
            block["by_stratum"][s] = {st: {k: (round(agg([r for r in rows if r["stratum"] == st], k), 4)
                                                if agg([r for r in rows if r["stratum"] == st], k) is not None else None)
                                           for k in ("answer_f1", "coverage", "evidence_recall", "complete_evidence", "latency_s")}
                                      for st in ("single", "multi", "unanswerable")}
        if "ours" in scored:
            for s in scored:
                if s != "ours":
                    block["deltas"][s] = {k: paired_delta(scored["ours"], scored[s], common, k)
                                          for k in ("answer_f1", "answerable_f1", "abstention_recall", "false_abstention",
                                                    "decision_accuracy", "evidence_recall", "complete_evidence")}
        for q in common[:40]:
            g = gt[q]
            block["examples"].append({"qid": q, "question": g["question"], "stratum": stratum(g),
                                      "gold": (g.get("gold_answers") or ["(unanswerable)"])[:2],
                                      "systems": {s: {"answer": str(recs[s][q].get("answer", ""))[:300], "abstained": scored[s][q]["abst"],
                                                      "f1": round(scored[s][q]["answer_f1"], 3)} for s in scored}})
        res["qa"][scope] = block
    FIG.parent.mkdir(parents=True, exist_ok=True)
    FIG.write_text(json.dumps(res, indent=1), "utf-8")
    return res


if __name__ == "__main__":
    import sys
    out = write_metrics(sys.argv[1] if len(sys.argv) > 1 else "test")
    for scope, b in out["qa"].items():
        print(f"\n[{scope}] n={b['n']} {b['strata']}")
        for s, m in b["systems"].items():
            print(f"  {LABELS[s]:<26} F1={m['answer_f1']}  abst.rec={m['abstention_recall']}  false.abst={m['false_abstention']}  "
                  f"evid={m['evidence_recall']}  lat={m['latency_s']}s")
    for scope, r in out["retrieval"].items():
        print(f"\n[retrieval/{scope}]")
        for name, m in r.items():
            print(f"  {name:<8} R@5={m['recall@5']}  R@15={m['recall@15']}  complete@5={m['complete@5']}  MRR={m['mrr']}  n={m['n']}")
