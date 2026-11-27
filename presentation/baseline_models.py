#!/usr/bin/env python3
"""
Baseline RAG model runners for QASPER evaluation.

Implements THREE baselines matching the reference repos:
  1. SimpleRAG   – BM25-only retrieval + no sufficiency check
                   (mirrors https://github.com/behitek/simple-rag)
  2. SelfRAG     – retrieve → score ISREL/ISSUP/ISUSE tokens per passage
                   (mirrors https://github.com/AkariAsai/self-rag, scoring mode)
  3. SufCtxRAG   – retrieval + heuristic sufficiency gating
                   (mirrors https://github.com/hljoren/sufficientcontext)

All three use the SAME underlying HybridRetriever (BM25 + BGE) that the main
pipeline uses, so retrieval quality is controlled.  No LLM generation is called
in this module — only retrieval + a lightweight scoring/gating layer — so the
baselines are fast and deterministic.

Usage (standalone):
    python baseline_models.py --gt data/qasper_gt/test.jsonl --out results/baselines/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retriever import HybridRetriever, DATA_PATH  # noqa: E402

# ── default hyper-parameters ──────────────────────────────────────────────────
DEFAULT_K = 5
DEFAULT_ALPHA = 0.7         # BM25 / dense blend weight (used by SufCtxRAG)
SIMPLE_ALPHA = 0.0          # SimpleRAG: BM25-only
SELFRAG_ALPHA = 0.7         # SelfRAG: hybrid like main pipeline
SUFCTX_THRESHOLD = 0.35     # SufCtxRAG: min top-1 score to consider "sufficient"


# =============================================================================
# 1. SimpleRAG  –  BM25-only retrieval, no gating
# =============================================================================

class SimpleRAGBaseline:
    """
    Plain retrieval baseline.

    Decision rule: if the top-1 retrieved paragraph score > min_score the
    question is considered *answerable*; otherwise it abstains.  This is the
    simplest possible RAG: no LLM, no gating.
    """

    name = "SimpleRAG"

    def __init__(
        self,
        retriever: HybridRetriever,
        k: int = DEFAULT_K,
        min_score: float = 0.1,
    ) -> None:
        self.retriever = retriever
        self.k = k
        self.min_score = min_score

    def run(self, question: str, paper_id: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        results = self.retriever.retrieve(
            question, k=self.k, alpha=SIMPLE_ALPHA, paper_id=paper_id
        )
        elapsed = time.perf_counter() - t0
        top1_score = results[0]["score"] if results else 0.0
        retrieved_ids = [r["para_id"] for r in results]
        pred_ans = top1_score > self.min_score
        return {
            "model": self.name,
            "predicted_answerable": pred_ans,
            "predicted_label": "SUFFICIENT" if pred_ans else "INSUFFICIENT",
            "top1_score": top1_score,
            "retrieved_para_ids": retrieved_ids,
            "num_retrieved": len(results),
            "rounds": 1,
            "latency_s": elapsed,
        }


# =============================================================================
# 2. SelfRAG  –  ISREL / adaptive retrieval (score-based approximation)
# =============================================================================
# The original Self-RAG (Asai et al., 2023) generates special reflection tokens
# (ISREL, ISSUP, ISUSE) inline.  Without the fine-tuned Self-RAG model weights
# we approximate the ISREL signal using the retrieval score and a lightweight
# lexical overlap heuristic for ISSUP.

def _token_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    """Micro-averaged token F1 (used as ISSUP proxy)."""
    if not pred_tokens or not gold_tokens:
        return 0.0
    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)
    common = pred_set & gold_set
    if not common:
        return 0.0
    p = len(common) / len(pred_set)
    r = len(common) / len(gold_set)
    return 2 * p * r / (p + r)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class SelfRAGBaseline:
    """
    Self-RAG approximation (score-based, no LLM weights required).

    Retrieval decision:  if the best single-passage *relevance* score exceeds
    `rel_threshold`, the passage is used.  ISUSE is approximated as the
    proportion of passages that are both relevant and supportive.
    """

    name = "SelfRAG"

    def __init__(
        self,
        retriever: HybridRetriever,
        k: int = DEFAULT_K,
        rel_threshold: float = 0.4,
        sup_threshold: float = 0.15,
        max_rounds: int = 2,
    ) -> None:
        self.retriever = retriever
        self.k = k
        self.rel_threshold = rel_threshold
        self.sup_threshold = sup_threshold
        self.max_rounds = max_rounds

    def _isrel(self, passage_score: float) -> bool:
        return passage_score >= self.rel_threshold

    def _issup(self, question_tokens: list[str], passage_content: str) -> float:
        """Approximation: token-level F1 between question and passage."""
        return _token_f1(question_tokens, _tokenize(passage_content))

    def run(self, question: str, paper_id: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_tokens = _tokenize(question)
        all_retrieved: list[dict] = []
        relevant_ids: list[int] = []
        rounds_used = 0

        for _round in range(self.max_rounds):
            rounds_used += 1
            results = self.retriever.retrieve(
                question, k=self.k, alpha=SELFRAG_ALPHA, paper_id=paper_id
            )
            new_relevant = False
            for r in results:
                if self._isrel(r["score"]):
                    sup = self._issup(q_tokens, r["content"])
                    r["issup_score"] = sup
                    r["isrel"] = True
                    if r["para_id"] not in {x["para_id"] for x in all_retrieved}:
                        all_retrieved.append(r)
                        relevant_ids.append(r["para_id"])
                        new_relevant = True
                else:
                    r["isrel"] = False
                    r["issup_score"] = 0.0

            # Adaptive stopping: no new relevant passages → stop early
            if not new_relevant:
                break

        isuse_scores = [r["issup_score"] for r in all_retrieved if r.get("isrel")]
        isuse_mean = sum(isuse_scores) / len(isuse_scores) if isuse_scores else 0.0
        predicted_answerable = len(relevant_ids) > 0 and isuse_mean >= self.sup_threshold
        elapsed = time.perf_counter() - t0

        return {
            "model": self.name,
            "predicted_answerable": predicted_answerable,
            "predicted_label": "SUFFICIENT" if predicted_answerable else "INSUFFICIENT",
            "top1_score": all_retrieved[0]["score"] if all_retrieved else 0.0,
            "retrieved_para_ids": [r["para_id"] for r in all_retrieved],
            "num_retrieved": len(all_retrieved),
            "num_relevant": len(relevant_ids),
            "isuse_mean": isuse_mean,
            "rounds": rounds_used,
            "latency_s": elapsed,
        }


# =============================================================================
# 3. SufficientContext RAG  –  heuristic sufficiency gating
# =============================================================================
# Mirrors the idea in hljoren/sufficientcontext: retrieve passages, then apply
# a *sufficiency check* before answering.  Here we approximate the check with
# the retrieval score and lexical coverage of the question tokens.

def _coverage(question_tokens: list[str], passages: list[dict]) -> float:
    """Fraction of unique question content tokens found in any passage."""
    if not question_tokens:
        return 0.0
    all_passage_tokens: set[str] = set()
    for p in passages:
        all_passage_tokens.update(_tokenize(p.get("content", "")))
    covered = sum(1 for t in question_tokens if t in all_passage_tokens)
    return covered / len(question_tokens)


class SufficientContextBaseline:
    """
    Sufficient-context baseline (hljoren/sufficientcontext approximation).

    After retrieval, computes a *sufficiency score* from:
      - top-1 retrieval score (relevance signal)
      - token coverage of the question by the retrieved passages
    If the combined score exceeds the threshold the question is answered,
    otherwise the system abstains (NOT SUFFICIENT).
    """

    name = "SufCtxRAG"

    def __init__(
        self,
        retriever: HybridRetriever,
        k: int = DEFAULT_K,
        threshold: float = SUFCTX_THRESHOLD,
        alpha: float = DEFAULT_ALPHA,
        coverage_weight: float = 0.4,
    ) -> None:
        self.retriever = retriever
        self.k = k
        self.threshold = threshold
        self.alpha = alpha
        self.coverage_weight = coverage_weight

    def run(self, question: str, paper_id: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        results = self.retriever.retrieve(
            question, k=self.k, alpha=self.alpha, paper_id=paper_id
        )
        elapsed = time.perf_counter() - t0

        q_tokens = [t for t in _tokenize(question) if len(t) > 2]
        top1_score = results[0]["score"] if results else 0.0
        coverage = _coverage(q_tokens, results)

        # Weighted combination: relevance + coverage
        sufficiency_score = (
            (1 - self.coverage_weight) * top1_score
            + self.coverage_weight * coverage
        )
        predicted_answerable = sufficiency_score >= self.threshold

        return {
            "model": self.name,
            "predicted_answerable": predicted_answerable,
            "predicted_label": "SUFFICIENT" if predicted_answerable else "INSUFFICIENT",
            "top1_score": top1_score,
            "coverage": coverage,
            "sufficiency_score": sufficiency_score,
            "retrieved_para_ids": [r["para_id"] for r in results],
            "num_retrieved": len(results),
            "rounds": 1,
            "latency_s": elapsed,
        }


# =============================================================================
# Batch runner
# =============================================================================

def run_baselines_on_gt(
    gt_path: Path,
    out_dir: Path,
    split: str = "test",
    k: int = DEFAULT_K,
    max_questions: int | None = None,
    verbose: bool = True,
) -> dict[str, Path]:
    """
    Run all three baselines over a ground-truth JSONL file.

    Returns a dict of {model_name: output_jsonl_path}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"[baselines] Loading retriever for split '{split}' …", flush=True)

    retriever = HybridRetriever(DATA_PATH, split=split)
    para_lookup = {p["para_id"]: p["content"][:512] for p in retriever.paragraphs}

    models = [
        SimpleRAGBaseline(retriever, k=k),
        SelfRAGBaseline(retriever, k=k),
        SufficientContextBaseline(retriever, k=k),
    ]

    # Pre-open output files
    out_files: dict[str, Any] = {m.name: (out_dir / f"{m.name}.jsonl").open("w", encoding="utf-8") for m in models}
    out_paths: dict[str, Path] = {m.name: out_dir / f"{m.name}.jsonl" for m in models}

    rows = [json.loads(l) for l in gt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_questions:
        rows = rows[:max_questions]

    if verbose:
        print(f"[baselines] Evaluating {len(rows)} questions …", flush=True)

    for idx, row in enumerate(rows):
        q = row["question"]
        pid = row.get("paper_id")

        for model in models:
            try:
                pred = model.run(q, paper_id=pid)
            except Exception as e:
                pred = {
                    "model": model.name,
                    "predicted_answerable": False,
                    "predicted_label": "INSUFFICIENT",
                    "error": str(e),
                    "top1_score": 0.0,
                    "retrieved_para_ids": [],
                    "num_retrieved": 0,
                    "rounds": 1,
                    "latency_s": 0.0,
                }

            # Derive an extractive answer from the top retrieved paragraph
            # (best-effort proxy; models without generation use this for Token-F1)
            if pred.get("predicted_answerable") and pred.get("retrieved_para_ids") and not pred.get("generated_answer"):
                top_pid = pred["retrieved_para_ids"][0]
                pred["generated_answer"] = para_lookup.get(top_pid, "")
            elif not pred.get("predicted_answerable"):
                pred["generated_answer"] = ""

            out_row = {
                "question_id": row["question_id"],
                "paper_id": row["paper_id"],
                "question": q,
                "is_answerable": row["is_answerable"],
                "unanimous_answerable": row.get("unanimous_answerable", row["is_answerable"]),
                "unanimous_unanswerable": row.get("unanimous_unanswerable", not row["is_answerable"]),
                "is_multi_paragraph": row.get("is_multi_paragraph", False),
                "gold_para_ids": row["gold_para_ids"],
                "annotator_evidence_sets": row.get("annotator_evidence_sets", []),
                "gold_answers": row["gold_answers"],
                "answer_type": row["answer_type"],
                **pred,
            }
            out_files[model.name].write(json.dumps(out_row, ensure_ascii=False) + "\n")

        if verbose and (idx + 1) % 50 == 0:
            print(f"  … {idx + 1}/{len(rows)}", flush=True)

    for fh in out_files.values():
        fh.close()

    if verbose:
        for name, path in out_paths.items():
            print(f"[baselines] {name} → {path}", flush=True)

    return out_paths


# =============================================================================
# CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, default=ROOT / "data" / "qasper_gt" / "test.jsonl",
                    help="Ground-truth JSONL from qasper_preprocess.py")
    ap.add_argument("--split", choices=("train", "validation", "test"), default="test")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "baseline_results")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--max-questions", type=int, default=None)
    args = ap.parse_args()

    if not args.gt.exists():
        sys.exit(f"Ground-truth file not found: {args.gt}\nRun qasper_preprocess.py first.")

    run_baselines_on_gt(
        args.gt,
        args.out / args.split,
        split=args.split,
        k=args.k,
        max_questions=args.max_questions,
    )


if __name__ == "__main__":
    main()
