#!/usr/bin/env python3
"""
QASPER Dataset EDA, Input→Output Ground-Truth Showcase, and Model Benchmarking Guide.

Reads the preprocessed paper JSONs (data/papers_json/<split>/*.json) and the
preprocessed ground-truth JSONL files (data/qasper_gt/<split>.jsonl) to:
  1. Compute full Exploratory Data Analysis (EDA) across train / validation / test.
  2. Display concrete Input (Document + Question) → Expected Output (Gold Answers +
     Gold Evidence Para IDs) examples from QASPER.
  3. Illustrate how Simple RAG, Sufficient Context, Self-RAG, and the Proposed
     3-way Sufficiency-Aware Pipeline consume these fields for benchmarking.
  4. Generate EDA plots in presentation/figs/eda/ and save eda_summary.json.

Usage:
    python presentation/qasper_eda.py
    python presentation/qasper_eda.py --split test --examples 3
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

PAPERS_DIR = ROOT / "data" / "papers_json"
GT_DIR = ROOT / "data" / "qasper_gt"
DEFAULT_OUT = HERE / "figs" / "eda"
SPLITS = ("train", "validation", "test")


def load_split_papers(split: str) -> dict[str, dict[str, Any]]:
    split_dir = PAPERS_DIR / split
    papers: dict[str, dict[str, Any]] = {}
    if not split_dir.exists():
        return papers
    for p in sorted(split_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            pid = str(d.get("paper_id", "")).strip()
            if pid:
                papers[pid] = d
        except (OSError, ValueError):
            continue
    return papers


def load_split_gt(split: str) -> list[dict[str, Any]]:
    gt_path = GT_DIR / f"{split}.jsonl"
    if not gt_path.exists():
        from qasper_preprocess import build_ground_truth
        build_ground_truth(split, GT_DIR, verbose=True)
    return [
        json.loads(line)
        for line in gt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compute_split_eda(split: str) -> dict[str, Any]:
    papers = load_split_papers(split)
    gt_rows = load_split_gt(split)

    para_counts = [len(p.get("paragraphs", [])) for p in papers.values()]
    word_counts: list[int] = []
    section_counts: Counter[str] = Counter()
    for p in papers.values():
        for para in p.get("paragraphs", []):
            txt = para.get("content", "")
            word_counts.append(len(txt.split()))
            sec = (para.get("section") or "Untitled").split(":::")[0].strip() or "Untitled"
            section_counts[sec] += 1

    answer_types = Counter(r.get("answer_type", "unknown") for r in gt_rows)
    unanimous_ans = sum(1 for r in gt_rows if r.get("unanimous_answerable"))
    unanimous_unans = sum(1 for r in gt_rows if r.get("unanimous_unanswerable"))
    mixed_ans = len(gt_rows) - unanimous_ans - unanimous_unans

    ev_zero = 0
    ev_single = 0
    ev_multi = 0
    for r in gt_rows:
        if not r.get("is_answerable"):
            continue
        n_ev = len(r.get("gold_para_ids") or [])
        if n_ev == 0:
            ev_zero += 1
        elif n_ev == 1:
            ev_single += 1
        else:
            ev_multi += 1

    return {
        "split": split,
        "num_papers": len(papers),
        "num_paragraphs": sum(para_counts),
        "num_questions": len(gt_rows),
        "paras_per_paper_mean": round(float(np.mean(para_counts)), 2) if para_counts else 0.0,
        "paras_per_paper_median": round(float(np.median(para_counts)), 2) if para_counts else 0.0,
        "words_per_para_mean": round(float(np.mean(word_counts)), 2) if word_counts else 0.0,
        "words_per_para_median": round(float(np.median(word_counts)), 2) if word_counts else 0.0,
        "answer_types": dict(answer_types),
        "unanimous_answerable": unanimous_ans,
        "unanimous_unanswerable": unanimous_unans,
        "mixed_answerability": mixed_ans,
        "evidence_0_para": ev_zero,
        "evidence_1_para": ev_single,
        "evidence_multi_para": ev_multi,
        "top_sections": section_counts.most_common(8),
        "para_counts_list": para_counts,
        "word_counts_list": word_counts,
        "_papers": papers,
        "_gt_rows": gt_rows,
    }


def print_eda_report(stats_by_split: dict[str, dict[str, Any]]) -> None:
    print("\n" + "=" * 84)
    print("  QASPER DATASET EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 84)
    print(f"{'Split':<12} {'Papers':>8} {'Paras':>9} {'Qs':>7} {'Unan.Ans':>10} {'Unan.Unan':>10} {'1-Para':>8} {'≥2-Para':>8}")
    print("-" * 84)
    tot_p = tot_pa = tot_q = tot_ua = tot_uu = tot_1 = tot_m = 0
    for s in SPLITS:
        if s not in stats_by_split:
            continue
        d = stats_by_split[s]
        tot_p += d["num_papers"]
        tot_pa += d["num_paragraphs"]
        tot_q += d["num_questions"]
        tot_ua += d["unanimous_answerable"]
        tot_uu += d["unanimous_unanswerable"]
        tot_1 += d["evidence_1_para"]
        tot_m += d["evidence_multi_para"]
        print(
            f"{s:<12} {d['num_papers']:>8,} {d['num_paragraphs']:>9,} {d['num_questions']:>7,} "
            f"{d['unanimous_answerable']:>10,} {d['unanimous_unanswerable']:>10,} "
            f"{d['evidence_1_para']:>8,} {d['evidence_multi_para']:>8,}"
        )
    print("-" * 84)
    print(
        f"{'TOTAL':<12} {tot_p:>8,} {tot_pa:>9,} {tot_q:>7,} "
        f"{tot_ua:>10,} {tot_uu:>10,} {tot_1:>8,} {tot_m:>8,}"
    )
    print("=" * 84)

    for s in SPLITS:
        if s not in stats_by_split:
            continue
        d = stats_by_split[s]
        print(
            f"\n[{s.upper()}] Paras/paper: mean={d['paras_per_paper_mean']}, median={d['paras_per_paper_median']} | "
            f"Words/para: mean={d['words_per_para_mean']}, median={d['words_per_para_median']}"
        )
        print(f"  Answer types : {d['answer_types']}")
        print(f"  Top sections : {', '.join(f'{k} ({v})' for k, v in d['top_sections'][:5])}")


def showcase_input_output_examples(
    stats: dict[str, Any], max_examples: int = 3
) -> None:
    """Print concrete Document + Question (Input) -> Gold GT (Expected Output) -> Model Usage."""
    papers = stats["_papers"]
    rows = stats["_gt_rows"]

    # Pick one single-para answerable, one multi-para answerable, one unanswerable
    picked: list[dict[str, Any]] = []
    for pred in (
        lambda r: r.get("is_answerable") and len(r.get("gold_para_ids") or []) == 1,
        lambda r: r.get("is_answerable") and len(r.get("gold_para_ids") or []) >= 2,
        lambda r: not r.get("is_answerable"),
    ):
        match = next((r for r in rows if pred(r) and r.get("paper_id") in papers), None)
        if match:
            picked.append(match)
    picked = picked[:max_examples]

    print("\n" + "=" * 84)
    print("  INPUT -> EXPECTED OUTPUT SHOWCASE & MODEL BENCHMARKING USAGE")
    print("=" * 84)

    for idx, row in enumerate(picked, 1):
        pid = row["paper_id"]
        paper = papers[pid]
        paras = paper.get("paragraphs", [])
        para_map = {p["para_id"]: p for p in paras}

        print(f"\n--- Example {idx}: {row['question_id']} (paper={pid}, {len(paras)} paragraphs) ---")
        print("INPUT DATA:")
        print(f"  Document : {pid} ({len(paras)} paragraphs, 384-d BGE embeddings + BM25 tokens)")
        if paras:
            preview = paras[0]["content"][:140].replace("\n", " ")
            print(f"  Para[0]  : [para_id={paras[0]['para_id']}, section={paras[0].get('section','')!r}] {preview}...")
        print(f"  Question : {row['question']}")

        print("\nEXPECTED OUTPUT (GROUND TRUTH):")
        print(f"  is_answerable          : {row['is_answerable']}")
        print(f"  answer_type            : {row['answer_type']}")
        print(f"  gold_answers           : {row['gold_answers'][:2]}")
        print(f"  gold_para_ids          : {row['gold_para_ids']}")
        print(f"  annotator_evidence_sets: {row.get('annotator_evidence_sets', [])}")
        for gpid in (row.get("gold_para_ids") or [])[:2]:
            gp = para_map.get(gpid)
            if gp:
                ev_txt = gp["content"][:140].replace("\n", " ")
                print(f"  Evidence [para_id={gpid}]: {ev_txt}...")

        print("\nHOW MODELS BENCHMARK AGAINST THIS:")
        if row["is_answerable"]:
            print("  • Simple RAG         : Retrieves top-5 paras -> computes Evidence Recall & Answer Token-F1 vs gold_answers.")
            print("  • Sufficient Context : Checks binary gate on top-5 -> penalized if it wrongly abstains (False Abstention).")
            print("  • Self-RAG           : Scores [IsRel]/[IsSup] on retrieved paras -> Selective Token-F1 if answered.")
            print("  • Sufficiency-Aware  : Checks E* ⊆ R_k -> SUFFICIENT if all gold_para_ids retrieved, else DISTRIBUTED (retry).")
        else:
            print("  • Simple RAG         : No explicit gate -> risks hallucinating an answer (Over-Confidence Error).")
            print("  • Sufficient Context : Binary gate -> rewarded on Abstention Recall if it abstains.")
            print("  • Self-RAG           : [IsRel]/[IsSup] below threshold -> abstains cleanly.")
            print("  • Sufficiency-Aware  : Gold label = INSUFFICIENT -> rewarded for abstaining without hallucination.")


def save_eda_plots(stats_by_split: dict[str, dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s for s in SPLITS if s in stats_by_split]

    # 1. Corpus & Answerability overview
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(splits))
    papers = [stats_by_split[s]["num_papers"] for s in splits]
    questions = [stats_by_split[s]["num_questions"] for s in splits]

    axes[0].bar(x - 0.18, papers, 0.35, label="Papers", color="#4C72B0")
    axes[0].bar(x + 0.18, questions, 0.35, label="Questions", color="#55A868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.capitalize() for s in splits])
    axes[0].set_title("QASPER Corpus Size by Split", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    unans_a = [stats_by_split[s]["unanimous_answerable"] for s in splits]
    mixed = [stats_by_split[s]["mixed_answerability"] for s in splits]
    unans_u = [stats_by_split[s]["unanimous_unanswerable"] for s in splits]
    axes[1].bar(x, unans_a, 0.5, label="Unanimous Answerable", color="#30d158")
    axes[1].bar(x, mixed, 0.5, bottom=unans_a, label="Mixed", color="#ffd60a")
    axes[1].bar(x, unans_u, 0.5, bottom=np.array(unans_a) + np.array(mixed), label="Unanimous Unanswerable", color="#ff453a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.capitalize() for s in splits])
    axes[1].set_title("Question Answerability Breakdown", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "eda_splits_overview.png", dpi=150)
    plt.close(fig)

    # 2. Answer Types & Evidence Multiplicity (Test Split)
    ref_split = "test" if "test" in stats_by_split else splits[0]
    ref = stats_by_split[ref_split]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    atypes = ["extractive", "abstractive", "boolean", "unanswerable"]
    acounts = [ref["answer_types"].get(t, 0) for t in atypes]
    axes[0].bar(atypes, acounts, color=["#4C72B0", "#55A868", "#DD8452", "#C44E52"])
    axes[0].set_title(f"Answer Types ({ref_split.capitalize()} Split)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    ev_labels = ["0 Text Paras\n(Fig/Table)", "1 Passage\n(Single-Hop)", "≥2 Passages\n(Multi-Hop)"]
    ev_counts = [ref["evidence_0_para"], ref["evidence_1_para"], ref["evidence_multi_para"]]
    axes[1].bar(ev_labels, ev_counts, color=["#86868b", "#34d399", "#64d2ff"])
    axes[1].set_title(f"Evidence Multiplicity ({ref_split.capitalize()} Answerable)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "eda_answer_types_evidence.png", dpi=150)
    plt.close(fig)

    # 3. Document & Paragraph Length Distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(ref["para_counts_list"], bins=25, color="#4C72B0", edgecolor="white")
    axes[0].set_xlabel("Paragraphs per Paper")
    axes[0].set_ylabel("Papers")
    axes[0].set_title(f"Document Length Distribution ({ref_split.capitalize()})", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)

    clipped_words = [min(w, 400) for w in ref["word_counts_list"]]
    axes[1].hist(clipped_words, bins=25, color="#55A868", edgecolor="white")
    axes[1].set_xlabel("Words per Paragraph (clipped at 400)")
    axes[1].set_ylabel("Paragraphs")
    axes[1].set_title(f"Paragraph Word Count ({ref_split.capitalize()})", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "eda_doc_lengths.png", dpi=150)
    plt.close(fig)

    # Save machine-readable summary (strip large raw lists)
    summary = {
        s: {
            k: v
            for k, v in d.items()
            if k not in ("para_counts_list", "word_counts_list", "_papers", "_gt_rows")
        }
        for s, d in stats_by_split.items()
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[eda] Saved EDA plots & eda_summary.json → {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    ap.add_argument("--examples", type=int, default=3, help="Number of Input->Output examples to print")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    target_splits = SPLITS if args.split == "all" else (args.split,)
    stats_by_split = {s: compute_split_eda(s) for s in target_splits}

    print_eda_report(stats_by_split)
    ref_split = "test" if "test" in stats_by_split else target_splits[0]
    showcase_input_output_examples(stats_by_split[ref_split], max_examples=args.examples)
    save_eda_plots(stats_by_split, args.out)


if __name__ == "__main__":
    main()
