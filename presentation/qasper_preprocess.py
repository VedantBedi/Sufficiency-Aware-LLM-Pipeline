#!/usr/bin/env python3
"""
QASPER Ground-Truth Pre-processing for Baseline Evaluation.

Loads the QASPER dataset from the local HuggingFace cache and the prepared
paper-JSON files, then builds a flat ground-truth JSONL where every row is:

    {
        "paper_id":        str,
        "split":           "train" | "validation" | "test",
        "question_id":     str,          # paper_id + "_q" + index
        "question":        str,
        "answer_type":     str,          # "abstractive" | "extractive" | "boolean" | "unanswerable"
        "gold_answers":    [str, ...],   # all annotator answers (normalized)
        "gold_para_ids":   [int, ...],   # paragraph IDs that are labelled as evidence
        "gold_evidence":   [str, ...],   # raw evidence strings from annotations
        "is_answerable":   bool,
        "num_annotators":  int,
    }

Usage:
    python qasper_preprocess.py                        # processes all 3 splits → data/qasper_gt/
    python qasper_preprocess.py --split test           # just the test split
    python qasper_preprocess.py --out /tmp/gt          # custom output directory
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets import load_dataset  # noqa: E402

DATASET_NAME = "allenai/qasper"
DATASET_REVISION = "06806e4608976fc2fac0a090ac425d5b2b29caf4"
DATASET_CONFIG = "qasper"
PARQUET_FILES = {
    split: (
        f"https://huggingface.co/datasets/{DATASET_NAME}/resolve/"
        f"{DATASET_REVISION}/{DATASET_CONFIG}/{split}/0000.parquet"
    )
    for split in ("train", "validation", "test")
}
PAPERS_DIR = ROOT / "data" / "papers_json"
CACHE_DIR = ROOT / "data" / "cache" / "datasets"


# ---------------------------------------------------------------------------
# Normalisation helpers (keep identical to build_classifier_examples.py)
# ---------------------------------------------------------------------------

def normalize(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("\u00a0", " ")).strip().casefold()


def safe_filename(paper_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id.strip())
    if not safe or safe in {".", ".."}:
        import hashlib
        safe = hashlib.sha256(paper_id.encode()).hexdigest()[:16]
    return safe


# ---------------------------------------------------------------------------
# Answer-type detection
# ---------------------------------------------------------------------------

def detect_answer_type(ann: dict) -> str:
    """Return the dominant answer type from one annotator annotation dict."""
    if ann.get("unanswerable"):
        return "unanswerable"
    if ann.get("yes_no") is not None:
        return "boolean"
    if ann.get("extractive_spans"):
        return "extractive"
    if ann.get("free_form_answer"):
        return "abstractive"
    return "unanswerable"


def annotation_text(ann: dict) -> str:
    """Return the string answer from one annotator annotation dict."""
    if ann.get("unanswerable"):
        return ""
    yn = ann.get("yes_no")
    if yn is not None:
        return "yes" if yn else "no"
    spans = ann.get("extractive_spans") or []
    if spans:
        return " | ".join(str(s) for s in spans)
    fa = ann.get("free_form_answer")
    return str(fa).strip() if fa else ""


# ---------------------------------------------------------------------------
# QASPER schema helpers (handles both struct-of-arrays and list-of-dicts)
# ---------------------------------------------------------------------------

def iter_annotations(qas: dict, q_index: int):
    """Yield individual annotator dicts for question q_index."""
    all_answers = qas.get("answers") or []
    if q_index >= len(all_answers):
        return
    item = all_answers[q_index]

    # Case 1: list of annotator dicts
    if isinstance(item, list):
        yield from (a for a in item if isinstance(a, dict))
        return

    # Case 2: struct of parallel arrays (Parquet flattening)
    if not isinstance(item, dict):
        return
    answers = item.get("answer")
    if isinstance(answers, list):
        yield from (a for a in answers if isinstance(a, dict))
        return
    yield item


def build_content_to_ids(paragraphs: list[dict]) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    for p in paragraphs:
        key = normalize(p.get("content", ""))
        mapping.setdefault(key, []).append(p["para_id"])
    return mapping


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

def build_ground_truth(split: str, out_dir: Path, verbose: bool = True) -> Path:
    split_dir = PAPERS_DIR / split
    if not split_dir.exists() or not any(split_dir.glob("*.json")):
        raise FileNotFoundError(
            f"No pre-processed paper JSON found for split '{split}' in {split_dir}.\n"
            "Run the pipeline's build_qasper_json.py (or scripts/build_papers.py) first."
        )

    if verbose:
        print(f"[qasper_preprocess] Loading QASPER '{split}' split …", flush=True)

    dataset = load_dataset(
        "parquet",
        data_files={split: PARQUET_FILES[split]},
        split=split,
        cache_dir=str(CACHE_DIR),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split}.jsonl"

    written = skipped = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for record in dataset:
            paper_id = str(record.get("id", "")).strip()
            if not paper_id:
                skipped += 1
                continue

            # Load the pre-built paper JSON (which has para_id + dense_embedding)
            json_path = split_dir / f"{safe_filename(paper_id)}.json"
            try:
                paper = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                if verbose:
                    print(f"  [skip] {paper_id}: paper JSON not found", flush=True)
                skipped += 1
                continue

            if paper.get("paper_id") != paper_id:
                skipped += 1
                continue

            paragraphs = paper.get("paragraphs") or []
            content_to_ids = build_content_to_ids(paragraphs)

            qas = record.get("qas") or {}
            questions = qas.get("question") or []

            for q_idx, question in enumerate(questions):
                q_text = str(question or "").strip()
                if not q_text:
                    continue

                ann_list = list(iter_annotations(qas, q_idx))
                if not ann_list:
                    continue

                gold_answers: list[str] = []
                gold_para_ids: set[int] = set()
                annotator_evidence_sets: list[list[int]] = []
                gold_evidence: list[str] = []
                answer_types: list[str] = []
                unans_flags: list[bool] = []

                for ann in ann_list:
                    unans_flags.append(bool(ann.get("unanswerable")))
                    atype = detect_answer_type(ann)
                    answer_types.append(atype)
                    ans_text = annotation_text(ann)
                    if ans_text:
                        gold_answers.append(ans_text)

                    ann_pids: set[int] = set()
                    for ev in (ann.get("evidence") or []):
                        ev_str = str(ev or "").strip()
                        if ev_str:
                            gold_evidence.append(ev_str)
                            matched = content_to_ids.get(normalize(ev_str), [])
                            ann_pids.update(matched)
                            gold_para_ids.update(matched)
                    if not ann.get("unanswerable"):
                        annotator_evidence_sets.append(sorted(ann_pids))

                # Dominant answer type (majority vote, prefer non-unanswerable)
                from collections import Counter
                type_counts = Counter(answer_types)
                dominant_type = type_counts.most_common(1)[0][0]
                if dominant_type == "unanswerable" and len(type_counts) > 1:
                    # At least one annotator found it answerable
                    dominant_type = [t for t, _ in type_counts.most_common() if t != "unanswerable"][0]

                unanimous_answerable = not any(unans_flags)
                unanimous_unanswerable = all(unans_flags)
                max_ev_count = max((len(s) for s in annotator_evidence_sets), default=0)

                row = {
                    "paper_id": paper_id,
                    "split": split,
                    "question_id": f"{paper_id}_q{q_idx}",
                    "question": q_text,
                    "answer_type": dominant_type,
                    "gold_answers": gold_answers,
                    "gold_para_ids": sorted(gold_para_ids),
                    "annotator_evidence_sets": annotator_evidence_sets,
                    "gold_evidence": gold_evidence,
                    "is_answerable": dominant_type != "unanswerable",
                    "unanimous_answerable": unanimous_answerable,
                    "unanimous_unanswerable": unanimous_unanswerable,
                    "is_multi_paragraph": max_ev_count >= 2,
                    "num_annotators": len(ann_list),
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1

    if verbose:
        print(
            f"[qasper_preprocess] Split '{split}': {written} questions written, "
            f"{skipped} papers skipped → {out_path}",
            flush=True,
        )
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--split",
        choices=("train", "validation", "test", "all"),
        default="all",
        help="Which QASPER split to process (default: all)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "qasper_gt",
        help="Output directory for the ground-truth JSONL files",
    )
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    splits = ("train", "validation", "test") if args.split == "all" else (args.split,)
    for s in splits:
        build_ground_truth(s, args.out, verbose=not args.quiet)

    print(f"\n[qasper_preprocess] Done. Ground-truth files saved to: {args.out}")


if __name__ == "__main__":
    main()
