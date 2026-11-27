#!/usr/bin/env python3
"""
QASPER Metric Engine — Recall@k, F1, Token-F1, Exact Match, Confusion Matrix,
and Heatmaps for all three baselines vs. Ground Truth.

Reads the prediction JSONL files produced by baseline_models.py and the
ground-truth JSONL from qasper_preprocess.py, then computes and saves:
  • Per-model: Precision / Recall / F1  (retrieval and answerability)
  • Per-model: Token-F1 (SQuAD-style) for answer text if available
  • Per-model: Recall@k for paragraph retrieval
  • Cross-model heatmap: metric comparison matrix
  • Per-model: confusion matrix (Predicted-Answerable vs. Gold-Answerable)
  • Per-answer-type: F1 breakdown heatmap

Usage:
    python qasper_metrics.py                        # uses default paths
    python qasper_metrics.py --results data/baseline_results/test/
    python qasper_metrics.py --out presentation/figs/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")           # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "data" / "baseline_results" / "test"
DEFAULT_GT_PATH = ROOT / "data" / "qasper_gt" / "test.jsonl"
DEFAULT_OUT = Path(__file__).resolve().parent / "figs"

MODEL_NAMES = ["SimpleRAG", "SelfRAG", "SufCtxRAG"]
ANSWER_TYPES = ["abstractive", "extractive", "boolean", "unanswerable"]
SUFF_CLASSES = ["SUFFICIENT", "DISTRIBUTED", "INSUFFICIENT"]

# ── Colour palette ─────────────────────────────────────────────────────────
PALETTE = {"SimpleRAG": "#4C72B0", "SelfRAG": "#DD8452", "SufCtxRAG": "#55A868"}


# =============================================================================
# Text normalisation helpers  (SQuAD-style)
# =============================================================================

def _normalize_answer(s: str) -> str:
    """Lower-case, remove articles and punctuation, collapse whitespace."""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def _get_tokens(s: str) -> list[str]:
    return _normalize_answer(s).split()


def token_f1_score(prediction: str, ground_truths: list[str]) -> float:
    """Max multiset token-F1 over all gold answers (PDF Equation 5 / SQuAD)."""
    if not prediction or not ground_truths:
        return 0.0
    best = 0.0
    pred_tokens = _get_tokens(prediction)
    if not pred_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    for gt in ground_truths:
        gt_tokens = _get_tokens(gt)
        if not gt_tokens:
            continue
        gt_counts = Counter(gt_tokens)
        common = sum((pred_counts & gt_counts).values())
        if common == 0:
            continue
        p = common / len(pred_tokens)
        r = common / len(gt_tokens)
        f1 = 2 * p * r / (p + r)
        best = max(best, f1)
    return best


def exact_match_score(prediction: str, ground_truths: list[str]) -> float:
    pred_norm = _normalize_answer(prediction)
    return float(any(pred_norm == _normalize_answer(gt) for gt in ground_truths))


# =============================================================================
# Retrieval Recall@k
# =============================================================================

def recall_at_k(retrieved_ids: list[int], gold_ids: list[int], k: int) -> float:
    if not gold_ids:
        return 1.0  # unanswerable: no evidence to find
    retrieved_top_k = set(retrieved_ids[:k])
    return len(retrieved_top_k & set(gold_ids)) / len(gold_ids)


# =============================================================================
# Load predictions
# =============================================================================

def load_predictions(results_dir: Path) -> dict[str, list[dict]]:
    preds: dict[str, list[dict]] = {}
    for name in MODEL_NAMES:
        p = results_dir / f"{name}.jsonl"
        if p.exists():
            preds[name] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:
            print(f"[metrics] Warning: {p} not found — skipping {name}", flush=True)
    return preds


# =============================================================================
# Compute all metrics for one model
# =============================================================================

def evidence_recall_eq7(retrieved_ids: list[int], annotator_sets: list[list[int]], fallback_gold_ids: list[int]) -> float | None:
    """Equation 7: max_j |R_i ∩ E_{i,j}| / |E_{i,j}| over annotators with text evidence."""
    ret_set = set(retrieved_ids)
    valid_sets = [set(s) for s in (annotator_sets or []) if s]
    if valid_sets:
        return max(len(ret_set & s) / len(s) for s in valid_sets)
    if fallback_gold_ids:
        return len(ret_set & set(fallback_gold_ids)) / len(fallback_gold_ids)
    return None


def gold_sufficiency_label(is_answerable: bool, retrieved_ids: list[int], annotator_sets: list[list[int]], fallback_gold_ids: list[int]) -> str:
    """Section 2.2: deterministic 3-way gold sufficiency label from QASPER."""
    if not is_answerable:
        return "INSUFFICIENT"
    ret_set = set(retrieved_ids)
    valid_sets = [set(s) for s in (annotator_sets or []) if s]
    if valid_sets:
        if any(s.issubset(ret_set) for s in valid_sets):
            return "SUFFICIENT"
        return "DISTRIBUTED"
    if fallback_gold_ids:
        if set(fallback_gold_ids).issubset(ret_set):
            return "SUFFICIENT"
        return "DISTRIBUTED"
    return "DISTRIBUTED"


def compute_metrics(rows: list[dict], k_values: tuple = (1, 3, 5)) -> dict:
    y_true, y_pred = [], []
    suff_true, suff_pred = [], []
    token_f1s_overall, ems_overall = [], []
    token_f1s_selective, ems_selective = [], []
    ev_recalls_all, ev_recalls_single, ev_recalls_multi = [], [], []
    recall_ks: dict[int, list[float]] = {k: [] for k in k_values}
    type_f1s: dict[str, list[float]] = defaultdict(list)
    latencies, rounds_list = [], []

    for row in rows:
        gold_ans = row.get("gold_answers", [])
        gold_ids = row.get("gold_para_ids", [])
        ann_sets = row.get("annotator_evidence_sets", [])
        pred_ids = row.get("retrieved_para_ids", [])
        pred_ans = row.get("generated_answer", "")
        is_ans = int(row.get("is_answerable", True))
        pred_ans_flag = int(row.get("predicted_answerable", True))
        pred_lbl = row.get("predicted_label") or ("SUFFICIENT" if pred_ans_flag else "INSUFFICIENT")
        atype = row.get("answer_type", "abstractive")
        is_multi = bool(row.get("is_multi_paragraph", len(gold_ids) >= 2))

        y_true.append(is_ans)
        y_pred.append(pred_ans_flag)

        # 3-way sufficiency ground truth & prediction
        g_lbl = gold_sufficiency_label(bool(is_ans), pred_ids, ann_sets, gold_ids)
        suff_true.append(g_lbl)
        suff_pred.append(pred_lbl)

        # Token-F1 & EM on answerable questions (Overall vs Selective, PDF Section 3.3)
        tf1 = token_f1_score(pred_ans, gold_ans) if (pred_ans_flag and pred_ans and gold_ans) else 0.0
        em = exact_match_score(pred_ans, gold_ans) if (pred_ans_flag and pred_ans and gold_ans) else 0.0
        if is_ans:
            token_f1s_overall.append(tf1)
            ems_overall.append(em)
            if pred_ans_flag:
                token_f1s_selective.append(tf1)
                ems_selective.append(em)
        type_f1s[atype].append(tf1)

        # Equation 7: Evidence Recall (overall, single-paragraph, multi-paragraph >=2)
        ev_rec = evidence_recall_eq7(pred_ids, ann_sets, gold_ids)
        if is_ans and ev_rec is not None:
            ev_recalls_all.append(ev_rec)
            if is_multi:
                ev_recalls_multi.append(ev_rec)
            else:
                ev_recalls_single.append(ev_rec)

        for k in k_values:
            recall_ks[k].append(recall_at_k(pred_ids, gold_ids, k))

        latencies.append(row.get("latency_s", 0.0))
        rounds_list.append(row.get("rounds", 1))

    # Binary Answerability P/R/F1
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    # Selective Abstention & Coverage (PDF Equation 4)
    n_total = len(rows)
    n_unans = sum(1 for y in y_true if y == 0)
    n_ans = sum(1 for y in y_true if y == 1)
    abstained_on_unans = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    abstained_on_ans = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    answered_total = sum(1 for yp in y_pred if yp == 1)

    abstention_recall = abstained_on_unans / n_unans if n_unans else 0.0
    false_abstention_rate = abstained_on_ans / n_ans if n_ans else 0.0
    coverage = answered_total / n_total if n_total else 0.0

    # 2x2 Confusion Matrix: rows=[Unanswerable(0), Answerable(1)], cols=[Abstained(0), Answered(1)]
    cm_2x2 = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    # 3-way Intrinsic Sufficiency Classification (PDF Equations 2 & 3)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        suff_true, suff_pred, labels=SUFF_CLASSES, zero_division=0
    )
    per_class_suff = {
        cls: {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }
        for i, cls in enumerate(SUFF_CLASSES)
    }
    macro_f1 = float(np.mean(f1_cls))
    balanced_acc = float(np.mean(r_cls))
    cm_3x3 = confusion_matrix(suff_true, suff_pred, labels=SUFF_CLASSES).tolist()
    # Critical Hallucination-Risk Error Rate: M[INSUFFICIENT, SUFFICIENT] / N_INSUFFICIENT
    n_insuff = sum(1 for s in suff_true if s == "INSUFFICIENT")
    n_dist = sum(1 for s in suff_true if s == "DISTRIBUTED")
    overconf_insuff = cm_3x3[2][0] / n_insuff if n_insuff else 0.0
    overconf_dist = cm_3x3[1][0] / n_dist if n_dist else 0.0

    return {
        "answerability_precision": float(prec),
        "answerability_recall": float(rec),
        "answerability_f1": float(f1),
        "abstention_recall": float(abstention_recall),
        "false_abstention_rate": float(false_abstention_rate),
        "coverage": float(coverage),
        "token_f1": float(np.mean(token_f1s_overall)) if token_f1s_overall else 0.0,
        "selective_token_f1": float(np.mean(token_f1s_selective)) if token_f1s_selective else 0.0,
        "exact_match": float(np.mean(ems_overall)) if ems_overall else 0.0,
        "selective_exact_match": float(np.mean(ems_selective)) if ems_selective else 0.0,
        "evidence_recall": float(np.mean(ev_recalls_all)) if ev_recalls_all else 0.0,
        "single_para_evidence_recall": float(np.mean(ev_recalls_single)) if ev_recalls_single else 0.0,
        "multi_para_evidence_recall": float(np.mean(ev_recalls_multi)) if ev_recalls_multi else 0.0,
        "recall_at_k": {k: float(np.mean(v)) for k, v in recall_ks.items()},
        "type_f1": {t: float(np.mean(v)) for t, v in type_f1s.items()},
        "sufficiency_per_class": per_class_suff,
        "sufficiency_macro_f1": macro_f1,
        "sufficiency_balanced_accuracy": balanced_acc,
        "overconfidence_error_insuff": float(overconf_insuff),
        "overconfidence_error_dist": float(overconf_dist),
        "confusion_2x2": cm_2x2,
        "confusion_3x3": cm_3x3,
        "mean_latency_s": float(np.mean(latencies)) if latencies else 0.0,
        "mean_rounds": float(np.mean(rounds_list)) if rounds_list else 1.0,
        "n": n_total,
        "n_answerable": n_ans,
        "n_unanswerable": n_unans,
        "y_true": y_true,
        "y_pred": y_pred,
    }


# =============================================================================
# Visualisation helpers
# =============================================================================

FIG_DPI = 150


def _savefig(fig, path: Path, label: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[metrics] Saved {label} → {path}", flush=True)


# ── 1. Confusion matrix ────────────────────────────────────────────────────

def plot_confusion_matrix(metrics: dict, model_name: str, out_dir: Path):
    y_true = metrics["y_true"]
    y_pred = metrics["y_pred"]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Answerable", "Answerable"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{model_name} – Answerability Confusion Matrix", fontsize=11, fontweight="bold")
    _savefig(fig, out_dir / f"confusion_{model_name}.png", f"{model_name} confusion matrix")


# ── 2. Per-model metric bar chart ──────────────────────────────────────────

def plot_model_metrics(all_metrics: dict[str, dict], out_dir: Path):
    metric_keys = ["answerability_precision", "answerability_recall", "answerability_f1", "token_f1", "exact_match"]
    metric_labels = ["Precision", "Recall", "F1", "Token-F1", "Exact Match"]
    models = list(all_metrics.keys())
    x = np.arange(len(metric_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (model, metrics) in enumerate(all_metrics.items()):
        vals = [metrics.get(k, 0.0) for k in metric_keys]
        bars = ax.bar(x + i * width, vals, width, label=model, color=PALETTE.get(model, f"C{i}"))
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=7,
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Baseline Comparison – QASPER Test Set", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    _savefig(fig, out_dir / "metrics_comparison.png", "metrics comparison bar chart")


# ── 3. Recall@k line chart ─────────────────────────────────────────────────

def plot_recall_at_k(all_metrics: dict[str, dict], out_dir: Path, k_values=(1, 3, 5)):
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, metrics in all_metrics.items():
        rk = metrics.get("recall_at_k", {})
        vals = [rk.get(k, 0.0) for k in k_values]
        ax.plot(k_values, vals, marker="o", label=model, color=PALETTE.get(model, None), linewidth=2)
        for kv, v in zip(k_values, vals):
            ax.annotate(f"{v:.2f}", (kv, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)

    ax.set_xticks(k_values)
    ax.set_xlabel("k (retrieved paragraphs)", fontsize=11)
    ax.set_ylabel("Recall@k", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_title("Retrieval Recall@k – QASPER Test Set", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _savefig(fig, out_dir / "recall_at_k.png", "Recall@k line chart")


# ── 4. Cross-model heatmap ─────────────────────────────────────────────────

def plot_metrics_heatmap(all_metrics: dict[str, dict], out_dir: Path):
    metric_keys = [
        "answerability_precision", "answerability_recall", "answerability_f1",
        "token_f1", "exact_match",
    ]
    metric_labels = ["Precision", "Recall", "F1", "Token-F1", "EM"]
    models = list(all_metrics.keys())
    data = np.array([[all_metrics[m].get(k, 0.0) for k in metric_keys] for m in models])

    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.heatmap(
        data,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=metric_labels,
        yticklabels=models,
        ax=ax,
        linewidths=0.5,
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Score"},
    )
    ax.set_title("Model × Metric Heatmap – QASPER Test Set", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    _savefig(fig, out_dir / "metrics_heatmap.png", "metrics heatmap")


# ── 5. Per-answer-type F1 heatmap ──────────────────────────────────────────

def plot_type_f1_heatmap(all_metrics: dict[str, dict], out_dir: Path):
    models = list(all_metrics.keys())
    data = []
    for model in models:
        type_f1 = all_metrics[model].get("type_f1", {})
        row = [type_f1.get(t, 0.0) for t in ANSWER_TYPES]
        data.append(row)
    data_arr = np.array(data)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.heatmap(
        data_arr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=[t.capitalize() for t in ANSWER_TYPES],
        yticklabels=models,
        ax=ax,
        linewidths=0.5,
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Token-F1"},
    )
    ax.set_title("Token-F1 by Answer Type – QASPER Test Set", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    _savefig(fig, out_dir / "type_f1_heatmap.png", "answer-type F1 heatmap")


# ── 6. Recall@k heatmap (k × model) ───────────────────────────────────────

def plot_recall_heatmap(all_metrics: dict[str, dict], out_dir: Path, k_values=(1, 3, 5)):
    models = list(all_metrics.keys())
    data = []
    for model in models:
        rk = all_metrics[model].get("recall_at_k", {})
        data.append([rk.get(k, 0.0) for k in k_values])
    data_arr = np.array(data)

    fig, ax = plt.subplots(figsize=(6, 3))
    sns.heatmap(
        data_arr,
        annot=True,
        fmt=".3f",
        cmap="Greens",
        xticklabels=[f"@{k}" for k in k_values],
        yticklabels=models,
        ax=ax,
        linewidths=0.5,
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Recall"},
    )
    ax.set_title("Retrieval Recall@k Heatmap", fontsize=12, fontweight="bold")
    _savefig(fig, out_dir / "recall_heatmap.png", "Recall@k heatmap")


# ── 7. Latency comparison ──────────────────────────────────────────────────

def plot_latency(all_metrics: dict[str, dict], out_dir: Path):
    models = list(all_metrics.keys())
    lats = [all_metrics[m].get("mean_latency_s", 0.0) * 1000 for m in models]  # convert to ms

    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(models, lats, color=[PALETTE.get(m, f"C{i}") for i, m in enumerate(models)])
    for bar, val in zip(bars, lats):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}ms", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean latency (ms per question)", fontsize=10)
    ax.set_title("Latency Comparison – QASPER Test Set", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    _savefig(fig, out_dir / "latency.png", "latency chart")


# =============================================================================
# Save textual summary
# =============================================================================

def save_summary(all_metrics: dict[str, dict], out_dir: Path):
    out = {}
    for model, m in all_metrics.items():
        out[model] = {
            "answerability_precision": round(m["answerability_precision"], 4),
            "answerability_recall": round(m["answerability_recall"], 4),
            "answerability_f1": round(m["answerability_f1"], 4),
            "abstention_recall": round(m["abstention_recall"], 4),
            "false_abstention_rate": round(m["false_abstention_rate"], 4),
            "coverage": round(m["coverage"], 4),
            "token_f1": round(m["token_f1"], 4),
            "selective_token_f1": round(m["selective_token_f1"], 4),
            "exact_match": round(m["exact_match"], 4),
            "selective_exact_match": round(m["selective_exact_match"], 4),
            "evidence_recall": round(m["evidence_recall"], 4),
            "single_para_evidence_recall": round(m["single_para_evidence_recall"], 4),
            "multi_para_evidence_recall": round(m["multi_para_evidence_recall"], 4),
            "recall_at_k": {str(k): round(v, 4) for k, v in m["recall_at_k"].items()},
            "type_f1": {t: round(v, 4) for t, v in m.get("type_f1", {}).items()},
            "sufficiency_per_class": {
                c: {k: round(v, 4) if isinstance(v, float) else v for k, v in vals.items()}
                for c, vals in m["sufficiency_per_class"].items()
            },
            "sufficiency_macro_f1": round(m["sufficiency_macro_f1"], 4),
            "sufficiency_balanced_accuracy": round(m["sufficiency_balanced_accuracy"], 4),
            "overconfidence_error_insuff": round(m["overconfidence_error_insuff"], 4),
            "overconfidence_error_dist": round(m["overconfidence_error_dist"], 4),
            "confusion_2x2": m["confusion_2x2"],
            "confusion_3x3": m["confusion_3x3"],
            "mean_latency_s": round(m["mean_latency_s"], 4),
            "mean_rounds": round(m["mean_rounds"], 2),
            "n": m["n"],
            "n_answerable": m["n_answerable"],
            "n_unanswerable": m["n_unanswerable"],
        }
    path = out_dir / "metrics_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[metrics] Summary → {path}", flush=True)
    return out


def print_table(all_metrics: dict[str, dict]):
    print("\n" + "=" * 98)
    print(f"{'Model':<12} {'AbstRec':>7} {'FalseAb':>7} {'Cov':>6} {'EvRec':>6} {'MultiR':>6} {'TokF1':>6} {'SelF1':>6} {'MacF1':>6} {'OverC':>6} {'R@5':>6}")
    print("-" * 98)
    for model, m in all_metrics.items():
        rk = m.get("recall_at_k", {})
        print(
            f"{model:<12}"
            f" {m['abstention_recall']:>7.3f}"
            f" {m['false_abstention_rate']:>7.3f}"
            f" {m['coverage']:>6.3f}"
            f" {m['evidence_recall']:>6.3f}"
            f" {m['multi_para_evidence_recall']:>6.3f}"
            f" {m['token_f1']:>6.3f}"
            f" {m['selective_token_f1']:>6.3f}"
            f" {m['sufficiency_macro_f1']:>6.3f}"
            f" {m['overconfidence_error_insuff']:>6.3f}"
            f" {rk.get(5, 0):>6.3f}"
        )
    print("=" * 98 + "\n")


# =============================================================================
# Main
# =============================================================================

def run_metrics(
    results_dir: Path,
    out_dir: Path,
    k_values: tuple = (1, 3, 5),
    verbose: bool = True,
) -> dict[str, dict]:
    preds = load_predictions(results_dir)
    if not preds:
        raise FileNotFoundError(f"No baseline prediction files found in {results_dir}")

    all_metrics: dict[str, dict] = {}
    for model_name, rows in preds.items():
        if verbose:
            print(f"[metrics] Computing metrics for {model_name} ({len(rows)} rows) …", flush=True)
        all_metrics[model_name] = compute_metrics(rows, k_values=k_values)

    if verbose:
        print_table(all_metrics)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Plots
    for model_name, m in all_metrics.items():
        plot_confusion_matrix(m, model_name, out_dir)

    plot_model_metrics(all_metrics, out_dir)
    plot_recall_at_k(all_metrics, out_dir, k_values)
    plot_metrics_heatmap(all_metrics, out_dir)
    plot_type_f1_heatmap(all_metrics, out_dir)
    plot_recall_heatmap(all_metrics, out_dir, k_values)
    plot_latency(all_metrics, out_dir)

    save_summary(all_metrics, out_dir)
    return all_metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS_DIR,
                    help="Directory with SimpleRAG.jsonl / SelfRAG.jsonl / SufCtxRAG.jsonl")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="Output directory for figures and summary JSON")
    ap.add_argument("--k", nargs="+", type=int, default=[1, 3, 5])
    args = ap.parse_args()

    if not args.results.exists():
        sys.exit(f"Results directory not found: {args.results}\nRun baseline_models.py first.")

    run_metrics(args.results, args.out, k_values=tuple(args.k))


if __name__ == "__main__":
    main()
