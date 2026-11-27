#!/usr/bin/env python3
"""Serve the presentation and the live pipeline from one process.

Keep this folder next to dashboard.py and main.py, then from the repo root run:

    python presentation/serve.py            # http://127.0.0.1:8000
    python presentation/serve.py --port 8080

    /            the scroll website
    /deck        the earlier slide deck
    /dashboard   your original dashboard page
    /run         dashboard.py's streaming endpoint (runs main.py --split test --query ...)
    /api/disk    real 2-D PCA of every paragraph embedding, section mix, samples (cached)
    /api/scan    streams exact counts from the preprocessed paper JSON on disk
    /api/replays saved runs from .dashboard_cache.json, used as the offline fallback
    /api/para    one paragraph (?k=paper_id/para_id): text, embedding preview, questions about its paper
    /api/qa      one question (?qid=... or ?random=1): ground truth, expected label, retrieval, baseline outputs
    /api/eda     per-split dataset summary (figs/eda/eda_summary.json)
    /api/eda_deep  question / answer / evidence statistics from the ground truth (cached in figs/eda/eda_deep.json)
    /api/gt_list   ground-truth browser (?split=&stratum=&type=&q=&offset=)
    /api/gt_search ground-truth questions matching a typed query (?q=)
    /api/benchmark comparative benchmark results (figs/benchmark.json, written by benchmark.py)
    POST /api/ask  live search console: {question, systems:[...], qid?, scope: split|paper} -> streamed NDJSON events

Before presenting, save real runs for the fallback:
    python dashboard.py --warm "What is the seed lexicon?" "What is forcesplit?"
"""
import argparse
import collections
import json
import os
import re
import sys
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dashboard  # noqa: E402  (reuses its Handler, cache and build_command)


SKIP = {"node_modules", "__pycache__", "venv", "env", "site-packages", "presentation"}
EXPECT = (("test", ("test",)), ("validation", ("validation", "valid", "val", "dev")), ("train", ("train",)))


def split_of(rel):
    parts = re.split(r"[^a-z]+", rel.lower())
    for name, keys in EXPECT:
        if any(k in parts for k in keys):
            return name
    return "unsorted"


_DISK = None


def build_disk():
    """Read every preprocessed paper JSON on disk: 2-D PCA of the real BGE embeddings, section mix, length histogram."""
    import random
    try:
        import numpy as np
    except ImportError:
        np = None
    root = Path(os.environ.get("QASPER_DATA_DIR", dashboard.ROOT))
    keys, spl, emb, secs, lens, snip, seen = [], [], [], {}, [0] * 8, [], 0
    ppp, cnt, words = [], {}, 0
    sx, sxn, secl = {}, {}, []
    STOP = set("that this with from which were have they their than been also these each such into more other used using only when where will there what both some about after bibref inlineform tabref figref displayform".split())  # last five: citation/math placeholders in QASPER text
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if not d.startswith(".") and d not in SKIP]
        for f in fn:
            if not f.endswith(".json") or f.startswith("."):
                continue
            p = Path(dp) / f
            try:
                d = json.loads(p.read_text("utf-8"))
            except (OSError, ValueError):
                continue
            if not (isinstance(d, dict) and isinstance(d.get("paragraphs"), list) and "paper_id" in d):
                continue
            sp = ("train", "validation", "test", "unsorted").index(split_of(str(p.relative_to(root))))
            ppp.append(len(d["paragraphs"]))
            for q in d["paragraphs"]:
                e = q.get("dense_embedding")
                if not e:
                    continue
                keys.append("%s/%s" % (d["paper_id"], q.get("para_id")))
                spl.append(sp)
                emb.append(np.asarray(e, dtype="float32") if np else e[:3])
                top = re.split(r"\s*:::\s*", q.get("section") or "")[0].strip().lower()[:28] or "untitled"
                secs[top] = secs.get(top, 0) + 1
                secl.append(top)
                txt = q.get("content") or ""
                lens[min(7, len(txt.split()) // 60)] += 1
                seen += 1
                words += len(txt.split())
                for t in re.findall(r"[a-z]{4,}", txt.lower()):
                    if t not in STOP:
                        cnt[t] = cnt.get(t, 0) + 1
                row = [d["paper_id"], q.get("section") or "", txt[:340], sp]
                sxn[sp] = sxn.get(sp, 0) + 1
                a = sx.setdefault(sp, [])
                r5 = [d["paper_id"], d.get("title") or "", q.get("section") or "", txt[:420]]
                if len(txt) > 120:
                    if len(a) < 4:
                        a.append(r5)
                    elif random.random() < 4 / sxn[sp]:
                        a[random.randrange(4)] = r5
                if len(snip) < 8:
                    snip.append(row)
                elif random.random() < 8 / seen:
                    snip[random.randrange(8)] = row
    if not keys:
        return {"n": 0}
    if np:
        X = np.stack(emb)
        X = X - X.mean(0)
        _, S, Vt = np.linalg.svd(X[:: max(1, len(X) // 4000)], full_matrices=False)
        xy = X @ Vt[:3].T
        evr = [float(v) for v in (S[:3] ** 2 / (S ** 2).sum())]
    else:
        xy = emb  # no numpy: fall back to the first two embedding dimensions
    evr = locals().get("evr", [])
    xs = [float(r[0]) for r in xy]
    ys = [float(r[1]) for r in xy]
    zs = [float(r[2]) for r in xy]
    def norm(v):
        lo, hi = sorted(v)[int(len(v) * .01)], sorted(v)[int(len(v) * .99)]
        return [round(min(1, max(0, (a - lo) / ((hi - lo) or 1))), 4) for a in v]
    top = sorted(secs.items(), key=lambda kv: -kv[1])[:10]
    sidx = {name: i for i, (name, _) in enumerate(top)}
    return {"c": [sidx.get(t, -1) for t in secl], "ev": evr,
            "sx": {("train", "validation", "test", "unsorted")[k]: v for k, v in sx.items()},
            "n": len(keys), "x": norm(xs), "y": norm(ys), "z": norm(zs), "s": spl, "k": keys, "sections": top,
            "lens": lens, "samples": snip, "pca": bool(np),
            "words": words, "vocab": len(cnt), "terms": sorted(cnt.items(), key=lambda kv: -kv[1])[:12],
            "ppp": [sum(1 for c in ppp if min(7, c * 8 // (max(ppp) + 1)) == b) for b in range(8)], "pmax": max(ppp)}


# ---------- QASPER ground truth, paragraphs and baseline outputs (for the interactive data pages) ----------
_QA = {"root": None, "papers": None, "gt": None, "base": None, "byq": None}
BASE_MODELS = ("SimpleRAG", "SufCtxRAG", "SelfRAG")


def _qa_root():
    return Path(os.environ.get("QASPER_DATA_DIR", dashboard.ROOT))


def _paper_index():
    """paper_id -> (split, path) for every preprocessed paper JSON."""
    if _QA["papers"] is None:
        idx = {}
        for dp, dn, fn in os.walk(_qa_root()):
            dn[:] = [d for d in dn if not d.startswith(".") and d not in SKIP]
            for f in fn:
                if f.endswith(".json") and not f.startswith(".") and "papers_json" in dp:
                    p = Path(dp) / f
                    idx[f[:-5]] = (split_of(str(p.relative_to(_qa_root()))), p)
        _QA["papers"] = idx
    return _QA["papers"]


_PCACHE = {}


def _paper(pid):
    if pid in _PCACHE:
        return _PCACHE[pid]
    hit = _paper_index().get(pid)
    if not hit:
        return None
    try:
        d = json.loads(hit[1].read_text("utf-8"))
    except (OSError, ValueError):
        return None
    out = {"split": hit[0], "paras": d.get("paragraphs") or []}
    if len(_PCACHE) > 64:
        _PCACHE.clear()
    _PCACHE[pid] = out
    return out


def _ilist(v):
    import ast
    if isinstance(v, list):
        return v
    try:
        return list(ast.literal_eval(str(v)))
    except (ValueError, SyntaxError):
        return []


def _gt():
    """All ground-truth records from data/qasper_gt/*.jsonl, indexed by question_id and by paper_id."""
    if _QA["gt"] is None:
        byq, byp = {}, {}
        for f in sorted((_qa_root() / "data" / "qasper_gt").glob("*.jsonl")):
            try:
                for line in f.open(encoding="utf-8"):
                    if line.strip():
                        g = json.loads(line)
                        byq[g["question_id"]] = g
                        byp.setdefault(g["paper_id"], []).append(g["question_id"])
            except (OSError, ValueError):
                continue
        _QA["gt"], _QA["byq"] = byq, byp
    return _QA["gt"]


def _base():
    """Recorded baseline outputs: question_id -> {model: record}."""
    if _QA["base"] is None:
        out = {}
        for f in (_qa_root() / "data" / "baseline_results").glob("*/*.jsonl"):
            m = f.stem
            try:
                for line in f.open(encoding="utf-8"):
                    if line.strip():
                        r = json.loads(line)
                        out.setdefault(r["question_id"], {})[m] = r
            except (OSError, ValueError):
                continue
        _QA["base"] = out
    return _QA["base"]


def _para_lookup(pid):
    p = _paper(pid)
    if not p:
        return {}
    return {str(q.get("para_id")): (i, q) for i, q in enumerate(p["paras"])}


def _clip(s, n):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


def qa_record(qid):
    """One question with its ground truth, the expected sufficiency label, the retrieved paragraphs and what each baseline did."""
    g = _gt().get(qid)
    if not g:
        return None
    look = _para_lookup(g["paper_id"])
    base = _base().get(qid, {})
    seen, answers = set(), []
    for a in g.get("gold_answers") or []:
        a = _clip(a, 300)
        if a and a.lower() not in seen:
            seen.add(a.lower())
            answers.append(a)
    gold_ids = [int(x) for x in g.get("gold_para_ids") or []]
    gold = []
    for pid in gold_ids[:4]:
        i, q = look.get(str(pid), (None, {}))
        gold.append({"para_id": pid, "section": q.get("section") or "", "text": _clip(q.get("content"), 700)})
    sets = [set(int(x) for x in s) for s in g.get("annotator_evidence_sets") or [] if s]
    ref = base.get("SimpleRAG") or next(iter(base.values()), {})
    ret_ids = [int(x) for x in _ilist(ref.get("retrieved_para_ids"))]
    retrieved = []
    for r, pid in enumerate(ret_ids, 1):
        i, q = look.get(str(pid), (None, {}))
        retrieved.append({"rank": r, "para_id": pid, "section": q.get("section") or "", "text": _clip(q.get("content"), 420),
                          "gold": pid in gold_ids})
    rs = set(ret_ids)
    if g.get("unanimous_unanswerable"):
        exp = ("NOT SUFFICIENT", "Every annotator marked this question unanswerable, so the correct behaviour is to abstain.")
    elif not g.get("unanimous_answerable"):
        exp = ("MIXED", "Annotators disagree on whether the paper answers this question; it is excluded from the strict ground truth.")
    elif any(s and s <= rs for s in sets):
        exp = ("SUFFICIENT", "The top-5 retrieved paragraphs contain the complete evidence of at least one annotator, so the model should answer.")
    elif sets:
        miss = min((s - rs for s in sets), key=len)
        exp = ("INCOMPLETE", "The question is answerable, but %d gold evidence paragraph%s missing from the top 5, so the pipeline should retrieve again (k = 10, then 15)."
               % (len(miss), " is" if len(miss) == 1 else "s are"))
    else:
        exp = ("SUFFICIENT", "Answerable; the annotators cite figures or tables rather than text paragraphs, which this text-only index cannot retrieve.")
    models = {}
    for m in BASE_MODELS:
        b = base.get(m)
        if b:
            models[m] = {"label": b.get("predicted_label"), "answer": _clip(b.get("generated_answer"), 420),
                         "rounds": b.get("rounds"), "latency": round(float(b.get("latency_s") or 0), 3)}
    return {"qid": qid, "paper_id": g["paper_id"], "split": g.get("split"), "question": g["question"],
            "answer_type": g.get("answer_type"), "annotators": g.get("num_annotators"),
            "multi": bool(g.get("is_multi_paragraph")), "answers": answers[:4], "gold": gold, "n_gold": len(gold_ids),
            "retrieved": retrieved, "expected": {"label": exp[0], "reason": exp[1]}, "models": models,
            "n_paras": len(look)}


def para_record(key):
    """One paragraph (key = paper_id/para_id) with its text, position, an embedding preview and the questions asked about its paper."""
    pid, _, para = key.partition("/")
    p = _paper(pid)
    if not p:
        return None
    look = _para_lookup(pid)
    i, q = look.get(para, (None, None))
    if q is None:
        return None
    emb = q.get("dense_embedding") or []
    if isinstance(emb, str):
        try:
            emb = json.loads(emb)
        except ValueError:
            emb = []
    _gt()
    qs = []
    for qid in (_QA["byq"] or {}).get(pid, []):
        g = _QA["gt"][qid]
        gids = [int(x) for x in g.get("gold_para_ids") or []]
        qs.append({"qid": qid, "question": g["question"], "answer_type": g.get("answer_type"),
                   "unanswerable": bool(g.get("unanimous_unanswerable")), "here": int(para) in gids if para.isdigit() else False,
                   "gold": ["%s/%s" % (pid, x) for x in gids]})
    text = q.get("content") or ""
    return {"key": key, "paper_id": pid, "para_id": para, "split": p["split"], "section": q.get("section") or "",
            "text": text, "words": len(text.split()), "chars": len(text), "pos": i + 1, "n_paras": len(p["paras"]),
            "emb_dim": len(emb), "emb_head": [round(float(x), 4) for x in emb[:10]],
            "emb_norm": round(sum(float(x) ** 2 for x in emb) ** .5, 3) if emb else None, "questions": qs}


def qa_random(split="test"):
    import random
    have = _paper_index()
    ids = [k for k, g in _gt().items() if g.get("split") == split and k in _base() and g["paper_id"] in have] or \
          [k for k, g in _gt().items() if g["paper_id"] in have]
    return qa_record(random.choice(ids)) if ids else None


def eda_summary():
    for f in (HERE / "figs" / "eda" / "eda_summary.json", HERE / "data" / "eda.json"):
        try:
            return json.loads(f.read_text("utf-8"))
        except (OSError, ValueError):
            continue
    return {}


# ---------- live search console, benchmark results and deep EDA ----------
_ASK = {"engine": None, "lock": __import__("threading").Lock(), "load": __import__("threading").Lock()}


def _engine(emit):
    """Load the shared engine once (BGE index + local Qwen); DPR loads on first use."""
    with _ASK["load"]:
        if _ASK["engine"] is None:
            emit({"t": "status", "text": "Loading the index and the local Qwen model (first query only)…"})
            sys.path.insert(0, str(HERE))
            try:
                from dotenv import load_dotenv
                load_dotenv(Path(dashboard.ROOT) / ".env")
            except Exception:
                pass
            from engine import Engine
            _ASK["engine"] = Engine(split="test")
            _ASK["engine"].clf._load_model()
        return _ASK["engine"]


def _gt_match(question, qid=None):
    gt = _gt()
    if qid and qid in gt:
        return gt[qid]
    key = " ".join(re.findall(r"\w+", (question or "").lower()))
    for g in gt.values():
        if g.get("split", "test") == "test" and " ".join(re.findall(r"\w+", g["question"].lower())) == key:
            return g
    return None


def query_metrics(result, g):
    """Per-query metrics: always the cost / retrieval figures; with a matched ground-truth question also the answer
    and evidence scores against the annotators (same definitions as benchmark_metrics.py)."""
    sys.path.insert(0, str(HERE))
    import benchmark_metrics as bm
    rounds = result.get("retrieved") or [[]]
    final = rounds[-1] if rounds else []
    m = {"latency_s": result.get("latency_s"), "llm_calls": result.get("llm_calls"), "rounds": result.get("rounds"),
         "documents": len(final), "abstained": bool(result.get("abstained"))}
    if g:
        st = bm.stratum(g)
        unans = st == "unanswerable"
        golds = g.get("gold_answers") or []
        abst = bool(result.get("abstained"))
        f1 = (1.0 if abst else 0.0) if unans else (0.0 if abst else bm.best_f1(result.get("answer", ""), golds))
        er, ce = (None, None) if unans else bm.evid(final, g)
        m.update({"qid": g["question_id"], "stratum": st, "answer_type": g.get("answer_type"),
                  "answer_f1": round(f1, 4), "exact_match": None if unans else (0.0 if abst else bm.best_em(result.get("answer", ""), golds)),
                  "evidence_recall": None if er is None or er != er else round(er, 4),
                  "complete_evidence": None if ce is None or ce != ce else ce,
                  "expected": "abstain" if unans else "answer", "decision_ok": abst == unans,
                  "gold_answers": [a for a in golds if str(a).strip()][:3],
                  "gold_para_ids": [int(x) for x in g.get("gold_para_ids") or []]})
    return m


def gt_search(q, limit=8):
    words = set(re.findall(r"[a-z0-9]{3,}", (q or "").lower()))
    if not words:
        return []
    sys.path.insert(0, str(HERE))
    import benchmark_metrics as bm
    scored = []
    for g in _gt().values():
        if g.get("split", "test") != "test":
            continue
        gw = set(re.findall(r"[a-z0-9]{3,}", g["question"].lower()))
        s = len(words & gw) / (len(words) + .5)
        if s > 0:
            scored.append((s, g))
    scored.sort(key=lambda x: -x[0])
    return [{"qid": g["question_id"], "question": g["question"], "paper_id": g["paper_id"], "stratum": bm.stratum(g),
             "answer_type": g.get("answer_type")} for _, g in scored[:limit]]


_EDA_DEEP = {"d": None}
SEC_CATS = (("abstract", r"abstract"), ("introduction", r"intro"), ("related work", r"related|background|prior"),
            ("data", r"data|corpus|annotation|collection"), ("method / model", r"method|model|approach|architecture|framework|system"),
            ("experiments", r"experiment|setup|setting|training|implementation|baseline"), ("results / analysis", r"result|analysis|evaluation|discussion|ablation|error"),
            ("conclusion", r"conclu|future|summary"))


def _sec_cat(s):
    top = (s or "").split(":::")[0].strip().lower()
    for name, pat in SEC_CATS:
        if re.search(pat, top):
            return name
    return "other"


def eda_deep():
    """Question / answer / evidence statistics from the ground truth, plus where the gold evidence sits in each paper."""
    if _EDA_DEEP["d"] is not None:
        return _EDA_DEEP["d"]
    cache = HERE / "figs" / "eda" / "eda_deep.json"
    try:
        newest = max(f.stat().st_mtime for f in (_qa_root() / "data" / "qasper_gt").glob("*.jsonl"))
        if cache.exists() and cache.stat().st_mtime >= newest:
            _EDA_DEEP["d"] = json.loads(cache.read_text("utf-8"))
            return _EDA_DEEP["d"]
    except (OSError, ValueError):
        pass
    gt = _gt()
    out = {}
    for split in ("train", "validation", "test", "all"):
        rows = [g for g in gt.values() if split == "all" or g.get("split") == split]
        if not rows:
            continue
        qlen = collections.Counter(min(30, len(g["question"].split())) for g in rows)
        first = collections.Counter((re.findall(r"[a-z]+", g["question"].lower()) or ["other"])[0] for g in rows)
        wh = {}
        for w, c in first.most_common():
            k = w if w in ("what", "how", "which", "do", "does", "did", "is", "are", "was", "were", "who", "where", "why", "when", "can") else "other"
            k = {"does": "do / does / did", "do": "do / does / did", "did": "do / does / did", "is": "is / are / was", "are": "is / are / was",
                 "was": "is / are / was", "were": "is / are / was"}.get(k, k)
            wh[k] = wh.get(k, 0) + c
        alen = {}
        for g in rows:
            t = g.get("answer_type") or "unknown"
            if t == "unanswerable":
                continue
            ls = [len(str(a).split()) for a in g.get("gold_answers") or [] if str(a).strip()]
            if ls:
                alen.setdefault(t, []).append(sorted(ls)[len(ls) // 2])
        ngold = collections.Counter(min(6, len(g.get("gold_para_ids") or [])) for g in rows if g.get("is_answerable"))
        nann = collections.Counter(min(6, int(g.get("num_annotators") or 0)) for g in rows)
        per_paper = collections.Counter(collections.Counter(g["paper_id"] for g in rows).values())
        agree = {"unanimous answerable": sum(1 for g in rows if g.get("unanimous_answerable")),
                 "unanimous unanswerable": sum(1 for g in rows if g.get("unanimous_unanswerable"))}
        agree["annotators disagree"] = len(rows) - sum(agree.values())
        out[split] = {"n": len(rows), "papers": len({g["paper_id"] for g in rows}),
                      "question_len": [qlen.get(i, 0) for i in range(31)], "wh": dict(sorted(wh.items(), key=lambda x: -x[1])),
                      "answer_len": {t: {"median": sorted(v)[len(v) // 2], "hist": [sum(1 for x in v if lo <= x < hi) for lo, hi in
                                     ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 10 ** 6))], "n": len(v)} for t, v in alen.items()},
                      "gold_paras": [ngold.get(i, 0) for i in range(7)], "annotators": [nann.get(i, 0) for i in range(7)],
                      "questions_per_paper": [per_paper.get(i, 0) for i in range(1, 11)], "agreement": agree,
                      "types": dict(collections.Counter(g.get("answer_type") or "unknown" for g in rows))}
    # where the evidence lives: section category and relative position in the paper (needs the paper files)
    sec, pos, seen = collections.Counter(), [0] * 10, 0
    by_paper = {}
    for g in gt.values():
        for pid in g.get("gold_para_ids") or []:
            by_paper.setdefault(g["paper_id"], set()).add(str(pid))
    base = collections.Counter()
    for pid, gold in by_paper.items():
        p = _paper(pid)
        if not p:
            continue
        n = len(p["paras"])
        for i, q in enumerate(p["paras"]):
            c = _sec_cat(q.get("section"))
            base[c] += 1
            if str(q.get("para_id")) in gold:
                sec[c] += 1
                pos[min(9, int(10 * i / max(1, n)))] += 1
                seen += 1
    if seen:
        out["evidence"] = {"section": dict(sec.most_common()), "section_base": dict(base.most_common()), "position": pos, "n": seen}
    _EDA_DEEP["d"] = out
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out), "utf-8")
    except OSError:
        pass
    return out


def gt_list(split="test", stratum_f="", type_f="", q="", offset=0, limit=40):
    sys.path.insert(0, str(HERE))
    import benchmark_metrics as bm
    words = set(re.findall(r"[a-z0-9]{3,}", (q or "").lower()))
    rows = []
    for g in _gt().values():
        if split != "all" and g.get("split") != split:
            continue
        st = bm.stratum(g) or "mixed / figure-only"
        if stratum_f and st != stratum_f:
            continue
        if type_f and g.get("answer_type") != type_f:
            continue
        if words and not words <= set(re.findall(r"[a-z0-9]{3,}", (g["question"] + " " + g["paper_id"]).lower())):
            continue
        rows.append(g)
    tot = len(rows)
    rows = rows[offset:offset + limit]
    return {"total": tot, "offset": offset, "rows": [{"qid": g["question_id"], "paper_id": g["paper_id"], "split": g.get("split"),
            "question": g["question"], "type": g.get("answer_type"), "stratum": bm.stratum(g) or "mixed / figure-only",
            "annotators": g.get("num_annotators"), "n_gold": len(g.get("gold_para_ids") or []),
            "answer": next((str(a) for a in g.get("gold_answers") or [] if str(a).strip()), ""),
            "gold": ["%s/%s" % (g["paper_id"], x) for x in g.get("gold_para_ids") or []]} for g in rows]}


EVAL_CMD = [""]
EVAL_NAMES = ("evaluate.py", "evaluation.py", "eval.py", "evaluate_all.py", "run_eval.py", "compute_metrics.py", "metrics.py")
KEEP = re.compile(r"recall|mrr|precision|f1|accuracy|exact|\bem\b|rouge|bleu|ndcg|\bmap\b|hit|abstain|refus|caught|answered|latency|rounds|coverage|score|rate|rounds|sufficient|questions|runs|failed|verdict|count|answerable|gate", re.I)
PAIR = re.compile(r"([A-Za-z][A-Za-z0-9@_.\-]*(?: [A-Za-z0-9@_.\-]+){0,3}?)\s*[:=]\s*(-?\d+(?:\.\d+)?)\s*(%?)")
METRIC_CACHE = Path(dashboard.ROOT) / ".metrics_cache.json"
_EVAL_LOCK = __import__("threading").Lock()


def eval_cmd():
    """The metrics script to run: --eval-cmd / SUFF_EVAL_CMD, else the first evaluate/eval/metrics .py in the repo."""
    import shlex
    c = EVAL_CMD[0] or os.environ.get("SUFF_EVAL_CMD")
    if c:
        return shlex.split(c)
    root = Path(dashboard.ROOT)
    for d in (HERE, root, root / "scripts", root / "eval", root / "evaluation"):
        for n in EVAL_NAMES:
            if (d / n).is_file():
                return [sys.executable, str(d / n)]
    return None


def parse_metrics(text):
    out = {}
    for line in text.splitlines():
        for n, val, pc in PAIR.findall(line):
            n = n.strip()
            if KEEP.search(n):
                out[n] = {"v": float(val) if "." in val else int(val), "p": bool(pc)}
    return out


_TL = __import__("threading").local()


def k_flag():
    """The retrieval-depth option main.py exposes (--k, --top-k, ...), or None."""
    try:
        src = Path(dashboard.MAIN).read_text("utf-8")
    except OSError:
        return None
    m = re.search(r"""add_argument\(\s*["'](--(?:top[-_]?k|k|retrieval[-_]k|initial[-_]k|num[-_]k))["']""", src)
    return m.group(1) if m else None


_orig_bc = getattr(dashboard, "build_command", None)
if _orig_bc:
    def _bc(*a, **kw):
        cmd, k, f = _orig_bc(*a, **kw), getattr(_TL, "k", None), k_flag()
        return cmd + [f, str(k)] if isinstance(cmd, list) and k and f and f not in cmd else cmd
    dashboard.build_command = _bc


_EV = {"log": [], "run": False}
_EVL = __import__("threading").Lock()


def ev_start(n=None):
    """Start the metrics script in the background (once). Every viewer tails the same run."""
    with _EVL:
        if _EV["run"]:
            return True
        cmd = eval_cmd()
        if not cmd:
            return False
        if Path(cmd[-1]).name == "evaluate.py":
            cmd = cmd + ["--budget", os.environ.get("EVAL_BUDGET", "10")] + (["--n", str(n)] if n else [])
        _EV["log"], _EV["run"] = ["$ %s\n" % " ".join(cmd)], True

    def work():
        import subprocess
        buf, code = [], 1
        try:
            p = subprocess.Popen(cmd, cwd=str(dashboard.ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            for line in p.stdout:
                buf.append(line)
                _EV["log"].append(line)
            code = p.wait()
        except OSError as e:
            _EV["log"].append("%s\n" % e)
        m = parse_metrics("".join(buf))
        if m:
            METRIC_CACHE.write_text(json.dumps({"cmd": " ".join(cmd), "time": time.strftime("%Y-%m-%d %H:%M"), "metrics": m}), "utf-8")
        _EV["log"].append("\n[process exited with code %d]\n@@METRICS@@%s" % (code, json.dumps(m)))
        _EV["run"] = False
    __import__("threading").Thread(target=work, daemon=True).start()
    return True


class Handler(dashboard.Handler):
    server_version = "SufficiencyDeck/1.0"

    def _scan(self):
        """Stream newline-delimited JSON while counting the preprocessed QASPER paper files on disk."""
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(**kw):
            self.wfile.write((json.dumps(kw) + "\n").encode("utf-8"))
            self.wfile.flush()

        root = Path(os.environ.get("QASPER_DATA_DIR", dashboard.ROOT))
        t0, n, sp, dims, pq = time.perf_counter(), 0, {}, set(), []
        try:
            emit(t="log", text="$ scan %s" % root)
            for dp, dn, fn in os.walk(root):
                dn[:] = [d for d in dn if not d.startswith(".") and d not in SKIP]
                for f in fn:
                    p = Path(dp) / f
                    if f.endswith(".parquet"):
                        rows = None
                        try:
                            import pyarrow.parquet as pqt
                            rows = pqt.ParquetFile(str(p)).metadata.num_rows
                        except Exception:
                            pass
                        pq.append([str(p.relative_to(root)), p.stat().st_size, rows])
                        emit(t="log", text="parquet %s  %s records" % (f, rows if rows is not None else "?"))
                        continue
                    if not f.endswith(".json") or f.startswith("."):
                        continue
                    try:
                        if p.stat().st_size > 400_000_000:
                            continue
                        d = json.loads(p.read_text("utf-8"))
                    except (OSError, ValueError):
                        continue
                    if not (isinstance(d, dict) and isinstance(d.get("paragraphs"), list) and "paper_id" in d):
                        continue
                    sname = split_of(str(p.relative_to(root)))
                    a = sp.setdefault(sname, [0, 0])
                    a[0] += 1
                    a[1] += len(d["paragraphs"])
                    n += 1
                    if d["paragraphs"]:
                        dims.add(len(d["paragraphs"][0].get("dense_embedding") or []))
                    emit(t="log", text="paper %-12s %4d paragraphs  [%s]" % (d["paper_id"], len(d["paragraphs"]), sname))
                    if n % 5 == 0:
                        emit(t="stat", splits=sp)
            states, runs = {}, 0
            try:
                cache = json.loads(dashboard.CACHE_FILE.read_text("utf-8"))
                runs = len(cache)
                for v in cache.values():
                    m = re.search(r"Classifier state:\s*(.+)", v.get("output", ""))
                    if m:
                        states[m.group(1).strip()] = states.get(m.group(1).strip(), 0) + 1
            except (OSError, ValueError):
                pass
            if not n:
                emit(t="log", text="no paper JSON (paper_id + paragraphs) found under %s; set QASPER_DATA_DIR" % root)
            emit(t="done", splits=sp, dims=sorted(x for x in dims if x), parquet=pq, runs=runs, states=states,
                 seconds=round(time.perf_counter() - t0, 1))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _metrics_run(self):
        """Run the repo's metrics script, stream its output, then append the parsed metrics as a final @@METRICS@@ line."""
        import subprocess
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        w = lambda t: (self.wfile.write(t.encode("utf-8")), self.wfile.flush())
        cmd = eval_cmd()
        try:
            if not cmd:
                return w("No metrics script found in the repo (looked for %s).\nRun with --eval-cmd \"python your_script.py\" or set SUFF_EVAL_CMD.\n" % ", ".join(EVAL_NAMES))
            if not _EVAL_LOCK.acquire(blocking=False):
                return w("An evaluation is already running.\n")
            try:
                w("$ %s\n" % " ".join(cmd))
                p = subprocess.Popen(cmd, cwd=str(dashboard.ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     env={**os.environ, "PYTHONUNBUFFERED": "1"})
                buf = []
                try:
                    for line in p.stdout:
                        buf.append(line)
                        w(line)
                except (BrokenPipeError, ConnectionResetError):
                    p.kill()
                    return
                code = p.wait()
                m = parse_metrics("".join(buf))
                if m:
                    METRIC_CACHE.write_text(json.dumps({"cmd": " ".join(cmd), "time": time.strftime("%Y-%m-%d %H:%M"), "metrics": m}), "utf-8")
                w("\n[process exited with code %d]\n@@METRICS@@%s" % (code, json.dumps(m)))
            finally:
                _EVAL_LOCK.release()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _metrics_tail(self):
        """Stream the (already running or freshly started) evaluation from its first line."""
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        w = lambda t: (self.wfile.write(t.encode("utf-8")), self.wfile.flush())
        try:
            from urllib.parse import parse_qs, urlparse
            q = (parse_qs(urlparse(self.path).query).get("n") or [""])[0]
            if not ev_start(int(q) if q.isdigit() else None):
                return w("No metrics script found in the repo (looked for %s).\n" % ", ".join(EVAL_NAMES))
            i = 0
            while True:
                while i < len(_EV["log"]):
                    w(_EV["log"][i])
                    i += 1
                if not _EV["run"] and i >= len(_EV["log"]):
                    break
                time.sleep(0.2)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _ask(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            body = {}
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(ev):
            self.wfile.write((json.dumps(ev) + "\n").encode("utf-8"))
            self.wfile.flush()

        q = str(body.get("question") or "").strip()[:1000]
        systems = [s for s in (body.get("systems") or [body.get("system") or "ours"]) if isinstance(s, str)]
        try:
            if not q:
                return emit({"t": "error", "text": "Type a question first."})
            if not _ASK["lock"].acquire(blocking=False):
                return emit({"t": "error", "text": "Another query is still running. Try again when it finishes."})
            try:
                eng = _engine(emit)
                import engine as E
                g = _gt_match(q, body.get("qid"))
                pid = g["paper_id"] if g and body.get("scope") == "paper" else None
                if g:
                    emit({"t": "gt", "qid": g["question_id"], "paper_id": g["paper_id"], "answer_type": g.get("answer_type"),
                          "gold_para_ids": [int(x) for x in g.get("gold_para_ids") or []],
                          "gold_answers": [a for a in g.get("gold_answers") or [] if str(a).strip()][:3],
                          "unanswerable": bool(g.get("unanimous_unanswerable")), "scope": "paper" if pid else "split"})
                rows = []
                for s in systems:
                    if s not in E.SYSTEMS:
                        continue
                    try:
                        r = eng.run(s, q, pid, emit=emit, max_new_tokens=int(body.get("max_new_tokens") or 384))
                    except (BrokenPipeError, ConnectionResetError):
                        raise
                    except Exception as e:
                        emit({"t": "error", "system": s, "text": "%s failed: %s" % (E.LABELS.get(s, s), repr(e)[:300])})
                        continue
                    m = query_metrics(r, g)
                    emit({"t": "metrics", "system": s, "metrics": m})
                    rows.append({"system": s, "label": E.LABELS[s], "answer": r.get("answer", ""), **m})
                if len(rows) > 1:
                    emit({"t": "compare", "rows": rows})
                emit({"t": "end"})
            finally:
                _ASK["lock"].release()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        if self.path.split("?")[0] == "/api/ask":
            return self._ask()
        if self.path.startswith("/run?"):
            m = re.search(r"[?&]k=(\d+)", self.path)
            _TL.k = min(50, int(m.group(1))) if m else None
            self.path = "/run"
            try:
                return super().do_POST()
            finally:
                _TL.k = None
        if self.path.split("?")[0] == "/api/metrics/run":
            return self._metrics_tail()
        return super().do_POST()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html", "/matrix", "/matrix.html"):
            name = "matrix.html" if path.startswith("/matrix") else "index.html"
            page = HERE / name
            if not page.exists():
                page = HERE / ("matrix.html" if name == "index.html" else "index.html")
            return self._reply(200, page.read_text("utf-8"), "text/html; charset=utf-8")
        if path == "/api/disk":
            global _DISK
            if _DISK is None:
                _DISK = build_disk()
            return self._reply(200, json.dumps(_DISK), "application/json")
        if path == "/api/para":
            from urllib.parse import parse_qs, urlparse
            k = (parse_qs(urlparse(self.path).query).get("k") or [""])[0]
            r = para_record(k) if k else None
            return self._reply(200 if r else 404, json.dumps(r or {"error": "not found"}), "application/json")
        if path == "/api/qa":
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            r = qa_random((q.get("split") or ["test"])[0]) if q.get("random") else qa_record((q.get("qid") or [""])[0])
            return self._reply(200 if r else 404, json.dumps(r or {"error": "not found"}), "application/json")
        if path in ("/api/gt_search", "/api/gt_list", "/api/eda_deep", "/api/benchmark"):
            from urllib.parse import parse_qs, urlparse
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            if path == "/api/gt_search":
                d = gt_search(q.get("q", ""))
            elif path == "/api/gt_list":
                d = gt_list(q.get("split", "test"), q.get("stratum", ""), q.get("type", ""), q.get("q", ""), int(q.get("offset", 0) or 0))
            elif path == "/api/eda_deep":
                d = eda_deep()
            else:
                try:
                    d = json.loads((HERE / "figs" / "benchmark.json").read_text("utf-8"))
                except (OSError, ValueError):
                    d = {}
            return self._reply(200, json.dumps(d), "application/json")
        if path == "/api/eda":
            return self._reply(200, json.dumps(eda_summary()), "application/json")
        if path == "/api/config":
            return self._reply(200, json.dumps({"kflag": k_flag()}), "application/json")
        if path == "/api/metrics":
            try:
                d = json.loads(METRIC_CACHE.read_text("utf-8"))
            except (OSError, ValueError):
                d = {}
            d["running"] = _EV["run"]
            return self._reply(200, json.dumps(d), "application/json")
        if path == "/api/baselines":
            bf = HERE / "figs" / "metrics_summary.json"
            try:
                d = json.loads(bf.read_text("utf-8"))
            except (OSError, ValueError):
                d = {}
            return self._reply(200, json.dumps(d), "application/json")
        if path == "/api/scan":
            return self._scan()
        if path == "/deck":
            return self._reply(200, (HERE / "deck.html").read_text("utf-8"), "text/html; charset=utf-8")
        if path == "/dashboard":
            return self._reply(200, dashboard.PAGE, "text/html; charset=utf-8")
        if path == "/api/replays":
            try:
                data = json.loads(dashboard.CACHE_FILE.read_text("utf-8"))
            except (OSError, ValueError):
                data = {}
            return self._reply(200, json.dumps(data), "application/json")
        if path.startswith("/figs/") and path.endswith(".json"):
            f = (HERE / path.lstrip("/")).resolve()
            if (HERE / "figs") in f.parents and f.is_file():
                return self._reply(200, f.read_text("utf-8"), "application/json")
            return self._reply(404, "not found", "text/plain")
        if path.startswith("/assets/"):
            f = (HERE / path.lstrip("/")).resolve()
            if HERE in f.parents and f.is_file():
                import mimetypes
                data, code, rng = f.read_bytes(), 200, self.headers.get("Range")
                tot, extra = len(data), []
                if rng and rng.startswith("bytes="):
                    a_, _, b_ = rng[6:].partition("-")
                    st = int(a_ or 0); en = int(b_) if b_ else tot - 1
                    data, code = data[st:en + 1], 206
                    extra = [("Content-Range", "bytes %d-%d/%d" % (st, st + len(data) - 1, tot))]
                self.send_response(code)
                self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                for k, v in extra:
                    self.send_header(k, v)
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            return self._reply(404, "not found", "text/plain")
        return super().do_GET()  # /health and 404


def export(out):
    """Write a static copy (index.html + data/*.json) that works on any static host, with replays instead of the live backend."""
    out = Path(out); (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text((HERE / ("index.html" if (HERE / "index.html").exists() else "matrix.html")).read_text("utf-8"), "utf-8")
    (out / "data" / "disk.json").write_text(json.dumps(build_disk()), "utf-8")
    (out / "data" / "eda.json").write_text(json.dumps(eda_summary()), "utf-8")
    try:
        rep = dashboard.CACHE_FILE.read_text("utf-8")
    except OSError:
        rep = "{}"
    (out / "data" / "replays.json").write_text(rep, "utf-8")
    if METRIC_CACHE.exists():
        (out / "data" / "metrics.json").write_text(METRIC_CACHE.read_text("utf-8"), "utf-8")
    bf = HERE / "figs" / "metrics_summary.json"
    if bf.exists():
        (out / "data" / "baselines.json").write_text(bf.read_text("utf-8"), "utf-8")
    if (HERE / "assets").is_dir():
        import shutil; shutil.copytree(HERE / "assets", out / "assets", dirs_exist_ok=True)
    print("static site written to %s  (serve with: python -m http.server -d %s)" % (out, out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--export", metavar="DIR", help="write a static, deployable copy (recorded runs instead of the live backend) and exit")
    ap.add_argument("--eval-cmd", metavar="CMD", help="command for the Run metrics script button (default: first evaluate/eval/metrics .py found in the repo)")
    ap.add_argument("--no-auto-eval", action="store_true", help="do not start the evaluation when the server starts")
    ap.add_argument("--preload", action="store_true", help="load the index and Qwen at startup so the first live search is instant")
    args = ap.parse_args()
    EVAL_CMD[0] = args.eval_cmd or ""
    if args.export:
        return export(args.export)
    if not dashboard.MAIN.exists():
        print("warning: main.py not found; the deck works, the live demo will fall back to replays")
    if not args.no_auto_eval and dashboard.MAIN.exists() and ev_start():
        print("Evaluation started in the background (saved runs first, so metrics appear within seconds).")
    import threading
    threading.Thread(target=lambda: (_gt(), _base(), eda_deep()), daemon=True).start()   # warm the data pages
    if args.preload:
        threading.Thread(target=lambda: (_engine(lambda e: print(e.get("text", ""), flush=True)), print("Live search ready.", flush=True)),
                         daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("Site:      http://%s:%d/\nDashboard: http://%s:%d/dashboard  (Ctrl+C to stop)" % (args.host, args.port, args.host, args.port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
