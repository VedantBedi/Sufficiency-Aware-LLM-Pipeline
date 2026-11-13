#!/usr/bin/env python3
"""Train and test the retrieval and sufficiency-gate parts of the pipeline on QASPER, and report the metrics.

    python train_eval.py train      # tune hybrid alpha on validation; fit a sufficiency gate on train; save gate_model.json
    python train_eval.py test       # Recall@k / MRR for BM25, dense, hybrid, plus gate metrics, on the test split
    python train_eval.py all

Data (under QASPER_DATA_DIR, default: the repo): your preprocessed paper JSON (paper_id + paragraphs with
dense_embedding) and the official QASPER files qasper-train-v0.3.json / qasper-dev-v0.3.json / qasper-test-v0.3.json
(questions, answers, gold evidence). Split is taken from the folder or file name (train / dev|validation / test).
Questions are embedded with BGE-small-en-v1.5 (pip install sentence-transformers). Needs numpy only otherwise.
The gate is a small logistic regression on retrieval-score features. Label = the gold evidence is in the top 5.
It stands in for the LLM sufficiency check, so you can compare it with Gemini's gate on the same questions.
"""
import argparse, json, math, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "main.py").exists() else HERE.parent
DATA = Path(os.environ.get("QASPER_DATA_DIR", ROOT))
MODEL = ROOT / "gate_model.json"
SKIP = {"node_modules", "__pycache__", "venv", "env", "site-packages", ".venv", "presentation"}
SPL = {"train": ("train",), "validation": ("validation", "valid", "val", "dev"), "test": ("test",)}
TOK = re.compile(r"[a-z0-9]+")
ALPHAS = [i / 10 for i in range(11)]
KS = (5, 10, 15)


def norm(t):
    return " ".join(t.split()).lower()


def split_of(rel):
    parts = re.split(r"[^a-z]+", rel.lower())
    return next((n for n, ks in SPL.items() if any(k in parts for k in ks)), None)


def scan():
    corp, raw = {k: [] for k in SPL}, {k: {} for k in SPL}
    for dp, dn, fn in os.walk(DATA):
        dn[:] = [d for d in dn if not d.startswith(".") and d not in SKIP]
        for f in fn:
            if not f.endswith(".json") or f.startswith("."):
                continue
            p = Path(dp) / f
            sp = split_of(str(p.relative_to(DATA)))
            if not sp:
                continue
            try:
                d = json.loads(p.read_text("utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(d, dict) and isinstance(d.get("paragraphs"), list) and "paper_id" in d:
                corp[sp].append(d)
            elif isinstance(d, dict) and d and all(isinstance(v, dict) and "qas" in v for v in list(d.values())[:3]):
                raw[sp].update(d)
    return corp, raw


def embed(qs):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-small-en-v1.5")
    pre = "Represent this sentence for searching relevant passages: "
    return m.encode([pre + q for q in qs], normalize_embeddings=True, batch_size=64)


class BM25:
    def __init__(s, texts, k1=1.5, b=0.75):
        toks = [TOK.findall(t.lower()) for t in texts]
        s.N = len(texts)
        dl = np.array([len(t) for t in toks]) or np.zeros(0)
        avg = dl.mean() or 1.0
        post = {}
        for i, t in enumerate(toks):
            tf = {}
            for w in t:
                tf[w] = tf.get(w, 0) + 1
            for w, c in tf.items():
                a = post.setdefault(w, ([], []))
                a[0].append(i)
                a[1].append(c * (k1 + 1) / (c + k1 * (1 - b + b * dl[i] / avg)))
        s.post = {w: (np.array(a, dtype=np.int32), np.array(v, dtype=np.float32) * math.log(1 + (s.N - len(a) + .5) / (len(a) + .5)))
                  for w, (a, v) in post.items()}

    def score(s, q):
        out = np.zeros(s.N, np.float32)
        for w in set(TOK.findall(q.lower())):
            if w in s.post:
                i, v = s.post[w]
                out[i] += v
        return out


def build(sp, corp, raw):
    texts, owner, E, papers = [], [], [], {}
    for d in corp[sp]:
        for q in d["paragraphs"]:
            e = q.get("dense_embedding")
            if e:
                papers.setdefault(d["paper_id"], []).append(len(texts))
                texts.append(q.get("content") or "")
                E.append(e)
    E = np.asarray(E, dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    Q = []
    for pid, entry in raw[sp].items():
        idx = papers.get(pid)
        if not idx:
            continue
        by = {norm(texts[i]): i for i in idx}
        for qa in entry["qas"]:
            ans = [a["answer"] for a in qa["answers"]]
            gold = {by[norm(e)] for a in ans for e in a.get("evidence", []) if norm(e) in by}
            Q.append({"q": qa["question"], "gold": sorted(gold), "unans": all(a.get("unanswerable") for a in ans)})
    if not Q:
        sys.exit("no questions matched paragraphs for the %s split; check QASPER_DATA_DIR and that the official QASPER JSON files are there" % sp)
    qe = embed([x["q"] for x in Q])
    return {"texts": texts, "E": E, "bm": BM25(texts), "Q": Q, "qe": qe}


def mm(x):
    return (x - x.min()) / ((x.max() - x.min()) or 1.0)


def retrieval(S, alphas):
    """Best gold rank per question (inf if none) for every alpha, over all paragraphs of the split."""
    ranks = {a: [] for a in alphas}
    for i, x in enumerate(S["Q"]):
        if not x["gold"]:
            continue
        dn, bn = mm(S["E"] @ S["qe"][i]), mm(S["bm"].score(x["q"]))
        for a in alphas:
            s = a * dn + (1 - a) * bn
            ranks[a].append((s > s[x["gold"]].max()).sum() + 1)
    return {a: np.array(r, dtype=float) for a, r in ranks.items()}


def rmetrics(r):
    return {**{"Recall@%d" % k: 100 * float((r <= k).mean()) for k in KS}, "MRR": float((1 / r).mean())}


def features(S, alpha):
    X, y, un = [], [], []
    for i, x in enumerate(S["Q"]):
        d = S["E"] @ S["qe"][i]
        bn = mm(S["bm"].score(x["q"]))
        s = alpha * mm(d) + (1 - alpha) * bn
        top = np.argsort(-s)[:5]
        hs = s[top]
        qt = {w for w in TOK.findall(x["q"].lower()) if len(w) > 3}
        ctx = set(TOK.findall(" ".join(S["texts"][j] for j in top).lower()))
        X.append([hs[0], hs[0] - hs[1], hs.mean(), hs.std(), d[top[0]], d[top].mean(), bn[top[0]], len(x["q"].split()),
                  len(qt & ctx) / (len(qt) or 1)])
        y.append(int((not x["unans"]) and bool(set(x["gold"]) & set(top.tolist()))))
        un.append(int(x["unans"]))
    return np.array(X), np.array(y), np.array(un)


def fit(X, y, l2=1e-2, steps=3000, lr=0.2):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z, w, b = (X - mu) / sd, np.zeros(X.shape[1]), 0.0
    sw = np.where(y == 1, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw / len(y)
        w -= lr * (Z.T @ g + l2 * w)
        b -= lr * g.sum()
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b)}


def prob(m, X):
    return 1 / (1 + np.exp(-(((X - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["w"]) + m["b"])))


def auroc(y, s):
    if y.min() == y.max():
        return float("nan")
    r = np.empty(len(s))
    r[np.argsort(s)] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def gate_metrics(m, X, y, un, thr):
    p, ans = prob(m, X), prob(m, X) >= thr
    tp, fp, fn = int((ans & (y == 1)).sum()), int((ans & (y == 0)).sum()), int((~ans & (y == 1)).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"Gate AUROC": auroc(y, p), "Gate accuracy": 100 * float((ans == (y == 1)).mean()), "Gate precision": 100 * pr,
            "Gate recall": 100 * rc, "Gate F1": 100 * (2 * pr * rc / max(pr + rc, 1e-9)),
            "Abstention recall": 100 * float((~ans & (un == 1)).sum() / max(un.sum(), 1)),
            "Answerable wrongly refused": 100 * float((~ans & (un == 0)).sum() / max((un == 0).sum(), 1)),
            "Answered coverage": 100 * float(ans.mean()), "Always answer accuracy": 100 * float(y.mean())}


def show(title, d):
    print("\n== %s ==" % title)
    for k, v in d.items():
        print("%s: %s" % (k, ("%.3f" % v) if k in ("MRR", "Gate AUROC") else "%.1f%%" % v))


def train(corp, raw):
    V = build("validation", corp, raw)
    rk = retrieval(V, ALPHAS)
    sc = {a: float((1 / r).mean()) for a, r in rk.items()}
    alpha = max(sc, key=sc.get)
    print("Alpha selected: %.1f" % alpha)
    show("Validation retrieval (alpha %.1f)" % alpha, rmetrics(rk[alpha]))
    T = build("train", corp, raw)
    Xt, yt, _ = features(T, alpha)
    m = fit(Xt, yt)
    Xv, yv, uv = features(V, alpha)
    pv = prob(m, Xv)
    ths = np.quantile(pv, np.linspace(0.05, 0.95, 37))
    bal = [0.5 * (((pv >= t) & (yv == 1)).sum() / max((yv == 1).sum(), 1) + ((pv < t) & (yv == 0)).sum() / max((yv == 0).sum(), 1)) for t in ths]
    m.update(alpha=alpha, threshold=float(ths[int(np.argmax(bal))]))
    MODEL.write_text(json.dumps(m))
    print("Gate threshold: %.3f  (saved to %s)" % (m["threshold"], MODEL.name))
    show("Validation gate", gate_metrics(m, Xv, yv, uv, m["threshold"]))


def test(corp, raw):
    if not MODEL.exists():
        sys.exit("run `python train_eval.py train` first")
    m = json.loads(MODEL.read_text())
    S = build("test", corp, raw)
    rk = retrieval(S, [0.0, 1.0, m["alpha"]])
    res = {}
    for name, a in (("BM25", 0.0), ("Dense", 1.0), ("Hybrid", m["alpha"])):
        r = rmetrics(rk[a])
        show("Test retrieval: %s" % name, r)
        res.update({"%s %s" % (name, k): v for k, v in r.items()})
    X, y, un = features(S, m["alpha"])
    g = gate_metrics(m, X, y, un, m["threshold"])
    show("Test gate", g)
    res.update(g)
    print("\nQuestions tested: %d" % len(S["Q"]))
    (ROOT / ".train_eval_results.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("train", "test", "all"))
    a = ap.parse_args()
    corp, raw = scan()
    if a.mode in ("train", "all"):
        train(corp, raw)
    if a.mode in ("test", "all"):
        test(corp, raw)


if __name__ == "__main__":
    main()
