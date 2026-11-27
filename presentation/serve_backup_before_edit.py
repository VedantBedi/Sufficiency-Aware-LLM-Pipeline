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

Before presenting, save real runs for the fallback:
    python dashboard.py --warm "What is the seed lexicon?" "What is forcesplit?"
"""
import argparse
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
    STOP = set("that this with from which were have they their than been also these each such into more other used using only when where will there what both some about after".split())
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

    def do_POST(self):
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
        if path in ("/", "/matrix"):
            page = HERE / ("matrix.html" if (HERE / "matrix.html").exists() else "index.html")
            return self._reply(200, page.read_text("utf-8"), "text/html; charset=utf-8")
        if path in ("/classic", "/index.html"):
            return self._reply(200, (HERE / "index.html").read_text("utf-8"), "text/html; charset=utf-8")
        if path == "/api/disk":
            global _DISK
            if _DISK is None:
                _DISK = build_disk()
            return self._reply(200, json.dumps(_DISK), "application/json")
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
    (out / "index.html").write_text((HERE / ("matrix.html" if (HERE / "matrix.html").exists() else "index.html")).read_text("utf-8"), "utf-8")
    (out / "data" / "disk.json").write_text(json.dumps(build_disk()), "utf-8")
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
    args = ap.parse_args()
    EVAL_CMD[0] = args.eval_cmd or ""
    if args.export:
        return export(args.export)
    if not dashboard.MAIN.exists():
        print("warning: main.py not found; the deck works, the live demo will fall back to replays")
    if not args.no_auto_eval and dashboard.MAIN.exists() and ev_start():
        print("Evaluation started in the background (saved runs first, so metrics appear within seconds).")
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
