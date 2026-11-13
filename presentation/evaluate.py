#!/usr/bin/env python3
"""End-to-end evaluation of the sufficiency-aware pipeline.

Runs main.py (the command the dashboard runs) for a fixed question set. Qwen runs locally, so there is no API quota,
but each fresh question still takes time on CPU. Saved runs are used first, and every fresh run is saved to
.dashboard_cache.json so the dashboard and the website can replay it.

    python evaluate.py                 # 10 questions, saved runs first
    python evaluate.py --n 18          # the full built-in set
    python evaluate.py --budget 4      # at most 4 fresh runs (0 = unlimited)
    python evaluate.py --cached        # only saved runs, never call main.py
    python evaluate.py --questions my.txt   # one per line; start a line with "!" if it should abstain
"""
import argparse, json, re, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "main.py").exists() else HERE.parent
CACHE = ROOT / ".dashboard_cache.json"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
ECHO = re.compile(r"^(Retrieval round|Classifier state|Checking|Answer:)")
ANSWERABLE = ["What is the seed lexicon?", "What is forcesplit?", "How does SentencePiece prune its lexicon?",
              "What datasets are used for evaluation?", "What baselines does the paper compare against?",
              "Which evaluation metrics are reported?", "What pretrained embeddings are used?", "How large is the training set?",
              "Which languages are covered?", "What is the proposed architecture?", "What loss function is used?",
              "What are the main limitations?"]
OUT_OF_SCOPE = ["Who won the 2018 FIFA World Cup?", "What is the capital of Australia?", "How do I bake sourdough bread?",
                "What is the current price of Bitcoin?", "Who wrote Pride and Prejudice?", "Who is the prime minister of Canada?"]


def key_of(q):
    return "test|" + " ".join(q.lower().split())


def cache_load():
    try:
        return json.loads(CACHE.read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def cache_save(q, out, secs):
    data = cache_load()
    data[key_of(q)] = {"output": out, "seconds": round(secs, 1)}
    CACHE.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")


def question_set(n, path):
    if path:
        rows = [l.strip() for l in Path(path).read_text("utf-8").splitlines() if l.strip()]
        return [(l.lstrip("!").strip(), not l.startswith("!")) for l in rows][:n]
    a, o, out = list(ANSWERABLE), list(OUT_OF_SCOPE), []
    while a or o:  # two answerable, then one out-of-scope, so any --n keeps the mix
        for _ in range(2):
            if a:
                out.append((a.pop(0), True))
        if o:
            out.append((o.pop(0), False))
    return out[:n]


def exec_main(q, timeout):
    p = subprocess.Popen([sys.executable, "-u", str(ROOT / "main.py"), "--split", "test", "--query", q], cwd=str(ROOT),
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    buf = []

    def pump():
        for line in p.stdout:
            buf.append(line)
            c = ANSI.sub("", line).rstrip()
            if ECHO.match(c):
                print("      " + c[:110], flush=True)

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    t0 = beat = time.time()
    while p.poll() is None:
        time.sleep(0.4)
        if time.time() - t0 > timeout:
            p.kill()
            th.join(2)
            return "".join(buf), time.time() - t0, None
        if time.time() - beat >= 20:
            beat = time.time()
            print("      ... still working (%ds)" % (time.time() - t0), flush=True)
    th.join(5)
    return ANSI.sub("", "".join(buf)), time.time() - t0, p.returncode


def run_one(q, cache, state, timeout=300):
    """Returns (output, seconds, status) with status in cached, ok, skipped, fail."""
    k = key_of(q)
    if k in cache:
        out = ANSI.sub("", cache[k].get("output", ""))
        m = re.search(r"after ([\d.]+)s\]", out) or re.search(r"originally ([\d.]+)s", out)
        return out, float(m.group(1)) if m else float(cache[k].get("seconds", 0)), "cached"
    if state["cached_only"] or (state["budget"] and state["fresh"] >= state["budget"]):
        return None, 0.0, "skipped"
    state["fresh"] += 1
    out, secs, code = exec_main(q, timeout)
    if code == 0:
        cache_save(q, out, secs)
        return out, secs, "ok"
    print("      run failed (%s)" % ("timed out" if code is None else "exit code %s" % code), flush=True)
    print("\n".join("      " + l for l in out.strip().splitlines()[-2:]), flush=True)
    return None, 0.0, "fail"


def parse(out):
    lines = out.splitlines()
    last = max([i for i, l in enumerate(lines) if l.startswith("Classifier state:")], default=-1)
    verdict = lines[last].split(":", 1)[1].strip() if last >= 0 else "none"
    ans = ""
    if last >= 0:
        for i in range(last + 1, len(lines)):
            if lines[i].startswith("Answer:"):
                ans = "\n".join([lines[i][7:]] + [l for l in lines[i + 1:] if not l.startswith("[process")]).strip()
                break
    top1 = [float(x) for x in re.findall(r"^#1\s+paper=\S+.*?score=([\d.]+)", out, re.M)]
    return {"verdict": verdict, "rounds": sum(1 for l in lines if l.startswith("Retrieval round")), "answer": ans,
            "abstained": (not ans) or bool(re.match(r"not enough context", ans, re.I)), "top1": top1[-1] if top1 else 0.0}


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--questions")
    ap.add_argument("--cached", action="store_true", help="only saved runs")
    ap.add_argument("--budget", type=int, default=10, help="max fresh runs per invocation (0 = unlimited)")
    ap.add_argument("--timeout", type=int, default=300, help="seconds to wait for one question")
    a = ap.parse_args()
    if not (ROOT / "main.py").exists():
        sys.exit("main.py not found next to this script")
    cache = cache_load()
    qs = question_set(a.n, a.questions)
    qs.sort(key=lambda t: key_of(t[0]) not in cache)  # saved runs first, so metrics appear immediately
    state = {"cached_only": a.cached, "fresh": 0, "budget": a.budget}
    res, fails = [], 0
    print("Evaluating %d questions through main.py (%d have saved runs)\n" % (len(qs), sum(key_of(q) in cache for q, _ in qs)), flush=True)
    for i, (q, exp) in enumerate(qs, 1):
        print("[%d/%d] %s" % (i, len(qs), q), flush=True)
        out, secs, status = run_one(q, cache, state, a.timeout)
        if out is None:
            fails += status == "fail"
            print("  skipped: %s" % ("no saved run and the fresh-run budget is used up" if status == "skipped" else "the run failed"), flush=True)
            continue
        r = parse(out)
        r.update(q=q, exp=exp, secs=secs, status=status, ok=(not r["abstained"]) if exp else r["abstained"])
        res.append(r)
        print("  %s %s - %s, %d round(s), %.1fs%s" % ("[correct]" if r["ok"] else "[wrong]  ", q, r["verdict"], r["rounds"], secs, " (saved run)" if status == "cached" else ""), flush=True)
    ans, oos, n = [r for r in res if r["exp"]], [r for r in res if not r["exp"]], len(res)
    print("\n== Results ==")
    print("Questions run: %d" % n)
    print("Questions from saved runs: %d" % sum(r["status"] == "cached" for r in res))
    print("Fresh Qwen runs: %d" % sum(r["status"] == "ok" for r in res))
    print("Runs failed: %d" % fails)
    print("Answered rate: %.1f%%" % pct(sum(not r["abstained"] for r in res), n))
    print("Abstain rate: %.1f%%" % pct(sum(r["abstained"] for r in res), n))
    print("Answerable answered rate: %.1f%%" % pct(sum(not r["abstained"] for r in ans), len(ans)))
    print("Answerable wrongly refused: %d" % sum(r["abstained"] for r in ans))
    print("Unanswerable caught rate: %.1f%%" % pct(sum(r["abstained"] for r in oos), len(oos)))
    print("Gate accuracy: %.1f%%" % pct(sum(r["ok"] for r in res), n))
    print("Retry rate: %.1f%%" % pct(sum(r["rounds"] > 1 for r in res), n))
    print("Mean rounds: %.2f" % (sum(r["rounds"] for r in res) / n if n else 0))
    print("Mean latency sec: %.1f" % (sum(r["secs"] for r in res) / n if n else 0))
    print("Mean top-1 score: %.3f" % (sum(r["top1"] for r in res) / n if n else 0))
    for v in ("SUFFICIENT", "INCOMPLETE", "NOT SUFFICIENT"):
        print("Verdict %s count: %d" % (v, sum(r["verdict"].upper() == v for r in res)))
    try:
        (ROOT / ".eval_results.json").write_text(json.dumps(res, indent=1), "utf-8")
    except OSError:
        pass
    sys.exit(0 if n else 1)


if __name__ == "__main__":
    main()
