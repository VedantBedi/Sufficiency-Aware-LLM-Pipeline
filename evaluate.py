#!/usr/bin/env python3
"""End-to-end evaluation of the sufficiency-aware pipeline.

Sends a fixed question set through main.py (the same command the dashboard runs), then reports how the
sufficiency gate behaved. Each question is either answerable from the QASPER papers or deliberately
out of scope (it should abstain). Place this file next to main.py (or in presentation/).

    python evaluate.py                 # 12 questions (answerable and out-of-scope, interleaved)
    python evaluate.py --n 18          # the full built-in set
    python evaluate.py --cached        # reuse runs saved in .dashboard_cache.json instead of calling Gemini
    python evaluate.py --questions my.txt   # one question per line; start a line with "!" if it should abstain

Retrieval Recall@k / MRR need gold evidence labels, which main.py does not print, so they are not computed here.
"""
import argparse, json, re, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "main.py").exists() else HERE.parent
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
ANSWERABLE = ["What is the seed lexicon?", "What is forcesplit?", "How does SentencePiece prune its lexicon?",
              "What datasets are used for evaluation?", "What baselines does the paper compare against?",
              "Which evaluation metrics are reported?", "What pretrained embeddings are used?", "How large is the training set?",
              "Which languages are covered?", "What is the proposed architecture?", "What loss function is used?",
              "What are the main limitations?"]
OUT_OF_SCOPE = ["Who won the 2018 FIFA World Cup?", "What is the capital of Australia?", "How do I bake sourdough bread?",
                "What is the current price of Bitcoin?", "Who wrote Pride and Prejudice?", "Who is the prime minister of Canada?"]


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


ECHO = re.compile(r"^(Retrieval round|Classifier state|Checking|Answer:)")


def run_one(q, retries, cache, timeout):
    key = "test|" + " ".join(q.lower().split())
    if key in cache:
        out = ANSI.sub("", cache[key].get("output", ""))
        m = re.search(r"after ([\d.]+)s\]", out) or re.search(r"originally ([\d.]+)s", out)
        return out, float(m.group(1)) if m else 0.0
    for a in range(retries + 1):
        p = subprocess.Popen([sys.executable, str(ROOT / "main.py"), "--split", "test", "--query", q], cwd=str(ROOT),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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
            time.sleep(0.5)
            if time.time() - t0 > timeout:
                p.kill()
                th.join(2)
                print("      timed out after %ds, Gemini never answered" % timeout, flush=True)
                return None, 0.0
            if time.time() - beat >= 15:
                beat = time.time()
                print("      ... still waiting (%ds)" % (time.time() - t0), flush=True)
        th.join(5)
        out = ANSI.sub("", "".join(buf))
        if p.returncode == 0:
            return out, time.time() - t0
        busy = re.search(r"503|UNAVAILABLE|429|high demand", out)
        print("      run failed (%s)" % ("Gemini busy" if busy else "see error"), flush=True)
        if busy and a < retries:
            time.sleep(8 * (a + 1))
            continue
        print("\n".join("      " + l for l in out.strip().splitlines()[-3:]), flush=True)
        return None, 0.0
    return None, 0.0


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
    return {"verdict": verdict, "rounds": sum(1 for l in lines if l.startswith("Retrieval round")),
            "abstained": (not ans) or bool(re.match(r"not enough context", ans, re.I)), "top1": top1[-1] if top1 else 0.0}


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--questions")
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=150, help="seconds to wait for one question before giving up on it")
    a = ap.parse_args()
    if not (ROOT / "main.py").exists():
        sys.exit("main.py not found next to this script")
    cache = {}
    if a.cached:
        try:
            cache = json.loads((ROOT / ".dashboard_cache.json").read_text("utf-8"))
        except (OSError, ValueError):
            pass
    qs, res, fails = question_set(a.n, a.questions), [], 0
    print("Evaluating %d questions through main.py\n" % len(qs), flush=True)
    for i, (q, exp) in enumerate(qs, 1):
        print("[%d/%d] %s" % (i, len(qs), q), flush=True)
        out, secs = run_one(q, a.retries, cache, a.timeout)
        if out is None:
            fails += 1
            continue
        r = parse(out)
        r.update(q=q, exp=exp, secs=secs, ok=(not r["abstained"]) if exp else r["abstained"])
        res.append(r)
        print("  %s %s · %s · %d round(s) · %.1fs" % ("[correct]" if r["ok"] else "[wrong]  ", q, r["verdict"], r["rounds"], secs), flush=True)
    ans, oos = [r for r in res if r["exp"]], [r for r in res if not r["exp"]]
    n = len(res)
    print("\n== Results ==")
    print("Questions run: %d" % n)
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
