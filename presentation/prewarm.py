#!/usr/bin/env python3
"""Save real pipeline runs for every demo case, so the live demo can replay them instantly.

Cases the demo should be able to show:
  answerable   SUFFICIENT in round 1, grounded answer
  retry        INCOMPLETE, a larger k or an expanded query, then an answer
  abstain      NOT SUFFICIENT (or still INCOMPLETE after round 3), no answer

    python prewarm.py                  # runs only the questions that have no saved run yet
    python prewarm.py --budget 6       # at most 6 fresh runs
    python prewarm.py --extra "Your own question?"

Saved runs go to .dashboard_cache.json, the file the dashboard and the website replay. Run it again until the
coverage line says every case is covered. Qwen runs locally, so only time limits how much you can save.
"""
import argparse
import sys

import evaluate as ev

CASES = [("answerable", "What is the seed lexicon?"), ("abstain", "Who won the 2018 FIFA World Cup?"),
         ("answerable", "What is forcesplit?"), ("retry", "What datasets are used and which metrics are reported?"),
         ("abstain", "What is the capital of Australia?"), ("answerable", "How does SentencePiece prune its lexicon?"),
         ("retry", "How does the proposed method work and how is it evaluated?"), ("abstain", "What is the boiling point of water?")]


def behaviour(r):
    if r["abstained"]:
        return "abstain"
    return "retry" if r["rounds"] > 1 else "answerable"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", type=int, default=8, help="max fresh runs (0 = unlimited)")
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    cache = ev.cache_load()
    state = {"cached_only": False, "fresh": 0, "budget": a.budget}
    seen = {}
    cases = CASES + [("extra", q) for q in a.extra]
    cases.sort(key=lambda c: ev.key_of(c[1]) not in cache)
    for want, q in cases:
        print("[%s] %s" % (want, q), flush=True)
        out, secs, status = ev.run_one(q, cache, state)
        if out is None:
            print("  no result (%s)" % status, flush=True)
            continue
        r = ev.parse(out)
        got = behaviour(r)
        seen.setdefault(got, q)
        print("  %s, %d round(s), showed: %s%s" % (r["verdict"], r["rounds"], got, " (saved run)" if status == "cached" else " (saved now)"), flush=True)
    missing = [c for c in ("answerable", "retry", "abstain") if c not in seen]
    print("\nCoverage: " + ", ".join("%s %s" % (c, "OK" if c in seen else "MISSING") for c in ("answerable", "retry", "abstain")))
    if missing:
        print("Still missing: %s. Run again, or add questions with --extra." % ", ".join(missing))
    sys.exit(0 if not missing else 2)


if __name__ == "__main__":
    main()
