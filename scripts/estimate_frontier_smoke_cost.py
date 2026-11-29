"""Estimate the R3 frontier smoke (Fable 5.2, GPT-6.2 Astra) from logged R3 tokens.

Free: reads R3 episode.json files, no API calls.

    PYTHONPATH=<worktree> python scripts/estimate_frontier_smoke_cost.py --r3 <r3-20261114 dir> \
        [--mazes mix_all,mix_commitment,mix_recoverable] [--json out.json]

Method
------
Each new model is priced on the token behaviour of its predecessor in the same
arm: Fable 5.2 on Opus 5.5's logged queries (same tokenizer), GPT-6.2 Astra on
GPT-6 Astra's. Per (model line, arm), over all 18 R3 mazes, we fit:

  * prompt size per query: input_i = a + b*i (full-history context grows
    linearly with the query index i);
  * per query, the median uncached input and median cache write (the rest of
    the prompt is a cache read);
  * mean output tokens per query (thinking included), and queries per step.

An episode of N steps is then priced query by query at the new model's rates
(OpenAI long-context rates above 272K input tokens). Scenarios per maze x arm:

  low       N = the predecessor's own R3 episode length, output x1.0
  expected  N = the longer of the two R3 episodes on that maze x arm (a model
            that gets past the opening goes about as far as the better
            predecessor), output x1.3
  high      N = max_steps (the episode budget, 3x optimal), output x2.0

``low`` also reports the exact repricing of the predecessor's logged queries as
a check on the fit.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

LONG = 272_000
# USD per 1M tokens: input, cache read, cache write, output (short; long for OpenAI).
# Fable writes at the 1-hour TTL price ($16): the smoke uses cache_ttl "1h" because
# R3 Opus calls over 5 minutes let the 5-minute cache lapse (302 full rewrites).
PRICES = {
    "fable-5.2": {"short": (8.00, 0.20, 16.00, 40.00), "long": None},
    "astra-6.2": {"short": (8.00, 0.40, 10.00, 40.00), "long": (16.00, 0.80, 20.00, 60.00)},
}
LINEAGE = {"fable-5.2": "claude-opus-5-5", "astra-6.2": "gpt-6-astra"}
SCENARIO_OUT = {"low": 1.0, "expected": 1.3, "high": 2.0}
ARMS = {"nl": "r3-nl", "2d": "r3-2d", "3d": "r3-3d"}


def _usage_parts(u: dict) -> tuple[int, int, int, int]:
    total = int(u.get("input_tokens") or 0)
    read = int(u.get("cache_read_input_tokens") or u.get("cached_input_tokens") or 0)
    write = int(u.get("cache_creation_input_tokens") or 0)
    read = min(read, total)
    write = min(write, total - read)
    return total, read, write, int(u.get("output_tokens") or 0)


def query_usd(new: str, total: int, read: int, write: int, out: float) -> float:
    p = PRICES[new]
    rates = p["long"] if (p["long"] is not None and total > LONG) else p["short"]
    p_in, p_read, p_write, p_out = rates
    unc = max(0, total - read - write)
    return (unc * p_in + read * p_read + write * p_write + out * p_out) / 1e6


def load(r3: Path) -> list[dict]:
    eps = []
    for arm, folder in ARMS.items():
        for ep in glob.glob(f"{r3}/{folder}/runs/*/*/*/seed_0/default/episode.json"):
            parts = ep.split("/")
            e = json.loads(Path(ep).read_text())
            qs = [t for t in e["transcript"] if t["kind"] == "query"]
            eps.append({
                "arm": arm, "model": parts[-4], "task": parts[-6],
                "end": e.get("end_reason"), "steps": int(e.get("steps_used") or 0),
                "max_steps": int(e["task_spec"]["max_steps"]),
                "queries": [_usage_parts(q.get("usage") or {}) for q in qs],
            })
    return eps


def fit(eps: list[dict]) -> dict:
    xs, ys, unc, wr, out = [], [], [], [], []
    steps = queries = 0
    for e in eps:
        steps += e["steps"]
        queries += len(e["queries"])
        for i, (total, read, write, o) in enumerate(e["queries"]):
            xs.append(i)
            ys.append(total)
            unc.append(max(0, total - read - write))
            wr.append(write)
            out.append(o)
    mx, my = st.fmean(xs), st.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-9, sum((x - mx) ** 2 for x in xs))
    return {"a": my - b * mx, "b": b, "unc": st.median(unc), "write": st.median(wr),
            "out_mean": st.fmean(out), "out_p90": sorted(out)[int(0.9 * len(out))],
            "q_per_step": queries / max(1, steps)}


def synthetic_usd(new: str, f: dict, steps: int, out_mult: float) -> tuple[float, int]:
    n = max(1, round(steps * f["q_per_step"]))
    usd, over = 0.0, 0
    for i in range(n):
        total = int(f["a"] + f["b"] * i)
        write = min(int(f["write"]), total)
        unc = min(int(f["unc"]), total - write)
        read = max(0, total - write - unc)
        over += total > LONG
        usd += query_usd(new, total, read, write, f["out_mean"] * out_mult)
    return usd, over


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", required=True, type=Path)
    ap.add_argument("--mazes", default="mix_all,mix_commitment,irreversible_planning_exclusive_disappear_gates")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    eps = load(a.r3)
    fits = {(m, arm): fit([e for e in eps if e["model"] == LINEAGE[m] and e["arm"] == arm])
            for m in PRICES for arm in ARMS}
    print("Per-query fit (predecessor line, all 18 R3 mazes):")
    for (m, arm), f in fits.items():
        print(f"  {m:9s} {arm}: input {f['a']:.0f} + {f['b']:.0f}/query, uncached {f['unc']:.0f}, write {f['write']:.0f},"
              f" output mean {f['out_mean']:.0f} (p90 {f['out_p90']}), queries/step {f['q_per_step']:.2f}")

    wanted = a.mazes.split(",")
    by = {(e["task"], e["arm"], e["model"]): e for e in eps}
    tasks = sorted({e["task"] for e in eps})
    rows = []
    for task in tasks:
        short = task.replace("25x25_dense_kr_sg_kb_", "").rstrip("_0").rstrip("_") or "base"
        for arm in ARMS:
            both = [by.get((task, arm, LINEAGE[m])) for m in PRICES]
            longest = max(e["steps"] for e in both if e)
            for m in PRICES:
                own = by[(task, arm, LINEAGE[m])]
                f = fits[(m, arm)]
                exact = sum(query_usd(m, t, r, w, o) for t, r, w, o in own["queries"])
                row = {"maze": short, "task": task, "arm": arm, "model": m, "own_steps": own["steps"],
                       "own_end": own["end"], "max_steps": own["max_steps"], "exact_reprice_usd": round(exact, 2)}
                for sc, n in (("low", own["steps"]), ("expected", longest), ("high", own["max_steps"])):
                    usd, over = synthetic_usd(m, f, n, SCENARIO_OUT[sc])
                    row[sc] = {"steps": n, "usd": round(usd, 2), "long_context_queries": over}
                rows.append(row)

    def table(sel, title):
        print(f"\n{title}")
        print(f"{'maze':22s} {'arm':3s} {'model':9s} {'R3 end':>12s} {'low':>14s} {'expected':>14s} {'high':>15s}")
        tot = {"low": 0.0, "expected": 0.0, "high": 0.0, "exact": 0.0}
        for r in sel:
            print(f"{r['maze'][:22]:22s} {r['arm']:3s} {r['model']:9s} {r['own_end'] + ' ' + str(r['own_steps']):>12s} "
                  + " ".join(f"{r[s]['steps']:4d}st ${r[s]['usd']:7.2f}" for s in ("low", "expected", "high"))
                  + f"   (exact reprice ${r['exact_reprice_usd']:.2f})")
            for s in ("low", "expected", "high"):
                tot[s] += r[s]["usd"]
            tot["exact"] += r["exact_reprice_usd"]
        print(f"{'TOTAL':40s} low ${tot['low']:.0f}  expected ${tot['expected']:.0f}  high ${tot['high']:.0f}"
              f"  (exact reprice of R3 episodes ${tot['exact']:.0f})")
        for m in PRICES:
            for arm in ARMS:
                sub = [r for r in sel if r["model"] == m and r["arm"] == arm]
                if sub:
                    print(f"   {m:9s} {arm}: low ${sum(r['low']['usd'] for r in sub):7.2f}"
                          f"  expected ${sum(r['expected']['usd'] for r in sub):7.2f}"
                          f"  high ${sum(r['high']['usd'] for r in sub):7.2f}"
                          f"  worst episode (high) ${max(r['high']['usd'] for r in sub):.2f}")
        return tot

    smoke = [r for r in rows if any(r["task"].endswith(f"_{w}_0") for w in wanted)]
    tot_smoke = table(smoke, f"SMOKE: {len(smoke)} episodes ({', '.join(wanted)})")
    tot_full = table(rows, f"FULL RUN: {len(rows)} episodes (2 models x 18 mazes x 3 arms)")
    if a.json:
        a.json.write_text(json.dumps({"fits": {f"{m}|{arm}": f for (m, arm), f in fits.items()},
                                      "rows": rows, "smoke_total": tot_smoke, "full_total": tot_full}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
