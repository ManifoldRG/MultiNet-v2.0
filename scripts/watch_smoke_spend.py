"""Watch in-flight Fable spend against the re-priced expectation (free, local).

    PYTHONPATH=<worktree> python scripts/watch_smoke_spend.py --stage <stage dir> --r3 <r3 dir> \
        [--ratio 1.81] [--every 1200] [--alert 1.3]

Reads the per-call spend logs (<episode>.spend.jsonl) the Claude agent writes
as calls return. For each episode it compares spend so far with the expected
spend at the same call count: Opus's logged R3 token pattern for that view,
output x --ratio (1.81 = Fable/Opus measured in the text view), at Fable
prices. Prints a summary line every --every seconds and an ALERT line at once
when an episode with 10+ calls runs above --alert x expected. Exits when every
episode process has finished (no new lines for 2 h and the stage log says done).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import estimate_frontier_smoke_cost as E  # noqa: E402


def expected_curve(fit: dict, ratio: float, n_max: int = 600) -> list:
    out, total = [0.0], 0.0
    for i in range(n_max):
        t = int(fit["a"] + fit["b"] * i)
        w = min(int(fit["write"]), t)
        u = min(int(fit["unc"]), t - w)
        total += E.query_usd("fable-5.2", t, max(0, t - w - u), w, fit["out_mean"] * ratio)
        out.append(total)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, type=Path)
    ap.add_argument("--r3", required=True, type=Path)
    ap.add_argument("--ratio", type=float, default=1.81)
    ap.add_argument("--every", type=float, default=1200)
    ap.add_argument("--alert", type=float, default=1.3)
    ap.add_argument("--done-marker", default="finished (any process failed")
    a = ap.parse_args(argv)
    eps = E.load(a.r3)
    curves = {arm: expected_curve(E.fit([e for e in eps if e["model"] == "claude-opus-5-5" and e["arm"] == arm]), a.ratio)
              for arm in ("2d", "3d")}
    alerted, last_summary = set(), 0.0
    print(f"watching {a.stage}: alert when spend > {a.alert}x the re-priced expectation (Opus output x {a.ratio})", flush=True)
    while True:
        rows = []
        for log in sorted(glob.glob(f"{a.stage}/*.spend.jsonl")):
            name = Path(log).name.replace(".spend.jsonl", "")
            arm = name.split(".")[0]
            calls = [json.loads(l) for l in Path(log).read_text().splitlines() if l.strip()]
            if not calls:
                continue
            n, spent = len(calls), sum(c["usd"] + c.get("reserved_for_retries_usd", 0) for c in calls)
            exp = curves.get(arm, curves["3d"])[min(n, len(curves["3d"]) - 1)]
            ratio = spent / exp if exp else 0.0
            retries = sum(len(c.get("http_retries") or []) for c in calls)
            out = sum(c.get("output_tokens") or 0 for c in calls) / n
            rows.append((name, n, spent, exp, ratio, retries, out))
            if n >= 10 and ratio > a.alert and name not in alerted:
                alerted.add(name)
                print(f"ALERT {name}: ${spent:.2f} after {n} calls vs ${exp:.2f} expected ({ratio:.2f}x); "
                      f"output {out:.0f}/call; retries {retries}", flush=True)
            if retries and (name, "retry") not in alerted:
                alerted.add((name, "retry"))
                print(f"RETRY {name}: {retries} HTTP retries so far (each timeout/drop reserves a worst-case call)", flush=True)
        now = time.time()
        if rows and now - last_summary >= a.every:
            last_summary = now
            total = sum(r[2] for r in rows)
            exp_total = sum(r[3] for r in rows)
            print("SUMMARY " + "; ".join(f"{r[0]} {r[1]} calls ${r[2]:.1f} ({r[4]:.2f}x)" for r in rows)
                  + f" | total ${total:.1f} vs ${exp_total:.1f} expected", flush=True)
        stage_log = a.stage.parent / "launch-fable_images.log"
        if stage_log.exists() and a.done_marker in stage_log.read_text():
            print("stage finished", flush=True)
            return 0
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
