"""Per-step milestones for R3 no-switch probe episodes (and R3 originals).

    python scripts/r3_probe_milestones.py <episode.json> [...]

For each episode: end reason, steps, cost (R3's pricing), and the first step at
which the agent passed (6,1) (the opening), stood on the second switch s1
(11,3), turned s1 on, passed gate g1 (9,11), picked up the blue key, opened the
decoy DB2 (14,21) or the real DB (17,23). Also lists every TOGGLE with the cell
the agent stood on and the cell it faced, and steps spent on rotating tiles.
"""
from __future__ import annotations

import json
import os
import sys

CLAUDE = (4.00, 0.20, 20.00)
ASTRA_FLEX = (5.00, 0.50, 25.00)
DIRS = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}


def query_usd(model, usage):  # as results r3-20261114/plot_r3.py
    if model.startswith("claude"):
        p_in, p_read, p_out = CLAUDE
        total_in = int(usage.get("input_tokens") or 0)
        read = int(usage.get("cache_read_input_tokens") or 0)
        w5 = int(usage.get("cache_creation_5m_input_tokens") or 0)
        w1 = int(usage.get("cache_creation_1h_input_tokens") or 0)
        if w5 + w1 == 0:
            w5 = int(usage.get("cache_creation_input_tokens") or 0)
        unc = max(0, total_in - read - w5 - w1)
        return (unc * p_in + read * p_read + w5 * p_in * 1.25 + w1 * p_in * 2.0
                + int(usage.get("output_tokens") or 0) * p_out) / 1e6
    p_in, p_c, p_out = ASTRA_FLEX
    total_in = int(usage.get("input_tokens") or 0)
    cached = min(int(usage.get("cached_input_tokens") or usage.get("cache_read_input_tokens") or 0), total_in)
    return ((total_in - cached) * p_in + cached * p_c + int(usage.get("output_tokens") or 0) * p_out) / 1e6


def milestones(path: str) -> dict:
    e = json.load(open(path))
    model = (e.get("config") or {}).get("model") or os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path))))
    steps = [t for t in e["transcript"] if t["kind"] == "step"]
    queries = [t for t in e["transcript"] if t["kind"] == "query"]
    usd = sum(query_usd(model, q.get("usage") or {}) for q in queries)
    out = {"episode": path, "model": model, "end": e["end_reason"], "steps": e["steps_used"], "queries": len(queries),
           "usd": round(usd, 2), "out_tokens_mean": round(sum((q.get("usage") or {}).get("output_tokens", 0) for q in queries) / max(1, len(queries)))}
    first = {}

    def hit(name, i):
        first.setdefault(name, i)

    toggles, rot_steps = [], 0
    for t in steps:
        i = t["env_step_count"]
        sb, sa = t.get("state_before") or {}, t.get("state_after") or {}
        pos = tuple(sa.get("agent_position") or ())
        if pos and pos[0] >= 7:
            hit("past_opening", i)
        if pos == (11, 3):
            hit("on_s1", i)
        if "s1" in (sa.get("active_switches") or []) and "s1" not in (sb.get("active_switches") or []):
            hit("s1_on", i)
        if pos == (9, 11):
            hit("through_g1", i)
        if "kB" in (sa.get("collected_keys") or []) or (sa.get("agent_carrying") or "") == "kB":
            hit("blue_key", i)
        od_a, od_b = set(sa.get("open_doors") or []), set(sb.get("open_doors") or [])
        for door in od_a - od_b:
            hit(f"opened_{door}", i)
        if t["action"] in ("TOGGLE",):
            p = tuple(sb.get("agent_position") or ())
            dx, dy = DIRS.get(sb.get("agent_direction", 0), (0, 0))
            toggles.append({"step": i, "on": list(p), "facing": [p[0] + dx, p[1] + dy] if p else None, "event": t.get("event_type")})
        if t.get("event_type") and "ROTAT" in str(t.get("event_type")).upper():
            rot_steps += 1
    out["first"] = first
    out["toggles"] = toggles
    out["rotating_events"] = rot_steps
    last = steps[-1]["state_after"] if steps else {}
    out["final_position"] = last.get("agent_position")
    return out


def main(argv=None) -> int:
    for p in (argv if argv is not None else sys.argv[1:]):
        print(json.dumps(milestones(p), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
