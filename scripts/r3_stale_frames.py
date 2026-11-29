"""Size the 3D frame-cache bug on logged R3 3D episodes (free; no API).

Replays Mujoco3DBackend._frame_for's cache key from each logged state_after:
a step is a cache hit when the key equals the previous step's key (the
backend keeps one cached frame). A hit is a STALE frame when the sealed cells
or any phased patch's open/closed status differ from the state the cached
frame was rendered with. Reports per model and maze, and stale frames among
the last 5 steps of failed (stuck/stalled) episodes.

    python scripts/r3_stale_frames.py <r3-3d runs dir>
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def phase_status(patches, tick):
    out = []
    for p in patches:
        period = p["open_steps"] + p["closed_steps"]
        out.append(period > 0 and (tick + p.get("offset", 0)) % period >= p["open_steps"])
    return tuple(out)


def key_of(s):
    return (tuple(s["agent_position"]), s["agent_direction"], json.dumps(s.get("agent_carrying"), sort_keys=True),
            frozenset(s.get("active_switches") or []), frozenset(s.get("open_gates") or []),
            frozenset((k, tuple(v)) for k, v in (s.get("key_positions") or {}).items()),
            frozenset(s.get("open_doors") or []), tuple(s.get("rotator_dirs") or []), s.get("freeze_remaining", 0))


def main(root: str) -> int:
    rows = []
    for ep in sorted(Path(root).glob("*/*/*/seed_0/default/episode.json")):
        maze, model = ep.parts[-6], ep.parts[-4]
        e = json.loads(ep.read_text())
        patches = (e.get("task_spec") or {}).get("mechanisms", {}).get("phased_patches", []) or []
        reset = next(t for t in e["transcript"] if t["kind"] == "reset")["state"]
        steps = [t for t in e["transcript"] if t["kind"] == "step"]
        prev_key = key_of(reset)
        rendered = (frozenset(map(tuple, reset.get("sealed") or [])), phase_status(patches, reset.get("rule_tick", 0)))
        hits = stale = 0
        stale_steps = []
        for t in steps:
            s = t["state_after"]
            k = key_of(s)
            now = (frozenset(map(tuple, s.get("sealed") or [])), phase_status(patches, s.get("rule_tick", 0)))
            if k == prev_key:
                hits += 1
                if now != rendered:
                    stale += 1
                    stale_steps.append(t["env_step_count"])
            else:
                rendered = now
            prev_key = k
        failed = e["end_reason"] in ("stuck", "stalled")
        last = {t["env_step_count"] for t in steps[-5:]}
        rows.append({"maze": maze.replace("25x25_dense_kr_sg_kb_", ""), "model": model, "steps": len(steps),
                     "end": e["end_reason"], "cache_hits": hits, "stale": stale,
                     "stale_in_last5_of_failed": bool(failed and last & set(stale_steps)),
                     "has_disappear_or_phased": bool(patches) or "disappear_after" in ((e.get("task_spec") or {}).get("rules") or {})})
    tot = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        t = tot[r["model"]]; t[0] += 1; t[1] += r["cache_hits"]; t[2] += r["stale"]; t[3] += r["stale"] > 0
        if r["stale"] or r["cache_hits"]:
            print(r)
    for m, (n, h, s, e) in tot.items():
        print(f"{m}: {n} episodes, {h} cache hits, {s} stale frames, {e} episodes with >=1 stale frame; "
              f"stale in last 5 steps of a failed episode: {sum(r['stale_in_last5_of_failed'] for r in rows if r['model'] == m)}")
    print("steps total:", sum(r["steps"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
