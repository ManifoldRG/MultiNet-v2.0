"""Apply the two R3 pre-run maze fixes (team sync, 2026-12-04) to the 18 M11-M14 mazes.

The fixed mazes live where a run reads them: gridworld/fixtures/manifest.r3.json
points at ogbench/ogbench/procgen/maze_jsons/M11..M14/, and the ogbench repo
fixes mazes in place (same file, same task_id). The mazes as R3 ran them
(ogbench 606654b) are not tracked in this repo: scripts/r3_mazes.py generates
them from the submodule's history into gridworld/fixtures/r3_as_run/, and this
script builds the fixed files from those.

1. Opening. The middle opening rotating tile (4,1) becomes plain floor, so an
   agent that reaches the opening gate with the switch off can walk back to the
   switch. In the five mazes with disappearing floor the freed cell is a stable
   tile (it never disappears). Same change as gridworld/fixtures/r3_opening/
   (scripts/build_r3_opening_redesign.py), applied in place.

2. Death tiles. Every maze has two, at (12,23) and (12,7). Both could be entered
   from the part of the maze an agent is in before it opens the real blue door:
   (12,23) from (13,23), three steps from the decoy blue door, and (12,7) from
   (11,7), the end of the dead-end pocket behind that door. Dying resets the
   maze, so under the default stuck rule (a reachable death tile counts as
   recovery) an agent that has spent its only blue key on the decoy could
   restart. After the fix a death tile can only be entered from beyond a blue
   door that leads to the goal:
   * (12,23) becomes a wall, and the tile moves to (20,15), a wall cell between
     (19,15) and (21,15), which every optimal route passes;
   * (12,7) stays where it is, beside the route corner (13,7), and (11,7)
     becomes a wall, which closes the pocket's way in.
   No floor cell on any optimal route changes.

Each fixed maze also gets ``metadata.prerun_fixes``, so an episode's stored
task_spec says which design it ran on (the task_id is unchanged).

    python scripts/build_r3_prerun_fixes.py            # write the 18 fixed mazes into ogbench/
    python scripts/build_r3_prerun_fixes.py --check    # fail if ogbench/ differs from a fresh build
    python scripts/build_r3_prerun_fixes.py --report   # also solve every maze before and after (slow)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.r3_opening_retry import check_opening, without_rotators  # noqa: E402

AS_RUN_MANIFEST = REPO / "gridworld/fixtures/manifest.r3_as_run.json"
MANIFEST = REPO / "gridworld/fixtures/manifest.r3.json"

OPENING_FREED = (4, 1)
DEATH_AS_RUN = ((12, 23), (12, 7))
DEATH_MOVED_FROM, DEATH_MOVED_TO = (12, 23), (20, 15)
DEATH_KEPT, POCKET_SEALED = (12, 7), (11, 7)
DEATH_FIXED = (DEATH_MOVED_TO, DEATH_KEPT)
MARKER = ("2026-12-04: opening rotating tile (4,1) is plain floor{stable}; death tile (12,23) moved to (20,15); "
          "(11,7) is a wall, so no death tile can be entered before a blue door that leads to the goal is open")
_N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _occupied(d: dict) -> set[tuple[int, int]]:
    """Every cell that holds a mechanism, the start or the goal."""
    m = d["mechanisms"]
    cells = {tuple(d["maze"]["start"]), tuple(d["maze"]["goal"])}
    for kind in ("keys", "doors", "switches", "gates", "blocks"):
        cells |= {tuple(e["position"]) for e in m.get(kind, [])}
    for t in m.get("teleporters", []):
        cells |= {tuple(p) for p in (t.get("positions") or [t["position_a"], t["position_b"]])}
    for kind in ("hazards", "rotating_tiles", "frozen_tiles", "death_portals", "stable_tiles"):
        cells |= {tuple(p) for p in m.get(kind, [])}
    for patch in m.get("phased_patches", []):
        cells |= {tuple(p) for p in patch["cells"]}
    return cells


def relocate_death(d: dict) -> dict:
    """Move the death tile (12,23) to (20,15) and wall off (11,7); see the module docstring."""
    v = copy.deepcopy(d)
    walls = [tuple(w) for w in v["maze"]["walls"]]
    row_major = walls == sorted(walls, key=lambda p: (p[1], p[0]))
    assert row_major or walls == sorted(walls), d["task_id"]
    wall_set, busy = set(walls), _occupied(d)
    assert tuple(tuple(p) for p in v["mechanisms"]["death_portals"]) == DEATH_AS_RUN, d["task_id"]
    assert POCKET_SEALED not in wall_set and POCKET_SEALED not in busy, d["task_id"]
    assert DEATH_MOVED_TO in wall_set, d["task_id"]
    # The new cell touches only (19,15) and (21,15): it opens no new way through.
    open_sides = {(DEATH_MOVED_TO[0] + dx, DEATH_MOVED_TO[1] + dy) for dx, dy in _N4} - wall_set
    assert open_sides == {(19, 15), (21, 15)} and not open_sides & busy, d["task_id"]
    wall_set = (wall_set | {DEATH_MOVED_FROM, POCKET_SEALED}) - {DEATH_MOVED_TO}
    v["maze"]["walls"] = [list(p) for p in sorted(wall_set, key=(lambda p: (p[1], p[0])) if row_major else None)]
    v["mechanisms"]["death_portals"] = [list(p) for p in DEATH_FIXED]
    return v


def apply_fixes(d: dict) -> dict:
    """The maze as a new run reads it: opening fix, then death-tile fix. task_id and description stay."""
    check_opening(d)
    v = relocate_death(without_rotators(d, [OPENING_FREED]))
    stable = " and stable" if v["rules"].get("disappear_after") is not None else ""
    v.setdefault("metadata", {})["prerun_fixes"] = MARKER.format(stable=stable)
    return v


def death_entry_cells(d: dict) -> dict[str, dict]:
    """Where the death tiles can be entered from, by the part of the maze the agent is in.

    Flood-fills from the start with death tiles as walls and portals joining
    their ends; gates, non-blue doors and phased cells count as open (the
    generous case). ``no_blue_door_open``: every blue door shut. One entry per
    blue door that does not lead to the goal on its own (a decoy): that door
    open, the others shut. Each value lists, per death tile, the neighbouring
    cells the agent could step in from.
    """
    m = d["mechanisms"]
    w, h = d["maze"]["dimensions"]
    walls = {tuple(p) for p in d["maze"]["walls"]}
    walls |= {(x, y) for x in range(w) for y in (0, h - 1)} | {(x, y) for y in range(h) for x in (0, w - 1)}
    kills = [tuple(p) for p in m["death_portals"]]
    blue = [tuple(e["position"]) for e in m["doors"] if e["color"] == "blue"]
    ends = {}
    for t in m.get("teleporters", []):
        cells = [tuple(p) for p in (t.get("positions") or [t["position_a"], t["position_b"]])]
        for c in cells:
            ends[c] = [o for o in cells if o != c]

    def region(shut: set) -> set:
        start = tuple(d["maze"]["start"])
        seen, queue = {start}, deque([start])
        while queue:
            x, y = queue.popleft()
            for n in [(x + dx, y + dy) for dx, dy in _N4] + ends.get((x, y), []):
                if n not in seen and n not in walls and n not in shut and n not in kills:
                    seen.add(n)
                    queue.append(n)
        return seen

    def entries(cells: set) -> dict:
        return {str(k): sorted((k[0] + dx, k[1] + dy) for dx, dy in _N4 if (k[0] + dx, k[1] + dy) in cells)
                for k in kills}

    out = {"no_blue_door_open": entries(region(set(blue)))}
    goal = tuple(d["goal"]["target"])
    for door in blue:
        cells = region(set(blue) - {door})
        if goal not in cells:
            out[f"decoy_{door[0]}_{door[1]}_open"] = entries(cells)
    return out


def build() -> dict[Path, str]:
    as_run = json.loads(AS_RUN_MANIFEST.read_text())["tasks"]
    target = json.loads(MANIFEST.read_text())["tasks"]
    assert [t["task_id"] for t in as_run] == [t["task_id"] for t in target]
    files = {}
    for src, dst in zip(as_run, target):
        d = json.loads((REPO / src["source"]).read_text())
        files[REPO / dst["source"]] = json.dumps(apply_fixes(d), indent=2) + "\n"
    return files


def report() -> list[dict]:
    """Beatable and optimal length (task validator) for every maze, as run and fixed."""
    from gridworld.task_spec import TaskSpecification
    from gridworld.task_validator import compute_difficulty

    rows = []
    for t in json.loads(AS_RUN_MANIFEST.read_text())["tasks"]:
        d = json.loads((REPO / t["source"]).read_text())
        v = apply_fixes(d)
        spec = TaskSpecification.from_dict(v)
        ok, errors = spec.validate()
        before, after = compute_difficulty(TaskSpecification.from_dict(d)), compute_difficulty(spec)
        rows.append({"task": t["task_id"], "level": t["level"], "spec_ok": ok, "spec_errors": errors,
                     "beatable": after.is_beatable, "optimal_as_run": before.optimal_steps,
                     "optimal_fixed": after.optimal_steps,
                     "death_entries_as_run": death_entry_cells(d), "death_entries_fixed": death_entry_cells(v)})
    return rows


def main(argv=None) -> int:
    from scripts import r3_mazes

    r3_mazes.ensure()  # the mazes are generated from the ogbench submodule, not tracked
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the files on disk instead of writing")
    ap.add_argument("--report", action="store_true", help="solve every maze as run and fixed, print the table")
    a = ap.parse_args(argv)
    files = build()
    bad = []
    if a.report:
        for r in report():
            before = sum(len(c) for part in r["death_entries_as_run"].values() for c in part.values())
            after = sum(len(c) for part in r["death_entries_fixed"].values() for c in part.values())
            print(f"{r['level']} {r['task'].replace('25x25_dense_kr_sg_kb_', ''):48} beatable={r['beatable']} "
                  f"spec_ok={r['spec_ok']} optimal {r['optimal_as_run']} -> {r['optimal_fixed']}  "
                  f"death entries before a goal-side blue door {before} -> {after}")
            if not (r["beatable"] and r["spec_ok"] and r["optimal_as_run"] == r["optimal_fixed"] and after == 0):
                bad.append(r["task"])
    if a.check:
        stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
        print(f"{len(files)} files; {len(stale)} differ from a fresh build: {[str(p.relative_to(REPO)) for p in stale]}")
        return 1 if stale or bad else 0
    for p, text in files.items():
        p.write_text(text)
    print(f"wrote {len(files)} files under ogbench/; {len(bad)} mazes failed the report checks")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
