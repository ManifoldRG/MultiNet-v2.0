"""Find safe corridor shortcuts in the R3 no-switch mazes (probe, 2026-11-25).

A candidate cut opens one wall cell next to the optimal route. It is "safe" when
the two sides it joins are already in the same component of plain floor (doors,
gates, switches, keys, portals, rotating/frozen tiles and death portals all
count as barriers), so it shortens a winding corridor without bypassing any
mechanism. For each maze we report each safe cut's saving and the optimal step
at which the maze's decision point is reached, then apply cuts greedily.
"""
from __future__ import annotations

import copy
import json
import sys
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from gridworld.baselines import plan_bfs_path  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402

VAR = REPO / "gridworld/fixtures/r3_noswitch"


def _coords(v):
    """Every [x, y] pair inside a (possibly nested) JSON value."""
    if isinstance(v, list) and len(v) == 2 and all(isinstance(a, int) for a in v):
        return [tuple(v)]
    if isinstance(v, list):
        return [c for x in v for c in _coords(x)]
    if isinstance(v, dict):
        return [c for x in v.values() for c in _coords(x)]
    return []


def barriers(d):
    """Cells that are not plain floor for traversal. Keys and switches are walkable
    objects (picked up / toggled on their own cell), so they count as floor."""
    m = d["mechanisms"]
    cells = set()
    for k in ("doors", "gates", "blocks", "hazards"):
        for x in m.get(k, []):
            cells.add(tuple(x["position"]))
    for t in m.get("teleporters", []):
        cells.update(_coords({k: v for k, v in t.items() if k not in ("id", "color", "bidirectional")}))
    for k in ("rotating_tiles", "frozen_tiles", "death_portals", "stable_tiles"):
        for c in m.get(k, []):
            cells.add(tuple(c))
    for p in m.get("phased_patches", []):
        cells.update(_coords(p))
    return cells


def signature(p):
    """Ordered mechanism interactions of a plan: non-walking actions with their cell,
    plus portal jumps (consecutive positions more than one cell apart)."""
    sig = []
    for i, lab in enumerate(p.action_labels):
        a, b = tuple(p.positions[i]), tuple(p.positions[i + 1]) if i + 1 < len(p.positions) else None
        if lab not in ("move_forward", "turn_left", "turn_right", "rotate", "rotate_wait", "freeze"):
            sig.append((lab, b))
        elif b is not None and abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1 and lab == "move_forward":
            sig.append(("jump", a, b))
    froze = sorted({tuple(p.positions[i + 1]) for i, l in enumerate(p.action_labels) if l == "freeze"})
    rot = sorted({tuple(p.positions[i + 1]) for i, l in enumerate(p.action_labels) if l in ("rotate", "rotate_wait")})
    return sig, froze, rot


def components(d):
    W, H = d["maze"]["dimensions"]
    walls = {tuple(w) for w in d["maze"]["walls"]}
    bar = barriers(d)
    comp = {}
    n = 0
    for y in range(H):
        for x in range(W):
            if (x, y) in walls or (x, y) in bar or (x, y) in comp:
                continue
            n += 1
            q = deque([(x, y)]); comp[(x, y)] = n
            while q:
                cx, cy = q.popleft()
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in walls and (nx, ny) not in bar and (nx, ny) not in comp:
                        comp[(nx, ny)] = n; q.append((nx, ny))
    return comp


def plan(d):
    p = plan_bfs_path(TaskSpecification.from_dict(d))
    return p


def first_step(p, pred):
    for i, pos in enumerate(p.positions):
        if pred(i, tuple(pos)):
            return i
    return None


DECISION = {  # optimal-step marker of each maze's decision point
    "irreversible_exclusive_key": lambda p: first_step(p, lambda i, pos: pos == (13, 21)),  # beside the decoy door (14,21)
    "planning_drop": lambda p: next((i + 1 for i, l in enumerate(p.action_labels) if l.startswith("drop")), None),
    "planning_portal_chain": lambda p: first_step(p, lambda i, pos: pos == (15, 18)),  # first jump of the chain
}


def main():
    from scripts import r3_mazes

    r3_mazes.ensure()  # the mazes are generated from the ogbench submodule, not tracked
    out = {}
    for factor, dec in DECISION.items():
        src = VAR / f"25x25_dense_kr_sg_kb_{factor}_0_noswitch.json"
        d = json.loads(src.read_text())
        base = plan(d)
        comp = components(d)
        walls = [tuple(w) for w in d["maze"]["walls"]]
        W, H = d["maze"]["dimensions"]
        route = {tuple(p) for p in base.positions}
        cands = []
        for w in walls:
            x, y = w
            if x in (0, W - 1) or y in (0, H - 1):
                continue
            nb = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
            if not any(n in route for n in nb):
                continue
            bar = barriers(d)
            if any(n in bar for n in nb):  # touches a door/gate/portal/special tile: could open a bypass
                continue
            sides = {comp[n] for n in nb if n in comp}
            if len(sides) != 1:  # joins different components (or touches no plain floor): unsafe
                continue
            v = copy.deepcopy(d); v["maze"]["walls"] = [list(c) for c in walls if c != w]
            p = plan(v)
            if not p.success or dec(p) is None:  # a cut that routes around the decision point is not a corridor cut
                continue
            if signature(p)[0] != signature(base)[0] or signature(p)[1] != signature(base)[1]:
                continue  # the plan's mechanism interactions changed: not a pure corridor cut
            cands.append({"cell": list(w), "optimal": len(p.actions), "saving": len(base.actions) - len(p.actions),
                          "decision_step": dec(p), "decision_saving": dec(base) - dec(p)})
        cands.sort(key=lambda c: (-c["decision_saving"], -c["saving"]))
        # greedy: apply cuts that save before the decision, re-planning after each
        chosen, cur = [], copy.deepcopy(d)
        for c in cands:
            if c["decision_saving"] <= 0:
                continue
            trial = copy.deepcopy(cur)
            trial["maze"]["walls"] = [w for w in trial["maze"]["walls"] if w != c["cell"]]
            p_cur, p_try = plan(cur), plan(trial)
            if (p_try.success and dec(p_try) is not None and dec(p_try) < dec(p_cur)
                    and signature(p_try)[:2] == signature(base)[:2]):
                chosen.append(c["cell"]); cur = trial
        pf = plan(cur)
        out[factor] = {"optimal": len(base.actions), "decision_step": dec(base),
                       "safe_cuts": cands[:12], "greedy_cuts": chosen,
                       "greedy_optimal": len(pf.actions), "greedy_decision_step": dec(pf)}
        print(f"{factor}: optimal {len(base.actions)}, decision at {dec(base)}; greedy cuts {chosen} -> optimal {len(pf.actions)}, decision at {dec(pf)}")
        for c in cands[:8]:
            print("   ", c)
    (VAR / "corridor_cuts.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
