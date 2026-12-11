"""Which 'stuck' R3 endings would continue under the death-portal-recovers rule?

Free, local. Replays each stuck episode's actions on the runtime, confirms the
R3 rule still says stuck at the end, then asks goal_still_reachable with
death_portal_recovers=True (the rule origin/r3_mazes 2f12cf9 adopts).

    PYTHONPATH=<worktree> python scripts/r3_stuck_recoverable_check.py <runs root> [<runs root> ...]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from gridworld.backends.minigrid_backend import MiniGridBackend  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402
from gridworld.world_model import goal_still_reachable  # noqa: E402
from interface.parser import ACTION_ORDER  # noqa: E402


def check(episode_path: str) -> dict | None:
    e = json.loads(Path(episode_path).read_text())
    if e.get("end_reason") != "stuck":
        return None
    spec = TaskSpecification.from_dict(e["task_spec"])
    be = MiniGridBackend(render_mode="rgb_array")
    be.death_portal_recovers = False  # replay under the R3 rule the episode ran with
    be.configure(spec)
    be.reset(seed=0)
    steps = [t for t in e["transcript"] if t["kind"] == "step"]
    for t in steps:
        be.step(ACTION_ORDER.index(t["action"]))
    env = be.env.unwrapped if hasattr(be.env, "unwrapped") else be.env
    ctx = env._planning_context()
    state = env._read_planner_state(ctx)
    return {"episode": episode_path, "steps": len(steps), "position": list(state.agent_pos),
            "r3_rule_stuck": not goal_still_reachable(ctx, state, death_portal_recovers=False),
            "recoverable_rule_continues": goal_still_reachable(ctx, state, death_portal_recovers=True)}


def main(argv=None) -> int:
    roots = (argv or sys.argv[1:])
    rows = [r for root in roots for p in sorted(glob.glob(f"{root}/**/episode.json", recursive=True))
            if (r := check(p))]
    for r in rows:
        parts = r["episode"].split("/")
        print(f"{parts[-6]:58s} {parts[-4]:16s} steps={r['steps']:3d} R3-rule stuck={r['r3_rule_stuck']} "
              f"recoverable rule continues={r['recoverable_rule_continues']}")
    print(f"{len(rows)} stuck episodes; R3 rule reproduces stuck on {sum(r['r3_rule_stuck'] for r in rows)}; "
          f"the recoverable rule would continue {sum(r['recoverable_rule_continues'] for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
