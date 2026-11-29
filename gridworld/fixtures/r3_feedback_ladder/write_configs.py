"""B3: feedback ladder on the R3 opening, GPT-6 Astra, 2D, base maze (M11).

    python gridworld/fixtures/r3_feedback_ladder/write_configs.py [--budget 45] [--cap 7]

Cumulative arms on the R3 2D cell:
  1 as run       R3 2D unchanged
  2 + outcome    each history step also shows its Feedback line (as the text view)
  3 + notes      + a NOTES line the model rewrites each step, shown back next step
  4 + rules      + the repo's stand-on interaction-rules line (minimal_interaction_rules_stand)
Approved 2026-11-28 at a $14 shared cap, budget 45. Hidden step budget (default 45: R3 2D Astra passed the opening gate at steps 36-49
when it passed at all). GPT-6 Astra on Flex, max_tokens 10000 (as A3/B1). All four
arms share one hard cap in one process (scripts/run_configs_shared_cap.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = "25x25_dense_kr_sg_kb_0"
ARMS = [
    ("1_as_run", {}),
    ("2_outcome", {"image_history_feedback": True}),
    ("3_notes", {"image_history_feedback": True, "model_notes": True}),
    ("4_rules", {"image_history_feedback": True, "model_notes": True, "prompting": "minimal_interaction_rules_stand"}),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=45)
    ap.add_argument("--cap", type=float, default=7.0)
    a = ap.parse_args(argv)
    r3 = json.loads((HERE.parent / "run_config.r3_2d.json").read_text())
    astra = dict(r3["models"]["gpt6_astra"])
    astra.update({"max_tokens": 10000, "spend_cap_usd": a.cap, "tasks": [TASK], "worker_concurrency": 1, "max_in_flight": 1})
    for arm, extra in ARMS:
        cfg = {"description": f"B3 arm {arm}: R3 2D cell + {extra or 'nothing'}; base maze; hidden budget {a.budget}; "
                              f"shared ${a.cap} cap across the four arms.",
               "manifest": r3["manifest"],
               "experiment_config": {**r3["experiment_config"], "death_portal_recovers": False,
                                     "probe_step_budget": a.budget, **extra},
               "models": {"gpt6_astra": astra}}
        (HERE / f"run_config.{arm}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
