"""Part A: Opus 5.5 and GPT-6 Astra on the R3 text view with the corrected gate text.

    python gridworld/fixtures/r3_textfix_rerun/write_configs.py

R3 NL config unchanged (run_config.r3_nl.json: same models, effort, tier, output
cap, timeouts, R3 stuck rule) except one episode per config with a per-episode
hard cap. Caps: Opus $24, Astra $4.30 per episode; 3 mazes = $84.90 of the $85.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent
MAZES = {
    "mix_all": "25x25_dense_kr_sg_kb_mix_all_0",
    "mix_commitment": "25x25_dense_kr_sg_kb_mix_commitment_0",
    "irreversible_dynamic_exclusive_phased": "25x25_dense_kr_sg_kb_irreversible_dynamic_exclusive_phased_0",
    "irreversible_planning_exclusive_disappear_gates": "25x25_dense_kr_sg_kb_irreversible_planning_exclusive_disappear_gates_0",
}
CAPS = {"claude_opus55": 24.0, "gpt6_astra": 4.3}


def main() -> int:
    r3 = json.loads((FIXTURES / "run_config.r3_nl.json").read_text())
    for maze, task_id in MAZES.items():
        for name, model in r3["models"].items():
            entry = {k: v for k, v in model.items() if k not in ("worker_concurrency", "max_in_flight", "tasks")}
            entry.update({"tasks": [task_id], "spend_cap_usd": CAPS[name], "worker_concurrency": 1, "max_in_flight": 1})
            cfg = {"description": (f"Part A (2026-11-28): {model['model']} on {maze}, R3 text view with the corrected "
                                   f"gate text; otherwise run_config.r3_nl.json. One episode, hard cap ${CAPS[name]}."),
                   "manifest": r3["manifest"], "experiment_config": {**r3["experiment_config"], "death_portal_recovers": False}, "models": {name: entry}}
            (HERE / f"run_config.nl.{name}.{maze}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
