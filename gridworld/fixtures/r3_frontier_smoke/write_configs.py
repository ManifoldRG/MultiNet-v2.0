"""Write the R3 frontier-smoke run configs: one config per episode.

    python gridworld/fixtures/r3_frontier_smoke/write_configs.py

Each episode runs in its own process so its spend cap is a per-episode cap
(the agents' ledgers are process-wide). The experiment cell and render block
are copied from the R3 configs (run_config.r3_{nl,2d,3d}.json) unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent
MAZES = {
    "mix_all": "25x25_dense_kr_sg_kb_mix_all_0",
    "mix_commitment": "25x25_dense_kr_sg_kb_mix_commitment_0",
    "irreversible_planning_exclusive_disappear_gates": "25x25_dense_kr_sg_kb_irreversible_planning_exclusive_disappear_gates_0",
}  # set B (2026-11-28): fewest solves in R3's text and 3D cells; 2D cells break the tie, then mechanisms
# Per-episode hard caps (USD): about 300 steps at 1.3x the predecessor's output
# per step, plus the agent's one-worst-call reserve (estimate_frontier_smoke_cost.py).
# Approved: 2026-11-28 the text view for both models and GPT-6.2 Astra 2D/3D ($525);
# 2026-11-29 Fable 5.2 2D/3D at option C caps ($170 / $225 per episode, $1,185).
CAPS = {"fable52": {"nl": 85, "2d": 170, "3d": 225}, "astra62": {"nl": 10, "2d": 40, "3d": 40}}


def model_entry(model: str, arm: str, task_id: str) -> dict:
    common = {"max_tokens": 64000, "enable_prompt_cache": True, "group": f"{model}-smoke", "worker_count": 1,
              "worker_role": "worker", "worker_concurrency": 1, "max_in_flight": 1, "tasks": [task_id],
              "spend_cap_usd": CAPS[model][arm]}
    if model == "fable52":
        # Same request shape as R3 Opus (adaptive thinking, summarized display,
        # effort xhigh, 64k output). Differences: 1-hour cache TTL (R3 Opus calls
        # over 5 minutes let the 5-minute cache lapse: 302 full rewrites, $258)
        # and a 3,600 s timeout (13 R3 3D Opus calls passed 1,800 s and were retried).
        return {"provider": "claude", "model": "claude-fable-5-2", "timeout": 3600, "max_attempts": 8,
                "enable_thinking": True, "effort": "xhigh", "cache_ttl": "1h", **common}
    # Same as R3 GPT-6 Astra except the tier: GPT-6.2 Astra has no Flex (Standard).
    return {"provider": "openai", "model": "gpt-6.2-astra", "reasoning_effort": "xhigh", "image_detail": "high",
            "timeout": 1800, "max_attempts": 30, **common}


def main() -> int:
    written = []
    for arm in ("nl", "2d", "3d"):
        r3 = json.loads((FIXTURES / f"run_config.r3_{arm}.json").read_text())
        for model in ("fable52", "astra62"):
            if arm not in CAPS[model]:
                continue  # not approved
            for maze, task_id in MAZES.items():
                cfg = {
                    "description": (f"R3 frontier smoke: {model} on {maze}, {arm.upper()}. R3 cell unchanged "
                                    f"(copied from run_config.r3_{arm}.json); one episode, hard cap "
                                    f"${CAPS[model][arm]} incl. the one-worst-call reserve."),
                    "manifest": r3["manifest"],
                    "experiment_config": {**r3["experiment_config"], "death_portal_recovers": False},  # the R3 stuck rule
                    "models": {model: model_entry(model, arm, task_id)},
                }
                if r3.get("render"):
                    cfg["render"] = r3["render"]
                path = HERE / f"run_config.{arm}.{model}.{maze}.json"
                path.write_text(json.dumps(cfg, indent=2) + "\n")
                written.append(path.name)
    print(f"{len(written)} configs; caps total ${sum(CAPS[m][a] for m in CAPS for a in CAPS[m]) * len(MAZES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
