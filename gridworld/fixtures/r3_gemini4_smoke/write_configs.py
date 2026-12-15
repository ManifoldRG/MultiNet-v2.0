"""Write the R3 Gemini 4 smoke run configs: one config per episode.

    python gridworld/fixtures/r3_gemini4_smoke/write_configs.py           # write
    python gridworld/fixtures/r3_gemini4_smoke/write_configs.py --check   # fail if the files differ

Gemini 4 Neon and Gemini 4 Carbon (two different models) on the frontier
smoke's three mazes (set B) in R3's three views, so each episode sits beside a
GPT-6.2 Astra and a Fable 5.2 episode from 2026-11-28/29. The experiment cell,
manifest and render block are copied from the R3 configs
(run_config.r3_{nl,2d,3d}.json), which pin the R3 stuck rule. Each episode runs
in its own process so its spend cap is a per-episode cap (the agent's ledger is
process-wide). NOT APPROVED: the caps below are proposed, and
scripts/launch_gemini4_smoke.sh will not start without an explicit total.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent
MAZES = {
    "mix_all": "25x25_dense_kr_sg_kb_mix_all_0",
    "mix_commitment": "25x25_dense_kr_sg_kb_mix_commitment_0",
    "irreversible_planning_exclusive_disappear_gates": "25x25_dense_kr_sg_kb_irreversible_planning_exclusive_disappear_gates_0",
}  # the frontier smoke's set B
# Proposed per-episode hard caps (USD), each model from its own price row: the
# dearest episode of that view "as Fable 5.2 played" with no cache hits
# (scripts/estimate_gemini4_smoke_cost.py: Neon $28.83 / $61.48 / $102.43,
# Carbon $38.43 / $81.97 / $136.57), rounded up. The cap includes the agent's
# one-worst-call reserve.
CAPS = {"neon": {"nl": 30, "2d": 65, "3d": 105}, "carbon": {"nl": 40, "2d": 85, "3d": 140}}
# Each model at its own highest thinking level, as Astra and Fable ran (xhigh).
# Carbon has no xhigh, and returns only 32,768 tokens per non-streaming request,
# so its 64,000 cap needs stream: true (interface/agents/gemini.py).
MODELS = {
    "neon": {"model": "gemini-4-neon", "thinking_level": "xhigh"},
    "carbon": {"model": "gemini-4-carbon", "thinking_level": "high", "stream": True},
}


def model_entry(name: str, arm: str, task_id: str) -> dict:
    # Standard tier, default image resolution (1,120 tokens per image), 64k
    # output cap as every R3 model. No enable_prompt_cache: Gemini 4 caching is
    # implicit only.
    return {"provider": "gemini", **MODELS[name], "max_tokens": 64000, "timeout": 1800, "max_attempts": 8,
            "group": f"{name}-smoke", "worker_count": 1, "worker_role": "worker", "worker_concurrency": 1,
            "max_in_flight": 1, "tasks": [task_id], "spend_cap_usd": CAPS[name][arm]}


def configs() -> dict[Path, str]:
    out = {}
    for arm in ("nl", "2d", "3d"):
        r3 = json.loads((FIXTURES / f"run_config.r3_{arm}.json").read_text())
        assert r3["experiment_config"].get("death_portal_recovers") is False, f"run_config.r3_{arm}.json must pin the R3 rule"
        for name in MODELS:
            for maze, task_id in MAZES.items():
                cfg = {
                    "description": (f"R3 Gemini 4 smoke: {name} on {maze}, {arm.upper()}. R3 cell unchanged "
                                    f"(copied from run_config.r3_{arm}.json, R3 stuck rule pinned); one episode, "
                                    f"proposed hard cap ${CAPS[name][arm]} incl. the one-worst-call reserve."),
                    "manifest": r3["manifest"],
                    "experiment_config": dict(r3["experiment_config"]),
                    "models": {name: model_entry(name, arm, task_id)},
                }
                if r3.get("render"):
                    cfg["render"] = r3["render"]
                out[HERE / f"run_config.{arm}.{name}.{maze}.json"] = json.dumps(cfg, indent=2) + "\n"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    files = configs()
    if a.check:
        stale = [p.name for p, text in files.items() if not p.exists() or p.read_text() != text]
        print(f"{len(files)} configs; differ from a fresh build: {stale}")
        return 1 if stale else 0
    for p, text in files.items():
        p.write_text(text)
    print(f"{len(files)} configs; caps total ${sum(CAPS[m][a] for m in CAPS for a in CAPS[m]) * len(MAZES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
