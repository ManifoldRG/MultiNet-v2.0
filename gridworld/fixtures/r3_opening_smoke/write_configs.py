"""Write the R3 opening smoke run configs: GPT-6.2 Astra, 2D, redesigned opening.

    python gridworld/fixtures/r3_opening_smoke/write_configs.py           # write
    python gridworld/fixtures/r3_opening_smoke/write_configs.py --check   # fail if the files differ

The question (Sean, 2026-12-03): with the middle opening tile freed, once a model
fails the opening the first time, does it walk back and turn the switch on, and
what does it hit next?

One config per episode, so each episode's spend cap is its own hard cap (the
agent's ledger is process-wide). The cell is R3's 2D cell, copied from
run_config.r3_2d.json, which now pins the R3 stuck rule. The mazes are the
redesigned ones (manifest.r3_opening.json). The model entry is the frontier
smoke's GPT-6.2 Astra 2D entry; only the cap differs. The stall-line fix is in
the code, not the config: any launch at or after commit 90a462f uses it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent
MANIFEST = "gridworld/fixtures/manifest.r3_opening.json"
# Set B of the frontier smoke, so each episode has an old-opening twin (GPT-6.2 Astra 2D,
# 2026-11-28): Astra failed the opening on mix_all and mix_commitment (stalled at step 36)
# and got past it on the third (stuck at step 113).
MAZES = {
    "mix_all": "25x25_dense_kr_sg_kb_mix_all_0_opening",
    "mix_commitment": "25x25_dense_kr_sg_kb_mix_commitment_0_opening",
    "irreversible_planning_exclusive_disappear_gates":
        "25x25_dense_kr_sg_kb_irreversible_planning_exclusive_disappear_gates_0_opening",
}
CAP_USD = 25  # per episode, including the agent's one-worst-call reserve
TOTAL_CAP_USD = CAP_USD * len(MAZES)


def model_entry(task_id: str) -> dict:
    # The frontier smoke's GPT-6.2 Astra entry (Standard tier: GPT-6.2 Astra has no Flex).
    return {"provider": "openai", "model": "gpt-6.2-astra", "reasoning_effort": "xhigh", "image_detail": "high",
            "timeout": 1800, "max_attempts": 30, "max_tokens": 64000, "enable_prompt_cache": True,
            "group": "astra62-opening-smoke", "worker_count": 1, "worker_role": "worker",
            "worker_concurrency": 1, "max_in_flight": 1, "tasks": [task_id], "spend_cap_usd": CAP_USD}


def configs() -> dict[Path, str]:
    r3 = json.loads((FIXTURES / "run_config.r3_2d.json").read_text())
    assert r3["experiment_config"].get("death_portal_recovers") is False, "run_config.r3_2d.json must pin the R3 rule"
    out = {}
    for maze, task_id in MAZES.items():
        cfg = {
            "description": (f"R3 opening smoke: astra62 on {maze}, 2D, middle opening tile freed "
                            f"(manifest.r3_opening.json). R3 2D cell otherwise (copied from run_config.r3_2d.json, "
                            f"R3 stuck rule pinned); one episode, hard cap ${CAP_USD} incl. the one-worst-call reserve."),
            "manifest": MANIFEST,
            "experiment_config": dict(r3["experiment_config"]),
            "models": {"astra62": model_entry(task_id)},
        }
        out[HERE / f"run_config.2d.astra62.{maze}.json"] = json.dumps(cfg, indent=2) + "\n"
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
        print("wrote", p.relative_to(FIXTURES.parent.parent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
