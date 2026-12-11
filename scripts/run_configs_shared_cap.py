"""Run several run configs one after another in ONE process (PAID).

The agents' spend ledgers are process-wide, so each config's spend_cap_usd,
set to the same total, becomes one shared hard cap across all the configs
(B3: four prompt arms under one cap). Configs run in the order given; once
the cap is reached, later episodes stop at their first call.

    PYTHONPATH=<worktree> python scripts/run_configs_shared_cap.py --out <dir> --label <id> cfg1.json cfg2.json ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_pipeline import run_from_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("configs", nargs="+", type=Path)
    a = ap.parse_args(argv)
    caps = {json.dumps(m.get("spend_cap_usd")) for c in a.configs for m in json.loads(c.read_text())["models"].values()}
    if len(caps) != 1 or caps == {"null"}:
        raise SystemExit(f"every config must carry the same spend_cap_usd (the shared cap); got {caps}")
    for cfg in a.configs:
        rc = json.loads(cfg.read_text())
        name = cfg.stem.replace("run_config.", "")
        print(f"== {name}", flush=True)
        run_from_config(run_config_path=cfg, manifest_path=rc["manifest"], artifacts_root=a.out / name,
                        run_set_id=f"{a.label}_{name}", difficulty_max_static_score=500000)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
