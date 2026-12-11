"""The R3 opening smoke package (prepared 2026-12-03, paid, launch only with Sean's approval)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts import report_r3_opening_smoke as report

REPO = Path(__file__).resolve().parents[1]
CFG_DIR = REPO / "gridworld/fixtures/r3_opening_smoke"
CONFIGS = sorted(CFG_DIR.glob("run_config.*.json"))


def test_configs_match_the_writer():
    out = subprocess.run(["python", str(CFG_DIR / "write_configs.py"), "--check"], cwd=REPO,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_three_capped_astra_2d_episodes_on_the_redesigned_mazes_in_r3s_cell():
    r3 = json.loads((REPO / "gridworld/fixtures/run_config.r3_2d.json").read_text())
    smoke = json.loads((REPO / "gridworld/fixtures/r3_frontier_smoke/run_config.2d.astra62.mix_all.json").read_text())
    manifest = json.loads((REPO / "gridworld/fixtures/manifest.r3_opening.json").read_text())
    ids = {t["task_id"] for t in manifest["tasks"]}
    assert len(CONFIGS) == 3
    caps = 0
    for p in CONFIGS:
        c = json.loads(p.read_text())
        assert c["manifest"] == "gridworld/fixtures/manifest.r3_opening.json"
        assert c["experiment_config"] == r3["experiment_config"]
        assert c["experiment_config"]["death_portal_recovers"] is False
        (m,) = c["models"].values()
        (task,) = m["tasks"]
        assert task in ids and task.endswith("_opening")
        caps += m["spend_cap_usd"]
        old = smoke["models"]["astra62"]
        same = {k: v for k, v in m.items() if k not in ("group", "tasks", "spend_cap_usd")}
        assert same == {k: v for k, v in old.items() if k not in ("group", "tasks", "spend_cap_usd")}
    assert caps == 75


def test_launcher_parses():
    assert subprocess.run(["bash", "-n", str(REPO / "scripts/launch_r3_opening_smoke.sh")]).returncode == 0


def _steps(path, switch_on_at=None):
    return [{"env_step_count": i + 1,
             "state_after": {"agent_position": list(pos),
                             "active_switches": ["s0"] if switch_on_at is not None and i + 1 >= switch_on_at else []}}
            for i, pos in enumerate(path)]


@pytest.mark.parametrize("path,on_at,verdict", [
    ([(2, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1)], 2, "passed first try"),
    ([(2, 1), (3, 1), (4, 1), (5, 1), (4, 1), (3, 1), (2, 1), (2, 1), (3, 1)], 8, "failed, then switch on"),
    ([(2, 1), (3, 1), (4, 1), (5, 1), (4, 1), (3, 1), (2, 1), (3, 1)], None, "failed, back on the switch, never on"),
    ([(2, 1), (3, 1), (4, 1), (5, 1), (4, 1), (5, 1), (4, 1)], None, "failed, never back on the switch"),
])
def test_opening_verdicts(path, on_at, verdict):
    o = report.opening(_steps(path, on_at), "s0")
    assert o["opening"] == verdict
    if verdict == "failed, then switch on":
        assert (o["fail@"], o["back@"], o["on@"], o["fail_to_on"]) == (4, 7, 8, 4)


@pytest.mark.parametrize("cfg_path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_the_pipeline_accepts_each_config_and_builds_the_first_prompt(cfg_path):
    """Free: the pipeline's own loaders resolve the task, and the first prompt carries the
    corrected stall line. No agent is built and nothing is sent."""
    from gridworld.backends.minigrid_backend import MiniGridBackend
    from gridworld.task_spec import TaskSpecification
    from interface.config import ExperimentConfig
    from interface.runner import build_runner
    from scripts import r3_mazes
    from scripts import run_pipeline as rp

    r3_mazes.require()  # the redesigned mazes are generated, not tracked
    manifest = REPO / "gridworld/fixtures/manifest.r3_opening.json"
    rc = rp.load_run_config(cfg_path)
    rp.check_run_config_expectations(rc, manifest, None)
    (m,) = rc["models"].values()
    (row,) = rp.resolve_task_rows(m["tasks"], rp.load_manifest(manifest), manifest)
    spec = TaskSpecification.from_dict(json.loads((REPO / row["source"]).read_text()))
    assert (4, 1) not in {tuple(p) for p in spec.to_dict()["mechanisms"]["rotating_tiles"]}
    config = ExperimentConfig.from_dict(rc["experiment_config"])
    assert config.death_portal_recovers is False and config.progress_stall_k == 30
    be = MiniGridBackend(render_mode="rgb_array")
    be.configure(spec)
    _obs, state, _info = be.reset(seed=0)
    system, message = build_runner(config, be, spec).build_prompt_message(state, "", [])
    content = message["content"]
    text = content if isinstance(content, str) else " ".join(b.get("text", "") for b in content)
    assert "Moves remaining until stall: 30. If you make no progress for that many steps, " \
           "the episode will be terminated due to a stall." in text
    assert "state change" not in text and "state change" not in system
    assert "{current_image}" in text  # the frame goes here when the stepper sends the query
