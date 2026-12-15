"""The stuck rule as a run setting (ExperimentConfig.death_portal_recovers).

The default is r3_mazes' rule (a reachable death portal counts as recovery).
R3, its probes and the frontier smoke ran the R3 rule (death portals are walls);
their run configs pin it, and resume never guesses which rule an archive used.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gridworld.backends import apply_stuck_rule
from gridworld.backends.minigrid_backend import MiniGridBackend
from gridworld.task_spec import TaskSpecification
from gridworld.world_model import DEATH_PORTAL_RECOVERS_DEFAULT
from interface.config import ExperimentConfig
from scripts import resume_from_archive as resume

REPO = Path(__file__).resolve().parents[1]
R3_REPRODUCTION_CONFIGS = (
    "gridworld/fixtures/r3_frontier_smoke/run_config.*.json",
    "gridworld/fixtures/r3_gemini4_smoke/run_config.*.json",
    "gridworld/fixtures/r3_textfix_rerun/run_config.*.json",
    "gridworld/fixtures/r3_feedback_ladder/run_config.*.json",
    "gridworld/fixtures/r3_noswitch/run_config.probe_*.json",
    "gridworld/fixtures/r3_noswitch/late/run_config.probe_*.json",
    "gridworld/fixtures/run_config.r3_*.json",  # R3's own 2D, text and 3D configs (pinned 2026-12-03)
)


def test_default_is_r3_mazes_rule():
    assert DEATH_PORTAL_RECOVERS_DEFAULT is True


def test_config_field_is_optional_and_validated():
    assert "death_portal_recovers" not in ExperimentConfig().to_dict()  # unset: hashes unchanged
    for value in (False, True):
        d = ExperimentConfig(death_portal_recovers=value).to_dict()
        assert d["death_portal_recovers"] is value
        assert ExperimentConfig.from_dict(d).death_portal_recovers is value
    with pytest.raises(ValueError):
        ExperimentConfig(death_portal_recovers="r3")


def _first_step(rule):
    """One turn in a room where only a death portal is reachable."""
    be = MiniGridBackend(render_mode="rgb_array")
    if rule is not None:
        be.death_portal_recovers = rule
    be.configure(TaskSpecification.from_dict(resume._STUCK_RULE_PROBE_SCENE))
    be.reset(seed=0)
    env = be.env.unwrapped if hasattr(be.env, "unwrapped") else be.env
    _obs, _reward, terminated, _truncated, info = env.step(int(env.actions.left))
    return terminated, bool(info.get("stuck"))


@pytest.mark.parametrize("rule,stuck", [(False, True), (True, False), (None, not DEATH_PORTAL_RECOVERS_DEFAULT)])
def test_runtime_stuck_check_follows_the_setting(rule, stuck):
    terminated, flagged = _first_step(rule)
    assert flagged is stuck
    assert terminated is stuck


def test_apply_stuck_rule_forwards_to_the_2d_state_backend_and_fails_closed():
    inner = MiniGridBackend(render_mode="rgb_array")
    inner.configure(TaskSpecification.from_dict(resume._STUCK_RULE_PROBE_SCENE))
    inner.reset(seed=0)
    apply_stuck_rule(SimpleNamespace(state_backend=inner), False)  # how the 3D backend wraps it
    assert inner.death_portal_recovers is False
    assert inner.env.death_portal_recovers is False  # an env already built takes it too
    apply_stuck_rule(inner, None)  # None leaves the setting alone
    assert inner.death_portal_recovers is False
    apply_stuck_rule(object(), None)
    with pytest.raises(ValueError):
        apply_stuck_rule(object(), False)


def test_episode_stepper_applies_the_run_setting():
    from interface.episode_step import EpisodeStepper

    be = MiniGridBackend(render_mode="rgb_array")
    runner = SimpleNamespace(backend=be, task_spec=None, config=ExperimentConfig(death_portal_recovers=False),
                             prompt=None, querying=None)
    try:
        EpisodeStepper(runner)
    except AttributeError:
        pass  # the stepper reads more from a real runner; the rule is applied first
    assert be.death_portal_recovers is False


def test_r3_reproduction_configs_pin_the_r3_rule():
    paths = [p for pattern in R3_REPRODUCTION_CONFIGS for p in sorted(REPO.glob(pattern))]
    assert len(paths) == 61  # 18 smoke, 18 Gemini 4 smoke, 8 Part A, 4 B3, 10 probes, 3 R3
    for path in paths:
        ec = json.loads(path.read_text())["experiment_config"]
        assert ec.get("death_portal_recovers") is False, path
        assert ExperimentConfig.from_dict(ec).death_portal_recovers is False


def test_resume_never_guesses_the_rule():
    with pytest.raises(SystemExit):
        resume.resolve_stuck_rule({"prompting": "minimal"}, None)
    assert resume.resolve_stuck_rule({}, "r3")["death_portal_recovers"] is False
    assert resume.resolve_stuck_rule({}, "portal-recovers")["death_portal_recovers"] is True
    assert resume.resolve_stuck_rule({"death_portal_recovers": False}, None)["death_portal_recovers"] is False
    assert resume.resolve_stuck_rule({"death_portal_recovers": False}, "r3")["death_portal_recovers"] is False
    with pytest.raises(SystemExit):
        resume.resolve_stuck_rule({"death_portal_recovers": False}, "portal-recovers")


def test_resume_probe_reads_this_codes_default():
    assert resume._as_run_default_stuck_rule() is DEATH_PORTAL_RECOVERS_DEFAULT
    cfg = {"prompting": "minimal", "death_portal_recovers": False}
    assert resume.fit_stuck_rule_to_as_run_code(cfg) == cfg  # this code takes the setting


def test_resume_on_older_code_checks_its_fixed_rule(monkeypatch):
    import interface.config as config_module

    @dataclasses.dataclass
    class OlderConfig:  # an as-run commit from before the setting existed
        prompting: str = "minimal"

    monkeypatch.setattr(config_module, "ExperimentConfig", OlderConfig)
    monkeypatch.setattr(resume, "_as_run_default_stuck_rule", lambda: False)  # pre-merge code: the R3 rule
    assert resume.fit_stuck_rule_to_as_run_code({"prompting": "minimal", "death_portal_recovers": False}) == {
        "prompting": "minimal"}
    with pytest.raises(SystemExit):
        resume.fit_stuck_rule_to_as_run_code({"prompting": "minimal", "death_portal_recovers": True})
