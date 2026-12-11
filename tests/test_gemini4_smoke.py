"""The R3 Gemini 4 smoke package (Neon, Carbon): configs, launcher guards, cost estimate.
Prepared 2026-12-11; paid and not approved. Nothing here makes an API call."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from interface.agents import gemini
from scripts import estimate_gemini4_smoke_cost as est
from scripts import report_frontier_smoke as report

REPO = Path(__file__).resolve().parents[1]
CFG_DIR = REPO / "gridworld/fixtures/r3_gemini4_smoke"
CONFIGS = sorted(CFG_DIR.glob("run_config.*.json"))
LAUNCHER = REPO / "scripts/launch_gemini4_smoke.sh"


def test_configs_match_the_writer():
    out = subprocess.run([sys.executable, str(CFG_DIR / "write_configs.py"), "--check"], cwd=REPO,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_eighteen_capped_episodes_in_r3s_cell_beside_the_frontier_smoke():
    assert len(CONFIGS) == 18  # 2 models x 3 views x 3 mazes
    caps = {"neon": 0, "carbon": 0}
    for p in CONFIGS:
        arm, name, maze = p.name.split(".")[1:4]
        c = json.loads(p.read_text())
        r3 = json.loads((REPO / f"gridworld/fixtures/run_config.r3_{arm}.json").read_text())
        twin = json.loads((REPO / f"gridworld/fixtures/r3_frontier_smoke/run_config.{arm}.astra62.{maze}.json").read_text())
        assert c["experiment_config"] == r3["experiment_config"] == twin["experiment_config"]
        assert c["experiment_config"]["death_portal_recovers"] is False
        assert c["manifest"] == twin["manifest"] and c.get("render") == twin.get("render")
        ((key, m),) = c["models"].items()
        assert key == name and m["provider"] == "gemini" and m["model"] == f"gemini-4-{name}"
        assert m["tasks"] == twin["models"]["astra62"]["tasks"]
        # The cap every R3 model ran with, so no model truncates at a different depth.
        assert m["max_tokens"] == twin["models"]["astra62"]["max_tokens"] == 64000
        assert "service_tier" not in m and "media_resolution" not in m  # Standard tier, default image size
        gemini.GeminiAgent(gemini.GeminiConfig(**{k: v for k, v in m.items()
                                                  if k in gemini.GeminiConfig.__dataclass_fields__}), api_key="k")
        caps[name] += m["spend_cap_usd"]
    neon = json.loads((CFG_DIR / "run_config.nl.neon.mix_all.json").read_text())["models"]["neon"]
    carbon = json.loads((CFG_DIR / "run_config.nl.carbon.mix_all.json").read_text())["models"]["carbon"]
    # Two different models: each at its own top thinking level; only Carbon needs streaming for 64k.
    assert (neon["thinking_level"], neon.get("stream")) == ("xhigh", None)
    assert (carbon["thinking_level"], carbon.get("stream")) == ("high", True)
    assert caps == {"neon": 3 * (30 + 65 + 105), "carbon": 3 * (40 + 85 + 140)}


@pytest.mark.parametrize("cfg_path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_the_pipeline_accepts_each_config(cfg_path):
    from scripts import run_pipeline as rp

    manifest = REPO / "gridworld/fixtures/manifest.r3.json"
    rc = rp.load_run_config(cfg_path)
    rp.check_run_config_expectations(rc, manifest, None)
    (m,) = rc["models"].values()
    (row,) = rp.resolve_task_rows(m["tasks"], rp.load_manifest(manifest), manifest)
    assert row["task_id"] == m["tasks"][0]


def _launch(*args, cap=None):
    env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_SMOKE_CAP_USD", "GEMINI_API_KEY")}
    env["PY"] = sys.executable
    if cap is not None:
        env["GEMINI_SMOKE_CAP_USD"] = str(cap)
    return subprocess.run(["bash", str(LAUNCHER), *args], cwd=REPO, env=env, capture_output=True, text=True)


def test_launcher_parses_and_needs_an_explicit_total_cap():
    assert subprocess.run(["bash", "-n", str(LAUNCHER)]).returncode == 0
    out = _launch("neon", "text", "--dry-run")
    assert out.returncode != 0 and "GEMINI_SMOKE_CAP_USD is required" in out.stderr
    assert _launch("argon", "text", "--dry-run", cap=1000).returncode == 2


@pytest.mark.parametrize("model,stage,total", [("neon", "text", 90), ("neon", "images", 510), ("neon", "all", 600),
                                               ("carbon", "text", 120), ("carbon", "images", 675),
                                               ("carbon", "all", 795)])
def test_launcher_refuses_caps_over_the_approved_total(model, stage, total):
    out = _launch(model, stage, "--dry-run", cap=total - 1)
    assert out.returncode == 5, out.stdout + out.stderr
    assert f"add up to ${total}, over GEMINI_SMOKE_CAP_USD=${total - 1}" in out.stderr


def test_launcher_dry_run_prints_the_episodes_and_starts_nothing():
    if subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=REPO).returncode != 0:
        pytest.skip("the launcher refuses a dirty tree; covered once the change is committed")
    out = _launch("carbon", "all", "--dry-run", cap=795)
    assert out.returncode == 0, out.stdout + out.stderr
    cmds = [line for line in out.stdout.splitlines() if "scripts.run_pipeline" in line]
    assert len(cmds) == 9 and all("r3_gemini4_smoke/run_config." in c and ".carbon." in c for c in cmds)
    assert "9 episodes, per-episode caps total $795" in out.stdout


def _episode(root: Path, cell: str, model: str, queries: list, **kw) -> None:
    d = root / "stage-abc" / cell / "runs" / "task" / "minigrid" / model / "seed_0" / "default"
    d.mkdir(parents=True)
    image = {"type": "image", "file": "f.png"}
    transcript = [{"kind": "query", "usage": usage,
                   "agent_messages": [{"role": "system", "content": "s"},
                                      {"role": "user", "content": [{"type": "text", "text": "t"}] + [image] * images}]}
                  for images, usage in queries]
    (d / "episode.json").write_text(json.dumps({
        "success": kw.get("success", False), "end_reason": kw.get("end", "stuck"), "steps_used": len(queries),
        "task_spec": {"max_steps": 459}, "transcript": transcript}))


def test_estimate_reprices_measured_episodes_for_each_model(tmp_path, capsys):
    astra = [(2, {"input_tokens": 2000 + 2 * 758, "cached_input_tokens": 0, "output_tokens": 100}),
             (10, {"input_tokens": 3000 + 10 * 758, "cached_input_tokens": 5290, "output_tokens": 200})]
    _episode(tmp_path, "3d.astra62.mix_all", "gpt-6.2-astra", astra)
    _episode(tmp_path, "3d.fable52.mix_all", "claude-fable-5-2", [(1, {"input_tokens": 9}), ])  # replaced by its resume
    fable = [(0, {"input_tokens": 5000, "cache_read_input_tokens": 4000, "output_tokens": 20_000})]
    (tmp_path / "stage-abc" / "3d.fable52.mix_all.resume").mkdir()
    (tmp_path / "stage-abc" / "3d.fable52.mix_all.resume" / "episode.json").write_text(json.dumps({
        "success": True, "steps_used": 1, "task_spec": {"max_steps": 459},
        "transcript": [{"kind": "query", "usage": fable[0][1], "agent_messages": []}]}))

    rep = est.build(tmp_path, None)
    rows = {(r["basis"], r["model"]): r for r in rep["rows"]}
    assert set(rows) == {(b, m) for b in ("astra62", "fable52") for m in est.GEMINI_MODELS}
    # Astra basis: text tokens kept, images re-counted at 1,120; query 1 is under 4,096 tokens (no cache
    # hit possible), query 2 keeps Astra's read share (5290 / 10580 = half of 14,200).
    neon, carbon = rows[("astra62", "gemini-4-neon")], rows[("astra62", "gemini-4-carbon")]
    assert neon["input_tokens"] == (2000 + 2 * 1120) + (3000 + 10 * 1120) == carbon["input_tokens"]
    assert neon["cached"] == pytest.approx((4240 * 3 + 7100 * 3 + 7100 * 0.15 + 300 * 15) / 1e6, abs=1e-4)
    assert neon["no_cache"] == pytest.approx((18_440 * 3 + 300 * 15) / 1e6, abs=1e-4)
    assert carbon["no_cache"] == pytest.approx((18_440 * 4 + 300 * 20) / 1e6, abs=1e-4)
    # Fable basis comes from the resumed episode; 5,000-token prompt, 80% read, 20k thinking + output.
    f = rows[("fable52", "gemini-4-carbon")]
    assert (f["end"], f["queries"], f["max_query_output"]) == ("success", 1, 20_000)
    assert f["cached"] == pytest.approx((1000 * 4 + 4000 * 0.20 + 20_000 * 20) / 1e6, abs=1e-4)
    assert f["after_jan12"] == pytest.approx((1000 * 4 * 1.25 + 4000 * 0.20 + 20_000 * 20) / 1e6, abs=1e-4)
    assert f["measured_usd"] == pytest.approx((1000 * 8 + 4000 * 0.20 + 20_000 * 40) / 1e6, abs=0.006)  # 2 dp
    # Flex is half of Standard for both models.
    flex = {(r["basis"], r["model"]): r for r in est.build(tmp_path, "flex")["rows"]}
    assert flex[("fable52", "gemini-4-carbon")]["cached"] == pytest.approx(f["cached"] / 2, abs=1e-4)

    assert est.main(["--smoke", str(tmp_path), "--json", str(tmp_path / "out.json")]) == 0
    text = capsys.readouterr().out
    for needle in ("gemini-4-neon    3.00 / 0.150 / 15.00", "gemini-4-carbon  4.00 / 0.200 / 20.00",
                   "1120 tokens per image", "4,096+ tokens", "1.25x (2027-01-12)", "as fable52 played"):
        assert needle in text
    assert json.loads((tmp_path / "out.json").read_text())["tier"] == "standard"


def test_estimate_needs_measured_episodes(tmp_path):
    with pytest.raises(SystemExit, match="no frontier-smoke episode.json"):
        est.build(tmp_path, None)


def test_report_prices_gemini_episodes_at_the_served_tier():
    usage = {"input_tokens": 10_000, "cached_input_tokens": 8_000, "output_tokens": 400}
    standard = (2_000 * 4.00 + 8_000 * 0.20 + 400 * 20.00) / 1e6
    assert report.spend("gemini-4-carbon", [{"usage": usage}]) == pytest.approx(standard)
    assert report.spend("gemini-4-carbon", [{"usage": usage, "api_meta": {"service_tier": "flex"}}]) == pytest.approx(
        standard / 2)
    assert report.spend("gemini-4-neon", [{"usage": usage}]) == pytest.approx(
        (2_000 * 3.00 + 8_000 * 0.15 + 400 * 15.00) / 1e6)
