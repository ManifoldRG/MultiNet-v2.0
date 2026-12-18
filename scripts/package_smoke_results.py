"""Copy the R3 frontier smoke (and Part A) into the results repo's R3 layout (free, local).

    PYTHONPATH=<worktree> python scripts/package_smoke_results.py --dest <results repo>/r3-20261114/frontier-smoke-20261128

Layout (mirrors r3-20261114/r3-{nl,2d,3d}/runs/...):
    r3-{nl,2d,3d}/runs/<task>/<backend>/<model>/seed_0/default/   episode.json, report.txt, run_inputs.json,
                                                                    run_score.json, frames/, queries/
    r3-{nl,2d,3d}/tasks/<task>/                                     canonical_paths.json, scored_static.json
    part-a-textfix/r3-nl/runs/...                                   Opus 5.5 / GPT-6 Astra on corrected gate text
    configs/                                                        the run configs as committed
    logs/                                                           stage, episode, resume, spend and watcher logs
The resumed 3D mix_all episode uses the resume's complete episode (all 177 steps),
its frames and queries, the original run_inputs.json, and a run_score.json written
by scripts/rescore_episode.py; the aborted 30-step original is kept beside it as
episode_aborted_at_step_30.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "artifacts"
STAGES = {
    "text": ART / "r3_frontier_smoke/text-9eba417",
    "images": ART / "r3_frontier_smoke/images-9eba417",
    "fable_images": ART / "r3_frontier_smoke/fable_images-b033e55",
    "part_a": ART / "partA_textfix-38e3dc7",
}
ARM_DIR = {"nl": "r3-nl", "2d": "r3-2d", "3d": "r3-3d"}
KEEP = ("episode.json", "report.txt", "run_inputs.json", "run_score.json")


def copy_run(src_default: Path, dest_root: Path) -> Path:
    """src_default = .../runs/<task>/<backend>/<model>/seed_0/default"""
    rel = src_default.relative_to(src_default.parents[5])  # runs/<task>/<backend>/<model>/seed_0/default
    dest = dest_root / rel
    dest.mkdir(parents=True, exist_ok=True)
    for name in KEEP:
        if (src_default / name).exists():
            shutil.copy2(src_default / name, dest / name)
    for sub in ("frames", "queries", "images"):
        if (src_default / sub).is_dir():
            shutil.copytree(src_default / sub, dest / sub, dirs_exist_ok=True)
    return dest


def copy_tasks(stage_episode_root: Path, dest_arm: Path) -> None:
    for task_dir in (stage_episode_root / "tasks").glob("*"):
        if task_dir.is_dir():
            out = dest_arm / "tasks" / task_dir.name
            out.mkdir(parents=True, exist_ok=True)
            for f in ("canonical_paths.json", "scored_static.json"):
                if (task_dir / f).exists():
                    shutil.copy2(task_dir / f, out / f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, type=Path)
    a = ap.parse_args(argv)
    dest = a.dest
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for stage in ("text", "images", "fable_images"):
        root = STAGES[stage]
        for ep_root in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith(".resume")):
            arm = ep_root.name.split(".")[0]
            for ep in glob.glob(f"{ep_root}/runs/*/*/*/seed_0/default/episode.json"):
                src = Path(ep).parent
                d = copy_run(src, dest / ARM_DIR[arm])
                copied.append(d)
            copy_tasks(ep_root, dest / ARM_DIR[arm])
    # Resumed 3D mix_all: replace the aborted 30-step episode with the complete one.
    fi = STAGES["fable_images"]
    orig = Path(glob.glob(f"{fi}/3d.fable52.mix_all/runs/*/*/*/seed_0/default/episode.json")[0]).parent
    target = dest / "r3-3d" / orig.relative_to(orig.parents[5])
    shutil.copy2(target / "episode.json", target / "episode_aborted_at_step_30.json")
    (target / "report.txt").rename(target / "report_aborted_at_step_30.txt")
    (target / "run_score.json").rename(target / "run_score_aborted_at_step_30.json")
    res = fi / "3d.fable52.mix_all.resume"
    shutil.copy2(res / "episode.json", target / "episode.json")
    shutil.copy2(res / "report.txt", target / "report.txt")
    for sub in ("frames", "queries", "images"):
        if (res / sub).is_dir():
            shutil.rmtree(target / sub, ignore_errors=True)
            shutil.copytree(res / sub, target / sub)
    subprocess.run([sys.executable, str(REPO / "scripts/rescore_episode.py"), "--episode", str(target / "episode.json"),
                    "--artifacts-root", str(fi / "3d.fable52.mix_all"), "--manifest",
                    str(REPO / "gridworld/fixtures/manifest.r3.json"), "--model", "claude-fable-5-2",
                    "--backend", "mujoco3d_first_person_grid_map_r4", "--out", str(target / "run_score.json")],
                   check=True)
    (target / "RESUME.md").write_text(
        "This episode was aborted at step 30 when the Anthropic workspace reached its monthly usage limit\n"
        "(HTTP 400, 2026-11-29 ~04:21 UTC). After the limit was raised it was resumed from the archived 30\n"
        "steps with scripts/resume_from_archive.py (replay verified step by step, then continued; cap $212.88).\n"
        "episode.json is the complete resumed episode (177 steps, success); run_score.json was written by\n"
        "scripts/rescore_episode.py with the pipeline's scoring code. The aborted original is kept as\n"
        "episode_aborted_at_step_30.json / run_score_aborted_at_step_30.json / report_aborted_at_step_30.txt.\n")
    # Part A
    for ep_root in sorted(p for p in STAGES["part_a"].iterdir() if p.is_dir()):
        for ep in glob.glob(f"{ep_root}/runs/*/*/*/seed_0/default/episode.json"):
            copied.append(copy_run(Path(ep).parent, dest / "part-a-textfix" / "r3-nl"))
        copy_tasks(ep_root, dest / "part-a-textfix" / "r3-nl")
    # Configs and logs
    for src, sub in ((REPO / "gridworld/fixtures/r3_frontier_smoke", "configs/frontier_smoke"),
                     (REPO / "gridworld/fixtures/r3_textfix_rerun", "configs/part_a_textfix")):
        out = dest / sub
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*")):
            if f.is_file():
                shutil.copy2(f, out / f.name)
    logs = dest / "logs"
    for stage, root in STAGES.items():
        out = logs / stage
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted(root.glob("*")):
            if f.is_file() and f.suffix in (".log", ".jsonl") or f.name == "watcher.log":
                shutil.copy2(f, out / f.name)
    for f in sorted((ART / "r3_frontier_smoke").glob("launch-*.log")):
        shutil.copy2(f, logs / f.name)
    print(f"{len(copied)} episode dirs copied to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
