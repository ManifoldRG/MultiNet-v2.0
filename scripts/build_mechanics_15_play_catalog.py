"""Build the vendored Mechanics-15 play catalog for the web demo.

Reads Multinet-v2-results (sibling or MULTINET_RESULTS_ROOT) and writes
``demo/data/mechanics_15_results_catalog.json``.

  python scripts/build_mechanics_15_play_catalog.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_RESULTS = _REPO.parent / "Multinet-v2-results"

MODELS = ("claude-opus-5-5", "kimi-k3", "gpt-6-astra")
MODALITY_EPISODE_ROOTS = {
    "2d": Path("r2-20261025") / "mech15-2d",
    "coords": Path("r2-20261025") / "mech15-nl",
    "ascii": Path("r2-20261025") / "mech15-nl-ascii",
    "json": Path("r2-20261025") / "mech15-nl-json",
}
CENSUS_2D = Path("r2-20261025") / "analysis-2d" / "derived" / "census_2d.json"
FAILURE_3D = (
    Path("r2-mech15-3d-20261023")
    / "analysis"
    / "codex"
    / "metrics"
    / "failure_classifications.csv"
)
MANIFEST = _REPO / "gridworld" / "fixtures" / "manifest.mechanics_15.json"
OUT = _REPO / "demo" / "data" / "mechanics_15_results_catalog.json"

# Failure end reasons -> primary_class (a demo.compare._FAILURE_BLURBS key).
# A stall maps to plain "stalled": the end card already shows the step count,
# and "late" or "immediate" needs the analysis's own stall flags (used for 3D).
_END_TO_OUTCOME = {
    "stalled": "stalled",
    "stall_kill": "stalled",
    "truncated": "bfs_cap_kill",
    "bfs_cap_kill": "bfs_cap_kill",
}
# 3D failure_classifications.csv classes specific enough to show as-is.
_SPECIFIC_3D_CLASSES = {
    "wall_walking", "spin_in_place", "mixed_churn", "short_loop_oscillation",
    "late_stall", "immediate_stall", "productive_wander_cap", "near_miss",
}


def _results_root() -> Path:
    import os

    override = os.environ.get("MULTINET_RESULTS_ROOT")
    if override:
        return Path(override)
    if _DEFAULT_RESULTS.is_dir():
        return _DEFAULT_RESULTS
    nested = _REPO / "Multinet-v2-results"
    if nested.is_dir():
        return nested
    raise SystemExit(
        f"Multinet-v2-results not found at {_DEFAULT_RESULTS} "
        "(set MULTINET_RESULTS_ROOT)"
    )


def _outcome(end: str, success: bool) -> tuple[str, str, str]:
    """Solved is decided by the success flag alone: an episode can end with
    end_reason 'success' (terminated) without reaching the goal."""
    if success:
        return "solved", "solved", ""
    if end in ("success", "solved"):
        return "other_failure", "other_failure", ""
    primary = _END_TO_OUTCOME.get(end, "infra_terminated")
    return end or "infra_terminated", primary, ""


def _model_row(
    model: str, success: bool, steps: int, optimal: int, end: str, failure_class: str = ""
) -> dict:
    outcome, primary, stall = _outcome(end, success)
    if not success and failure_class:
        primary = failure_class
    return {
        "model": model,
        "success": bool(success),
        "steps": int(steps),
        "optimal_steps": int(optimal),
        "outcome": outcome,
        "primary_class": primary,
        "stall_subclass": stall,
    }


def _load_manifest_meta() -> dict[str, dict]:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for row in data["tasks"]:
        tid = row["task_id"]
        grid = str(row.get("grid") or "18x18")
        size = int(grid.split("x")[0])
        out[tid] = {
            "optimal_steps": int(row["optimal_steps"]),
            "grid_size": size,
            "topology": row.get("topology") or "dense",
            "condition": row.get("maze_category") or row.get("condition") or "M",
            "maze_category": row.get("maze_category"),
            "new_mechanisms": list(row.get("new_mechanisms") or []),
            "chain_depth": 0,
            "n_keys": 0,
            "n_doors": 0,
            "n_switches": 0,
            "n_gates": 0,
            "n_distractors": 0,
        }
    return out


def _from_census_2d(results: Path, meta: dict[str, dict]) -> dict[str, list[dict]]:
    rows = json.loads((results / CENSUS_2D).read_text(encoding="utf-8"))
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        tid = r["task"]
        opt = int(r.get("bfs") or meta[tid]["optimal_steps"])
        by_task.setdefault(tid, []).append(
            _model_row(r["model"], r["success"], r["steps"], opt, r.get("end") or "")
        )
    return by_task


def _from_episode_trees(
    results: Path, rel: Path, meta: dict[str, dict]
) -> dict[str, list[dict]]:
    root = results / rel
    by_task: dict[str, list[dict]] = {}
    for model in MODELS:
        model_dir = root / model
        if not model_dir.is_dir():
            raise SystemExit(f"Missing model dir {model_dir}")
        for maze_dir in sorted(model_dir.iterdir()):
            if not maze_dir.is_dir():
                continue
            tid = maze_dir.name
            ep = json.loads((maze_dir / "episode.json").read_text(encoding="utf-8"))
            opt = meta[tid]["optimal_steps"]
            by_task.setdefault(tid, []).append(
                _model_row(
                    model,
                    bool(ep["success"]),
                    int(ep["steps_used"]),
                    opt,
                    str(ep.get("end_reason") or ""),
                )
            )
    return by_task


def _from_3d_csv(results: Path, meta: dict[str, dict]) -> dict[str, list[dict]]:
    path = results / FAILURE_3D
    by_task: dict[str, list[dict]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tid = row["task_id"]
            success = str(row["recorded_success"]).lower() == "true"
            end = row.get("recorded_end_reason") or ""
            # The analysis's own failure class, when it says more than the end
            # reason does ("other_failure" does not: keep the end reason).
            cls = row.get("exclusive_failure_class") or ""
            if str(row.get("immediate_stall_flag")).lower() == "true":
                cls = "immediate_stall"
            elif cls not in _SPECIFIC_3D_CLASSES:
                cls = ""
            opt = int(float(row.get("bfs_min_steps") or meta[tid]["optimal_steps"]))
            by_task.setdefault(tid, []).append(
                _model_row(
                    row["model_key"],
                    success,
                    int(float(row["env_steps"])),
                    opt,
                    end,
                    cls,
                )
            )
    return by_task


def _normalize(by_task: dict[str, list[dict]], meta: dict[str, dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for tid in meta:
        rows = by_task.get(tid)
        if not rows:
            raise SystemExit(f"Missing results for {tid}")
        by_model = {r["model"]: r for r in rows}
        ordered = []
        for model in MODELS:
            if model not in by_model:
                raise SystemExit(f"{tid}: missing model {model}")
            ordered.append(by_model[model])
        out[tid] = ordered
    return out


def main() -> None:
    results = _results_root()
    meta = _load_manifest_meta()
    modalities = {
        "2d": _normalize(_from_census_2d(results, meta), meta),
        "coords": _normalize(
            _from_episode_trees(results, MODALITY_EPISODE_ROOTS["coords"], meta), meta
        ),
        "ascii": _normalize(
            _from_episode_trees(results, MODALITY_EPISODE_ROOTS["ascii"], meta), meta
        ),
        "json": _normalize(
            _from_episode_trees(results, MODALITY_EPISODE_ROOTS["json"], meta), meta
        ),
        "3d": _normalize(_from_3d_csv(results, meta), meta),
    }
    payload = {
        "description": (
            "Mechanics-15 play catalog for the MultiNet web demo. "
            "Keys under modalities are play observation modes."
        ),
        "models": [
            {"id": "claude-opus-5-5", "display": "Opus 5.5"},
            {"id": "kimi-k3", "display": "Kimi K3"},
            {"id": "gpt-6-astra", "display": "Astra"},
        ],
        "tasks": meta,
        "modalities": modalities,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    n_tasks = len(meta)
    n_mod = len(modalities)
    print(f"Wrote {OUT} ({n_tasks} tasks × {n_mod} modalities × {len(MODELS)} models)")


if __name__ == "__main__":
    main()
    sys.exit(0)
