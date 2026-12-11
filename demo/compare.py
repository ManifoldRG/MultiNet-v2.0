"""Model-comparison lookup for the human-play demo's end screen.

R1: canonical CSV (env override, Multinet-v2-results, or vendored
``demo/data/canonical_results_table.csv``).

R2 / Mechanics-15: vendored ``demo/data/mechanics_15_results_catalog.json``
(built by ``scripts/build_mechanics_15_play_catalog.py``), keyed by play
modality (``2d`` / ``coords`` / ``ascii`` / ``json`` / ``3d``).
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path


MODEL_DISPLAY: tuple[tuple[str, str], ...] = (
    ("claude-opus-4-8", "Claude"),
    ("kimi-k2.6", "Kimi"),
    ("Qwen_Qwen3.6-27B", "Qwen"),
)

_FAILURE_BLURBS = {
    "wall_walking": "kept walking into walls",
    "spin_in_place": "spun in place",
    "mixed_churn": "got stuck looping",
    "short_loop_oscillation": "oscillated in a short loop",
    "late_stall": "stalled late in the run",
    "immediate_stall": "stalled almost immediately",
    "productive_wander_cap": "wandered until the step limit",
    "near_miss": "almost reached the goal",
    "bfs_cap_kill": "hit the step cap",
    "infra_terminated": "run ended early",
    "solved": "solved",
    "other_failure": "failed",
    "mixed_other": "got stuck looping",
    "stalled": "stalled",
    "truncated": "hit the step cap",
}

# Where the R1 results table comes from, most specific first:
#   1. MULTINET_R1_RESULTS_CSV, for a deployment that mounts it elsewhere.
#   2. A Multinet-v2-results checkout - authoritative, and what anyone
#      working across both repos already has - either sibling to this repo
#      or nested inside it (both layouts occur in practice).
#   3. demo/data/, a vendored copy. This is the one that matters for the
#      container: an image has no results checkout to reach into, and
#      without it the API raises FileNotFoundError at import.
_RESULTS_TABLE_TAIL = (
    Path("r1-20260717") / "analysis" / "metrics" / "canonical_results_table.csv"
)
_SIBLING_CSV = Path(__file__).resolve().parents[1].parent / "Multinet-v2-results" / _RESULTS_TABLE_TAIL
_NESTED_CSV = Path(__file__).resolve().parents[1] / "Multinet-v2-results" / _RESULTS_TABLE_TAIL
_VENDORED_CSV = Path(__file__).resolve().parent / "data" / "canonical_results_table.csv"


def _default_csv() -> Path:
    override = os.environ.get("MULTINET_R1_RESULTS_CSV")
    if override:
        return Path(override)
    if _SIBLING_CSV.is_file():
        return _SIBLING_CSV
    if _NESTED_CSV.is_file():
        return _NESTED_CSV
    return _VENDORED_CSV


def r1_task_id(task_path: Path) -> str:
    """Canonical R1 id: ``r1_{parent_folder}_{stem}``."""
    return f"r1_{task_path.parent.name}_{task_path.stem}"


def mech15_task_id(task_path: Path) -> str:
    """Canonical Mechanics-15 id: ``mech15_{parent_folder}_{stem}``."""
    return f"mech15_{task_path.parent.name}_{task_path.stem}"


def task_id_for_path(task_path: Path, catalog=None) -> str:
    """The results-table id for a maze file opened without its manifest row.
    Mechanics-15 and R1 ids are both derived from the folder and file name;
    the one the catalog knows wins, and the R1 form is the fallback."""
    task_path = Path(task_path)
    for candidate in (mech15_task_id(task_path), r1_task_id(task_path)):
        if catalog is not None and candidate in catalog:
            return candidate
    return r1_task_id(task_path)


@dataclass(frozen=True)
class ModelResult:
    model_id: str
    display_name: str
    success: bool
    steps: int
    optimal_steps: int
    outcome: str
    primary_class: str
    stall_subclass: str

    @property
    def failure_blurb(self) -> str:
        if self.success:
            return "solved"
        for key in (self.stall_subclass, self.primary_class, self.outcome):
            if key and key in _FAILURE_BLURBS:
                return _FAILURE_BLURBS[key]
        return "failed"

    @property
    def summary_line(self) -> str:
        if self.success:
            return f"{self.steps} steps"
        return f"{self.steps} steps  -  {self.failure_blurb}"


@dataclass(frozen=True)
class TaskComparison:
    task_id: str
    optimal_steps: int
    models: tuple[ModelResult, ...]
    grid_size: int
    topology: str
    condition: str
    chain_depth: int
    n_keys: int
    n_doors: int
    n_switches: int
    n_gates: int
    n_distractors: int


class R1ResultCatalog:
    """Index of R1 canonical results, keyed by ``r1_*`` task_id.

    When ``csv_path`` isn't given explicitly, the table is auto-discovered
    via ``_default_csv`` (env override, then a sibling or nested
    Multinet-v2-results checkout, then the vendored ``demo/data/`` copy).
    The vendored copy ships with the package, so discovery only fails on a
    broken install -- and that, or an explicitly-passed ``csv_path`` that
    doesn't exist, raises ``FileNotFoundError``.
    """

    def __init__(self, csv_path: Path | None = None):
        self.csv_path = Path(csv_path) if csv_path else _default_csv()
        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"R1 results CSV not found at {self.csv_path}. Expected a "
                "Multinet-v2-results checkout (sibling or nested), a vendored "
                "demo/data/ copy, or MULTINET_R1_RESULTS_CSV pointing at one."
            )
        self._by_task: dict[str, list[dict]] = {}
        with open(self.csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tid = row["task_id"].strip()
                self._by_task.setdefault(tid, []).append(row)

    def __contains__(self, task_id: str) -> bool:
        return task_id in self._by_task

    def optimal_steps(self, task_id: str) -> int:
        """The maze's shortest solution (KeyError if it is not in the table)."""
        return self.lookup(task_id).optimal_steps

    def lookup(self, task_id: str) -> TaskComparison:
        rows = self._by_task.get(task_id)
        if rows is None:
            if self.csv_path is None:
                raise KeyError(
                    f"No R1 results table is available (no Multinet-v2-results "
                    f"checkout found); cannot look up {task_id!r}."
                )
            raise KeyError(f"Task {task_id!r} not in R1 results table ({self.csv_path})")
        return self._build(task_id, rows)

    def _build(self, task_id: str, rows: list[dict]) -> TaskComparison:
        by_model = {r["model"]: r for r in rows}
        models: list[ModelResult] = []
        optimal = 0
        for model_id, display in MODEL_DISPLAY:
            row = by_model[model_id]
            steps = int(float(row["steps"]))
            opt = int(float(row["optimal_steps"]))
            if opt:
                optimal = opt
            models.append(
                ModelResult(
                    model_id=model_id,
                    display_name=display,
                    success=row["success"] == "True",
                    steps=steps,
                    optimal_steps=opt,
                    outcome=row["outcome"],
                    primary_class=row["primary_class"],
                    stall_subclass=row["stall_subclass"],
                )
            )
        if len(models) != len(MODEL_DISPLAY):
            raise ValueError(f"{task_id}: expected {len(MODEL_DISPLAY)} models, got {len(models)}")
        meta = rows[0]
        return TaskComparison(
            task_id=task_id,
            optimal_steps=optimal,
            models=tuple(models),
            grid_size=int(float(meta["grid_size"])),
            topology=meta["topology"].strip(),
            condition=meta["condition"].strip(),
            chain_depth=int(float(meta["chain_depth"])),
            n_keys=int(float(meta["n_keys"])),
            n_doors=int(float(meta["n_doors"])),
            n_switches=int(float(meta["n_switches"])),
            n_gates=int(float(meta["n_gates"])),
            n_distractors=int(float(meta["n_distractors"])),
        )


_VENDORED_R2_JSON = (
    Path(__file__).resolve().parent / "data" / "mechanics_15_results_catalog.json"
)


def _default_r2_json() -> Path:
    override = os.environ.get("MULTINET_R2_RESULTS_JSON")
    if override:
        return Path(override)
    return _VENDORED_R2_JSON


class R2ResultCatalog:
    """Mechanics-15 results, keyed by ``mech15_*`` task_id and play modality."""

    def __init__(self, json_path: Path | None = None):
        self.json_path = Path(json_path) if json_path else _default_r2_json()
        payload = json.loads(self.json_path.read_text(encoding="utf-8"))
        self._tasks: dict[str, dict] = payload["tasks"]
        self._modalities: dict[str, dict[str, list[dict]]] = payload["modalities"]
        self._model_display = tuple((m["id"], m["display"]) for m in payload["models"])

    def __contains__(self, task_id: str) -> bool:
        return task_id in self._tasks

    def optimal_steps(self, task_id: str) -> int:
        """The maze's shortest solution, from the task metadata alone, so a
        missing comparison row cannot drop the step cap (KeyError if the
        task is not in the catalog)."""
        return int(self._tasks[task_id]["optimal_steps"])

    def lookup(self, task_id: str, modality: str = "2d") -> TaskComparison:
        rows = self._modalities[modality][task_id]
        meta = self._tasks[task_id]
        by_model = {r["model"]: r for r in rows}
        optimal = int(meta["optimal_steps"])
        models = tuple(
            ModelResult(
                model_id=model_id,
                display_name=display,
                success=bool(by_model[model_id]["success"]),
                steps=int(by_model[model_id]["steps"]),
                optimal_steps=int(by_model[model_id]["optimal_steps"]),
                outcome=by_model[model_id]["outcome"],
                primary_class=by_model[model_id]["primary_class"],
                stall_subclass=by_model[model_id]["stall_subclass"],
            )
            for model_id, display in self._model_display
        )
        return TaskComparison(
            task_id=task_id,
            optimal_steps=optimal,
            models=models,
            grid_size=int(meta["grid_size"]),
            topology=meta["topology"],
            condition=meta["condition"],
            chain_depth=int(meta["chain_depth"]),
            n_keys=int(meta["n_keys"]),
            n_doors=int(meta["n_doors"]),
            n_switches=int(meta["n_switches"]),
            n_gates=int(meta["n_gates"]),
            n_distractors=int(meta["n_distractors"]),
        )
