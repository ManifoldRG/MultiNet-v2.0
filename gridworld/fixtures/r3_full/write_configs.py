"""Build the R3 full-run fleet run configs: one per view, any subset of models and mazes.

    python gridworld/fixtures/r3_full/write_configs.py [--out DIR] [--views nl 2d 3d]
        [--models fable52 astra63] [--mazes mix_all ...] [--concurrency fable52=4]

Writes run_config.r3_full_<view>.json into --out (default artifacts/r3_full/configs,
which git ignores: the configs are generated, models.json is the source) and prints
the per-episode caps and the worst-case total. scripts/r3_full_run.py builds the
config of each launch through build_run_config().

The experiment cell and the render block are copied from the R3 configs
(run_config.r3_{nl,2d,3d}.json), as the frontier smoke did; the model entries come
from models.json. Each entry carries the cap of ONE episode (spend_cap_usd with
spend_cap_scope "episode"), which the coordinator needs for a budgeted job.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Optional

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent
REPO = FIXTURES.parents[1]
MAZE_PREFIX = "25x25_dense_kr_sg_kb_"


def load_models(path: Optional[Path] = None) -> dict[str, Any]:
    return json.loads((path or HERE / "models.json").read_text(encoding="utf-8"))


def pick_models(registry: dict[str, Any], wanted: Optional[Iterable[str]] = None) -> list[str]:
    """The named models, or the registry's default_models when none is named."""
    return _pick(wanted or registry.get("default_models"), registry["models"], "model")


def maze_short(task_id: str) -> str:
    """mix_all for 25x25_dense_kr_sg_kb_mix_all_0; the M11 maze (no factor) is "base"."""
    body = task_id.removeprefix(MAZE_PREFIX)
    return "base" if body == "0" else body.removesuffix("_0")


def maze_ids(registry: dict[str, Any]) -> dict[str, str]:
    """short name -> task id, in manifest order."""
    manifest = json.loads((REPO / registry["manifest"]).read_text(encoding="utf-8"))
    out = {maze_short(row["task_id"]): row["task_id"] for row in manifest["tasks"]}
    if len(out) != len(manifest["tasks"]):
        raise ValueError("maze short names collide")
    return out


def _pick(wanted: Optional[Iterable[str]], known: Iterable[str], what: str) -> list[str]:
    known = list(known)
    if not wanted:
        return known
    wanted = list(wanted)
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise ValueError(f"unknown {what}: {unknown}; known: {known}")
    if len(set(wanted)) != len(wanted):
        raise ValueError(f"{what} listed twice: {wanted}")
    return [k for k in known if k in wanted]


def build_run_config(
    view: str,
    *,
    models: Optional[Iterable[str]] = None,
    mazes: Optional[Iterable[str]] = None,
    concurrency: Optional[dict[str, int]] = None,
    episodes: Optional[Iterable[tuple[str, str]]] = None,
    registry: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """The fleet run config of one view. ``mazes`` are short names (see maze_short).
    ``episodes`` (model, maze short name) pairs, when given, are the only ones kept."""
    registry = registry or load_models()
    if view not in registry["views"]:
        raise ValueError(f"unknown view {view!r}; known: {registry['views']}")
    ids = maze_ids(registry)
    model_names = pick_models(registry, models)
    maze_names = _pick(mazes, ids, "maze")
    keep = None if episodes is None else set(episodes)
    r3 = json.loads((FIXTURES / f"run_config.r3_{view}.json").read_text(encoding="utf-8"))
    out_models: dict[str, Any] = {}
    for name in model_names:
        spec = registry["models"][name]
        tasks = [ids[m] for m in maze_names if keep is None or (name, m) in keep]
        if not tasks:
            continue
        n = int((concurrency or {}).get(name, spec["worker_concurrency"]))
        if n < 1:
            raise ValueError(f"worker concurrency for {name} must be at least 1; got {n}")
        out_models[name] = {
            **spec["entry"],
            "spend_cap_usd": spec["caps_usd"][view],
            "spend_cap_scope": "episode",
            "group": f"{name}-r3",
            "worker_count": 1,
            "worker_role": "worker",
            "worker_concurrency": n,
            "max_in_flight": n,
            "tasks": tasks,
        }
    if not out_models:
        raise ValueError("the selection leaves no episode to run")
    config = {
        "description": (f"R3 full run, {view.upper()}: {', '.join(out_models)}. R3 cell unchanged (copied from "
                        f"run_config.r3_{view}.json); spend_cap_usd is the hard cap of one episode."),
        "manifest": registry["manifest"],
        "experiment_config": {**r3["experiment_config"], "death_portal_recovers": False},  # the R3 stuck rule
        "models": out_models,
    }
    if r3.get("render"):
        config["render"] = r3["render"]
    return config


def episode_caps(config: dict[str, Any]) -> list[tuple[str, str, float]]:
    """(model, task id, cap) of every episode of a run config."""
    return [(name, task, float(entry["spend_cap_usd"]))
            for name, entry in config["models"].items() for task in entry["tasks"]]


def main(argv: Optional[list[str]] = None) -> int:
    registry = load_models()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "artifacts" / "r3_full" / "configs")
    ap.add_argument("--views", nargs="+", default=registry["views"])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--mazes", nargs="+")
    ap.add_argument("--concurrency", nargs="+", default=[], metavar="MODEL=N")
    a = ap.parse_args(argv)
    concurrency = {k: int(v) for k, v in (item.split("=", 1) for item in a.concurrency)}
    a.out.mkdir(parents=True, exist_ok=True)
    total, per_model = 0.0, {}
    print(f"{'view':4} {'model':10} {'episodes':>8} {'cap/episode':>12} {'worst case':>11}")
    for view in a.views:
        config = build_run_config(view, models=a.models, mazes=a.mazes, concurrency=concurrency, registry=registry)
        path = a.out / f"run_config.r3_full_{view}.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for name, entry in config["models"].items():
            worst = len(entry["tasks"]) * float(entry["spend_cap_usd"])
            total += worst
            per_model[name] = per_model.get(name, 0.0) + worst
            print(f"{view:4} {name:10} {len(entry['tasks']):8d} {entry['spend_cap_usd']:12,.0f} {worst:11,.0f}")
    for name, worst in per_model.items():
        print(f"worst case {name}: ${worst:,.0f}")
    print(f"worst case total: ${total:,.0f}  ({len(a.views)} config(s) in {a.out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
