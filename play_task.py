#!/usr/bin/env python3
"""Interactive human-play demo.

    python play_task.py                                   # Mechanics-15 mazes
    python play_task.py --backend mujoco3d                # ... in first-person 3D
    python play_task.py --manifest gridworld/fixtures/manifest.json --experiment r1
    python play_task.py --tasks-dir ogbench/ogbench/procgen/maze_jsons/M1

The legacy R1 set (its manifest, or --experiment r1) plays with the R1
protocol and is compared against the R1 results; everything else plays with
the Mechanics-15 protocol and its results.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from demo.compare import R1ResultCatalog, R2ResultCatalog
from demo.r1_config import (
    DEFAULT_EXPERIMENT,
    DEFAULT_MANIFEST,
    LEGACY_R1_CONFIG,
    LEGACY_R1_EXPERIMENT,
    LEGACY_R1_MANIFEST,
    R1_CONFIG,
)
from demo.session import MiniGridPlaySession
from demo.ui import MiniGridPlayerUI
from gridworld.render3d.cameras import PRESETS as CAMERA_PRESETS
from scripts.run_pipeline import _EXPERIMENT_KEYWORDS


def main() -> None:
    parser = argparse.ArgumentParser(description="MultiNet Mechanics-15 human-play demo")
    parser.add_argument("task_file", nargs="?", default=None)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--tasks-dir", default=None)
    parser.add_argument(
        "--manifest", default=None, help=f"default: {DEFAULT_MANIFEST} (unless --tasks-dir)"
    )
    parser.add_argument(
        "--experiment",
        choices=sorted(_EXPERIMENT_KEYWORDS),
        default=None,
        help=f"default: {DEFAULT_EXPERIMENT} for the default manifest, all rows otherwise",
    )
    parser.add_argument("--backend", choices=("minigrid", "mujoco3d"), default="minigrid")
    parser.add_argument("--camera", choices=CAMERA_PRESETS, default=None)
    args = parser.parse_args()
    if args.manifest and args.tasks_dir:
        parser.error("--manifest and --tasks-dir are mutually exclusive.")
    if args.camera and args.backend != "mujoco3d":
        parser.error("--camera requires --backend mujoco3d")
    if args.experiment and args.tasks_dir:
        parser.error("--experiment selects manifest rows; it does not apply to --tasks-dir.")

    manifest = experiment = None
    if not args.tasks_dir:
        manifest = args.manifest or DEFAULT_MANIFEST
        experiment = args.experiment or (DEFAULT_EXPERIMENT if manifest == DEFAULT_MANIFEST else None)
    legacy_r1 = experiment == LEGACY_R1_EXPERIMENT or (
        manifest is not None and Path(manifest) == Path(LEGACY_R1_MANIFEST)
    )
    # The 3D play mode is first person (what the models saw); --camera still
    # overrides it for a look around.
    camera = args.camera or ("first_person" if args.backend == "mujoco3d" else None)

    session = MiniGridPlaySession(
        task_path=args.task_file,
        record=args.record,
        config=dataclasses.replace(LEGACY_R1_CONFIG if legacy_r1 else R1_CONFIG),
        tasks_dir=args.tasks_dir,
        manifest=manifest,
        experiment=experiment,
        backend=args.backend,
        camera=camera,
        result_catalog=R1ResultCatalog() if legacy_r1 else R2ResultCatalog(),
    )
    session.release = "r1" if legacy_r1 else "r2"
    session.play_mode = "3d" if args.backend == "mujoco3d" else "2d"
    MiniGridPlayerUI(session).run()


if __name__ == "__main__":
    main()
