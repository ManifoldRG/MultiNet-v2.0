#!/usr/bin/env python3
"""Interactive Mechanics-15 human-play demo.

    python play_task.py
    python play_task.py --backend mujoco3d --camera first_person
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from demo.r1_config import DEFAULT_EXPERIMENT, DEFAULT_MANIFEST, R1_CONFIG
from demo.session import MiniGridPlaySession
from demo.ui import MiniGridPlayerUI
from gridworld.render3d.cameras import PRESETS as CAMERA_PRESETS
from scripts.run_pipeline import _EXPERIMENT_KEYWORDS


def main() -> None:
    parser = argparse.ArgumentParser(description="MultiNet Mechanics-15 human-play demo")
    parser.add_argument("task_file", nargs="?", default=None)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--tasks-dir", default=None)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--experiment",
        choices=sorted(_EXPERIMENT_KEYWORDS),
        default=DEFAULT_EXPERIMENT,
    )
    parser.add_argument("--backend", choices=("minigrid", "mujoco3d"), default="minigrid")
    parser.add_argument("--camera", choices=CAMERA_PRESETS, default=None)
    args = parser.parse_args()
    if args.manifest and args.tasks_dir:
        parser.error("--manifest and --tasks-dir are mutually exclusive.")
    if args.camera and args.backend != "mujoco3d":
        parser.error("--camera requires --backend mujoco3d")

    session = MiniGridPlaySession(
        task_path=args.task_file,
        record=args.record,
        config=dataclasses.replace(R1_CONFIG),
        tasks_dir=args.tasks_dir,
        manifest=None if args.tasks_dir else args.manifest,
        experiment=None if args.tasks_dir else args.experiment,
        backend=args.backend,
        camera=args.camera,
    )
    session.release = "r2"
    session.play_mode = "3d" if args.backend == "mujoco3d" else "2d"
    MiniGridPlayerUI(session).run()


if __name__ == "__main__":
    main()
