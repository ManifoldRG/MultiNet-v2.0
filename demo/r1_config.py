"""Shared human-play config (desktop + web).

Mechanics-15 is the default (home / desktop). Legacy R1 stays available for
the website R1 Results page via ``release=r1``.
"""

from __future__ import annotations

from interface.config import ExperimentConfig

# --- Mechanics-15 (default / R2) --------------------------------------------
DEFAULT_MANIFEST = "gridworld/fixtures/manifest.mechanics_15.json"
DEFAULT_EXPERIMENT = "mechanics_15"

R1_CONFIG = ExperimentConfig(
    observation="image_only",
    context_window="full",
    include_current_observation_description=True,
    observation_text_includes_facing=True,
    action_space="egocentric",
    prompting="minimal",
    in_context_learning="zero_shot",
    progress_stall_k=30,
)

PLAY_MODES = {
    "2d": ("image_only", "coords", "minigrid", None),
    "coords": ("text_only", "coords", "minigrid", None),
    "ascii": ("text_only", "ascii", "minigrid", None),
    "json": ("text_only", "json", "minigrid", None),
    "3d": ("image_only", "coords", "mujoco3d", "first_person"),
}
DEFAULT_PLAY_MODE = "2d"
PLAY_MODE_ORDER = ("2d", "coords", "ascii", "json", "3d")

# --- Legacy R1 (website R1 Results play demo) -------------------------------
LEGACY_R1_MANIFEST = "gridworld/fixtures/manifest.json"
LEGACY_R1_EXPERIMENT = "r1"
LEGACY_R1_CONFIG = ExperimentConfig(
    observation="image_only",
    context_window="text_summary_and_last_n",
    include_current_observation_description=True,
    observation_text_includes_facing=True,
    action_space="egocentric",
    prompting="minimal",
    in_context_learning="zero_shot",
    progress_stall_k=30,
)
