"""Interactive human-play demo for MiniGrid tasks.

Split into layers so UI redesigns never have to touch game logic, and vice
versa:

- ``demo.session``: ``MiniGridPlaySession`` -- task loading, stepping,
  transcript recording, and the model-parity text views. No pygame
  dependency, so it's independently testable/reusable.
- ``demo.ui``: ``MiniGridPlayerUI`` -- the pygame window, layout chrome,
  input handling, and wiring. Holds a session and reads/drives it; owns
  no game logic.
- ``demo.theme``: layout constants, palette, fonts, and shared color helpers.
- ``demo.icons``: keycap / glyph drawing primitives used by the rails.
- ``demo.overlays``: start splash and end-of-episode result cards.
- ``demo.sounds``: synthesized UI interaction feedback.
- ``demo.fx``: display-only motion feedback composited on the rendered frame.
- ``demo.compare``: Mechanics-15 results lookup for the end-screen comparison.
- ``demo.r1_config`` / ``demo.r1_tasks``: shared Mechanics-15 config and task
  helpers used by both the desktop UI and the web API.
- ``demo.api``: FastAPI HTTP surface for the web player
  (``uvicorn demo.api.app:app --reload --app-dir .``).

``play_task.py`` at the repo root is the thin CLI entry point.
"""
