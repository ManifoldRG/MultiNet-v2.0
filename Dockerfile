# MultiNet MiniGrid play API - the backend behind the playable maze on
# multinet.ai.
#
# Local (init the ogbench submodule first — it carries the R1 maze corpus):
#   git submodule update --init
#   docker build -t multinet-maze .
#   docker run -p 8080:8080 -e MULTINET_CORS_ORIGINS=http://127.0.0.1:8899 multinet-maze
#
# Cloud Run: see deploy/CLOUDRUN.md.

FROM python:3.11-slim

# minigrid pulls in pygame transitively (minigrid.core.world_object), so pygame
# is a hard dependency of the API even though pyproject lists it only under the
# optional "visual" extra. Its manylinux wheel bundles SDL, but SDL still tries
# to open a display and an audio device at import unless told there are none.
# Without these two the image builds clean and dies on first boot.
#
# MUJOCO_GL=osmesa: the 3D view (play mode "3d") renders in software, as on
# the eval VMs (deploy/setup_mujoco3d.sh), because Cloud Run has no GPU or
# display. OSMesa is the libosmesa6 system library installed below.
#
# MALLOC_ARENA_MAX=1: glibc otherwise gives each thread its own heap and keeps
# what they free, so memory creeps up with traffic.
ENV SDL_VIDEODRIVER=dummy \
    SDL_AUDIODRIVER=dummy \
    MUJOCO_GL=osmesa \
    MALLOC_ARENA_MAX=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libosmesa6 && \
    rm -rf /var/lib/apt/lists/*

# Dependencies in their own layer so source edits don't rebuild the wheels.
# Pinned to the runtime set rather than `pip install .[web]`: the API needs
# pygame, which that extra does not carry. mujoco is the 3D view, pinned to
# the version the Mechanics-15 3D runs rendered with (run_inputs.json).
RUN pip install --upgrade pip && \
    pip install \
      gymnasium \
      minigrid \
      numpy \
      pillow \
      pygame \
      fastapi \
      "uvicorn[standard]" \
      "mujoco==3.17.0"

# The first-party modules the API actually loads. This list is not guesswork -
# it is what `sys.modules` contains after importing demo.api.app and calling
# list_play_tasks(). The chain reaches further than it looks: demo -> interface
# -> interface.coords -> prompting_experiments, and interface pulls pipeline
# and scorer behind that.
#
# demo/data/ carries the vendored Mechanics-15 results catalog; there is no
# sibling Multinet-v2-results checkout inside an image and R2ResultCatalog
# raises FileNotFoundError without it. The Mechanics-15 manifest resolves all
# 15 playable M7-M10 tasks under ogbench/.../maze_jsons/.
COPY demo/ ./demo/
COPY gridworld/ ./gridworld/
COPY interface/ ./interface/
COPY pipeline/ ./pipeline/
COPY prompting_experiments/ ./prompting_experiments/
COPY scorer/ ./scorer/
COPY scripts/ ./scripts/
COPY ogbench/ogbench/procgen/maze_jsons/ ./ogbench/ogbench/procgen/maze_jsons/
COPY model_interface.py ./

# Fail the build rather than the deploy. 3D must actually draw a frame here
# (mujoco_available renders one), or the API would quietly drop the "3d" mode.
# The task count is asserted, not just
# printed: load_manifest_tasks skips manifest rows whose `source` file is
# missing with a warning rather than an error, so a missing maze corpus would
# otherwise produce a container that boots happily and serves zero mazes.
RUN python -c "\
import demo.api.app; \
from demo.r1_tasks import list_legacy_r1_tasks, list_play_tasks, mujoco_available; \
assert mujoco_available(), '3D view cannot render: check libosmesa6 and MUJOCO_GL=osmesa'; \
n2 = len(list_play_tasks(demo.api.app.registry.catalog)); \
n1 = len(list_legacy_r1_tasks(demo.api.app.registry.r1_catalog)); \
assert n2 == 15, 'expected 15 Mechanics-15 tasks, got %d' % n2; \
assert n1 == 42, 'expected 42 R1 tasks, got %d' % n1; \
print('import ok,', n2, 'r2 tasks,', n1, 'r1 tasks')"

# Cloud Run injects PORT and ignores EXPOSE; 8080 is its default and a fine
# local one. One worker on purpose: GameRegistry holds live games in process
# memory, so a second worker would not recognise a game the first one started.
ENV PORT=8080
EXPOSE 8080
CMD exec uvicorn demo.api.app:app --host 0.0.0.0 --port ${PORT} --workers 1
