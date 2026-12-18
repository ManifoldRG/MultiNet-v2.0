"""Before/after pictures of the R3 2D opening redesign, drawn by the 2D view's own renderer.

    python scripts/render_r3_opening_redesign.py [--out artifacts/r3_opening]

Writes (gitignored script output):
* opening_before_after.png: the opening corridor of every R3 maze, as it is and
  with each candidate layout, at the start of the episode;
* mazes_before_after.png: each of the 18 mazes before (left) and after (right)
  the default redesign (gridworld/fixtures/manifest.r3_opening.json), changed
  cells ringed; "(stable)" marks the mazes whose freed cell is a stable tile.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from gridworld.backends.minigrid_backend import MiniGridBackend  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402
from scripts.r3_opening_retry import LAYOUTS  # noqa: E402

MANIFEST = REPO / "gridworld/fixtures/manifest.r3_as_run.json"
REDESIGN = REPO / "gridworld/fixtures/manifest.r3_opening.json"
LABEL = {"current": "R3 as run", "no_middle_rotator": "redesign: middle tile is floor (chosen)",
         "no_opening_rotators": "considered: all three tiles are floor",
         "no_opening_switch": "probe variant: switch and gate removed"}


def frame(d: dict) -> np.ndarray:
    be = MiniGridBackend(render_mode="rgb_array")
    be.configure(TaskSpecification.from_dict(d))
    be.reset(seed=0)
    env = be.env.unwrapped if hasattr(be.env, "unwrapped") else be.env
    return env.get_frame(highlight=False)


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def opening_sheet(d: dict, out: Path) -> None:
    rows, f = [], font(22)
    for layout, label in LABEL.items():
        img = frame(LAYOUTS[layout](d))
        t = img.shape[0] // d["maze"]["dimensions"][1]
        crop = Image.fromarray(img[0:3 * t, 0:9 * t]).resize((9 * 64, 3 * 64), Image.NEAREST)
        canvas = Image.new("RGB", (crop.width, crop.height + 34), "white")
        canvas.paste(crop, (0, 34))
        ImageDraw.Draw(canvas).text((4, 4), label, fill="black", font=f)
        rows.append(canvas)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height + 10 for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 10
    sheet.save(out)


def changed_cells(a: dict, b: dict) -> list[tuple[int, int]]:
    ra = {tuple(p) for p in a["mechanisms"]["rotating_tiles"]}
    rb = {tuple(p) for p in b["mechanisms"]["rotating_tiles"]}
    return sorted(ra ^ rb)


def mazes_sheet(out: Path) -> None:
    before = json.loads(MANIFEST.read_text())["tasks"]
    after = json.loads(REDESIGN.read_text())["tasks"]
    f, cells, pad = font(15), [], 6
    for tb, ta in zip(before, after):
        db, da = (json.loads((REPO / t["source"]).read_text()) for t in (tb, ta))
        assert da["metadata"]["variant_of"] == db["task_id"]
        pair = []
        for d in (db, da):
            img = Image.fromarray(frame(d))
            t = img.height // d["maze"]["dimensions"][1]
            draw = ImageDraw.Draw(img)
            for x, y in changed_cells(db, da):
                draw.ellipse([x * t - 6, y * t - 6, (x + 1) * t + 6, (y + 1) * t + 6], outline=(220, 0, 160), width=4)
            pair.append(img.resize((300, 300), Image.LANCZOS))
        name = tb["task_id"][len("25x25_dense_kr_sg_kb_"):-2] or "base"
        stable = " (stable)" if da["rules"].get("disappear_after") is not None else ""
        cell = Image.new("RGB", (600 + pad, 300 + 22), "white")
        cell.paste(pair[0], (0, 22))
        cell.paste(pair[1], (300 + pad, 22))
        ImageDraw.Draw(cell).text((2, 2), f"{tb['level']} {name}{stable}", fill="black", font=f)
        cells.append(cell)
    cols = 3
    w, h = cells[0].width + 14, cells[0].height + 14
    sheet = Image.new("RGB", (cols * w, -(-len(cells) // cols) * h), "white")
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * w, (i // cols) * h))
    sheet.save(out)


def main(argv=None) -> int:
    from scripts import r3_mazes

    r3_mazes.ensure()  # the mazes are generated from the ogbench submodule, not tracked
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "artifacts/r3_opening")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    base = json.loads((REPO / json.loads(MANIFEST.read_text())["tasks"][0]["source"]).read_text())
    opening_sheet(base, a.out / "opening_before_after.png")
    mazes_sheet(a.out / "mazes_before_after.png")
    print(f"wrote {a.out}/opening_before_after.png and mazes_before_after.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
