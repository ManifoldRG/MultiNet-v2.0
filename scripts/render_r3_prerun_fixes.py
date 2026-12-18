"""Before/after pictures of the R3 pre-run maze fixes, drawn by the 2D view's own renderer.

    python scripts/render_r3_prerun_fixes.py [--out artifacts/r3_prerun_fixes]

Writes (gitignored script output):
* death_tiles_before_after.png: three mazes (the M11 control, the M12 decoy-door
  maze and M14 mix_all) as R3 ran them (left) and fixed (right), with the cells
  the death-tile fix changes ringed and named;
* mazes_before_after.png: each of the 18 mazes as run (left) and as a new run
  reads it (right, both fixes), every changed cell ringed.

The opening's own pictures are scripts/render_r3_opening_redesign.py's.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.build_r3_prerun_fixes import (  # noqa: E402
    AS_RUN_MANIFEST, DEATH_MOVED_FROM, DEATH_MOVED_TO, MANIFEST, OPENING_FREED, POCKET_SEALED, relocate_death,
)
from scripts.render_r3_opening_redesign import font, frame  # noqa: E402

RING = (220, 0, 160)
DEATH_CELLS = {DEATH_MOVED_FROM: "death tile -> wall", DEATH_MOVED_TO: "wall -> death tile",
               POCKET_SEALED: "floor -> wall"}
CLOSE_UPS = ("25x25_dense_kr_sg_kb_0", "25x25_dense_kr_sg_kb_irreversible_exclusive_key_0",
             "25x25_dense_kr_sg_kb_mix_all_0")


def _name(task_id: str) -> str:
    return task_id[len("25x25_dense_kr_sg_kb_"):-2] or "base"


def _ringed(d: dict, cells, size: int, labels: dict | None = None) -> Image.Image:
    img = Image.fromarray(frame(d))
    scale = size / img.height
    img = img.resize((size, size), Image.LANCZOS)
    t = size / d["maze"]["dimensions"][1]
    draw, f = ImageDraw.Draw(img), font(max(12, int(13 * scale)))
    for x, y in cells:
        draw.ellipse([x * t - 5, y * t - 5, (x + 1) * t + 5, (y + 1) * t + 5], outline=RING, width=max(3, int(t // 8)))
        if labels and (x, y) in labels:
            text = f"({x},{y}) {labels[(x, y)]}"
            width = draw.textlength(text, font=f)
            left = min(max(4, x * t - width / 2 + t / 2), size - width - 6)
            top = (y + 1) * t + 6
            draw.rectangle([left - 3, top - 2, left + width + 3, top + f.size + 4], fill="white", outline=RING)
            draw.text((left, top), text, fill="black", font=f)
    return img


def death_sheet(out: Path, size: int = 800) -> None:
    as_run = {t["task_id"]: t for t in json.loads(AS_RUN_MANIFEST.read_text())["tasks"]}
    f, pad, rows = font(22), 12, []
    for task_id in CLOSE_UPS:
        d = json.loads((REPO / as_run[task_id]["source"]).read_text())
        pair = [_ringed(v, DEATH_CELLS, size, DEATH_CELLS) for v in (d, relocate_death(d))]
        row = Image.new("RGB", (2 * size + pad, size + 34), "white")
        row.paste(pair[0], (0, 34))
        row.paste(pair[1], (size + pad, 34))
        draw = ImageDraw.Draw(row)
        draw.text((4, 4), f"{as_run[task_id]['level']} {_name(task_id)}: as R3 ran it", fill="black", font=f)
        draw.text((size + pad + 4, 4), "death-tile fix (the opening is left as run here)", fill="black", font=f)
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height + pad for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + pad
    sheet.save(out)


def mazes_sheet(out: Path) -> None:
    before = json.loads(AS_RUN_MANIFEST.read_text())["tasks"]
    after = json.loads(MANIFEST.read_text())["tasks"]
    f, cells, pad = font(15), [], 6
    changed = [OPENING_FREED, *DEATH_CELLS]
    for tb, ta in zip(before, after):
        db, da = (json.loads((REPO / t["source"]).read_text()) for t in (tb, ta))
        assert da["task_id"] == db["task_id"] and "prerun_fixes" in da["metadata"]
        stable = " (stable)" if da["rules"].get("disappear_after") is not None else ""
        cell = Image.new("RGB", (600 + pad, 300 + 22), "white")
        cell.paste(_ringed(db, changed, 300), (0, 22))
        cell.paste(_ringed(da, changed, 300), (300 + pad, 22))
        ImageDraw.Draw(cell).text((2, 2), f"{tb['level']} {_name(tb['task_id'])}{stable}", fill="black", font=f)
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
    ap.add_argument("--out", type=Path, default=REPO / "artifacts/r3_prerun_fixes")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    death_sheet(a.out / "death_tiles_before_after.png")
    mazes_sheet(a.out / "mazes_before_after.png")
    print(f"wrote {a.out}/death_tiles_before_after.png and mazes_before_after.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
