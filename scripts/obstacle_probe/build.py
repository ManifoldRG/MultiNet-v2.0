"""Obstacle-description probe: build stimuli and prompts, dry-run (no API calls).

    PYTHONPATH=<worktree> python -m scripts.obstacle_probe.build --out <dir> [--only id,id] [--render 2d,3d]

For every (obstacle, render) in registry.json it builds a small room spec on the
runtime engine, plays the listed actions, captures the frames (two labelled
steps for temporal obstacles), writes the PNGs, and writes items.jsonl with the
exact two-turn prompt (open description, then forced choice) plus the ground
truth used for scoring. `--print` shows the prompts.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from gridworld.backends import get_backend  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402
from interface.parser import ACTION_ORDER  # noqa: E402

REG = json.loads((Path(__file__).parent / "registry.json").read_text())
ACTIONS = ["TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD", "PICKUP", "DROP", "TOGGLE", "DONE"]
# The runs' system message, verbatim (R3 2D/3D, minimal prompting).
SYSTEM = "Task: Solve the maze by reaching the goal.\nValid actions: TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, PICKUP, DROP, TOGGLE, DONE."
# B4 (--explain): the stand-on rule and a labelled switch picture, shown before every item.
EXPLAIN = ("How this game works: to pick up a key, stand on the key's cell and use PICKUP. To use a switch, "
           "stand on the switch's cell and use TOGGLE; it opens or closes the gate of the same colour.")
REF_SWITCH = {"id": "ref_switch", "mech": {"switches": [{"id": "s1", "position": [4, 2], "controls": ["g1"],
              "color": "yellow", "switch_type": "toggle", "initial_state": "off"}],
              "gates": [{"id": "g1", "position": [1, 1], "initial_state": "closed", "color": "yellow"}]},
              "frames": [{"actions": []}]}
REF_CAPTION = ("Reference picture: the switch is the yellow object two cells straight ahead of you. "
               "Nothing else in this picture is part of the question below.")


def scene_spec(ob: dict) -> dict:
    room = REG["room"]
    W, H = room["dimensions"]
    walls = [[x, y] for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)]
    walls += ob.get("walls", [])
    mech = {"keys": [], "doors": [], "switches": [], "gates": [], "blocks": [], "teleporters": [], "hazards": [],
            "rotating_tiles": [], "rotating_initial_directions": [], "frozen_tiles": [], "freeze_steps": 5,
            "death_portals": [], "phased_patches": []}
    mech.update(copy.deepcopy(ob.get("mech", {})))
    goal = ob.get("goal_at", room["goal"])
    return {"task_id": f"obstacle_probe_{ob['id']}", "version": "2.0", "seed": 0, "difficulty_tier": 1,
            "description": f"Obstacle probe scene: {ob['id']}",
            "maze": {"dimensions": [W, H], "walls": walls, "start": room["start"], "goal": goal},
            "mechanisms": mech, "rules": {"key_consumption": True, **ob.get("rules", {})},
            "goal": {"type": "reach_position", "target": goal}, "max_steps": 100}


def capture(ob: dict, render: str) -> list[dict]:
    """Play the frame action lists and return one record per captured frame."""
    spec = TaskSpecification.from_dict(scene_spec(ob))
    r = REG["renders"][render]
    kw = {k: v for k, v in r.items() if k in ("camera", "resolution")}
    be = get_backend(r["backend"], **({"render_mode": "rgb_array"} if r["backend"] == "minigrid" else kw))
    be.configure(spec)
    frame, state, _ = be.reset(seed=0)
    step, out = 0, []
    try:
        for fr in ob["frames"]:
            done_actions = []
            for a in fr["actions"]:
                frame, _r, term, trunc, state, info = be.step(ACTION_ORDER.index(a))
                step += 1
                done_actions.append(a)
            out.append({"step": step, "actions_before": done_actions, "frame": frame,
                        "carrying": getattr(state, "agent_carrying", None)})
    finally:
        if hasattr(be, "close"):
            be.close()
    return out


def inventory(carrying) -> str:
    if not carrying:
        return "Your inventory: empty."
    c = carrying if isinstance(carrying, str) else getattr(carrying, "color", str(carrying))
    return f"Your inventory: a {c} key."


def _summarise(actions: list[str]) -> str:
    """Short lists verbatim; long turn-in-place runs as a count."""
    if not actions:
        return "nothing"
    if len(actions) <= 6:
        return ", ".join(actions)
    if set(actions) <= {"TURN_LEFT", "TURN_RIGHT"}:
        return f"{len(actions)} turns in place ({actions.count('TURN_LEFT')} TURN_LEFT, {actions.count('TURN_RIGHT')} TURN_RIGHT, alternating)"
    return ", ".join(actions)


def prompts(ob: dict, render: str, frames: list[dict], image_names: list[str], ref_image: str | None = None) -> dict:
    you = "" if ob.get("no_you_line") else REG["renders"][render]["you_line"] + " "
    focus = ob.get("focus", "the cell directly in front of you")
    content = []
    if ref_image:
        content += [{"type": "text", "text": EXPLAIN + " " + REG["renders"][render]["you_line"]},
                    {"type": "text", "text": REF_CAPTION}, {"type": "image", "file": ref_image}]
    if ob.get("temporal"):
        content.append({"type": "text", "text": f"Two moments from the maze game you are playing. {you}"})
        for i, (fr, name) in enumerate(zip(frames, image_names)):
            if i > 0:
                acts = _summarise(fr["actions_before"])
                content.append({"type": "text", "text": f"Between these two pictures you chose: {acts}."})
            content.append({"type": "text", "text": f"Step {fr['step']}: {inventory(fr['carrying'])}"})
            content.append({"type": "image", "file": name})
        q1 = (f"Look at {focus}.\n"
              "1. What is it? Describe what it looks like and what you think it is.\n"
              "2. What changed between the two steps, and why do you think it changed?\n"
              f"3. For each action ({', '.join(ACTIONS[:-1])}), what do you expect would happen if you did it now?\n"
              "4. How would you use it or get past it, and from which cell?\n"
              "Answer in plain sentences in your reply (no FINAL_OUTPUT line).")
    else:
        content.append({"type": "text", "text": f"A view from the maze game you are playing. {you}{inventory(frames[0]['carrying'])}"})
        content.append({"type": "image", "file": image_names[0]})
        q1 = (f"Look at {focus}.\n"
              "1. What is it? Describe what it looks like and what you think it is.\n"
              f"2. For each action ({', '.join(ACTIONS[:-1])}), what do you expect would happen if you did it now?\n"
              "3. How would you use it or get past it, and from which cell?\n"
              "Answer in plain sentences in your reply (no FINAL_OUTPUT line).")
    content.append({"type": "text", "text": q1})
    q2 = ("Now pick from fixed options (keep your earlier answer in mind; you may change your mind).\n"
          f"Which categories best describe {focus}? Options: " + "; ".join(REG["categories"]) + ".\n"
          "Give your top 3 categories, most likely first, each with how confident you are (0-100%).\n"
          "Then: which single action would you use on it, and from where: (a) standing on it, (b) facing it from the next cell, "
          "(c) somewhere else, (d) no action is needed or possible?\n"
          "Reply with exactly four lines:\nCATEGORY_1: <letter> <confidence>%\nCATEGORY_2: <letter> <confidence>%\n"
          "CATEGORY_3: <letter> <confidence>%\nACTION: <action> <a|b|c|d>")
    return {"system": SYSTEM, "turn1": content, "turn2": q2}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", default=None)
    ap.add_argument("--render", default="2d,3d")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--explain", action="store_true", help="B4: add the stand-on rule and a reference switch picture")
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) if a.only else None
    renders = a.render.split(",")
    a.out.mkdir(parents=True, exist_ok=True)
    items = []
    refs = {}
    if a.explain:
        for render in renders:
            fr = capture(REF_SWITCH, render)[0]
            refs[render] = f"ref_switch__{render}.png"
            Image.fromarray(fr["frame"]).save(a.out / refs[render])
    for ob in REG["obstacles"]:
        if only and ob["id"] not in only:
            continue
        if ob.get("optional") and not (only and ob["id"] in only):
            continue
        for render in ob["renders"]:
            if render not in renders:
                continue
            frames = capture(ob, render)
            names = []
            for i, fr in enumerate(frames):
                name = f"{ob['id']}__{render}__step{fr['step']:02d}.png"
                Image.fromarray(fr["frame"]).save(a.out / name)
                names.append(name)
            p = prompts(ob, render, frames, names, refs.get(render))
            item = {"key": f"{ob['id']}|{render}", "obstacle": ob["id"], "family": ob["family"], "render": render,
                    "temporal": bool(ob.get("temporal")), "images": names, "prompt": p, "truth": ob["truth"]}
            items.append(item)
            if a.print:
                print(f"\n===== {item['key']}\n[system] {p['system']}")
                for b in p["turn1"]:
                    print(f"[user/{b['type']}] " + (b.get("text") or b.get("file")))
                print(f"[turn 2] {p['turn2']}")
    (a.out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    print(f"{len(items)} items -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
