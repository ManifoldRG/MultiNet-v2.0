"""Maze text layout and MiniGrid RGB rendering for NLU observations."""

from __future__ import annotations

import base64
import io
import json
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image

from interface.coords import (
    agent_facing,
    agent_row_col,
    compact_ids,
    goal_row_col,
    inventory_list,
    live_key_position,
    maze_rows_cols,
    rotating_pointing,
    to_row_col,
    wall_cells,
)
from prompting_experiments.prompt_templates import observation as observation_templates

if TYPE_CHECKING:
    from gridworld.backends.base import GridState
    from gridworld.task_spec import TaskSpecification
    from interface.tile_labels import TileLabeling

ObservationTextFormat = Literal["coords", "json", "ascii"]
_FACING = {"NORTH": "^", "EAST": ">", "SOUTH": "v", "WEST": "<"}
_ROTATING = {"NORTH": "^^", "EAST": ">>", "SOUTH": "vv", "WEST": "<<"}
_ASCII_MAP_HEADER = (
    "Map. Every cell is a two-character token and tokens are separated by a"
    " space, so row N is the Nth line and column N is the Nth token on it."
    " No border is drawn: the first token of the first line is cell (1,1)."
)


#TODO: Move to utils.py
def rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def png_data_url(png: bytes) -> str:
    b64 = base64.b64encode(png).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def rgb_to_png_data_url(rgb: np.ndarray) -> str:
    return png_data_url(rgb_to_png_bytes(rgb))


def image_url_block(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def rgb_to_image_block(rgb: np.ndarray) -> dict:
    return image_url_block(rgb_to_png_data_url(rgb))


def _static_layout_lines(task_spec: TaskSpecification) -> list[str]:
    rows, cols = maze_rows_cols(task_spec)
    walls = wall_cells(task_spec)
    wall_str = ", ".join(f"({r},{c})" for r, c in sorted(walls)) or "none"
    start = to_row_col(task_spec.maze.start)
    goal = goal_row_col(task_spec)
    return [
        observation_templates.WORLD_SIZE_LINE.format(rows=rows, cols=cols),
        observation_templates.COORDINATE_EXPLANATION,
        observation_templates.START_LINE.format(start=start),
        observation_templates.GOAL_LINE.format(goal=goal),
        observation_templates.WALLS_LINE.format(walls=wall_str)
    ]


def _rule_tick(state: GridState | None) -> int:
    return 0 if state is None else state.rule_tick


def _phased_open(patch, tick: int) -> bool:
    return (tick + patch.offset) % (patch.open_steps + patch.closed_steps) < patch.open_steps


def _sealed_row_cols(state: GridState | None) -> list[tuple[int, int]]:
    if state is None:
        return []
    return sorted(to_row_col(cell) for cell in state.sealed)


def _pad_list(ends) -> str:
    pads = [f"({row},{col})" for row, col in (to_row_col(end) for end in ends)]
    if len(pads) == 1:
        return pads[0]
    return ", ".join(pads[:-1]) + " and " + pads[-1]


def _named_tile_lines(task_spec: TaskSpecification, state: GridState | None) -> list[str]:
    """The R2 names of the tile kinds neutral labels relabel: death portals,
    frozen tiles, rotating tiles and teleporters (pairs and chains)."""
    parts: list[str] = []
    for cell in task_spec.mechanisms.kill_cells:
        row, col = to_row_col(cell)
        parts.append(observation_templates.DEATH_PORTAL_LINE.format(row=row, col=col))

    for cell in task_spec.mechanisms.frozen_tiles:
        row, col = to_row_col(cell)
        parts.append(observation_templates.FROZEN_TILE_LINE.format(row=row, col=col))

    for cell in task_spec.mechanisms.rotating_tiles:
        row, col = to_row_col(cell)
        parts.append(
            observation_templates.ROTATING_TILE_LINE.format(
                row=row,
                col=col,
                direction=rotating_pointing(task_spec, state, row, col),
            )
        )

    for teleporter in task_spec.mechanisms.teleporters:
        ends = teleporter.ends()
        if len(ends) > 2:
            parts.append(observation_templates.TELEPORTER_PADS_LINE.format(
                color=teleporter.color, pads=_pad_list(ends),
            ))
            continue
        row_a, col_a = to_row_col(ends[0])
        row_b, col_b = to_row_col(ends[-1])
        line = (
            observation_templates.TELEPORTER_LINE
            if teleporter.bidirectional
            else observation_templates.TELEPORTER_ONE_WAY_LINE
        )
        parts.append(line.format(
            color=teleporter.color,
            row_a=row_a, col_a=col_a, row_b=row_b, col_b=col_b,
        ))
    return parts


def _mechanism_lines(
    task_spec: TaskSpecification,
    state: GridState | None = None,
    labeling: TileLabeling | None = None,
) -> list[str]:
    parts: list[str] = []
    collected = state.collected_keys if state else set()
    open_doors = state.open_doors if state else set()
    active = state.active_switches if state else set()
    open_gates = state.open_gates if state else set()

    for key in task_spec.mechanisms.keys:
        if key.id in collected:
            continue
        # Live position, not the spec's: a dropped key moves (see coords.live_key_position)
        row, col = to_row_col(live_key_position(key, state) if state else key.position)
        parts.append(
            observation_templates.KEY_LINE.format(color=key.color, row=row, col=col)
        )

    for door in task_spec.mechanisms.doors:
        row, col = to_row_col(door.position)
        status = "open" if door.id in open_doors else ("locked" if state is not None else door.initial_state)
        parts.append(
            observation_templates.DOOR_LINE.format(
                status=status,
                requires_key=door.requires_key,
                row=row,
                col=col,
            )
        )

    gates, switches = compact_ids(task_spec)
    for switch in task_spec.mechanisms.switches:
        row, col = to_row_col(switch.position)
        on_off = "on" if switch.id in active else ("off" if state is not None else switch.initial_state)
        parts.append(
            observation_templates.SWITCH_LINE.format(
                switch_id=switches[switch.id],
                switch_type=switch.switch_type,
                row=row,
                col=col,
                state=on_off,
            )
        )

    for gate in task_spec.mechanisms.gates:
        row, col = to_row_col(gate.position)
        cur = "open" if gate.id in open_gates else ("closed" if state is not None else gate.initial_state)
        parts.append(
            observation_templates.GATE_LINE.format(
                gate_id=gates[gate.id],
                row=row,
                col=col,
                state=cur,
                initial_state=gate.initial_state,
            )
        )

    if labeling is None:
        parts += _named_tile_lines(task_spec, state)
    else:
        # Neutral labels replace exactly the tile kinds they relabel
        # (tile_labels.KINDS). The phased-cell lines below only say whether a
        # cell is open or closed now, so they are shown as with named tiles.
        parts += labeling.tile_lines(task_spec, state)

    tick = _rule_tick(state)
    for patch in task_spec.mechanisms.phased_patches:
        open_now = _phased_open(patch, tick)
        for cell in patch.cells:
            row, col = to_row_col(cell)
            parts.append(observation_templates.PHASED_CELL_LINE.format(
                row=row, col=col, state="open" if open_now else "closed",
            ))
    return parts


def _dumps(obj, indent: int = 0) -> str:
    """json.dumps(indent=2) with [row, col] lists kept on one line."""
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        body = ",\n".join(
            f"{pad}  {json.dumps(k)}: {_dumps(v, indent + 2)}" for k, v in obj.items()
        )
        return f"{{\n{body}\n{pad}}}"
    if isinstance(obj, list):
        if not obj or all(isinstance(x, int) for x in obj) or all(
            isinstance(x, list) and all(isinstance(i, int) for i in x) for x in obj
        ):
            return "[" + ", ".join(json.dumps(v) for v in obj) + "]"
        body = ",\n".join(f"{pad}  {_dumps(v, indent + 2)}" for v in obj)
        return f"[\n{body}\n{pad}]"
    return json.dumps(obj)


def _key_status(key, state: GridState | None) -> dict:
    collected = state.collected_keys if state else set()
    row, col = to_row_col(live_key_position(key, state) if state else key.position)
    if state and key.id in collected:
        carried = state.agent_carrying == key.color
        return {"color": key.color, "status": "carried" if carried else "used"}
    dropped = state is not None and to_row_col(key.position) != (row, col)
    return {
        "color": key.color,
        "status": "dropped" if dropped else "on_ground",
        "row": row,
        "col": col,
    }


def _mechanism_payload(task_spec: TaskSpecification, state: GridState | None = None) -> dict:
    open_doors = state.open_doors if state else set()
    active = state.active_switches if state else set()
    open_gates = state.open_gates if state else set()
    gates, switches = compact_ids(task_spec)
    payload = {
        "keys": [_key_status(key, state) for key in task_spec.mechanisms.keys],
        "doors": [
            {
                "status": "open" if door.id in open_doors else ("locked" if state is not None else door.initial_state),
                "color": door.requires_key,
                "row": to_row_col(door.position)[0],
                "col": to_row_col(door.position)[1],
            }
            for door in task_spec.mechanisms.doors
        ],
        "switches": [
            {
                "id": switches[switch.id],
                "switch_type": switch.switch_type,
                "row": to_row_col(switch.position)[0],
                "col": to_row_col(switch.position)[1],
                "status": "on" if switch.id in active else ("off" if state is not None else switch.initial_state),
            }
            for switch in task_spec.mechanisms.switches
        ],
        "gates": [
            {
                "id": gates[gate.id],
                "row": to_row_col(gate.position)[0],
                "col": to_row_col(gate.position)[1],
                "status": "open" if gate.id in open_gates else ("closed" if state is not None else gate.initial_state),
                "initial_status": gate.initial_state,
            }
            for gate in task_spec.mechanisms.gates
        ],
        "death_portals": [
            {
                "row": row,
                "col": col,
            }
            for row, col in (to_row_col(cell) for cell in task_spec.mechanisms.kill_cells)
        ],
        "frozen_tiles": [
            {
                "row": row,
                "col": col,
            }
            for row, col in (to_row_col(cell) for cell in task_spec.mechanisms.frozen_tiles)
        ],
        "rotating_tiles": [
            {
                "row": row,
                "col": col,
                "pointing": rotating_pointing(task_spec, state, row, col),
            }
            for cell in task_spec.mechanisms.rotating_tiles
            for row, col in [to_row_col(cell)]
        ],
        "teleporters": [_teleporter_payload(teleporter) for teleporter in task_spec.mechanisms.teleporters],
    }
    phased = _phased_payload(task_spec, state)
    if phased:
        payload["phased_cells"] = phased
    return payload


def _teleporter_payload(teleporter) -> dict:
    ends = teleporter.ends()
    if len(ends) > 2:
        return {
            "color": teleporter.color,
            "positions": [list(to_row_col(end)) for end in ends],
            "bidirectional": teleporter.bidirectional,
        }
    row_a, col_a = to_row_col(ends[0])
    row_b, col_b = to_row_col(ends[-1])
    return {
        "color": teleporter.color,
        "row_a": row_a,
        "col_a": col_a,
        "row_b": row_b,
        "col_b": col_b,
        "bidirectional": teleporter.bidirectional,
    }


def _phased_payload(task_spec: TaskSpecification, state: GridState | None) -> list[dict]:
    tick = _rule_tick(state)
    return [
        {"row": row, "col": col, "status": "open" if _phased_open(patch, tick) else "closed"}
        for patch in task_spec.mechanisms.phased_patches
        for row, col in (to_row_col(cell) for cell in patch.cells)
    ]


def _ascii_grid(
    task_spec: TaskSpecification,
    state: GridState | None,
    include_facing: bool,
) -> tuple[list[str], list[tuple[str, str]], tuple[str, str] | None]:
    rows, cols = maze_rows_cols(task_spec)
    walls = wall_cells(task_spec) | set(_sealed_row_cols(state))
    gates, switches = compact_ids(task_spec)
    open_doors = state.open_doors if state else set()
    open_gates = state.open_gates if state else set()
    active = state.active_switches if state else set()
    collected = state.collected_keys if state else set()
    cells: dict[tuple[int, int], tuple[str, str]] = {}

    def place(row, col, token, desc):
        cells.setdefault((row, col), (token, desc))

    if state is not None:
        pos, facing = agent_row_col(state), agent_facing(state)
    else:
        pos, facing = to_row_col(task_spec.maze.start), "EAST"
    place(*goal_row_col(task_spec), "G", "the goal")

    for key in task_spec.mechanisms.keys:
        if key.id in collected:
            continue
        row, col = to_row_col(live_key_position(key, state) if state else key.position)
        if key.color.lower() in ("grey", "gray"):
            place(row, col, "k", "key")
        else:
            place(row, col, f"k{key.color[0].upper()}", f"{key.color} key")

    for door in task_spec.mechanisms.doors:
        row, col = to_row_col(door.position)
        color = "grey" if door.requires_key.lower() in ("grey", "gray") else door.requires_key
        if door.id in open_doors:
            token = "o" if color == "grey" else f"o{door.requires_key[0].upper()}"
            place(row, col, token, f"unlocked {color} door")
        elif color == "grey":
            place(row, col, "d", f"{door.initial_state} grey door")
        else:
            place(row, col, f"d{door.requires_key[0].upper()}",
                  f"{door.initial_state} {color} door")

    for gate in task_spec.mechanisms.gates:
        row, col = to_row_col(gate.position)
        place(
            row,
            col,
            gates[gate.id],
            "open gate" if gate.id in open_gates else "closed gate",
        )

    for switch in task_spec.mechanisms.switches:
        row, col = to_row_col(switch.position)
        on = switch.id in active if state else switch.initial_state == "on"
        place(
            row,
            col,
            switches[switch.id],
            "on switch" if on else "off switch",
        )

    for cell in task_spec.mechanisms.kill_cells:
        row, col = to_row_col(cell)
        place(row, col, "xx", "death portal")

    for cell in task_spec.mechanisms.frozen_tiles:
        row, col = to_row_col(cell)
        place(row, col, "!!", "frozen tile")

    for cell in task_spec.mechanisms.rotating_tiles:
        row, col = to_row_col(cell)
        pointing = rotating_pointing(task_spec, state, row, col)
        place(row, col, _ROTATING[pointing], f"rotating tile pointing {pointing}")

    for teleporter in task_spec.mechanisms.teleporters:
        color = teleporter.color
        token = "t" if color.lower() in ("grey", "gray") else f"t{color[0].upper()}"
        for end in teleporter.ends():
            row, col = to_row_col(end)
            place(row, col, token, f"{color} teleporter")

    tick = _rule_tick(state)
    for patch in task_spec.mechanisms.phased_patches:
        open_now = _phased_open(patch, tick)
        for cell in patch.cells:
            row, col = to_row_col(cell)
            place(row, col, "op" if open_now else "cl", "open" if open_now else "closed")

    agent_token = _FACING[facing] if include_facing else "A"
    agent_desc = f"you, facing {facing}" if include_facing else "you"
    under = cells.get(pos)
    cells[pos] = (agent_token, agent_desc)

    grid, legend = [], []
    used_wall = used_open = False
    for row in range(1, rows + 1):
        line = []
        for col in range(1, cols + 1):
            if (row, col) in cells:
                line.append(cells[(row, col)][0])
            elif (row, col) in walls:
                line.append("#")
                used_wall = True
            else:
                line.append(".")
                used_open = True
        grid.append(" ".join(t.ljust(2) for t in line).rstrip())
    if used_wall:
        legend.append(("#", "wall"))
    if used_open:
        legend.append((".", "open floor"))
    seen = {t for t, _ in legend}
    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            entry = cells.get((row, col))
            if entry and entry[0] not in seen:
                seen.add(entry[0])
                legend.append(entry)
    return grid, legend, under


def _spent_key_colors(task_spec: TaskSpecification, state: GridState | None) -> list[str]:
    collected = state.collected_keys if state else set()
    carrying = inventory_list(state) if state else []
    return [
        k.color for k in task_spec.mechanisms.keys
        if k.id in collected and k.color not in carrying
    ]


def _ascii_status(
    task_spec: TaskSpecification,
    state: GridState | None,
    remaining: int | None = None,
    stall_remaining: int | None = None,
    standing: tuple[str, str] | None = None,
) -> list[str]:
    _, switches = compact_ids(task_spec)
    active = state.active_switches if state else set()
    carrying = inventory_list(state) if state else []
    lines = ["Status:", f"  Carrying: {', '.join(f'{c} key' for c in carrying) or 'nothing'}"]
    if standing:
        lines.append(f"  Standing on: {standing[1]}")
    if remaining is not None:
        lines.append(f"  Moves remaining: {remaining}")
    if stall_remaining is not None:
        lines.append("  " + observation_templates.STALL_REMAINING_LINE.format(n=stall_remaining))
    spent = _spent_key_colors(task_spec, state)
    if spent:
        lines.append(f"  Keys used up: {', '.join(spent)}")
    if state is not None and state.freeze_remaining > 0:
        lines.append("  " + observation_templates.FROZEN_STATUS_LINE)
    if task_spec.mechanisms.switches:
        on = [
            switches[s.id] for s in task_spec.mechanisms.switches
            if (s.id in active if state else s.initial_state == "on")
        ]
        lines.append(f"  Switches on: {', '.join(on) or 'none'}")
    return lines


def _ascii_block(task_spec, state, include_facing: bool, remaining=None, stall_remaining=None) -> str:
    grid, legend, under = _ascii_grid(task_spec, state, include_facing)
    return "\n".join([
        _ASCII_MAP_HEADER, "", *grid, "",
        "Legend:",
        *(f"  {token} = {desc}" for token, desc in legend),
        "", *_ascii_status(
            task_spec, state, remaining, stall_remaining, standing=under,
        ),
    ])


def _check_labeling_format(labeling, observation_text_format: str) -> None:
    # The json and ascii renderings name the tile kinds in their keys and legend.
    if labeling is not None and observation_text_format != "coords":
        raise ValueError(
            f"neutral tile labels are only rendered in the coords text format, not {observation_text_format!r}"
        )


def render_initial_maze_text(
    task_spec: TaskSpecification,
    *,
    observation_text_format: ObservationTextFormat = "coords",
    include_facing: bool = False,
    labeling: TileLabeling | None = None,
) -> str:
    _check_labeling_format(labeling, observation_text_format)
    if observation_text_format == "json":
        rows, cols = maze_rows_cols(task_spec)
        return _dumps({
            "world": {"rows": rows, "cols": cols},
            "coordinates": observation_templates.COORDINATE_EXPLANATION,
            "start": list(to_row_col(task_spec.maze.start)),
            "goal": list(goal_row_col(task_spec)),
            "walls": [list(c) for c in sorted(wall_cells(task_spec))],
            "mechanisms": _mechanism_payload(task_spec),
        })
    if observation_text_format == "ascii":
        return (
            observation_templates.COORDINATE_EXPLANATION
            + "\n\n"
            + _ascii_block(task_spec, None, include_facing)
        )
    return "\n".join(_static_layout_lines(task_spec) + _mechanism_lines(task_spec, labeling=labeling))


def _moves_remaining(state) -> int:
    return state.max_steps - state.step_count


def render_user_observation_text(
    task_spec: TaskSpecification,
    state: GridState,
    *,
    include_facing: bool = False,
    observation_text_format: ObservationTextFormat = "coords",
    stall_remaining: int | None = None,
    labeling: TileLabeling | None = None,
) -> str:
    _check_labeling_format(labeling, observation_text_format)
    pos = agent_row_col(state)
    inv = inventory_list(state)
    remaining = _moves_remaining(state)
    if observation_text_format == "json":
        agent: dict = {"row": pos[0], "col": pos[1]}
        if include_facing:
            agent["facing"] = agent_facing(state)
        payload = {
            "agent": agent,
            "inventory": inv,
            "moves_remaining": remaining,
            "map_contents": _mechanism_payload(task_spec, state),
        }
        if state.freeze_remaining > 0:
            payload["frozen"] = observation_templates.FROZEN_STATUS_LINE
        if stall_remaining is not None:
            payload["stall"] = observation_templates.STALL_REMAINING_LINE.format(
                n=stall_remaining
            )
        sealed = _sealed_row_cols(state)
        if sealed:
            payload["walls"] = [list(cell) for cell in sealed]
        return _dumps(payload)
    if observation_text_format == "ascii":
        return _ascii_block(
            task_spec, state, include_facing, remaining=remaining, stall_remaining=stall_remaining
        )

    agent_line = (
        observation_templates.CURRENT_AGENT_LINE.format(position=pos, facing=agent_facing(state))
        if include_facing
        else observation_templates.CURRENT_AGENT_POSITION_LINE.format(position=pos)
    )
    head = [
        agent_line,
        observation_templates.CURRENT_INVENTORY_LINE.format(inventory=", ".join(inv) or "empty"),
        observation_templates.MOVES_REMAINING_LINE.format(n=remaining),
    ]
    # Neutral labels: no frozen status line. That the agent's actions are being
    # swallowed shows only in the step feedback (NOTHING), after the fact.
    if state.freeze_remaining > 0 and labeling is None:
        head.append(observation_templates.FROZEN_STATUS_LINE)
    if stall_remaining is not None:
        head.append(observation_templates.STALL_REMAINING_LINE.format(n=stall_remaining))
    spent = _spent_key_colors(task_spec, state)
    if spent:
        head.append(observation_templates.CURRENT_KEYS_USED_UP_LINE.format(keys=", ".join(spent)))
    sealed = _sealed_row_cols(state)
    if sealed:
        head.append(observation_templates.WALLS_LINE.format(
            walls=", ".join(f"({row},{col})" for row, col in sealed)
        ))
    if labeling is None:
        header = observation_templates.CURRENT_MAP_CONTENTS_HEADER
        empty = observation_templates.NO_MECHANISMS_LINE
    else:
        header = observation_templates.NEUTRAL_MAP_CONTENTS_HEADER
        empty = observation_templates.NEUTRAL_NO_MECHANISMS_LINE
    head += ["", header]
    head += _mechanism_lines(task_spec, state, labeling) or [empty]
    return "\n".join(head)


def render_current_inventory_text(state: GridState) -> str:
    inv = ", ".join(inventory_list(state)) or "empty"
    return observation_templates.CURRENT_INVENTORY_LINE.format(inventory=inv)
