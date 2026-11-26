"""Diagnose prompt-cache misses on resumed OpenAI episodes (free; no API calls).

Builds the exact OpenAI request bodies (agent message translation + body) for:
  fresh  - a normal episode replayed from reset with the archived replies, at
           queries N-1 and N (what the original process sent);
  resume - the resume path (resume_stepper from the archive) at its first two
           queries.
and reports where each pair first differs, block by block.

    PYTHONPATH=<worktree> python scripts/diag_resume_prefix.py <archive run dir>
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from gridworld.backends.minigrid_backend import MiniGridBackend  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402
from interface.agents.openai_agent import _build_body, _to_openai_messages  # noqa: E402
from interface.agents.reply import Reply  # noqa: E402
from interface.config import ExperimentConfig  # noqa: E402
from interface.episode_checkpoint import resume_stepper  # noqa: E402
from interface.episode_step import EpisodeStepper  # noqa: E402
from interface.runner import build_runner  # noqa: E402
from scripts.resume_from_archive import build_checkpoint_payload  # noqa: E402


def body_for(messages, mc):
    return _build_body(_to_openai_messages(messages, mc.get("image_detail"), True),
                       model=mc["model"], max_tokens=mc["max_tokens"], reasoning_effort=mc.get("reasoning_effort"),
                       service_tier=mc.get("service_tier"), prompt_cache=True)


def blocks(body):
    """Flatten a body's messages into comparable (role, kind, payload) blocks."""
    out = []
    for m in body["messages"]:
        c = m["content"]
        for b in ([{"type": "text", "text": c}] if isinstance(c, str) else c):
            kind = b.get("type")
            if kind == "image_url":
                payload = b["image_url"]["url"]
            else:
                payload = b.get("text")
            out.append((m["role"], kind, payload, json.dumps({k: v for k, v in b.items() if k not in ("text", "image_url")}, sort_keys=True)))
    return out


def first_diff(a, b):
    ba, bb = blocks(a), blocks(b)
    for i, (x, y) in enumerate(zip(ba, bb)):
        if x != y:
            what = []
            if x[:2] != y[:2]:
                what.append(f"role/kind {x[:2]} vs {y[:2]}")
            if x[2] != y[2]:
                if x[1] == "image_url":
                    what.append(f"image bytes differ (len {len(x[2])} vs {len(y[2])})")
                else:
                    what.append(f"text differs: {x[2][:80]!r} vs {y[2][:80]!r}")
            if x[3] != y[3]:
                what.append(f"block attrs {x[3]} vs {y[3]}")
            return i, len(ba), len(bb), "; ".join(what)
    return min(len(ba), len(bb)), len(ba), len(bb), "identical up to the shorter one"


def main(run_dir: str) -> int:
    d = Path(run_dir)
    episode = json.loads((d / "episode.json").read_text())
    run_inputs = json.loads((d / "run_inputs.json").read_text())
    mc = run_inputs["model_config"]
    exp = dict(run_inputs["experiment_config"])
    q = [r for r in episode["transcript"] if r["kind"] == "query"]
    n = len(q)

    def fresh_runner(budget):
        cfg = ExperimentConfig.from_dict({**exp, "probe_step_budget": budget})
        spec = TaskSpecification.from_dict(episode["task_spec"])
        be = MiniGridBackend(render_mode="rgb_array"); be.configure(spec)
        return build_runner(cfg, be, spec)

    # fresh: replay from reset with the archived replies; keep bodies for the last two queries
    st = EpisodeStepper(fresh_runner(n + 5), verbose=False); st.start()
    fresh = []
    for i in range(n):
        msgs = st.next_query()
        if i >= n - 2:
            fresh.append(body_for(msgs, mc))
        st.apply_reply(Reply(text=q[i]["assistant_reply"], usage={}))
    fresh_next = body_for(st.next_query(), mc)  # what the original process would send at query n+1

    # resume: the resume path's first two queries
    payload = build_checkpoint_payload(episode, allow_probe_budget=True)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "ckpt.json"; p.write_text(json.dumps(payload))
        rs = resume_stepper(p, runner=fresh_runner(n + 5))
    r1 = body_for(rs.next_query(), mc)
    rs.apply_reply(Reply(text="FINAL_OUTPUT: TURN_LEFT", usage={}))
    r2 = body_for(rs.next_query(), mc)

    print("control  fresh q%d vs fresh q%d:" % (n - 1, n), first_diff(fresh[0], fresh[1]))
    print("original fresh q%d vs fresh next q%d:" % (n, n + 1), first_diff(fresh[1], fresh_next))
    print("resume   fresh next q%d vs resumed q%d:" % (n + 1, n + 1), first_diff(fresh_next, r1))
    print("resume   resumed q%d vs resumed q%d:" % (n + 1, n + 2), first_diff(r1, r2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
