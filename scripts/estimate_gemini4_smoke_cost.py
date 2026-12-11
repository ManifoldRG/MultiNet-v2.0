"""Estimate the Gemini 4 smoke (Neon, Carbon) from the measured frontier smoke.

Free: reads the frontier smoke's episode.json files, no API calls.

    PYTHONPATH=<worktree> python scripts/estimate_gemini4_smoke_cost.py \
        --smoke <r3-frontier-smoke worktree>/artifacts/r3_frontier_smoke [--tier flex] [--json out.json]

Method
------
The frontier smoke (2026-11-28/29) ran the same 3 mazes x 3 views on GPT-6.2
Astra and Fable 5.2. Each of those 18 measured episodes is re-priced, query by
query, as if Gemini 4 Neon or Gemini 4 Carbon had played it. The two measured
models bracket the unknown: Astra thought very little per step and Fable a lot,
and they reached different steps, so every Gemini cell gets two numbers,
"as Astra played" and "as Fable played". Neon and Carbon are priced separately
from their own price rows (interface/agents/gemini.py::GEMINI_PRICES).

Assumptions (all printed with the result):

  * Images: every image costs Gemini 1,120 input tokens (the default
    ``resolution``; docs/media-resolution, Gemini 4 table). The measured
    episodes paid 758 (Astra, detail high) and 850 (Fable) per 800x800 frame,
    least squares over the smoke's image episodes (754-761 and 845-859).
  * Text: Gemini counts the text part of a prompt as the measured model did
    (measured input minus its image tokens). Gemini's tokenizer is not measured.
  * Output: thinking + visible output per query is the measured model's
    (Astra xhigh, Fable xhigh). Gemini's thinking volume at Neon ``xhigh`` /
    Carbon ``high`` is unknown; this is the widest term, hence the two bases.
  * Caching: implicit only, 95% off cached input, hits need a 4,096-token
    prompt and are best effort. "cached" gives Gemini the measured model's
    cache-read share on each query; "no cache" is the bound with no hits.
  * From 2027-01-12 Google bills implicit cache writes at 1.25x input:
    "after Jan 12" prices every uncached token of a cacheable prompt that way.
  * Steps and queries are the measured episode's: an episode that ends earlier
    or runs to the step budget costs less or more in proportion.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from interface.agents import gemini  # noqa: E402
from interface.agents.claude import claude_usage_usd  # noqa: E402
from interface.agents.openai_agent import long_context_price_for, price_for, usage_cost_usd  # noqa: E402

GEMINI_MODELS = ("gemini-4-neon", "gemini-4-carbon")
BASES = {"astra62": "gpt-6.2-astra", "fable52": "claude-fable-5-2"}
# Input tokens the measured models paid per image (see the module docstring).
SOURCE_IMAGE_TOKENS = {"gpt-6.2-astra": 758, "claude-fable-5-2": 850}
ARMS = ("nl", "2d", "3d")
ARM_LABEL = {"nl": "text", "2d": "2D", "3d": "3D"}


def _images(agent_messages: object) -> int:
    n = 0
    for message in agent_messages if isinstance(agent_messages, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            n += sum(1 for b in content if isinstance(b, dict) and b.get("type") not in (None, "text"))
    return n


def load(smoke: Path) -> list[dict]:
    """One measured episode per (arm, model, maze). A resumed episode replaces
    the partial one it resumed (its episode.json holds the whole episode)."""
    found: dict[tuple, tuple[bool, Path]] = {}
    for p in sorted(glob.glob(f"{smoke}/**/episode.json", recursive=True)):
        path = Path(p)
        cell = next((part for part in path.relative_to(smoke).parts
                     if part.split(".")[0] in ARMS and len(part.split(".")) >= 3), None)
        if cell is None:
            continue
        arm, model, maze = cell.split(".")[:3]
        resumed = cell.endswith(".resume")
        if model in BASES and (resumed or (arm, model, maze) not in found):
            found[(arm, model, maze)] = (resumed, path)
    episodes = []
    for (arm, model, maze), (_resumed, path) in sorted(found.items()):
        e = json.loads(path.read_text())
        queries = []
        for t in e["transcript"]:
            if t.get("kind") != "query":
                continue
            u = t.get("usage") or {}
            total = int(u.get("input_tokens") or 0)
            read = min(total, int(u.get("cache_read_input_tokens") or u.get("cached_input_tokens") or 0))
            queries.append({"images": _images(t.get("agent_messages")), "input": total, "read": read,
                            "output": int(u.get("output_tokens") or 0), "usage": u})
        episodes.append({"arm": arm, "basis": model, "maze": maze, "success": bool(e.get("success")),
                         "end": "success" if e.get("success") else str(e.get("end_reason") or "").split(":")[0],
                         "steps": int(e.get("steps_used") or 0), "max_steps": int(e["task_spec"]["max_steps"]),
                         "queries": queries})
    return episodes


def measured_usd(episode: dict) -> float:
    """What the measured episode cost at its own model's prices (Standard tier)."""
    model = BASES[episode["basis"]]
    if model.startswith("claude"):
        return sum(claude_usage_usd(model, q["usage"]) for q in episode["queries"])
    return sum(usage_cost_usd(q["usage"], price_for(model, None), long_context_price_for(model, None))
               for q in episode["queries"])


def as_gemini(episode: dict, image_tokens: int = gemini.DEFAULT_IMAGE_TOKENS) -> list[dict]:
    """The measured queries as Gemini usage dicts (see Assumptions)."""
    src = SOURCE_IMAGE_TOKENS[BASES[episode["basis"]]]
    out = []
    for q in episode["queries"]:
        text = max(0, q["input"] - q["images"] * src)
        total = text + q["images"] * image_tokens
        share = q["read"] / q["input"] if q["input"] else 0.0
        cached = int(total * share) if total >= gemini.MIN_CACHEABLE_INPUT_TOKENS else 0
        out.append({"input_tokens": total, "cached_input_tokens": cached, "output_tokens": q["output"]})
    return out


def reprice(episode: dict, model: str, tier: str | None) -> dict:
    prices = gemini.price_for(model, tier)
    usages = as_gemini(episode)
    no_cache = [{**u, "cached_input_tokens": 0} for u in usages]
    return {
        "input_tokens": sum(u["input_tokens"] for u in usages),
        "output_tokens": sum(u["output_tokens"] for u in usages),
        "max_query_output": max((u["output_tokens"] for u in usages), default=0),
        "max_query_input": max((u["input_tokens"] for u in usages), default=0),
        "cached": sum(gemini.usage_cost_usd(u, prices) for u in usages),
        "no_cache": sum(gemini.usage_cost_usd(u, prices) for u in no_cache),
        "after_jan12": sum(gemini.usage_cost_usd(u, prices, gemini.CACHE_WRITE_MULTIPLIER) for u in usages),
    }


def build(smoke: Path, tier: str | None) -> dict:
    episodes = load(smoke)
    if not episodes:
        raise SystemExit(f"no frontier-smoke episode.json under {smoke}")
    rows = []
    for e in episodes:
        base = {"arm": e["arm"], "maze": e["maze"], "basis": e["basis"], "end": e["end"], "steps": e["steps"],
                "max_steps": e["max_steps"], "queries": len(e["queries"]), "measured_usd": round(measured_usd(e), 2)}
        for model in GEMINI_MODELS:
            r = reprice(e, model, tier)
            rows.append({**base, "model": model, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                    for k, v in r.items()}})
    cells = {}
    for model in GEMINI_MODELS:
        for arm in ARMS:
            for basis in BASES:
                sub = [r for r in rows if (r["model"], r["arm"], r["basis"]) == (model, arm, basis)]
                if not sub:
                    continue
                cells[f"{model}|{arm}|{basis}"] = {
                    "episodes": len(sub),
                    **{k: {"per_episode": round(sum(r[k] for r in sub) / len(sub), 2),
                           "total": round(sum(r[k] for r in sub), 2),
                           "worst_episode": round(max(r[k] for r in sub), 2)}
                       for k in ("cached", "no_cache", "after_jan12", "measured_usd")},
                }
    return {"tier": tier or "standard", "prices": {m: gemini.price_for(m, tier) for m in GEMINI_MODELS},
            "image_tokens": gemini.DEFAULT_IMAGE_TOKENS, "rows": rows, "cells": cells}


def render(report: dict) -> str:
    out = [f"Gemini 4 smoke estimate, {report['tier']} tier. USD per 1M tokens (input, cached input, output incl. thinking):"]
    for m, p in report["prices"].items():
        out.append(f"  {m:16s} {p[0]:.2f} / {p[1]:.3f} / {p[2]:.2f}")
    out += [
        "Assumptions: " + f"{report['image_tokens']} tokens per image (default resolution); text tokens, thinking + output per",
        "  query, steps and cache-read share as measured on the basis model (GPT-6.2 Astra xhigh or Fable 5.2",
        "  xhigh) in the frontier smoke; implicit caching, 95% off, prompts of 4,096+ tokens only, best effort",
        "  ('no cache' = no hits); 'after Jan 12' = uncached input of cacheable prompts at 1.25x (2027-01-12).",
        "",
        "Per episode (the measured episode re-priced; 'measured' is what the basis model itself cost):",
        f"{'view':4s} {'maze':24s} {'basis':8s} {'end':>9s} {'steps':>5s} {'measured':>9s} | "
        + " | ".join(f"{m.replace('gemini-4-', ''):>6s} cached  no cache  after Jan 12" for m in report["prices"]),
    ]
    keyed = {(r["arm"], r["maze"], r["basis"], r["model"]): r for r in report["rows"]}
    for arm, maze, basis in sorted({k[:3] for k in keyed}, key=lambda k: (ARMS.index(k[0]), k[1], k[2])):
        first = keyed[(arm, maze, basis, GEMINI_MODELS[0])]
        out.append(f"{ARM_LABEL[arm]:4s} {maze[:24]:24s} {basis:8s} {first['end'][:9]:>9s} {first['steps']:5d} "
                   f"${first['measured_usd']:8.2f} | "
                   + " | ".join(f"      ${keyed[(arm, maze, basis, m)]['cached']:7.2f} ${keyed[(arm, maze, basis, m)]['no_cache']:8.2f}"
                                f"     ${keyed[(arm, maze, basis, m)]['after_jan12']:8.2f}" for m in report["prices"]))
    out += ["", "Per view, 3 mazes (per episode = mean of the 3; total = their sum), cached / no cache:",
            f"{'model':16s} {'view':4s} {'basis':8s} {'per episode':>20s} {'3-maze total':>22s} {'worst episode':>14s} "
            f"{'basis measured total':>21s}"]
    grand: dict = {}
    for key, c in report["cells"].items():
        model, arm, basis = key.split("|")
        out.append(f"{model:16s} {ARM_LABEL[arm]:4s} {basis:8s} "
                   f"${c['cached']['per_episode']:8.2f} / ${c['no_cache']['per_episode']:8.2f} "
                   f"${c['cached']['total']:9.2f} / ${c['no_cache']['total']:9.2f} ${c['no_cache']['worst_episode']:13.2f} "
                   f"${c['measured_usd']['total']:20.2f}")
        g = grand.setdefault((model, basis), {"cached": 0.0, "no_cache": 0.0, "after_jan12": 0.0, "measured": 0.0})
        for k in ("cached", "no_cache", "after_jan12"):
            g[k] += c[k]["total"]
        g["measured"] += c["measured_usd"]["total"]
    out += ["", "All 9 episodes (3 mazes x text, 2D, 3D):"]
    for (model, basis), g in grand.items():
        out.append(f"  {model:16s} as {basis} played: ${g['cached']:8.2f} cached, ${g['no_cache']:8.2f} no cache, "
                   f"${g['after_jan12']:8.2f} after Jan 12   ({basis} itself measured ${g['measured']:.2f})")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", required=True, type=Path, help="the frontier smoke's artifacts/r3_frontier_smoke")
    ap.add_argument("--tier", choices=["standard", "flex", "priority"], default="standard")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    report = build(a.smoke, None if a.tier == "standard" else a.tier)
    print(render(report))
    if a.json:
        a.json.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
