"""Side-by-side report for the R3 frontier smoke (free, local).

    PYTHONPATH=<worktree> python scripts/report_frontier_smoke.py --smoke artifacts/r3_frontier_smoke \
        --r3 <results>/r3-20261114 [--json out.json]

One row per smoke episode, next to its predecessor on the same maze and arm
(Fable 5.2 vs Opus 5.5, GPT-6.2 Astra vs GPT-6 Astra): end state, steps and
steps / shortest path, what ended a failed run (the R3 failure_causes.py
classifier, when --r3 holds it), spend at each model's own prices, output
tokens per step, and billing facts from the calls (HTTP retries, served tier,
inference geography).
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

PREDECESSOR = {"claude-fable-5-2": "claude-opus-5-5", "gpt-6.2-astra": "gpt-6-astra"}
TIER = {"gpt-6-astra": "flex", "gpt-6.2-astra": None}  # what each line ran on
SHORTEST = {"mix_all": 153, "mix_commitment": 165, "mix_recoverable": 165,
            "irreversible_planning_exclusive_disappear_gates": 180}  # R3 analysis/maze_numbers.csv


def arm_of(run_dir: Path) -> str:
    ri = json.loads((run_dir / "run_inputs.json").read_text())
    if ri["experiment_config"].get("observation") == "text_only":
        return "nl"
    return "3d" if str(ri.get("backend", "")).startswith("mujoco3d") else "2d"


def spend(model: str, queries: list[dict]) -> float:
    if model.startswith("claude"):
        return sum(claude_usage_usd(model, q.get("usage")) for q in queries)
    if model in gemini.GEMINI_PRICES:
        # Priced at the tier each call says it was served on (standard when it says nothing).
        return sum(gemini.usage_cost_usd(q.get("usage"), gemini.price_for(
            model, (q.get("api_meta") or {}).get("service_tier"))) for q in queries)
    tier = TIER.get(model)
    return sum(usage_cost_usd(q.get("usage"), price_for(model, tier), long_context_price_for(model, tier))
               for q in queries)


def classify(r3: Path | None, episode: dict) -> str:
    """What ended a failed run, via the R3 classifier when available."""
    if r3 is None or not (r3 / "failure_causes.py").exists():
        return ""
    try:
        sys.path.insert(0, str(r3))
        import failure_causes as fc  # type: ignore
        from gridworld.world_model import TaskPlanningContext

        task = episode["task_spec"]["task_id"]
        factors = fc.factor_flags(task, episode["task_spec"])
        spec = fc.spec_of(episode)
        ctx = TaskPlanningContext(spec, drop_available=True, timers=True)
        trace = fc.replay(episode, ctx)
        if trace["mismatch"] is not None:
            return f"replay diverged at step {trace['mismatch']}"
        base = fc.load_episode("2d", "25x25_dense_kr_sg_kb_0", "gpt-6-astra")
        base_blue = {d.position.to_tuple() for d in fc.blue_doors(fc.spec_of(base))}
        solved = bool(episode.get("success"))
        end = "success" if solved else str(episode.get("end_reason") or "").split(":", 1)[0]
        doors = fc.blue_doors(spec)
        trap_ids = {d.id for d in doors if d.position.to_tuple() not in base_blue}
        blue_ids = [k.id for k in spec.mechanisms.keys if k.color == "blue"]
        trap_opened = bool(trace["ever_open"] & trap_ids) and factors["exclusive"]
        commitment = ""
        if not solved and end == "stuck":
            commitment = fc.commitment_of(trace["state"], ctx, factors, trap_ids, trap_opened, blue_ids)
        planning = fc.planning_of(factors, trace, spec, base_blue)
        return fc.detail_of(end, len(trace["steps"]), commitment, planning, trace,
                            trap_ids if factors["exclusive"] else set())
    except Exception as exc:  # the report must not die on the optional classifier
        return f"(classifier unavailable: {type(exc).__name__})"


def summarize(path: Path, r3: Path | None) -> dict:
    e = json.loads(path.read_text())
    parts = path.parts
    model = parts[-4]
    task = e["task_spec"]["task_id"]
    maze = task.replace("25x25_dense_kr_sg_kb_", "")[:-2]
    qs = [t for t in e["transcript"] if t["kind"] == "query"]
    steps = int(e.get("steps_used") or 0)
    meta = [q.get("api_meta") or {} for q in qs]
    return {
        "maze": maze, "arm": arm_of(path.parent), "model": model, "task": task,
        "end": "success" if e.get("success") else str(e.get("end_reason") or ""),
        "steps": steps, "x_shortest": round(steps / SHORTEST[maze], 2) if maze in SHORTEST else None,
        "usd": round(spend(model, qs), 2), "queries": len(qs),
        "out_per_step": round(sum((q.get("usage") or {}).get("output_tokens", 0) for q in qs) / max(1, steps)),
        "http_retries": sum(len(m.get("http_retries", [])) for m in meta),
        "tiers": sorted({str(m.get("service_tier")) for m in meta if m.get("service_tier")}),
        "geo": sorted({str(m.get("inference_geo")) for m in meta if m.get("inference_geo")}),
        "truncated": sum(1 for q in qs if q.get("token_truncated")),
        "refusals": sum(1 for q in qs if q.get("stop_reason") == "refusal"),
        "detail": classify(r3, e) if not e.get("success") else "",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True, type=Path)
    ap.add_argument("--r3", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    rows = []
    for p in sorted(glob.glob(f"{a.smoke}/**/episode.json", recursive=True)):
        new = summarize(Path(p), a.r3)
        old = None
        if a.r3:
            folder = {"nl": "r3-nl", "2d": "r3-2d", "3d": "r3-3d"}[new["arm"]]
            pred = PREDECESSOR.get(new["model"], new["model"])
            hits = glob.glob(f"{a.r3}/{folder}/runs/{new['task']}/*/{pred}/seed_0/default/episode.json")
            old = summarize(Path(hits[0]), a.r3) if hits else None
        rows.append({"new": new, "old": old})
    print("| maze | arm | model | end | steps (x shortest) | spend | out/step | what ended it | "
          "predecessor: end | steps | spend | out/step |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        n, o = r["new"], r["old"] or {}
        print(f"| {n['maze']} | {n['arm']} | {n['model']} | {n['end']} | {n['steps']} ({n['x_shortest']}x) | "
              f"${n['usd']:.2f} | {n['out_per_step']} | {n['detail']} | {o.get('end', '')} | {o.get('steps', '')} | "
              f"{'$%.2f' % o['usd'] if o else ''} | {o.get('out_per_step', '')} |")
        flags = {k: n[k] for k in ("http_retries", "truncated", "refusals") if n[k]}
        if flags or n["tiers"] or n["geo"]:
            print(f"|  |  | billing: {flags} tiers={n['tiers']} geo={n['geo']} |  |  |  |  |  |  |  |  |  |")
    print(f"\nSmoke spend ${sum(r['new']['usd'] for r in rows):.2f} over {len(rows)} episodes.")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
