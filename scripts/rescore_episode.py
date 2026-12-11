"""Write run_score.json for an episode the pipeline did not score (free, local).

Used for resumed episodes: resume_from_archive writes episode.json but no
run_score.json. Scores with the pipeline's own code path (episode_metrics +
compute_runtime_score), taking the canonical paths and static score from the
ORIGINAL run's artifacts root, exactly as score_episode in run_pipeline does.
It scores the logged episode as it ended and never evaluates the stuck rule, so
the runtime's stuck-rule default does not affect it.

    PYTHONPATH=<worktree> python scripts/rescore_episode.py --episode <episode.json> \
        --artifacts-root <original run artifacts root> --manifest <manifest> --model <model id> \
        --backend <backend label> --out <run_score.json> [--difficulty-max 500000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pipeline import episode_metrics  # noqa: E402
from scorer import compute_runtime_score, load_scorer_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True, type=Path)
    ap.add_argument("--artifacts-root", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--difficulty-max", type=float, default=500000.0)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    episode = json.loads(a.episode.read_text())
    task_id = episode["task_spec"]["task_id"]
    task_dir = a.artifacts_root / "tasks" / task_id
    canonical = json.loads((task_dir / "canonical_paths.json").read_text())
    scored_static = json.loads((task_dir / "scored_static.json").read_text())
    rows = json.loads(a.manifest.read_text())
    rows = rows["tasks"] if isinstance(rows, dict) else rows
    manifest_row = next(dict(r) for r in rows if r["task_id"] == task_id)
    metrics = episode_metrics.build_metrics(episode, canonical, manifest_row)
    enriched = episode_metrics.enrich_run_for_scoring(
        episode, manifest_row, agent_or_model=a.model, seed=a.seed, backend=a.backend, metrics=metrics)
    score = compute_runtime_score(enriched, static_score=scored_static, canonical_paths=canonical,
                                  config=load_scorer_config(), difficulty_max_static_score=a.difficulty_max).to_dict()
    a.out.write_text(json.dumps(score, indent=2), encoding="utf-8")
    print(f"wrote {a.out}: success={score['signals'].get('success')} steps={score['signals'].get('steps')} "
          f"composite={score.get('composite')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
