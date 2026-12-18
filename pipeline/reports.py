"""Stage 5 — thin aggregation reports for tests 1-3.

Pure functions over in-memory run rows (Appendix A.3 dicts), per-run composites,
static-score artifacts, and the manifest. These produce calibration *evidence*,
not a final MultiNet score.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any, Iterable, Optional

import numpy as np

from scorer.config import DIMENSION_NAMES


def _run_key(row: dict[str, Any]) -> tuple:
    return (
        row.get("task_id"),
        row.get("agent_or_model"),
        row.get("seed"),
        row.get("condition"),
        row.get("prompt_variant"),
    )


def _mean(values: list[float]) -> Optional[float]:
    return float(statistics.fmean(values)) if values else None


def _median(values: list[float]) -> Optional[float]:
    return float(statistics.median(values)) if values else None


def _model_outcomes(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows the model ended. A row stopped by the harness (``infra_stop``: spend
    cap, transport error, killed process) is an unfinished measurement, not a failure."""
    return [r for r in rows if not r.get("infra_stop")]


def _group_success(rows: Iterable[dict[str, Any]], key: str) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[bool]] = defaultdict(list)
    stopped: dict[str, int] = defaultdict(int)
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_name[str(row.get(key))].append(row)
        if row.get("infra_stop"):
            stopped[str(row.get(key))] += 1
            buckets.setdefault(str(row.get(key)), [])
            continue
        buckets[str(row.get(key))].append(bool(row.get("success")))
    return {
        name: {"n": len(flags), "success_rate": _mean([float(f) for f in flags]),
               **(_both_ways(by_name[name]) if stopped.get(name) else {})}
        for name, flags in buckets.items()
    }


def _both_ways(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The same rows counted the other way, so harness-stopped episodes cannot
    bias a rate unseen: ``success_rate_all`` is successes over every episode
    (a stopped one counts as not solved), with the stopped ones by class.
    ``success_rate`` beside it leaves them out. An episode cut by its spend cap
    is the usual case: the cap falls on long episodes, which are the likelier failures."""
    kinds = [r.get("infra_stop") for r in rows if r.get("infra_stop")]
    return {
        "n_all": len(rows),
        "success_rate_all": _mean([float(bool(r.get("success"))) for r in rows]),
        "n_infra_stop": len(kinds),
        "n_spend_cap": sum(1 for k in kinds if k == "spend_cap"),
        "infra_stop_by_kind": {k: kinds.count(k) for k in sorted(set(kinds))},
    }


def scoring_calibration_summary(
    rows: list[dict[str, Any]],
    composites: dict[tuple, float],
    static_by_task: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Test 1: success rates, optimality, and 12-dimension correlation evidence."""
    successful_opt = [
        float(r["optimality_ratio"])
        for r in rows
        if r.get("success") and r.get("optimality_ratio") is not None
    ]

    # Per-task mean composite, for correlating static dimensions against difficulty.
    comp_by_task: dict[str, list[float]] = defaultdict(list)
    succ_by_task: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        comp = composites.get(_run_key(r))
        if comp is not None:
            comp_by_task[r["task_id"]].append(float(comp))
        succ_by_task[r["task_id"]].append(float(bool(r.get("success"))))

    tasks = [t for t in static_by_task if t in comp_by_task]
    correlation: dict[str, Optional[float]] = {}
    point_weight_candidates: dict[str, Optional[float]] = {}
    if len(tasks) >= 2:
        dim_matrix = np.array(
            [
                [float((static_by_task[t].get("dimensions_12") or {}).get(name, 0.0)) for name in DIMENSION_NAMES]
                for t in tasks
            ],
            dtype=float,
        )
        target = np.array([_mean(comp_by_task[t]) or 0.0 for t in tasks], dtype=float)
        for idx, name in enumerate(DIMENSION_NAMES):
            col = dim_matrix[:, idx]
            if np.std(col) == 0 or np.std(target) == 0:
                correlation[name] = None
            else:
                correlation[name] = float(np.corrcoef(col, target)[0, 1])
        abs_corr = {n: abs(c) for n, c in correlation.items() if c is not None}
        total = sum(abs_corr.values())
        for name in DIMENSION_NAMES:
            point_weight_candidates[name] = (
                abs_corr[name] / total if total > 0 and name in abs_corr else None
            )

    static_scores = [
        float(static_by_task[t]["static_score"])
        for t in static_by_task
        if static_by_task[t].get("static_score") is not None
    ]
    tier_boundary_candidates = (
        {
            "p33": float(np.percentile(static_scores, 33)),
            "p66": float(np.percentile(static_scores, 66)),
        }
        if static_scores
        else {}
    )

    return {
        "experiment": "test1",
        "run_count": len(rows),
        "task_count": len(static_by_task),
        "ineligible_tasks": sorted(
            t for t, s in static_by_task.items() if not s.get("is_beatable", True)
        ),
        "success_rate_by_task": _group_success(rows, "task_id"),
        "success_rate_by_condition": _group_success(rows, "condition"),
        "success_rate_by_prompt_variant": _group_success(rows, "prompt_variant"),
        "success_rate_by_model": _group_success(rows, "agent_or_model"),
        "optimality_ratio_mean": _mean(successful_opt),
        "optimality_ratio_median": _median(successful_opt),
        "dimension_correlation": correlation,
        "point_weight_candidates": point_weight_candidates,
        "tier_boundary_candidates": tier_boundary_candidates,
    }


def complexity_distance_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Test 2: path-choice counts (short mechanistic vs long open route)."""
    test2 = [r for r in rows if r.get("experiment") == "test2"]
    by_group: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    overall: dict[str, int] = defaultdict(int)
    for r in test2:
        choice = r.get("path_choice") or "none"
        group = (
            f"{r.get('task_id')}|{r.get('condition')}|"
            f"{r.get('prompt_variant')}|{r.get('agent_or_model')}"
        )
        by_group[group][choice] += 1
        overall[choice] += 1
    return {
        "experiment": "test2",
        "run_count": len(test2),
        "path_choice_overall": dict(overall),
        "path_choice_by_group": {g: dict(c) for g, c in by_group.items()},
        "success_rate_by_path_choice": {
            choice: _mean(
                [float(bool(r.get("success"))) for r in test2 if (r.get("path_choice") or "none") == choice]
            )
            for choice in set((r.get("path_choice") or "none") for r in test2)
        },
    }


def mechanism_ordering_pairs(
    rows: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Test 3: paired success deltas across matched mechanism-ordering pairs."""
    pair_of = {m.get("task_id"): m.get("pair_id") for m in manifest_rows}
    expected_of = {m.get("task_id"): list(m.get("expected_mechanisms", []) or []) for m in manifest_rows}

    test3 = [r for r in rows if r.get("experiment") == "test3"]
    pairs: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in test3:
        pid = pair_of.get(r.get("task_id"))
        if pid is None:
            continue
        pairs[pid][str(r.get("condition"))].append(r)

    pair_reports: dict[str, Any] = {}
    for pid, conditions in pairs.items():
        cond_stats = {}
        for cond, cond_rows in conditions.items():
            failures: dict[str, int] = defaultdict(int)
            order_match = []
            for r in cond_rows:
                if not r.get("success"):
                    fp = r.get("failure_point") or {}
                    failures[str(fp.get("mechanism"))] += 1
                expected = expected_of.get(r.get("task_id"), [])
                # The interaction order also carries downstream effects (opened
                # doors/gates) that are not in expected_mechanisms; compare only
                # the actuated mechanisms' relative order so a correct solve matches.
                expected_set = set(expected)
                engaged_order = [
                    m for m in (r.get("mechanism_interaction_order") or []) if m in expected_set
                ]
                order_match.append(
                    float(engaged_order == expected) if expected else 0.0
                )
            cond_stats[cond] = {
                "n": len(cond_rows),
                "success_rate": _mean([float(bool(r.get("success"))) for r in cond_rows]),
                "failure_point_counts": dict(failures),
                "expected_order_match_rate": _mean(order_match),
            }
        sorted_conds = sorted(cond_stats)
        delta = None
        if len(sorted_conds) == 2:
            a, b = sorted_conds
            sr_a, sr_b = cond_stats[a]["success_rate"], cond_stats[b]["success_rate"]
            if sr_a is not None and sr_b is not None:
                delta = {"conditions": [a, b], "success_delta": sr_a - sr_b}
        pair_reports[pid] = {"conditions": cond_stats, "paired_success_delta": delta}

    return {
        "experiment": "test3",
        "run_count": len(test3),
        "pairs": pair_reports,
    }


def _summary(
    rows: list[dict[str, Any]], composites: dict[tuple, Optional[float]]
) -> dict[str, Any]:
    """Aggregate model-performance metrics over a set of run rows. Rows the
    harness stopped are counted in ``n_infra_stop`` and left out of the rest,
    except ``tokens_total``, which is what was paid for."""
    paid = [int(r["tokens"]) for r in rows if r.get("tokens") is not None]
    both = _both_ways(rows)
    rows = _model_outcomes(rows)
    opt = [
        float(r["optimality_ratio"])
        for r in rows
        if r.get("success") and r.get("optimality_ratio") is not None
    ]
    tokens = [int(r["tokens"]) for r in rows if r.get("tokens") is not None]
    comps = [
        c for c in (composites.get(_run_key(r)) for r in rows) if c is not None
    ]
    return {
        "n": len(rows),
        "success_rate": _mean([float(bool(r.get("success"))) for r in rows]),
        "optimality_ratio_mean": _mean(opt),
        "optimality_ratio_median": _median(opt),
        "steps_mean": _mean([float(r["steps"]) for r in rows if r.get("steps") is not None]),
        "tokens_mean": _mean([float(t) for t in tokens]),
        "tokens_total": float(sum(paid)) if paid else None,
        "composite_mean": _mean([float(c) for c in comps]),
        **both,
    }


def model_report(
    run_rows: list[dict[str, Any]],
    composites: dict[tuple, Optional[float]],
    model_id: str,
    run_set_id: str,
) -> dict[str, Any]:
    """Machine-readable per-model performance report.

    Provisional: the raw metrics (success/steps/optimality/tokens) are
    meaningful now, but composite fields are placeholders until the scorer is
    tuned. Shares one schema across models so an external tool can compare them.
    """
    rows = [r for r in run_rows if r.get("agent_or_model") == model_id]

    def _group(key: str) -> dict[str, Any]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[str(r.get(key))].append(r)
        return {name: _summary(group, composites) for name, group in buckets.items()}

    return {
        "schema_version": "0.1.0",
        "model_id": model_id,
        "run_set_id": run_set_id,
        "backend": rows[0].get("backend", "minigrid") if rows else "minigrid",
        "seeds": sorted({r.get("seed") for r in rows if r.get("seed") is not None}),
        "task_count": len({r.get("task_id") for r in rows}),
        "run_count": len(rows),
        "provisional": True,
        "overall": _summary(rows, composites),
        "by_experiment": _group("experiment"),
        "by_prompt_variant": _group("prompt_variant"),
        "tasks": [
            {
                "task_id": r.get("task_id"),
                "experiment": r.get("experiment"),
                "condition": r.get("condition"),
                "prompt_variant": r.get("prompt_variant"),
                "seed": r.get("seed"),
                "success": bool(r.get("success")),
                "infra_stop": r.get("infra_stop"),
                "steps": r.get("steps"),
                "optimal_steps": r.get("optimal_steps"),
                "optimality_ratio": r.get("optimality_ratio"),
                "path_choice": r.get("path_choice"),
                "tokens": r.get("tokens"),
                "composite": composites.get(_run_key(r)),
            }
            for r in rows
        ],
    }
