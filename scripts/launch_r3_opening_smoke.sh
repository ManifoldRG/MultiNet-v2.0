#!/usr/bin/env bash
# Launch the R3 opening smoke: GPT-6.2 Astra, 2D, middle opening tile freed.
# PAID: run only with Sean's approval of the package (Claude Doc "R3 pre-run fixes").
#
#   set -a; . <main checkout>/.env; set +a
#   scripts/launch_r3_opening_smoke.sh [--dry-run]
#
# Three episodes, one process each, all at once: mix_all, mix_commitment,
# irreversible_planning_exclusive_disappear_gates (the frontier smoke's set B,
# so each has an old-opening twin). Each process has spend_cap_usd 25, a hard
# cap that includes the agent's one-worst-call reserve, so the smoke cannot
# pass $75. An episode ends at the goal, a stall (30 steps without progress),
# stuck (R3 rule: death portals are walls), its step budget (3x optimal) or
# its cap.
#
# Only the three APPROVED episodes can start. Preflight fails closed: imports
# must resolve to this worktree, the tree must be clean, the configs must match
# write_configs.py and pin the R3 stuck rule, the stall line must be the
# corrected one, and the OpenAI key must be set. Nothing is resumed or
# relaunched: an episode that dies is reported with its spend and left for Sean.
set -euo pipefail
WT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
DRY="${1:-}"
[[ -z "$DRY" || "$DRY" == --dry-run ]] || { echo "usage: $0 [--dry-run]" >&2; exit 2; }

MAZES="mix_all mix_commitment irreversible_planning_exclusive_disappear_gates"
APPROVED=" 2d:astra62:mix_all 2d:astra62:mix_commitment 2d:astra62:irreversible_planning_exclusive_disappear_gates "
TOTAL_CAP_USD=75
CFG_DIR="gridworld/fixtures/r3_opening_smoke"
MANIFEST="gridworld/fixtures/manifest.r3_opening.json"

cd "$WT"
got="$(PYTHONPATH="$WT" "$PY" -c 'import gridworld; print(gridworld.__file__)')"
[[ "$got" == "$WT/gridworld/__init__.py" ]] || { echo "imports resolve to $got, not this worktree" >&2; exit 1; }
git diff --quiet && git diff --cached --quiet || { echo "worktree has uncommitted changes" >&2; exit 1; }
PYTHONPATH="$WT" "$PY" "$CFG_DIR/write_configs.py" --check >/dev/null \
  || { echo "configs differ from write_configs.py" >&2; exit 1; }
PYTHONPATH="$WT" "$PY" - "$CFG_DIR" "$TOTAL_CAP_USD" <<'PYCHECK' || exit 5
import glob, json, sys
from prompting_experiments.prompt_templates.observation import STALL_REMAINING_LINE
cfg_dir, total_cap = sys.argv[1], float(sys.argv[2])
caps = 0.0
for p in sorted(glob.glob(f"{cfg_dir}/run_config.*.json")):
    c = json.load(open(p))
    if c["experiment_config"].get("death_portal_recovers") is not False:
        sys.exit(f"REFUSED: {p} does not pin the R3 stuck rule")
    for m in c["models"].values():
        if m.get("spend_cap_usd") is None:
            sys.exit(f"REFUSED: {p} has no spend cap")
        caps += m["spend_cap_usd"]
if caps > total_cap:
    sys.exit(f"REFUSED: per-episode caps add up to ${caps:.0f}, over the ${total_cap:.0f} total")
if "state change" in STALL_REMAINING_LINE:
    sys.exit("REFUSED: the stall line is the old (R3) wording; this smoke uses the corrected one")
PYCHECK
[[ -n "${OPENAI_API_KEY:-}" ]] || [[ "$DRY" == --dry-run ]] || { echo "OPENAI_API_KEY not set" >&2; exit 1; }
SHA="$(git rev-parse --short HEAD)"
OUT="artifacts/r3_opening_smoke/2d-$SHA"
[[ "$DRY" == --dry-run ]] || { [[ ! -e "$OUT" ]] || { echo "$OUT exists: no relaunch" >&2; exit 1; }; mkdir -p "$OUT"; }
echo "R3 opening smoke at $SHA -> $OUT (caps: 3 x \$25, total \$$TOTAL_CAP_USD)"

pids=()
for maze in $MAZES; do
  ep="2d:astra62:$maze"
  [[ "$APPROVED" == *" $ep "* ]] || { echo "REFUSED: $ep is not approved" >&2; exit 4; }
  cfg="$CFG_DIR/run_config.2d.astra62.$maze.json"
  [[ -f "$cfg" ]] || { echo "missing $cfg" >&2; exit 1; }
  cmd=(env PYTHONPATH="$WT" "$PY" -m scripts.run_pipeline --run-config "$cfg"
       --manifest "$MANIFEST" --artifacts-root "$OUT/2d.astra62.$maze"
       --run-set-id "r3_opening_smoke_2d_astra62_$maze" --difficulty-max-static-score 500000)
  if [[ "$DRY" == --dry-run ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    "${cmd[@]}" > "$OUT/2d.astra62.$maze.log" 2>&1 &
    pids+=("$!")
    echo "started 2d astra62 $maze (pid $!)"
  fi
done
[[ "$DRY" == --dry-run ]] && exit 0
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "R3 opening smoke finished (any process failed: $status)"
PYTHONPATH="$WT" "$PY" scripts/report_r3_opening_smoke.py --smoke "$OUT" ${R3_SMOKE:+--baseline "$R3_SMOKE"} || true
exit "$status"
