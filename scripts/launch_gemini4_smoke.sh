#!/usr/bin/env bash
# Launch the R3 Gemini 4 smoke (Gemini 4 Neon, Gemini 4 Carbon), one model and
# stage at a time. PAID and NOT YET APPROVED: run only with Sean's approval.
#
#   set -a; . <main checkout>/.env; set +a
#   GEMINI_SMOKE_CAP_USD=<approved total for this launch> \
#     scripts/launch_gemini4_smoke.sh neon|carbon text|images|all [--dry-run]
#
# The frontier smoke's three mazes (set B: mix_all, mix_commitment,
# irreversible_planning_exclusive_disappear_gates) in R3's cell:
#   text    text view, 3 episodes       proposed caps  Neon 3 x $30 = $90    Carbon 3 x $40 = $120
#   images  2D and 3D, 6 episodes       proposed caps  Neon 3 x ($65 + $105) = $510
#                                                      Carbon 3 x ($85 + $140) = $675
#   all     text, then a health check, then images. The check stops before the
#           image stage if any text episode ended in an agent error, or any call
#           was truncated.
# Estimate first (free): scripts/estimate_gemini4_smoke_cost.py.
#
# GEMINI_SMOKE_CAP_USD is required and has no default: the launch is refused
# unless the per-episode caps of the episodes it would start add up to no more
# than it. Each episode is its own process, so its spend_cap_usd is a
# per-episode hard cap (the agent reserves the worst case of the next call, and
# of any retried timeout, before spending; a model with no price on record
# cannot be capped and fails at start). Each process writes a per-call spend
# log (<episode>.spend.jsonl) and waits before its next call while
# <stage dir>/PAUSE exists. Preflight fails closed: imports must resolve to
# this worktree, the tree must be clean, the configs must match write_configs.py
# and pin the R3 stuck rule, and GEMINI_API_KEY must be set. Nothing is resumed
# or relaunched: an existing stage directory is refused.
set -euo pipefail
WT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
USAGE="usage: GEMINI_SMOKE_CAP_USD=<usd> $0 neon|carbon text|images|all [--dry-run]"
MODEL="${1:?$USAGE}"
RUNG="${2:?$USAGE}"
DRY="${3:-}"
[[ "$MODEL" == neon || "$MODEL" == carbon ]] || { echo "$USAGE" >&2; exit 2; }
[[ -z "$DRY" || "$DRY" == --dry-run ]] || { echo "$USAGE" >&2; exit 2; }
: "${GEMINI_SMOKE_CAP_USD:?GEMINI_SMOKE_CAP_USD is required (the approved total for this launch, USD); no default}"

MAZES="mix_all mix_commitment irreversible_planning_exclusive_disappear_gates"
CFG_DIR="gridworld/fixtures/r3_gemini4_smoke"
case "$RUNG" in
  text) arms="nl" ;;
  images) arms="2d 3d" ;;
  all) arms="nl 2d 3d" ;;
  *) echo "unknown stage $RUNG" >&2; exit 2 ;;
esac

cd "$WT"
got="$(PYTHONPATH="$WT" "$PY" -c 'import gridworld; print(gridworld.__file__)')"
[[ "$got" == "$WT/gridworld/__init__.py" ]] || { echo "imports resolve to $got, not this worktree" >&2; exit 1; }
PYTHONPATH="$WT" "$PY" "$CFG_DIR/write_configs.py" --check >/dev/null \
  || { echo "configs differ from write_configs.py" >&2; exit 1; }
# Every episode this launch would start: R3 stuck rule pinned, capped, priced, within the approved total.
PYTHONPATH="$WT" "$PY" - "$CFG_DIR" "$MODEL" "$GEMINI_SMOKE_CAP_USD" $arms <<'PYCHECK' || exit 5
import glob, json, sys
from interface.agents.gemini import price_for
cfg_dir, model, total_cap, arms = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
caps, n = 0.0, 0
for arm in arms:
    for p in sorted(glob.glob(f"{cfg_dir}/run_config.{arm}.{model}.*.json")):
        c = json.load(open(p))
        if c["experiment_config"].get("death_portal_recovers") is not False:
            sys.exit(f"REFUSED: {p} does not pin the R3 stuck rule (experiment_config.death_portal_recovers: false)")
        (m,) = c["models"].values()
        if m.get("spend_cap_usd") is None:
            sys.exit(f"REFUSED: {p} has no spend cap")
        price_for(m["model"], m.get("service_tier"))  # raises for an unpriced model
        caps += m["spend_cap_usd"]
        n += 1
if n != 3 * len(arms):
    sys.exit(f"REFUSED: expected {3 * len(arms)} configs for {model} {arms}, found {n}")
if caps > total_cap:
    sys.exit(f"REFUSED: the {n} per-episode caps add up to ${caps:.0f}, over GEMINI_SMOKE_CAP_USD=${total_cap:.0f}")
print(f"{n} episodes, per-episode caps total ${caps:.0f} (approved total ${total_cap:.0f})")
PYCHECK
git diff --quiet && git diff --cached --quiet || { echo "worktree has uncommitted changes" >&2; exit 1; }
[[ -n "${GEMINI_API_KEY:-}" ]] || [[ "$DRY" == --dry-run ]] || { echo "GEMINI_API_KEY not set" >&2; exit 1; }
SHA="$(git rev-parse --short HEAD)"

run_stage() {  # run_stage <stage name> <arms...>: start the stage's episodes and wait for them
  local stage="$1"; shift
  local out="artifacts/r3_gemini4_smoke/$MODEL-$stage-$SHA" pids=() status=0 arm maze cfg
  if [[ "$DRY" != --dry-run ]]; then
    [[ ! -e "$out" ]] || { echo "$out exists: no relaunch" >&2; exit 1; }
    mkdir -p "$out"
  fi
  echo "stage $MODEL $stage at $SHA -> $out"
  for arm in "$@"; do for maze in $MAZES; do
    cfg="$CFG_DIR/run_config.$arm.$MODEL.$maze.json"
    [[ -f "$cfg" ]] || { echo "missing $cfg" >&2; exit 1; }
    cmd=(env PYTHONPATH="$WT" "$PY" -m scripts.run_pipeline --run-config "$cfg"
         --manifest gridworld/fixtures/manifest.r3.json --artifacts-root "$out/$arm.$MODEL.$maze"
         --run-set-id "gemini4_smoke_${arm}_${MODEL}_${maze}" --difficulty-max-static-score 500000)
    if [[ "$DRY" == --dry-run ]]; then
      printf '%q ' "${cmd[@]}"; echo
    else
      MULTINET_SPEND_LOG="$WT/$out/$arm.$MODEL.$maze.spend.jsonl" MULTINET_PAUSE_FILE="$WT/$out/PAUSE" \
        "${cmd[@]}" > "$out/$arm.$MODEL.$maze.log" 2>&1 &
      pids+=("$!")
      echo "started $arm $MODEL $maze (pid $!)"
    fi
  done; done
  [[ "$DRY" == --dry-run ]] && return 0
  for p in "${pids[@]}"; do wait "$p" || status=1; done
  echo "stage $MODEL $stage finished (any process failed: $status)"
  PYTHONPATH="$WT" "$PY" scripts/report_frontier_smoke.py --smoke "$out" || true
  STAGE_OUT="$out"
  return "$status"
}

if [[ "$RUNG" != all ]]; then
  run_stage "$RUNG" $arms
  exit $?
fi
run_stage text nl || { echo "text stage failed: image stage NOT started" >&2; exit 3; }
[[ "$DRY" == --dry-run ]] || PYTHONPATH="$WT" "$PY" - "$STAGE_OUT" <<'PYCHECK' || { echo "health check failed: image stage NOT started" >&2; exit 3; }
import glob, json, sys
bad = []
for p in glob.glob(f"{sys.argv[1]}/**/episode.json", recursive=True):
    e = json.load(open(p))
    if str(e.get("end_reason", "")).startswith("agent_error"):
        bad.append(f"{p}: {e['end_reason'][:120]}")
    for q in (t for t in e["transcript"] if t["kind"] == "query"):
        if q.get("token_truncated"):
            bad.append(f"{p}: query {q.get('query_index')} {q.get('stop_reason')}")
print("\n".join(bad) or "health check: text stage clean")
sys.exit(1 if bad else 0)
PYCHECK
run_stage images 2d 3d
