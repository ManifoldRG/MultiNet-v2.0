#!/usr/bin/env bash
# Launch the R3 frontier smoke (Fable 5.2, GPT-6.2 Astra), or one stage of it.
# PAID: run only with Sean's approval of the whole smoke.
#
#   set -a; . <main checkout>/.env; set +a
#   scripts/launch_frontier_smoke.sh all|text|images|fable_images [--dry-run]
#
# Stages, as approved 2026-11-28 (total cap $525; set B mazes: mix_all,
# mix_commitment, irreversible_planning_exclusive_disappear_gates):
#   text    text view, 3 mazes x Fable 5.2 and GPT-6.2 Astra (6 episodes)   caps 3 x ($85 + $10) = $285
#   images  2D and 3D, 3 mazes x GPT-6.2 Astra ONLY (6 episodes)            caps 6 x $40 = $240
#   fable_images  2D and 3D, 3 mazes x Fable 5.2 (6 episodes), approved 2026-11-29
#                 at option C caps: 3 x ($170 + $225) = $1,185
# Only the 18 episodes in APPROVED below can start: the guard refuses any other.
# Each Fable/Claude process writes a per-call spend log (<episode>.spend.jsonl)
# as calls return, and waits before its next call while <stage dir>/PAUSE exists.
#   all     text, then a health check, then images. The check stops before the
#           image stage if any text episode ended in an agent error, or any call
#           was refused or truncated.
#
# Each episode is its own process, so its spend_cap_usd is a per-episode hard
# cap (the agents reserve the worst case of the next call, and of any retried
# timeout, before spending). Preflight fails closed: imports must resolve to
# this worktree, the tree must be clean, both keys must be set. Nothing is
# resumed or relaunched automatically.
set -euo pipefail
WT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python}"
RUNG="${1:?usage: $0 all|text|images|fable_images [--dry-run]}"
DRY="${2:-}"

MAZES="mix_all mix_commitment irreversible_planning_exclusive_disappear_gates"
# Every episode approved for this smoke (arm:model:maze). Nothing else may start.
APPROVED=" "
for z in $MAZES; do
  APPROVED+="nl:fable52:$z nl:astra62:$z 2d:astra62:$z 3d:astra62:$z 2d:fable52:$z 3d:fable52:$z "
done
episodes() {
  local arms models
  case "$1" in
    text) arms="nl"; models="fable52 astra62" ;;
    images) arms="2d 3d"; models="astra62" ;;
    fable_images) arms="2d 3d"; models="fable52" ;;
    *) echo "unknown stage $1" >&2; exit 2 ;;
  esac
  for a in $arms; do for m in $models; do for z in $MAZES; do printf '%s ' "$a:$m:$z"; done; done; done
}
if [[ "$RUNG" == all ]]; then
  "$0" text "$DRY" || exit $?
  [[ "$DRY" == --dry-run ]] || PYTHONPATH="$WT" "$PY" - "$WT/artifacts/r3_frontier_smoke/text-$(git -C "$WT" rev-parse --short HEAD)" <<'PYCHECK' || { echo "health check failed: image stage NOT started" >&2; exit 3; }
import glob, json, sys
bad = []
for p in glob.glob(f"{sys.argv[1]}/**/episode.json", recursive=True):
    e = json.load(open(p))
    qs = [t for t in e["transcript"] if t["kind"] == "query"]
    if str(e.get("end_reason", "")).startswith("agent_error"):
        bad.append(f"{p}: {e['end_reason'][:120]}")
    for q in qs:
        if q.get("stop_reason") == "refusal" or q.get("token_truncated"):
            bad.append(f"{p}: query {q.get('query_index')} {q.get('stop_reason')}")
print("\n".join(bad) or "health check: text stage clean")
sys.exit(1 if bad else 0)
PYCHECK
  exec "$0" images "$DRY"
fi

cd "$WT"
got="$(PYTHONPATH="$WT" "$PY" -c 'import gridworld; print(gridworld.__file__)')"
[[ "$got" == "$WT/gridworld/__init__.py" ]] || { echo "imports resolve to $got, not this worktree" >&2; exit 1; }
git diff --quiet && git diff --cached --quiet || { echo "worktree has uncommitted changes" >&2; exit 1; }
[[ -n "${ANTHROPIC_API_KEY:-}" && -n "${OPENAI_API_KEY:-}" ]] || [[ "$DRY" == --dry-run ]] || { echo "API keys not set" >&2; exit 1; }
SHA="$(git rev-parse --short HEAD)"
OUT="artifacts/r3_frontier_smoke/$RUNG-$SHA"
mkdir -p "$OUT"
echo "rung $RUNG at $SHA -> $OUT"

pids=()
for ep in $(episodes "$RUNG"); do
  IFS=: read -r arm model maze <<<"$ep"
  if [[ "$APPROVED" != *" $ep "* ]]; then
    echo "REFUSED: $ep is not an approved episode for this smoke" >&2; exit 4
  fi
  cfg="gridworld/fixtures/r3_frontier_smoke/run_config.$arm.$model.$maze.json"
  [[ -f "$cfg" ]] || { echo "missing $cfg" >&2; exit 1; }
  # The smoke reproduces R3's cell, including its stuck rule (death portals are walls).
  "$PY" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["experiment_config"].get("death_portal_recovers") is not False)' "$cfg" \
    || { echo "REFUSED: $cfg does not pin the R3 stuck rule (experiment_config.death_portal_recovers: false)" >&2; exit 5; }
  cmd=(env PYTHONPATH="$WT" "$PY" -m scripts.run_pipeline --run-config "$cfg"
       --manifest gridworld/fixtures/manifest.r3.json --artifacts-root "$OUT/$arm.$model.$maze"
       --run-set-id "frontier_smoke_${arm}_${model}_${maze}" --difficulty-max-static-score 500000)
  if [[ "$DRY" == --dry-run ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    MULTINET_SPEND_LOG="$WT/$OUT/$arm.$model.$maze.spend.jsonl" MULTINET_PAUSE_FILE="$WT/$OUT/PAUSE" \
      "${cmd[@]}" > "$OUT/$arm.$model.$maze.log" 2>&1 &
    pids+=("$!")
    echo "started $arm $model $maze (pid $!)"
  fi
done
[[ "$DRY" == --dry-run ]] && exit 0
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "rung $RUNG finished (any process failed: $status)"
PYTHONPATH="$WT" "$PY" scripts/report_frontier_smoke.py --smoke "$OUT" ${R3_RESULTS:+--r3 "$R3_RESULTS"} || true
exit "$status"
