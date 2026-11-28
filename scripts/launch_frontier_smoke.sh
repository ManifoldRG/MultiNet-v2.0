#!/usr/bin/env bash
# Launch one rung of the R3 frontier smoke (Fable 5.2, GPT-6.2 Astra). PAID: run
# only with Sean's approval for that rung.
#
#   set -a; . <main checkout>/.env; set +a
#   scripts/launch_frontier_smoke.sh rung0|rung1|rung2|rung3 [--dry-run]
#
# Rungs (slow step-ups in price):
#   rung0  NL, mix_all, both models                       caps $85 + $10
#   rung1  NL, mix_commitment + mix_recoverable           caps 2 x ($85 + $10)
#   rung2  2D, all three mazes, both models               caps 3 x ($185 + $40)
#   rung3  3D, all three mazes, both models               caps 3 x ($250 + $40)
#
# Each episode is its own process, so its spend_cap_usd is a per-episode hard
# cap (the agents reserve the worst case of the next call, and of any retried
# timeout, before spending). Preflight fails closed: imports must resolve to
# this worktree, the tree must be clean, both keys must be set. Nothing is
# resumed or relaunched automatically.
set -euo pipefail
WT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/home/sean/venvs/multinet-3d/bin/python}"
RUNG="${1:?usage: $0 rung0|rung1|rung2|rung3 [--dry-run]}"
DRY="${2:-}"

episodes() {
  case "$1" in
    rung0) echo "nl:fable52:mix_all nl:astra62:mix_all" ;;
    rung1) echo "nl:fable52:mix_commitment nl:astra62:mix_commitment nl:fable52:mix_recoverable nl:astra62:mix_recoverable" ;;
    rung2|rung3)
      local arm=2d; [[ "$1" == rung3 ]] && arm=3d
      for m in fable52 astra62; do for z in mix_all mix_commitment mix_recoverable; do printf '%s ' "$arm:$m:$z"; done; done ;;
    *) echo "unknown rung $1" >&2; exit 2 ;;
  esac
}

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
  cfg="gridworld/fixtures/r3_frontier_smoke/run_config.$arm.$model.$maze.json"
  [[ -f "$cfg" ]] || { echo "missing $cfg" >&2; exit 1; }
  cmd=(env PYTHONPATH="$WT" "$PY" -m scripts.run_pipeline --run-config "$cfg"
       --manifest gridworld/fixtures/manifest.r3.json --artifacts-root "$OUT/$arm.$model.$maze"
       --run-set-id "frontier_smoke_${arm}_${model}_${maze}" --difficulty-max-static-score 500000)
  if [[ "$DRY" == --dry-run ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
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
