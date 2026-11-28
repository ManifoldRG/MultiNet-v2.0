#!/usr/bin/env bash
# Run each given run config as its own process (so its spend_cap_usd is a
# per-episode hard cap), wait for all, and print the side-by-side report. PAID.
#
#   set -a; . <main checkout>/.env; set +a
#   scripts/launch_episodes.sh <label> <run_config.json> [<run_config.json> ...]
#
# Preflight fails closed: imports resolve to this worktree, the tree is clean,
# both API keys are set. Nothing is resumed or relaunched.
set -euo pipefail
WT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/home/sean/venvs/multinet-3d/bin/python}"
LABEL="${1:?usage: $0 <label> <run_config.json>...}"; shift
cd "$WT"
got="$(PYTHONPATH="$WT" "$PY" -c 'import gridworld; print(gridworld.__file__)')"
[[ "$got" == "$WT/gridworld/__init__.py" ]] || { echo "imports resolve to $got" >&2; exit 1; }
git diff --quiet && git diff --cached --quiet || { echo "worktree has uncommitted changes" >&2; exit 1; }
[[ -n "${ANTHROPIC_API_KEY:-}" && -n "${OPENAI_API_KEY:-}" ]] || { echo "API keys not set" >&2; exit 1; }
SHA="$(git rev-parse --short HEAD)"
OUT="artifacts/$LABEL-$SHA"
mkdir -p "$OUT"
echo "$LABEL at $SHA -> $OUT"
pids=()
for cfg in "$@"; do
  name="$(basename "$cfg" .json)"; name="${name#run_config.}"
  manifest="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest"])' "$cfg")"
  PYTHONPATH="$WT" "$PY" -m scripts.run_pipeline --run-config "$cfg" --manifest "$manifest" \
    --artifacts-root "$OUT/$name" --run-set-id "${LABEL}_${name}" --difficulty-max-static-score 500000 \
    > "$OUT/$name.log" 2>&1 &
  pids+=("$!"); echo "started $name (pid $!)"
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "$LABEL finished (any process failed: $status)"
exit "$status"
