#!/usr/bin/env bash
# R3 full run on the GCP fleet, one STAGE per launch (PAID: launch needs approval).
#
# A stage is one view (nl | 2d | 3d), any subset of models and mazes, run as a
# BUDGETED coordinator job: every episode has its own hard cap, the stage has a
# total the coordinator never passes, a died or capped episode is never handed
# out again without `requeue`. The fleet is launch_distributed.sh's: one
# coordinator VM plus one API worker VM per model. Runbook: docs/r3-full-run.md.
#
#   ./launch_r3_full.sh launch --stage a1 --view nl --models astra63 --mazes mix_all ... [--dry-run]
#   ./launch_r3_full.sh status|spend|pause|resume RUN_ID [--dry-run]
#   ./launch_r3_full.sh requeue RUN_ID UNIT_ID          # the only way a died/capped episode runs again
#   ./launch_r3_full.sh close RUN_ID UNIT_ID            # a stale unit whose worker is gone: failed, keeps its spend
#   ./launch_r3_full.sh recover RUN_ID UNIT_ID          # a killed episode's replies, from its last checkpoint (no model call)
#   ./launch_r3_full.sh abandon RUN_ID                  # free the ledger entry of a launch that failed before it started
#   ./launch_r3_full.sh set-total-cap RUN_ID USD        # raise or lower a running stage's cap
#   ./launch_r3_full.sh finalize RUN_ID                 # aggregate, pull artifacts to $DEST, close the ledger entry
#   ./launch_r3_full.sh stop RUN_ID                     # STOP the stage's VMs (refused before finalize)
#
# Required for `launch`, none has a default:
#   R3_TOTAL_CAP_USD   cap of the WHOLE run, across stages (the ledger holds each stage's share)
#   MAX_RUN_DURATION   GCP floor: every VM is STOPPED after this (e.g. 40h)
#   R3_ASSIGN_WINDOW   no episode is handed out later than this after prepare (e.g. 28h); the
#                      difference to MAX_RUN_DURATION must cover the longest episode, because
#                      an episode in flight when a VM stops is lost with what it cost
#   DIFFICULTY_MAX     static-score normaliser; above the largest static score (mix_all: 449,057)
#   PRESCORED_TASKS    root holding tasks/<maze>/{scored_static,canonical_paths}.json
#                      and the scoring run's PROVENANCE*.json (code_sha, ogbench_sha). The launch
#                      refuses when HEAD's mazes or scoring code differ from that commit.
# Optional: R3_PRESCORED_SHA overrides the recorded commit (bundles without a PROVENANCE file).
# `--dry-run` prints the plan and every gcloud command and executes none.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
# shellcheck source=launch_distributed.sh
source "$HERE/launch_distributed.sh"   # its functions only; main runs when it is executed
set +e +o pipefail; set -euo pipefail

PY="${PY:-python3}"
R3_LEDGER="${R3_LEDGER:-$RUNS_DIR/r3-full/ledger.json}"
DRY=0
ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then DRY=1; else ARGS+=("$arg"); fi
done
set -- "${ARGS[@]:-}"
CMD="${1:-}"; [[ $# -gt 0 ]] && shift

if [[ "$DRY" == "1" ]]; then
  exec 3>&1
  # Stands in for gcloud: prints the command (never its stdin, which can carry an API
  # key) and answers the few reads the launch makes so it runs to the end.
  gcloud() {
    printf 'DRY-RUN gcloud' >&3; printf ' %q' "$@" >&3; printf '\n' >&3
    [[ -t 0 ]] || cat >/dev/null
    local all="$*"
    case "$all" in
      *"cat ~/MultiNet-v2.0/.deployed_sha"*) echo "${CODE_SHA:-}" ;;
      *"sha256sum ~/MultiNet-v2.0/scripts/distributed_run_pipeline.py"*)
        git show "${CODE_SHA:-HEAD}:scripts/distributed_run_pipeline.py" | sha256sum ;;
      *"setup_mujoco3d.sh"*) echo "mujoco3d-ok dry-run" ;;
      *"networkInterfaces[0].networkIP"*) echo "10.0.0.2" ;;
      *"value(disks[].source)"*) echo "zones/dry-run/disks/dry-run-disk" ;;
    esac
    return 0
  }
  require_gcloud() { return 0; }
  sleep() { :; }
fi

die() { echo "launch_r3_full: $*" >&2; exit 1; }
remote_py() { echo "cd ~/MultiNet-v2.0 && source .venv-multinet/bin/activate && python -m scripts.run_pipeline"; }
stage_manifest() {  # $1 run id -> COORD ZONE WORKERS from .runs/<run id>/manifest.json
  local mf="$RUNS_DIR/$1/manifest.json"
  if [[ ! -f "$mf" ]]; then
    [[ "$DRY" == "1" ]] || die "no manifest at $mf (was the stage launched from this checkout?)"
    COORD="$1-coord"; ZONE="${ZONE:-us-central1-c}"; WORKERS="$1-<model>-r3-0"; return 0
  fi
  COORD="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["coordinator"]["name"])' "$mf")"
  ZONE="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["zone"])' "$mf")"
  WORKERS="$("$PY" -c 'import json,sys; print(*[w["name"] for w in json.load(open(sys.argv[1]))["workers"]])' "$mf")"
}
coord_budget() {  # $1 run id  $2.. coordinator-budget arguments
  local run_id="$1"; shift
  stage_manifest "$run_id"
  gcloud compute ssh "$COORD" --zone "$ZONE" --command \
    "$(remote_py) --distributed-role coordinator-budget --artifacts-root artifacts/$run_id $*"
}

cmd_launch() {
  local stage="" view="" plan_args=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --stage) stage="$2"; shift 2 ;;
      --view) view="$2"; shift 2 ;;
      --models|--mazes|--concurrency|--relaunch)
        plan_args+=("$1"); shift
        while [[ $# -gt 0 && "$1" != --* ]]; do plan_args+=("$1"); shift; done ;;
      --stage-cap-usd) plan_args+=("$1" "$2"); shift 2 ;;
      *) die "unknown launch argument: $1" ;;
    esac
  done
  [[ -n "$stage" && -n "$view" ]] || die "launch needs --stage NAME and --view nl|2d|3d"
  [[ "$view" == "all" && "$DRY" != "1" ]] && die "--view all is for --dry-run only: one launch is one view"
  [[ -n "${R3_TOTAL_CAP_USD:-}" ]] || die "R3_TOTAL_CAP_USD is required (cap of the whole run; no default)"
  require_max_run_duration || exit 1
  [[ -n "${R3_ASSIGN_WINDOW:-}" ]] || die "R3_ASSIGN_WINDOW is required (e.g. 28h; no default): after it no episode starts"
  require_difficulty_max || exit 1
  [[ -n "${PRESCORED_TASKS:-}" ]] || die "PRESCORED_TASKS is required: the coordinator must not solve mazes at launch"
  local window floor
  window="$(parse_duration_seconds "$R3_ASSIGN_WINDOW")" || exit 1
  floor="$(parse_duration_seconds "$MAX_RUN_DURATION")" || exit 1
  (( window < floor )) || die "R3_ASSIGN_WINDOW ($R3_ASSIGN_WINDOW) must be shorter than MAX_RUN_DURATION ($MAX_RUN_DURATION)"

  # Keep each invocation's inputs private through reservation and VM startup.
  PLAN_TMP="$(mktemp -d)"
  trap 'rm -rf -- "$PLAN_TMP"' EXIT
  local out="$PLAN_TMP" strict=(--strict)
  if [[ "$DRY" == "1" ]]; then strict=(); fi
  # Plan: free and local. Builds the stage's run config, checks agents, static scores
  # and the ledger, and runs the coordinator's prepare here against the prescored bundles.
  "$PY" -m scripts.r3_full_run plan --stage "$stage" --view "$view" \
    --total-cap-usd "$R3_TOTAL_CAP_USD" --prescored "$PRESCORED_TASKS" \
    --prescored-sha "${R3_PRESCORED_SHA:-}" --difficulty-max "$DIFFICULTY_MAX" \
    --ledger "$R3_LEDGER" --out "$out" ${R3_REGISTRY:+--registry "$R3_REGISTRY"} \
    ${strict[@]+"${strict[@]}"} ${plan_args[@]+"${plan_args[@]}"} \
    || die "stage is not launchable (see above); nothing was created"

  local start_now; start_now="$(date +%s)"
  echo "   clocks (both count from the start of the launch, here taken as now, $(date -u -d "@$start_now" +%FT%TZ)):"
  echo "     last episode start: start + $R3_ASSIGN_WINDOW = $(date -u -d "@$((start_now + window))" +%FT%TZ)"
  echo "     VMs are STOPPED:    start + $MAX_RUN_DURATION = $(date -u -d "@$((start_now + floor))" +%FT%TZ) at the earliest"
  echo "     an episode started at the last moment has $(( (floor - window) / 3600 ))h $(( (floor - window) % 3600 / 60 ))m to finish;"
  echo "     a longer one is cut by the VM stop (its replies survive in the checkpoint; see the runbook)"
  local v views=("$view")
  [[ "$view" == "all" ]] && views=(nl 2d 3d)
  for v in "${views[@]}"; do
    local run_id="r3full-$stage-$v" stage_json
    stage_json="$out/$run_id/stage.json"
    if [[ "$DRY" == "1" ]]; then
      echo "-- gcloud commands of stage $run_id (none is executed) --"
      [[ -f "$stage_json" ]] || { echo "   (stage already reserved: no commands)"; continue; }
      if ! "$PY" -c 'import json,sys; sys.exit(1 if json.load(open(sys.argv[1]))["problems"] else 0)' "$stage_json"; then
        echo "   (stage has problems above: a real launch would stop before creating any VM)"
      fi
      [[ -f "$out/$run_id/run_config.json" ]] || { echo "   (no episode to run: no commands)"; continue; }
    else
      # The gates that need no VM run before anything is reserved or created.
      require_clean_tree || die "uncommitted changes: a paid run must be on a committed sha; nothing was created"
      python3 -m scripts.distributed_topology "$out/$run_id/run_config.json" "$run_id" --check-credentials >/dev/null \
        || die "an API key the stage needs is not set; nothing was created"
      "$PY" -m scripts.r3_full_run ledger launching --stage-json "$stage_json" --ledger "$R3_LEDGER" \
        || die "could not reserve $run_id in the ledger"
      mkdir -p "$RUNS_DIR/$run_id"
      cp "$out/$run_id/run_config.json" "$RUNS_DIR/$run_id/"
      "$PY" - "$stage_json" "$RUNS_DIR/$run_id" <<'PY'
import json, sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
dest = Path(sys.argv[2])
plan["run_config_path"] = str(dest / "run_config.json")
(dest / "stage.json").write_text(json.dumps(plan, indent=2) + "\n")
PY
    fi
    # Not `( ... ) || die`: that would switch errexit off inside the subshell, and a
    # gate of launch_distributed's main that only returns nonzero would be walked past.
    local rc=0
    set +e
    (
      set -euo pipefail
      export RUN_ID="$run_id" RUN_CONFIG="$out/$run_id/run_config.json" SHIP_RUN_CONFIG=1 REQUIRE_PRESCORED=1
      # One instant for both clocks: the VMs are created after this line, so their
      # run-duration floor ends no earlier than start + MAX_RUN_DURATION, and the
      # coordinator stops assigning at start + R3_ASSIGN_WINDOW whenever it prepares.
      export REQUIRE_BUDGET=1 ASSIGN_WINDOW_SECONDS="$window" ASSIGN_DEADLINE_EPOCH="$(( $(date +%s) + window ))"
      MANIFEST="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest"])' "$stage_json")" || exit 1
      TOTAL_CAP_USD="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage_cap_usd"])' "$stage_json")" || exit 1
      [[ "$TOTAL_CAP_USD" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "no stage cap in $stage_json: refusing to launch" >&2; exit 1; }
      export MANIFEST TOTAL_CAP_USD
      if [[ "$DRY" == "1" ]]; then
        export RUNS_DIR="$out/manifests" ALLOW_DIRTY=1
        git diff --quiet && git diff --cached --quiet || echo "   (worktree has uncommitted changes: a real launch would refuse)"
        local cred
        for cred in ANTHROPIC_API_KEY OPENAI_API_KEY; do
          [[ -n "${!cred:-}" ]] || export "$cred=dry-run-placeholder"
        done
        main </dev/null
        echo "-- DRY RUN of $run_id: nothing above was executed --"
      else
        main
      fi
    )
    rc=$?
    set -e
    [[ $rc -eq 0 ]] || die "launch of $run_id failed (VMs, if created, were STOPPED by launch_distributed). The ledger still holds the stage cap: if the coordinator never started, free it with ./launch_r3_full.sh abandon $run_id"
    if [[ "$DRY" != "1" ]]; then
      "$PY" -m scripts.r3_full_run ledger launched --stage-json "$stage_json" --ledger "$R3_LEDGER"
      log "stage $run_id launched. Watch: ./launch_r3_full.sh status $run_id   ./launch_r3_full.sh spend $run_id"
    fi
  done
}

cmd_status() {  # RUN_ID: every unit with status, outcome, spend, charge; totals
  coord_budget "${1:?usage: status RUN_ID}" --budget-action show
}

cmd_spend() {   # RUN_ID: follow the coordinator's live spend log (Ctrl-C to leave)
  local run_id="${1:?usage: spend RUN_ID}"
  stage_manifest "$run_id"
  gcloud compute ssh "$COORD" --zone "$ZONE" --command \
    "tail -n ${SPEND_TAIL:-40} -F ~/MultiNet-v2.0/artifacts/$run_id/distributed/spend_log.jsonl"
}

cmd_pause()  { coord_budget "${1:?usage: pause RUN_ID}" --budget-action pause; }
cmd_resume() { coord_budget "${1:?usage: resume RUN_ID}" --budget-action resume; }
cmd_requeue() {
  [[ $# -eq 2 ]] || die "usage: requeue RUN_ID UNIT_ID"
  coord_budget "$1" --budget-action requeue --unit-id "$2"
}

cmd_abandon() {  # RUN_ID: free the ledger entry of a launch that failed before its coordinator prepared the job
  local run_id="${1:?usage: abandon RUN_ID}"
  echo "abandon $run_id: only if the launch failed BEFORE the coordinator started (check: ./launch_r3_full.sh status $run_id" >&2
  echo "  fails or shows no unit started). A stage that started episodes must be finalized instead." >&2
  [[ "$DRY" == "1" ]] && { echo "DRY-RUN ledger abandon $run_id"; return 0; }
  "$PY" -m scripts.r3_full_run ledger abandon "$run_id" --ledger "$R3_LEDGER"
}
cmd_close() {  # RUN_ID UNIT_ID: a stale unit whose worker is gone becomes failed, charged what it reported
  local run_id="${1:?usage: close RUN_ID UNIT_ID}" unit="${2:?usage: close RUN_ID UNIT_ID}"
  coord_budget "$run_id" --budget-action close --unit-id "$unit"
}
cmd_recover() {  # RUN_ID UNIT_ID: write a killed episode from the checkpoint its worker last shipped (no model call)
  local run_id="${1:?usage: recover RUN_ID UNIT_ID}" unit="${2:?usage: recover RUN_ID UNIT_ID}"
  coord_budget "$run_id" --budget-action recover --unit-id "$unit"
}
cmd_set_total_cap() {
  [[ $# -eq 2 ]] || die "usage: set-total-cap RUN_ID USD"
  [[ -n "${R3_TOTAL_CAP_USD:-}" ]] || die "R3_TOTAL_CAP_USD is required (the run total the stage cap must fit under)"
  if [[ "$DRY" == "1" ]]; then
    coord_budget "$1" --budget-action set-total-cap --total-cap-usd "$2"
    return
  fi
  stage_manifest "$1"
  "$PY" -m scripts.r3_full_run ledger stage-cap "$1" "$2" --total-cap-usd "$R3_TOTAL_CAP_USD" \
    --ledger "$R3_LEDGER" --coordinator "$COORD" --zone "$ZONE" \
    || die "cap update unconfirmed. Check the coordinator before releasing any funds."
}

cmd_finalize() {  # RUN_ID: aggregate on the coordinator, pull everything, close the ledger entry
  local run_id="${1:?usage: finalize RUN_ID}"
  : "${DEST:?DEST is required (local directory the artifacts are pulled into)}"
  stage_manifest "$run_id"
  local dest="$DEST/$run_id" tgz="/tmp/egress_$run_id.tgz" vm
  # Seal first: the coordinator never assigns again, so its report is final and a unit
  # it lists as pending was never started. Refused while a unit is in flight or stale.
  coord_budget "$run_id" --budget-action seal \
    || die "$run_id has units in flight or stale (see status): nothing was changed. Let them end, or close/requeue them."
  gcloud compute ssh "$COORD" --zone "$ZONE" --command \
    "$(remote_py) --distributed-role coordinator-finalize --artifacts-root artifacts/$run_id --run-set-id $run_id --allow-partial-finalize" \
    || echo "launch_r3_full: coordinator-finalize returned nonzero; pulling what is there" >&2
  mkdir -p "$dest"
  gcloud compute ssh "$COORD" --zone "$ZONE" --command \
    "tar czf $tgz -C ~/MultiNet-v2.0/artifacts/$run_id ${EGRESS_TAR_ARGS:-} ."
  gcloud compute scp --zone "$ZONE" "$COORD:$tgz" "$dest/egress.tgz"
  # Worker disks: logs, per-call spend logs, and the run dir of any episode that
  # never reached the coordinator (a died unit's only trace). Frames stay behind.
  for vm in $WORKERS; do
    mkdir -p "$dest/workers/$vm"
    gcloud compute ssh "$vm" --zone "$ZONE" --command \
      "tar czf /tmp/worker_$run_id.tgz -C ~/multinet-worker-artifacts/$run_id --exclude='*.png' ." \
      && gcloud compute scp --zone "$ZONE" "$vm:/tmp/worker_$run_id.tgz" "$dest/workers/$vm/worker.tgz" \
      || echo "launch_r3_full: could not pull worker $vm (continuing)" >&2
  done
  [[ "$DRY" == "1" ]] && return 0
  tar xzf "$dest/egress.tgz" -C "$dest" && rm -f "$dest/egress.tgz"
  for vm in $WORKERS; do
    [[ -f "$dest/workers/$vm/worker.tgz" ]] && tar xzf "$dest/workers/$vm/worker.tgz" -C "$dest/workers/$vm" && rm -f "$dest/workers/$vm/worker.tgz"
  done
  local report="$dest/distributed/budget_report.json"
  [[ -f "$report" && -f "$dest/distributed/job_state.json" ]] \
    || die "egress is incomplete (no $report): VMs left up, ledger unchanged"
  "$PY" -m scripts.r3_full_run ledger finalize "$run_id" --report "$report" --ledger "$R3_LEDGER" \
    || die "ledger not closed (units still in flight?); artifacts are at $dest, VMs left up"
  echo "$dest" > "$RUNS_DIR/$run_id/egress_ok"
  log "stage $run_id finalized; artifacts at $dest. Now: ./launch_r3_full.sh stop $run_id"
}

cmd_stop() {  # RUN_ID: STOP (never delete) the stage's VMs, only after its artifacts were pulled
  local run_id="${1:?usage: stop RUN_ID}"
  stage_manifest "$run_id"
  if [[ "$DRY" != "1" && ! -f "$RUNS_DIR/$run_id/egress_ok" && "${STOP_WITHOUT_EGRESS:-0}" != "1" ]]; then
    die "$run_id was not finalized (no artifacts pulled). Run finalize first, or set STOP_WITHOUT_EGRESS=1 to stop anyway (disks are kept)."
  fi
  log "STOP (disks kept) in $ZONE: $COORD $WORKERS"
  # shellcheck disable=SC2086
  cs_stop_vms "$ZONE" "$COORD" $WORKERS
}

case "$CMD" in
  launch) cmd_launch "$@" ;;
  status) cmd_status "$@" ;;
  spend) cmd_spend "$@" ;;
  pause) cmd_pause "$@" ;;
  resume) cmd_resume "$@" ;;
  requeue) cmd_requeue "$@" ;;
  recover) cmd_recover "$@" ;;
  close) cmd_close "$@" ;;
  abandon) cmd_abandon "$@" ;;
  set-total-cap) cmd_set_total_cap "$@" ;;
  finalize) cmd_finalize "$@" ;;
  stop) cmd_stop "$@" ;;
  *) echo "usage: launch_r3_full.sh launch|status|spend|pause|resume|requeue|set-total-cap|finalize|stop ... [--dry-run]" >&2; exit 2 ;;
esac
