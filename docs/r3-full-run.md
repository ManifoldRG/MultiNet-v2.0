# R3 full run: operator runbook

18 mazes (`gridworld/fixtures/manifest.r3.json`) x 3 views (nl, 2d, 3d) x the
default models in `gridworld/fixtures/r3_full/models.json` (Claude Fable 5.2,
GPT-6.3 Astra) = 108 episodes. GPT-6.2 Astra, the smoke's model, is still in the
registry and runs only with `--models astra62`. The run is driven by the distributed coordinator on
GCP. Everything here is PAID except the commands marked dry run.

## How it is cut up

- **Stage** = one `launch_r3_full.sh launch`: one view, any subset of models
  and mazes, its own `RUN_ID` (`r3full-<stage>-<view>`), its own fleet: one
  coordinator VM (`multinet-coordinator-n2-20260629`, n2-standard-8) and one
  API worker VM per model (`multinet-api-runner-e2-20260629`, e2-standard-2).
  NL and 2D cannot share a coordinator (same backend label), so a view is the
  largest unit of one launch.
- **Episode settings** are the 2026-11-29 smoke's, per view and model
  (`tests/test_r3_full_run.py` compares each smoke config with the generated
  one; GPT-6.3 Astra has GPT-6.2 Astra's settings): xhigh, `max_tokens` 64000, stuck rule `death_portal_recovers: false`,
  stall K 30, Fable `cache_ttl` 1h and `timeout` 3600, Astra without Flex.
  The November `run_config.r3_{nl,2d,3d}.json` are not used.
- **A new model** is one entry in `models.json` (request settings, caps per
  view, worker concurrency). It runs by default only if `default_models` lists it.

## Money rules (enforced, not advisory)

| | nl | 2d | 3d | 18 mazes, all views |
|---|---|---|---|---|
| Fable 5.2 cap per episode | $85 | $170 | $225 | $8,640 |
| GPT-6.3 Astra cap per episode | $10 | $40 | $40 | $1,620 |

Worst case of the whole run (every episode at its cap): **$10,260**.

1. Each episode has its own cap. Before every call the agent refuses if its
   spend plus the worst case of that call would pass the cap; the episode ends
   as `cap_hit` with what it has. This holds at any worker concurrency.
2. `R3_TOTAL_CAP_USD` caps the whole run. The operator-side ledger
   (`.runs/r3-full/ledger.json`) gives each stage its share; the coordinator
   hands out an episode only while its full cap fits under the stage's share,
   counting episodes in flight at their full cap. The coordinator refuses
   a new limit below the amount already committed.
3. A worker confirms with the coordinator before every paid call. No answer,
   or PAUSE: it waits and spends nothing.
4. A died, stale, capped or errored episode keeps its recorded spend and is
   **never handed out again** until `requeue`. A failure halts assignment for
   the stage until `resume`. A restarted worker does not get its episode back.
5. A finished episode never runs again: not on re-prepare, restart or a later
   stage (the ledger leaves out every episode an earlier stage started; name
   it with `--relaunch view:model:maze` to run it on purpose).
6. A reply lost after its request was sent (timeout, dropped connection) is
   probably billed: the request is not streamed. Each lost attempt holds a
   worst-case call while the call is open and is then charged what the call
   that got through cost. These amounts are estimates, marked
   `lost_attempts` / `estimated_lost_usd` in both spend logs: reconcile them
   against the invoice. Only a failure before the request left costs nothing.
   A cap reached while retrying ends the episode as an agent error and halts.
7. Every assignment has an attempt token. An earlier attempt of a requeued or
   closed unit that is still alive somewhere is told to stop at its next
   call and can upload nothing.
8. The launch refuses, before any VM exists, on a dirty tree, a missing key
   or an empty cap; the coordinator VM refuses to prepare a job without a
   total cap (`REQUIRE_BUDGET=1`, set by the launcher).
9. The plan step builds every agent with no network call (Flex on a model
   without it, an unpriced capped model, an unknown key fail there) and checks
   the static scores, before any VM exists.

The caps were sized on smoke episodes that all ended by step 207. `max_steps`
is 423 to 612. The plan prints, per episode, how many steps the cap buys at
the smoke's spend per step: for Fable about 15-40% of `max_steps` in 2D and
65-100% in 3D. An episode that runs long is cut by its cap. Raising a cap is
an edit to `models.json` and is the owner's decision.

## Before the first launch

- Anthropic workspace usage limit raised above the stage's worst case (the
  smoke died on it once), OpenAI budget checked.
- Keys in `.env` (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`), read through
  `deploy/envkeys.py`; they are never printed.
- Clean tree on the commit to run; the launcher pushes `git archive HEAD` and
  the maze submodule to every VM and verifies the SHA (fail-closed).
- Static scores: `artifacts/r3_prescored_a8dfde7/prescored` (all 18, scored at
  code a8dfde7 / mazes b9493b0, with `PROVENANCE_and_timing.json`). The launch
  refuses if a selected maze has no usable bundle or if HEAD's maze submodule
  or scoring code (`gridworld/`, `scorer/`) differ from the recorded commit;
  it never falls back to solving (one maze takes 83 minutes).

```bash
export R3_TOTAL_CAP_USD=...        # the whole run, required
export MAX_RUN_DURATION=40h        # GCP stops every VM after this, required
export R3_ASSIGN_WINDOW=28h        # no episode starts later than this, required
export DIFFICULTY_MAX=500000       # above 449,057 (mix_all), required
export PRESCORED_TASKS=$PWD/artifacts/r3_prescored_a8dfde7/prescored
export DEST=$PWD/Multinet-v2-results/r3-full   # where finalize pulls to
```

Both clocks count from the start of the launch: the launcher takes the
instant before it creates the VMs, the coordinator stops assigning at that
instant plus `R3_ASSIGN_WINDOW`, and GCP stops each VM `MAX_RUN_DURATION`
after its creation. Preparing the job again does not move the deadline. The
launch output prints the last start, the earliest VM stop and how long an
episode started last has to finish; an episode in flight when a VM stops
ends there (see "A killed episode"). The two values are the operator's
decision.

Two launches may be started at the same time: the ledger reserves a stage
under a file lock and re-checks the run total and every episode. If a launch
fails before its coordinator started (nothing was spent), free its entry with
`./launch_r3_full.sh abandon RUN_ID`; otherwise finalize it.

Use `./launch_r3_full.sh set-total-cap RUN_ID USD` to change a running
stage's limit. The ledger reserves increases before contacting the coordinator
and releases decreases only after confirmation. Other ledger updates wait
during this call. If the connection fails, the larger reservation stays in
place. Check `status RUN_ID` and retry the desired limit to reconcile it.

## Steps

1. **Dry run (free)**: prints every episode with its cap, `max_steps` and what
   the cap buys, the worst case, the topology and every gcloud command.
   `./launch_r3_full.sh launch --stage full --view all --dry-run`
2. **First cheap step** (worst case $10): Astra on one maze, text view.
   `./launch_r3_full.sh launch --stage a1 --view nl --models astra63 --mazes mix_all --dry-run`,
   read it, then the same line without `--dry-run`.
3. Watch: `./launch_r3_full.sh spend r3full-a1-nl` (live log, one line per
   heartbeat and outcome) and `status r3full-a1-nl` (every unit: status,
   outcome, spend, charge). `pause` / `resume` act within one heartbeat.
4. `./launch_r3_full.sh finalize r3full-a1-nl`: seals the coordinator (it
   never assigns again, not after `resume`; refused while an episode is in
   flight or stale), aggregates, pulls the coordinator's artifacts and every
   worker's directory to `$DEST/<run id>`, checks them, closes the ledger
   entry at what was charged. Episodes still pending in a sealed stage were
   never started and are offered to later stages.
5. `./launch_r3_full.sh stop r3full-a1-nl`: STOPs the VMs (never deletes;
   refused before finalize unless `STOP_WITHOUT_EGRESS=1`).
6. Step up: one Fable episode per view, then the rest per view, e.g.
   `--stage f1 --view 3d --models fable52 --mazes mix_all`, then
   `--stage rest --view 3d` (episodes already started are left out).
   `--concurrency fable52=2` lowers a worker's parallel episodes (default 4;
   Astra 6).

## When something stops

- `status` shows `outcome`: `completed`, `cap_hit` (its own cap; expected),
  `agent_error` (provider or harness failure; assignment is halted).
- `stale`: no heartbeat from the unit's worker for 300 s. Assignment halts and
  the unit holds its full cap. If the worker was only cut off (a coordinator
  restart or outage) it takes the unit back and the halt lifts by itself. If
  the worker is gone: `close RUN_ID UNIT_ID` (the unit becomes failed and
  keeps what it reported) or `requeue`, then `resume`.
- Read the cause, fix it, `resume RUN_ID`. Run a stopped episode again only
  with `requeue RUN_ID UNIT_ID`: it restarts from step one, its first attempt
  stays charged and its artifacts move to `distributed/prior_attempts/`.
- To continue instead of restarting, pull the episode directory and use
  `scripts/resume_from_archive.py --mode continue --spend-cap-usd ...`.
  For a harness failure, the archive must record a safe query boundary.
  The driver checks the replayed state and step count before calling the
  model again. For older unmarked archives or a failure during a move,
  recover an earlier checkpoint if available.
- Rows of stopped episodes carry `infra_stop` in `episode_runs.jsonl`
  (`spend_cap`, `transport_at_cap`, `agent_error`, `harness_error`). Reports
  give `success_rate` without them and `success_rate_all` over every episode,
  with `n_spend_cap`: a cap falls on long episodes, so read both.

### A killed episode

Every episode is checkpointed before each model call
(`<run dir>.checkpoint.json` on the worker) and the worker ships the
checkpoint (without the request images) to the coordinator with its
heartbeat (`distributed/partial/`). If a worker process or VM dies:
`./launch_r3_full.sh recover RUN_ID UNIT_ID` writes the episode from the last
shipped checkpoint under `distributed/recovered/` with end reason
`agent_error:ProcessKilled`, calling no model; `resume_from_archive.py` can
continue it. The unit itself stays `failed`/`stale` and charged.

## Cost-safety checklist

- `MAX_RUN_DURATION` and `R3_TOTAL_CAP_USD` are required, no defaults.
- STOP, do not delete. Pull (finalize) before stopping.
- On-VM code equals the local committed SHA, verified.
- Idle VMs cost money too: stop a stage's fleet when it is finalized.
