<p align="center">
  <kbd>
  <img src="assets/multinet_logo.png" alt="MultiNet Logo" style="height:200px; border-radius:50%;">
  <h1 align="center" style="display: inline-block; vertical-align: middle; margin-left: 20px;">MultiNet v2.0 First Multi-domain Projections: Frontier Reasoning Agents Are Inconsistent Across Multi-Domain Mazes</h1>
  </kbd>
</p>

<p align="center">
  <a href="https://multinet.ai/"><img src="https://img.shields.io/badge/Website-009688?style=flat-square&logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="https://multinet.ai/static/pdfs/MultiNet_v2.0_First_Multi-domain_Projections.pdf"><img src="https://img.shields.io/badge/Paper-8B0000?style=flat-square&logo=googledocs&logoColor=white" alt="Paper"></a>
  <a href="https://github.com/ManifoldRG/MultiNet"><img src="https://img.shields.io/badge/MultiNet%20v1.0-181717?style=flat-square&logo=github&logoColor=white" alt="MultiNet v1.0"></a>
  <a href="https://discord.gg/Rk4gAq5aYr"><img src="https://img.shields.io/badge/Contribute-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Contribute"></a>
</p>

### MultiNet is a collaborative initiative with contributions from leading research teams at institutions like:

<p align="center">
  <a href="https://www.fig.inc/" target="_blank">
    <kbd>
    <img src="assets/fig_logo.png" alt="Fig Logo" height="40">
    </kbd>
  </a>
  <a href="https://www.manifoldrg.com/" target="_blank">
    <kbd>
    <img src="assets/manifold_logo.png" alt="Manifold Research Logo" height="40">
    </kbd>
  </a>
  <a href="https://www.mit.edu/" target="_blank">
    <kbd>
    <img src="assets/mit_logo_v1.jpg" alt="MIT Logo" height="40">
    </kbd>
  </a>
  <a href="https://www.gatech.edu/" target="_blank">
    <kbd>
    <img src="assets/gt_logo.png" alt="Georgia Tech Logo" style="height:40px; border-radius:50%;">
    </kbd>
  </a>
  <a href="https://www.tufts.edu/" target="_blank">
    <kbd>
    <img src="assets/tufts_logo.jpg" alt="Tufts Logo" style="height:40px; border-radius:50%;">
    </kbd>
  </a>
</p>

### _Interested in evaluating your model's cross-domain generalization, or collaborating on research? [Let's work together](https://tally.so/r/7RGXaZ?utm_source=multinet-codebase&utm_medium=github&utm_campaign=multinet-v2-multi-domain-projections)_

<p align="center">
  <img src="assets/multi_domain_outcomes_by_domain.png" alt="Per-maze outcomes for Claude Opus 5.5, GPT-6 Astra and Kimi K3 in the natural language, ASCII, JSON, 2D top-down and 3D first-person domains" width="100%">
  <br>
  <em>Claude Opus 5.5, GPT-6 Astra and Kimi K3 on the same 15 mazes, projected into five domains. Each cell is one maze; stars mark solves.</em>
</p>

## 📢 News

- 🌐 2026-12: MultiNet v2.0 First Multi-domain Projections - We project 15 mazes into five domains (natural language, ASCII, JSON, a 2D top-down image and a 3D first-person view) and evaluate Claude Opus 5.5, GPT-6 Astra and Kimi K3 on every maze in every domain. The models solve 132 of 135 episodes from text, but only 53 of 90 from images. Read our paper [here](https://multinet.ai/static/pdfs/MultiNet_v2.0_First_Multi-domain_Projections.pdf).
- 🔬 2026-10: MultiNet v2.0 Early Preview Addendum - We evaluate GPT-6 Astra and Claude Opus 5.5 on the same 50 2D mazes. Astra solves 11 and Opus 5.5 solves 7, including 14x14 mazes of 77 to 89 actions, and neither solves any of the 35 mazes with a switch. Read our technical report [here](https://www.fig.inc/blog/multinet-v2-preview-astra-opus/).
- 🏆 2026-09: Paper accepted at NeurIPS 2026! Our MultiNet v2.0 Early Preview work has been accepted at the VLM4RWD Workshop at NeurIPS 2026! Read our paper [here](https://arxiv.org/abs/2611.33162).
- 🌀 2026-08-26: MultiNet v2.0 Early Preview - We evaluate 3 frontier VLMs on 50 2D mazes to understand how, where, and why they break in an environment that requires exploration, planning, long-horizon action taking, and causal reasoning. Read our technical report [here](https://www.fig.inc/blog/multinet-v2-preview/).
- 🎓 2026-04-03: Paper accepted at CVPR 2026! Our work has been accepted at the [MMFM Workshop](https://mmfm-workshop.github.io/) at CVPR 2026! Read our paper [here](https://arxiv.org/abs/2512.11315).
- 🌟 2025-10-13: Multinet v1.0 - We release our most comprehensive benchmark yet - evaluating a SoTA VLM, VLA, and generalist model on a wide variety of multimodal understanding and action datasets. Read more [here](https://multinet.ai/static/pages/Multinetv1.html)
- 🏅 2025-06-10: Paper accepted at ICML 2025! Our paper detailing the Open-Source contributions of Multinet that benefit the AI community has been accepted at the [CodeML Workshop](https://codeml-workshop.github.io/codeml2025/) at ICML 2025! Read our paper [here](https://multinet.ai/static/pdfs/An%20Open-Source%20Software%20Toolkit%20&%20Benchmark%20Suite%20for%20the%20Evaluation%20and%20Adaptation%20of%20Multimodal%20Action%20Models.pdf).
- 🏆 2025-05-22: Multinet v0.2 - We systematically profile state-of-the-art VLAs and VLMs to understand how they perform in procedurally generated OOD game environments! Read more about our release [here](https://multinet.ai/static/pages/Multinetv02.html)
- 🎉 2024-11-08: We release the first version of MultiNet where we profiled SoTA VLMs and VLAs on real-world robotics tasks - Multinet v0.1! Check our [release page](https://multinet.ai/static/pages/Multinetv01.html) for more details.
- 🚀 2024-03-22: Introducing Multinet! A new generalist benchmark to evaluate Vision-Language & Action models. Learn more [here](https://multinet.ai)

## 🔍 The same maze, five domains

With MultiNet v2.0 we aim to build interactive environments that are proxies for real-world scenarios, while keeping the setup controllable, so that we can deterministically vary parameters in the environment and make it easier or harder for models to succeed.

The capabilities we aim to benchmark are long-horizon action taking and causal reasoning, which involve sub-capabilities such as planning, action execution, error recovery, visual object association, and much more. A maze with mechanisms brings all of these together, and it is projectable into multiple domains: the same maze can be re-rendered as text, as an image, or in 3D. Our Early Preview, presented at the VLM4RWD workshop at NeurIPS 2026, introduced this substrate as interactive 2D mazes.

In this release, MultiNet v2.0 First Multi-domain Projections, we ask a different question: does a model that solves a maze in one domain also solve it in another? We project 15 mazes into five domains. The maze layout, mechanisms, transition dynamics, goal and rules are identical in every domain; only the observation changes. **Frontier models turn out to be inconsistent: the same task, presented differently, produces very different performance.**

## 🧩 What we built

- **The environment:** 15 mazes on an 18×18 grid with dense corridors, built on [MiniGrid](https://github.com/Farama-Foundation/Minigrid), with an egocentric action space of 7 actions: turn left, turn right, move forward, pickup, drop, toggle, and done. The agent is told the goal and the actions, but not how any mechanism works; it has to find out by interacting.
- **Mechanisms:** every maze has two color-matched key-door pairs and a switch-gate. On top of that, the 15 mazes cover every non-empty combination of four added mechanisms: **portals** (step in, come out at the pair), **death tiles** (reset the maze but not the action count), **frozen tiles** (the next five actions do nothing but still cost a move) and **rotating tiles** (turn 90° every action and carry the agent where they point).
- **Five domain projections:** three text domains, **natural language** (coordinate-based text), **ASCII** and **JSON**, and two image domains, a **2D top-down** image of the whole maze after every action, and a **3D first-person** view rendered in [MuJoCo](https://github.com/google-deepmind/mujoco), with a top-down map of the maze's starting state shown once at the start.
- **A BFS oracle:** every maze has an executable shortest solution, found by breadth-first search over the full state (position, orientation, inventory, mechanism states and dynamic tiles). Optimal solutions range from 49 to 161 actions, and every trajectory can be compared with the shortest one, action by action.
- **An evaluation harness:** a config-driven episode runner (prompt assembly, strict action parsing, full interaction history, per-episode artifact logging, a step cap of 3× the BFS-optimal action count, and a watchdog that stops an episode after 30 actions without progress), model adapters behind one interface, mechanism-aware scoring, and the distributed run infrastructure that executed the evaluation across a fleet of VMs.

## 📊 A peek into the results

We evaluated **Claude Opus 5.5** (xhigh effort), **GPT-6 Astra** (xhigh reasoning effort) and **Kimi K3** (max reasoning effort) on all 15 mazes in all five domains: 225 episodes, zero-shot, with a 64k output-token cap per response.

<div align="center">
<table>
  <thead>
    <tr>
      <th>Domain</th>
      <th>Claude Opus 5.5</th>
      <th>GPT-6 Astra</th>
      <th>Kimi K3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>JSON</td>
      <td align="center">15 &middot; 1.06×</td>
      <td align="center">15 &middot; 1.03×</td>
      <td align="center">15 &middot; 1.09×</td>
    </tr>
    <tr>
      <td>ASCII</td>
      <td align="center">15 &middot; 1.08×</td>
      <td align="center">15 &middot; 1.12×</td>
      <td align="center">14 &middot; 1.09×</td>
    </tr>
    <tr>
      <td>Natural language (coordinates)</td>
      <td align="center">15 &middot; 1.09×</td>
      <td align="center">15 &middot; 1.14×</td>
      <td align="center">13 &middot; 1.19×</td>
    </tr>
    <tr>
      <td>2D top-down</td>
      <td align="center">11 &middot; 1.60×</td>
      <td align="center">12 &middot; 1.40×</td>
      <td align="center">0</td>
    </tr>
    <tr>
      <td>3D first-person</td>
      <td align="center">15 &middot; 1.44×</td>
      <td align="center">15 &middot; 1.10×</td>
      <td align="center">0</td>
    </tr>
  </tbody>
</table>
<em>Mazes solved out of 15 &middot; actions taken on the solved mazes, as a multiple of the BFS-optimal action count.</em>
</div>

**The three models solve 132 of 135 episodes (98%) from text, but only 53 of 90 (59%) from images.** Kimi K3 solves every maze from JSON and none from an image. Try the same mazes in all five domains [here](https://multinet.ai/#play-the-maze) and see how you fare!

- **The same score can hide very different runs.** In 3D, Opus 5.5 and Astra both solve all 15 mazes. Opus takes 1.44× the optimal actions to Astra's 1.10×, keeps only 5 of its 15 solves under a stricter stall limit (20 actions without a state change instead of 30) where Astra keeps all 15, and generates 12.76M output tokens to Astra's 0.61M. Kimi K3 generates 12.49M without solving a maze.
- **Reaching a mechanism is not the same as operating it.** In 3D, Astra toggles the switch within one or two actions of reaching it. Opus 5.5 walks off the switch on every route that uses it and toggles it 21 to 148 actions after first reaching it; the switch-gate phase accounts for 61% of its actions beyond the BFS optimum.
- **Seeing the whole maze does not make it easier.** Opus 5.5 and Astra solve more mazes from the 3D first-person view than from the 2D top-down image, which shows the complete maze after every action. The two domains differ in more than viewpoint, but an always-visible overhead view does not by itself guarantee better play.
- **Failures turn repetitive.** Kimi K3's image-domain episodes fill up with recurrent behavior: 178 bumps into walls in 2D, plus shuttling up and down corridors and riding rotating tiles.

<p align="center">
  <img src="assets/multi_domain_3d_same_score.png" alt="3D first-person domain: solves, action efficiency, stall-limit robustness and output tokens for each model" width="100%">
  <br>
  <em>3D first-person domain: identical solve counts, very different trajectories.</em>
</p>

<p align="center">
  <img src="assets/multi_domain_switch_activation.png" alt="Actions from first standing on the switch to the gate-opening toggle, in 2D and 3D" width="100%">
  <br>
  <em>Actions between first standing on the switch and toggling it, in 2D and 3D.</em>
</p>

For a deeper dive, read our [paper](https://multinet.ai/static/pdfs/MultiNet_v2.0_First_Multi-domain_Projections.pdf).

## 🚀 Quickstart

```bash
git clone --recurse-submodules https://github.com/ManifoldRG/MultiNet-v2.0.git
cd MultiNet-v2.0
# already cloned without submodules? run: git submodule update --init

conda create -n multinet-v2 python=3.10 && conda activate multinet-v2
# (or: python -m venv .venv && source .venv/bin/activate)
pip install -e ".[dev,visual,mujoco3d]"
```

The `ogbench` submodule holds the maze corpus. The 15 mazes of this release are listed in `gridworld/fixtures/manifest.mechanics_15.json`.

Mazes are declarative JSON task specifications. Load one, solve it with the BFS oracle, and project it into the text and 2D domains:

```python
from PIL import Image

from gridworld.task_spec import TaskSpecification
from gridworld.baselines import plan_bfs_path
from gridworld.backends.minigrid_backend import MiniGridBackend
from interface.renderer import render_initial_maze_text

# The maze with all four added mechanisms: portals, death, rotating and frozen tiles
spec = TaskSpecification.from_json(
    "ogbench/ogbench/procgen/maze_jsons/M10/18x18_dense_kr_sg_kb_portals_death_rotating_frozen_0.json"
)

plan = plan_bfs_path(spec)
print(len(plan.actions), plan.states_explored)  # 75 7428

for fmt in ("coords", "ascii", "json"):  # natural language, ASCII, JSON
    print(render_initial_maze_text(spec, observation_text_format=fmt))

backend = MiniGridBackend()  # 2D top-down
backend.configure(spec)
backend.reset(seed=0)
Image.fromarray(backend.render()).save("maze_2d.png")
```

Render all 15 mazes in 3D, from above and in first person:

```bash
python -m scripts.render_3d_mazes --manifest gridworld/fixtures/manifest.mechanics_15.json \
  --camera top_down --camera first_person --contact-sheet --out renders/
```

Or play them yourself (`[` / `]` steps through the mazes):

```bash
python play_task.py --manifest gridworld/fixtures/manifest.mechanics_15.json
python play_task.py --manifest gridworld/fixtures/manifest.mechanics_15.json --backend mujoco3d --camera first_person
```

### Run an evaluation

Every run is a run-config (models and settings) over a manifest (task list). A cheap smoke run with one Claude model on 3 small mazes checks the whole loop, from prompt assembly to scoring:

```bash
export ANTHROPIC_API_KEY=...
python -m scripts.run_pipeline \
  --run-config gridworld/fixtures/run_config.smoke_claude_sonnet.json \
  --manifest gridworld/fixtures/manifest.smoke_eval.json \
  --seeds 0 --difficulty-max-static-score 1000
```

The run-configs for this release are `run_config.mechanics_15_nl.json` (text), `run_config.mechanics_15_2d.json` (2D top-down) and `run_config.mechanics_15_3d.json` (3D first-person with the start map) in `gridworld/fixtures/`. For the ASCII and JSON domains, set `"observation_text_format"` to `"ascii"` or `"json"` in the text run-config's `experiment_config`. These runs call paid APIs (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `MOONSHOT_API_KEY`) and score every maze before the first model call, which takes tens of minutes per maze, so read the notes inside each run-config first:

```bash
python -m scripts.run_pipeline \
  --run-config gridworld/fixtures/run_config.mechanics_15_3d.json \
  --manifest gridworld/fixtures/manifest.mechanics_15.json \
  --seeds 0 --difficulty-max-static-score 8000
```

Artifacts land under `artifacts/runs/` (git-ignored). For fleet runs, scoring and evaluating your own model, see the [operator guide](./RUNME.md).

### Build your own maze

Copy a spec from `gridworld/tasks/` or the `ogbench` corpus, edit the layout and mechanisms, then validate it:

```python
from gridworld.task_spec import TaskSpecification
from gridworld.task_validator import compute_difficulty

spec = TaskSpecification.from_json("gridworld/tasks/tier3/key_switch_001.json")

report = compute_difficulty(spec)
print(report.is_beatable, report.optimal_steps, report.mechanism_count)
```

`compute_difficulty` runs the BFS oracle: if your maze is unsolvable, has a decorative mechanism, or has a distractor that can strand the agent, it will tell you.

## 📁 Repository structure

| Path | Contents |
|---|---|
| `gridworld/` | task specification, maze validator, BFS oracle, MiniGrid + MultiGrid backends |
| `gridworld/render3d/` | the MuJoCo 3D renderer: top-down and first-person cameras, start map |
| `gridworld/fixtures/` | manifests and run-configs, including those for this release |
| `interface/` | episode runner, prompt assembly, text observation formats, action parsing, model adapters |
| `prompting_experiments/` | every prompt template used in the protocol sweep |
| `scorer/` | static and runtime scoring, mechanism-aware progress |
| `demo/` | the playable maze demo |
| `scripts/` | evaluation pipeline entrypoints and run tooling |
| `deploy/` | distributed run infrastructure: VM fleet provisioning, teardown, and cost-safety rails |
| `ogbench/` | submodule: the maze corpus |

## 🗺️ MultiNet v2.0 Early Preview

The Early Preview of MultiNet v2.0 evaluated frontier VLMs on 50 interactive 2D mazes, attributing failures to navigation and to mechanism interaction. Read the [technical report](https://www.fig.inc/blog/multinet-v2-preview/), its [addendum](https://www.fig.inc/blog/multinet-v2-preview-astra-opus/) and the [paper](https://arxiv.org/abs/2611.33162).

## 📚 MultiNet v1.0

Our previous research with MultiNet v1.0 and earlier versions all live in the [MultiNet v1.0 repository](https://github.com/ManifoldRG/MultiNet): evaluations of VLMs, VLAs, and generalist models across a wide variety of domains such as robotics, multimodal understanding, game play, and tool-calling to understand their cross-domain generalization capabilities.

## 📜 Citation

Please cite this work as:

```
Guruprasad, P., Jain, A., Rivera, S., Lu, H., Njoroge, B. and Sikka, H. (2026) Frontier Vision-Language Models Behave Differently Across Domain Projections of the Same Interactive Environment. Available at: https://multinet.ai/static/pdfs/MultiNet_v2.0_First_Multi-domain_Projections.pdf
```

Or use the BibTeX citation:

```bibtex
@online{multinet_v2_multi_domain_projections_2026,
  title   = {Frontier Vision-Language Models Behave Differently Across Domain Projections of the Same Interactive Environment},
  author  = {Pranav Guruprasad and Arushi Jain and Sean Rivera and Helen Lu and Brayan Njoroge and Harshvardhan Sikka},
  year    = {2026},
  url     = {https://multinet.ai/static/pdfs/MultiNet_v2.0_First_Multi-domain_Projections.pdf},
  note    = {MultiNet v2.0 First Multi-domain Projections}
}
```

For the Early Preview:

```bibtex
@misc{guruprasad2026attributingagenticfailurereasoning,
  title         = {Attributing Agentic Failure in Reasoning Vision-Language Models with Interactive 2D Environments},
  author        = {Pranav Guruprasad and Sean Rivera and Helen Lu and Arushi Jain and Hangliang Ren and Harshvardhan Sikka},
  year          = {2026},
  eprint        = {2611.33162},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.33162}
}
```

## 🤝 Interested in evaluating your model's cross-domain generalization, or collaborating on research?

If you build environments, models or agents, or work on benchmarking and evaluation, we would love to hear from you - whether that means projecting your environment into different domains, evaluating your model on MultiNet v2.0, or working with us on what comes after.

<p align="center">
  <a href="https://tally.so/r/7RGXaZ?utm_source=multinet-codebase&amp;utm_medium=github&amp;utm_campaign=multinet-v2-multi-domain-projections">🧪 Let's work together</a>
  &nbsp;&nbsp;&middot;&nbsp;&nbsp;
  <a href="https://discord.gg/Rk4gAq5aYr">💬 Join the Discord</a>
</p>

Released under the [MIT License](./LICENSE).
