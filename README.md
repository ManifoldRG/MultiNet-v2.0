<p align="center">
  <kbd>
  <img src="assets/multinet_logo.png" alt="MultiNet Logo" style="height:200px; border-radius:50%;">
  <h1 align="center" style="display: inline-block; vertical-align: middle; margin-left: 20px;">MultiNet v2.0: Frontier Reasoning Agents Are Inconsistent Across Multi-Domain Mazes</h1>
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
  <img src="assets/multi_domain_reels.gif" alt="GPT-6 Astra, Claude Opus 5.5 and Kimi K3 (columns) playing the same maze in the coordinates, 2D image and 3D view domains (rows)" width="100%">
</p>

## 📢 News

- 🌐 2026-12: MultiNet v2.0 First Multi-domain Projections - We project 15 mazes into five domains (natural language, ASCII, JSON, 2D top-down and 3D first-person) and evaluate Claude Opus 5.5, GPT-6 Astra and Kimi K3 on every maze in every domain. The models solve 98% of episodes in text, but only 59% in images. Read our paper [here](https://multinet.ai/static/pdfs/MultiNet_v2.0_First_Multi-domain_Projections.pdf).
- 🔬 2026-10: MultiNet v2.0 Early Preview Addendum - We evaluate GPT-6 Astra and Claude Opus 5.5 on the same 50 2D mazes. Astra solves 11 and Opus 5.5 solves 7, including 14x14 mazes of 77 to 89 actions, and neither solves any of the 35 mazes with a switch. Read our technical report [here](https://www.fig.inc/blog/multinet-v2-preview-astra-opus/).
- 🏆 2026-09: Paper accepted at NeurIPS 2026! Our early preview of the MultiNet v2.0 benchmark has been accepted at the VLM4RWD Workshop at NeurIPS 2026! Read our paper [here](https://arxiv.org/abs/2611.33162).
- 🌀 2026-08-26: MultiNet v2.0 Early Preview - We evaluate 3 frontier VLMs on 50 2D mazes to understand how, where, and why they break in an environment that requires exploration, planning, long-horizon action taking, and causal reasoning. Read our technical report [here](https://www.fig.inc/blog/multinet-v2-preview/).
- 🎓 2026-04-03: Paper accepted at CVPR 2026! Our work has been accepted at the [MMFM Workshop](https://mmfm-workshop.github.io/) at CVPR 2026! Read our paper [here](https://arxiv.org/abs/2512.11315).
- 🌟 2025-10-13: Multinet v1.0 - We release our most comprehensive benchmark yet - evaluating a SoTA VLM, VLA, and generalist model on a wide variety of multimodal understanding and action datasets. Read more [here](https://multinet.ai/static/pages/Multinetv1.html)
- 🏅 2025-06-10: Paper accepted at ICML 2025! Our paper detailing the Open-Source contributions of Multinet that benefit the AI community has been accepted at the [CodeML Workshop](https://codeml-workshop.github.io/codeml2025/) at ICML 2025! Read our paper [here](https://multinet.ai/static/pdfs/An%20Open-Source%20Software%20Toolkit%20&%20Benchmark%20Suite%20for%20the%20Evaluation%20and%20Adaptation%20of%20Multimodal%20Action%20Models.pdf).
- 🏆 2025-05-22: Multinet v0.2 - We systematically profile state-of-the-art VLAs and VLMs to understand how they perform in procedurally generated OOD game environments! Read more about our release [here](https://multinet.ai/static/pages/Multinetv02.html)
- 🎉 2024-11-08: We release the first version of MultiNet where we profiled SoTA VLMs and VLAs on real-world robotics tasks - Multinet v0.1! Check our [release page](https://multinet.ai/static/pages/Multinetv01.html) for more details.
- 🚀 2024-03-22: Introducing Multinet! A new generalist benchmark to evaluate Vision-Language & Action models. Learn more [here](https://multinet.ai)

## 🔍 Multi-domain maze projections

Frontier VLMs are inconsistent in performance when the same underlying task is presented in different representations. To measure this, we project 15 interactive mazes into five domains: **natural language, ASCII, JSON, 2D top-down and 3D first-person**. The maze structure, mechanisms, transition dynamics, goal and rules are identical in every domain; only the mode of observation changes. When a model solves a maze in one domain and fails it in another, the gap comes from the representation, not the task, which makes this a direct test of **cross-domain generalization**.

This release builds on our [early preview](https://www.fig.inc/blog/multinet-v2-preview/) of MultiNet v2.0, which introduced interactive 2D mazes with mechanisms. Next, we will release a frontier version of the benchmark with harder mazes (irreversible choices, planning dependencies and time-dependent tiles), the first step towards our multi-domain projection framework: a collection of environments projected into new domains to quantify how well frontier models generalize across them.

## 🧩 What we built

- **The environment:** 15 mazes on an 18×18 grid with dense corridors, built on [MiniGrid](https://github.com/Farama-Foundation/Minigrid), with an egocentric action space of 7 actions: turn left, turn right, move forward, pickup, drop, toggle, and done. The agent is told the goal and the actions, but not how any mechanism works; it has to find out by interacting.
- **Mechanisms:** every maze has two color-matched key-door pairs and a switch-gate. On top of that, the 15 mazes cover every non-empty combination of four added mechanisms: **portals** (step in, come out at the pair), **death tiles** (reset the maze but not the action count), **frozen tiles** (the next five actions do nothing but still cost a move) and **rotating tiles** (turn 90° every action and carry the agent where they point).
- **Five domain projections:** three text domains, **natural language** (coordinate-based text), **ASCII** and **JSON**, and two image domains, a **2D top-down** image of the whole maze after every action, and a **3D first-person** view rendered in [MuJoCo](https://github.com/google-deepmind/mujoco), with a top-down map of the maze's starting state shown once at the start.
- **A BFS oracle:** every maze has an executable shortest solution, found by breadth-first search over the full state (position, orientation, inventory, mechanism states and dynamic tiles). Optimal solutions range from 49 to 161 actions, and every trajectory can be compared with the shortest one, action by action.
- **An evaluation harness:** a config-driven episode runner (prompt assembly, strict action parsing, full interaction history, per-episode artifact logging, a step cap of 3× the BFS-optimal action count, and a watchdog that stops an episode after 30 actions without progress), model adapters behind one interface, mechanism-aware scoring, and the distributed run infrastructure that executed the evaluation across a fleet of VMs.

## 📊 A peek into the results

We evaluated **Claude Opus 5.5**, **GPT-6 Astra** and **Kimi K3** zero-shot on all 15 mazes in all five domains (225 episodes).

- **Performance:** the three models solve **98% of episodes in text (132/135), but only 59% in images (53/90)**. Opus 5.5 and Astra solve every maze in every text domain and in 3D, but 11 and 12 of 15 in 2D. Kimi K3 solves 13-15 of 15 in each text domain and none in either image domain.
- **Efficiency:** equal solve rates can hide very different runs. In 3D, Opus 5.5 and Astra both solve 15/15, but Astra uses 1.10× the BFS-optimal number of actions and 0.61M output tokens, while Opus uses 1.44× and 12.76M tokens, about 21× more. Under a stricter stall limit (20 actions without a state change instead of 30), Opus keeps 5 of its 15 solves and Astra keeps all 15.

<p align="center">
  <img src="assets/multi_domain_outcomes_by_domain.png" alt="Per-maze outcomes for Claude Opus 5.5, GPT-6 Astra and Kimi K3 in the natural language, ASCII, JSON, 2D top-down and 3D first-person domains" width="100%">
</p>

<p align="center">
  <img src="assets/multi_domain_3d_same_score.png" alt="3D first-person domain: solves, action efficiency, stall-limit robustness and output tokens for each model" width="100%">
</p>

Play the same maze in all five domains [on our website](https://multinet.ai/#play-the-maze), and read the [paper](https://multinet.ai/static/pdfs/MultiNet_v2.0_First_Multi-domain_Projections.pdf) for the full analysis.

## 🚀 Quickstart

```bash
git clone https://github.com/ManifoldRG/MultiNet-v2.0.git
cd MultiNet-v2.0

conda create -n multinet-v2 python=3.10 && conda activate multinet-v2
# (or: python -m venv .venv && source .venv/bin/activate)
pip install -e ".[dev,visual,mujoco3d]"
```

Mazes are declarative JSON task specifications. Load an example maze, validate it with the BFS oracle, and project it into the text and 2D domains:

```python
from PIL import Image

from gridworld.task_spec import TaskSpecification
from gridworld.task_validator import compute_difficulty
from gridworld.backends.minigrid_backend import MiniGridBackend
from interface.renderer import render_initial_maze_text

spec = TaskSpecification.from_json("gridworld/tasks/tier3/key_switch_001.json")

report = compute_difficulty(spec)
print(report.is_beatable, report.optimal_steps, report.mechanism_count)  # True 30 4

for fmt in ("coords", "ascii", "json"):  # natural language, ASCII, JSON
    print(render_initial_maze_text(spec, observation_text_format=fmt))

backend = MiniGridBackend()  # 2D top-down
backend.configure(spec)
backend.reset(seed=0)
Image.fromarray(backend.render()).save("maze_2d.png")
```

Render the same maze in 3D, from above and in first person:

```bash
python -m scripts.render_3d_mazes --mazes gridworld/tasks/tier3/key_switch_001.json \
  --camera top_down --camera first_person --out renders/
```

To build your own maze, copy a spec from `gridworld/tasks/`, edit the layout and mechanisms, and run it through `compute_difficulty`: if your maze is unsolvable, has a decorative mechanism, or has a distractor that can strand the agent, it will tell you.

## 📁 Repository structure

| Path | Contents |
|---|---|
| `gridworld/` | task specification, maze validator, BFS oracle, environment runner |
| `gridworld/backends/` | environment backends: MiniGrid (2D top-down), MultiGrid and MuJoCo (3D first-person) |
| `gridworld/render3d/` | MuJoCo 3D renderer: first-person and top-down cameras, start map |
| `interface/renderer.py`, `interface/observation.py` | text domain projections: natural language (coordinates), ASCII and JSON observations |
| `interface/` | episode runner, prompt assembly, action parsing, progress watchdog, episode logging |
| `interface/agents/` | model adapters (Anthropic, OpenAI, Moonshot, Qwen) and batch APIs |
| `cross_domain/` | domain adapter interface for mapping one task specification to multiple domains |
| `prompting_experiments/` | every prompt template used in the protocol sweep |
| `scorer/` | static and runtime scoring, mechanism-aware progress |
| `pipeline/` | episode metrics and run reports |
| `scripts/` | evaluation pipeline entrypoints, 3D rendering and run tooling |
| `demo/` | the playable maze demo embedded on the website |
| `deploy/` | distributed run infrastructure: VM fleet provisioning, teardown, and cost-safety rails |
| `tests/` | unit and integration tests |

## 📚 MultiNet v1.0

Our previous research with MultiNet v1.0 and earlier versions all live in the [MultiNet v1.0 repository](https://github.com/ManifoldRG/MultiNet): evaluations of VLMs, VLAs, and generalist models across a wide variety of domains such as robotics, multimodal understanding, game play, and tool-calling to understand their cross-domain generalization capabilities.

## 🤝 Interested in evaluating your model's cross-domain generalization, or collaborating on research?

If you build environments, models or agents, or work on benchmarking and evaluation, we would love to hear from you - whether that means projecting your environment into different domains, evaluating your model on MultiNet v2.0, or working with us on what comes after.

<p align="center">
  <a href="https://tally.so/r/7RGXaZ?utm_source=multinet-codebase&amp;utm_medium=github&amp;utm_campaign=multinet-v2-multi-domain-projections">🧪 Let's work together</a>
  &nbsp;&nbsp;&middot;&nbsp;&nbsp;
  <a href="https://discord.gg/Rk4gAq5aYr">💬 Join the Discord</a>
</p>

Released under the [MIT License](./LICENSE).
