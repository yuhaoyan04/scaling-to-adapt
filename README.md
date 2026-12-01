<h1 align="center">Scaling to Adapt</h1>

<p align="center">
  <strong>Amortized In-Context Dynamics Adaptation in Visual World Models</strong><br>
  Yuhao Yan · Honghua Dong · Guo An · Zijing Wu · Qi Tian
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.38657"><img src="docs/assets/badge-arxiv.svg" height="32" alt="arXiv 2611.38657"></a>
  <a href="https://arxiv.org/pdf/2611.38657"><img src="docs/assets/badge-paper.svg" height="32" alt="Paper PDF"></a>
  <a href="#quickstart"><img src="docs/assets/badge-quickstart.svg" height="32" alt="Quickstart"></a>
  <a href="data/experiment_result/README.md"><img src="docs/assets/badge-results.svg" height="32" alt="Measured results"></a>
  <a href="#citation"><img src="docs/assets/badge-citation.svg" height="32" alt="BibTeX citation"></a>
</p>

[![Paper Figure 1. KeyDoor rotation and collision bounce combine into new dynamics. The plots show how prediction loss and accuracy change with pretraining compute for six context sizes.](paper/figures/figure1_adaptation.png)](paper/figures/figure1_adaptation.pdf)

<p align="center">
  <a href="#method">Method</a> · <a href="#results">Results</a> ·
  <a href="#environments">Environments</a> · <a href="#quickstart">Quickstart</a> ·
  <a href="#reproduce-the-paper">Reproduction</a>
</p>

## Method

A visual world model needs to infer how actions behave when the dynamics change.
During pretraining, the model learns across environments to use observed
transitions as context. Each record contains an RGB observation, an action, and
the next RGB observation. At test time, cross-attention connects a new query to
these records while the model weights stay frozen. A separate learned
goal-distance head scores imagined states for planning.

[![Paper Figure 2. Pretraining predicts a separate transition using context from the same environment. At deployment, a frozen model conditions on transitions from a new environment.](paper/figures/figure2_amortized.png)](paper/figures/figure2_amortized.pdf)

## Results

| Experiment | Finding |
| --- | --- |
| Unseen MechanismGrid rule pairs | Prediction accuracy rises from **31.6% to 69.3%** as context grows from 0 to 256 records. |
| MechanismGrid context controls | Matching dynamics on a different layout give **69.1%** prediction accuracy. Wrong dynamics on the same layout give **22.0%**. |
| PointMass gain transfer | Successor-frame retrieval rises from **11.7% to 32.9%**, averaged over two held-out actuator gains. |
| MechanismGrid and KeyDoor scaling | From the smallest to largest reported budget, the prediction accuracy gain from 256 records grows by **34.5 pp** in MechanismGrid and **75.7 pp** in KeyDoor. |
| MechanismGrid navigation | The learned planner's success-rate gain from context peaks at **45.9 pp** and is **26.6 pp** at the largest budget. |

The observed minimum training loss across model and data allocations follows
a decreasing power law over the fitted compute range in both grid environments.

![Prediction and navigation gains from 256 context records versus zero, across MechanismGrid and KeyDoor compute budgets.](docs/assets/context-gains.png)

Each point compares 256 versus zero context records using the same test queries
or navigation tasks and the same checkpoint. The sweep includes 14 MechanismGrid and
12 KeyDoor budgets. Navigation uses learned Scalar-CEM and varies across
budgets even when prediction improves. [Prediction data](data/experiment_result/tables/scaling_core/context_gain.csv) · [Navigation data](data/experiment_result/README.md#figures-c5-and-c6) · [Paper](https://arxiv.org/pdf/2611.38657)

## Environments

[![Three actual RGB transitions. An up command moves right under rotation in MechanismGrid, approaching a key collects it in KeyDoor, and a diagonal command is stretched horizontally in Continuous2D.](docs/assets/context-transitions.png)](paper/README.md#environment-transition-figures)

| Environment | Evaluation | Visual examples |
| --- | --- | --- |
| MechanismGrid | Held-out parameters and unseen combinations of grid movement rules | [RGB sequence](paper/figures/mg_rgb_transitions.png) · [Animation](paper/figures/mg_rgb_transitions.apng) |
| KeyDoor | One- and two-key maps with ordinary movement and held-out rule combinations | [RGB sequence](paper/figures/kd_continuous_rgb_transitions.png) |
| Continuous2D | Action scaling, drift, local rotation, and their combinations | [RGB sequence](paper/figures/c2d_remaining_rgb_transitions.png) · [Animation](paper/figures/c2d_remaining_rgb_transitions.apng) |
| PointMass and Reacher | Held-out actuator gains in RGB observations from `dm_control` | [RGB sequence](paper/figures/kd_continuous_rgb_transitions.png) |

[Figure gallery and generation commands](paper/README.md#environment-transition-figures)

## Quickstart

Use Python 3.10 or 3.11. The CPU example trains a small model and goal-distance
head, then evaluates prediction and learned navigation on one held-out
MechanismGrid environment. It creates its own data and weights.

```bash
git clone https://github.com/yuhaoyan04/scaling-to-adapt.git
cd scaling-to-adapt
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
bash scripts/smoke.sh
```

Look for `prediction.json` and `navigation.json` in the printed run directory
under `data/runs/`. [Simulator setup](docs/reproduction.md#install-and-run-the-small-example)

## Reproduce the paper

| Goal | Command | What you need |
| --- | --- | --- |
| Rebuild the plots, including Figures C.5 and C.6 | `bash scripts/rebuild_figures.sh` | Measurement tables included here |
| Find the settings and seeds for a study | `wm-icl recipes --study icl/mg_pairs` | Frozen configurations included here |
| Inspect the inputs for a recorded run | `wm-icl reproduce --id 25837ab28641014b5184 --inputs` | Command catalog included here |
| Replay the recorded evaluations | `wm-icl reproduce --id <id> --output <fresh-output> --device cuda:0 --execute` | Matching datasets, checkpoints, and manifests from the experiment archive |

The guide covers model and head training, context interventions, continuous
control, and the compute sweeps. It also gives the command that regenerates
the 320-environment MechanismGrid evaluation dataset byte for byte. Full replay
of paper runs requires access to the corresponding archived weights and RGB
arrays. [Reproduction guide](docs/reproduction.md) · [Replay checks](docs/reproducibility/replay_verification.json)

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/world_model_icl/`](src/world_model_icl/) | Environments, data generation, world model, training, navigation, and CLI |
| [`scripts/`](scripts/) | CPU example and one-command figure rebuild |
| [`data/experiment_result/`](data/experiment_result/) | Frozen recipes, measurement tables, and episode summaries |
| [`paper/`](paper/) | Figure gallery, plot inputs, table sources, and renderers |
| [`docs/`](docs/) | Reproduction instructions, command catalog, and artifact hashes |
| [`tests/`](tests/) | Dataset, model, release, and scaling-result checks |

```bash
wm-icl verify
python -m pytest -q
```

## Citation

```bibtex
@misc{yan2026scaling,
  title         = {{Scaling to Adapt}: Amortized In-Context Dynamics Adaptation in Visual World Models},
  author        = {Yan, Yuhao and Dong, Honghua and An, Guo and Wu, Zijing and Tian, Qi},
  year          = {2026},
  eprint        = {2611.38657},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.38657}
}
```
