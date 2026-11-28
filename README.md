# Scaling to Adapt

**Amortized In-Context Dynamics Adaptation in Visual World Models**

Yuhao Yan, Honghua Dong, Guo An, Zijing Wu, and Qi Tian

[Paper repository (private)](https://github.com/qun-team/wm-icl-clean) · [Reproduction guide](docs/reproduction.md) · [Citation](#citation)

## Overview

Can a visual world model adapt to an unseen rule without changing its weights?
We pretrain a predictor to use observed RGB transitions as context. At test
time the frozen model attends to the before image, action and after image of
each record to predict the outcome of a new action. For goal-directed control,
a learned distance head scores the states predicted by the frozen model.

![Figure 2 of the paper. Left, pretraining across environments with context and separate query transitions. Right, a frozen model predicts a new transition using context from the test environment.](assets/method.png)

## Environments

| Environment | Held-out dynamics |
| --- | --- |
| MechanismGrid | Movement parameters and new combinations of familiar grid rules |
| KeyDoor | Movement rules on maps with one or two keys and matching doors |
| Continuous2D | Action scaling, drift, and local rotation, separately or in combination |
| PointMass and Reacher | Actuator gains in RGB observations from dm_control |

## Findings

- With the same test queries, context improves prediction on unseen mechanism
  combinations and held-out parameters. Pairing each action with the correct
  before and after images matters.
- Across the tested compute ranges, minimum training loss in MechanismGrid and
  KeyDoor is well described by a decreasing power law. From the smallest to
  the largest included budget, the accuracy gain from 256 context records
  grows by 34.5 percentage points in MechanismGrid and 75.7 in KeyDoor.
- Prediction gains and navigation success can diverge at larger budgets. The
  discrete oracle planners diagnose how much decoding and distance scoring
  can affect navigation. Continuous studies test transfer; the compute-scaling
  results are from the two discrete environments.

## Quick start

Use Python 3.10 or 3.11 and install in an isolated environment from the
repository root.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
wm-icl verify
bash scripts/smoke.sh
```

The small CPU example runs data generation, world-model training, distance-head
training, prediction and learned-CEM navigation. It needs no downloads after
installation and writes its outputs under `data/runs/`. For paper-scale runs,
use the matching frozen configuration and data inputs. The simulator
dependencies and the commands for ICL, context interventions, scaling and
navigation are listed in the [reproduction guide](docs/reproduction.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/world_model_icl/` | Environments, model, objectives, evaluation, and planners |
| `scripts/smoke.sh` | Small end-to-end example |
| `data/experiment_result/protocols/` | Frozen configurations and recipe index |
| `docs/reproducibility/` | Recorded command metadata and expected replay inputs |
| `assets/method.png` | The paper's main method diagram |

## Citation

```bibtex
@unpublished{yan2026scaling,
  title = {{Scaling to Adapt}: Amortized In-Context Dynamics Adaptation in Visual World Models},
  author = {Yuhao Yan and Honghua Dong and Guo An and Zijing Wu and Qi Tian},
  year = {2026},
  note = {Preprint manuscript},
  url = {https://github.com/qun-team/wm-icl-clean}
}
```
