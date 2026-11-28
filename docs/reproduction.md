# Reproducing Scaling to Adapt

## Install and run the small example

Use Python 3.10 or 3.11 in an isolated environment and install from this checkout.
The training code uses PyTorch 2.2. A CUDA device is recommended for the paper-scale runs.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
wm-icl verify
bash scripts/smoke.sh
```

The smoke script generates a small MechanismGrid dataset, trains a world model and a
distance head, and runs prediction and learned-CEM navigation on one held-out
environment at two context sizes. It runs on CPU by default. Pass a device such
as `cuda:0` to use a GPU. Each run writes to a fresh folder under `data/runs/`.

For the PointMass and Reacher experiments, install the simulator dependencies
and select a renderer. EGL requires a compatible graphics driver. OSMesa is
an alternative on machines with the software renderer installed.

```bash
python -m pip install -e '.[public-control]'
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

## Find the recipe for a paper experiment

| Paper section | Study filter | What the experiment varies |
| --- | --- | --- |
| MG generalization | `icl/mg_pairs`, `icl/mg_parameter`, `icl/mg_high_order` | Familiar and unseen pairs, held-out values, and three- to five-rule combinations |
| KeyDoor generalization | `icl/kd` | One or two keys, and ordinary motion or held-out combinations |
| Continuous2D | `icl/c2d_parameter`, `icl/c2d_composition` | Unseen action scales, drifts, and rotations, or combinations of them |
| Native continuous control | `icl/pointmass`, `icl/reacher` | Held-out actuator gains with a two-frame observation |
| Context interventions | `icl/mg_parameter` | Compare intact records with cyclic shifts of the actions or successor images using the same queries |
| Compute and model–data allocation | `scaling/MG`, `scaling/KD` | Model size and training-query count within a fixed compute budget |
| Prediction at the selected models | `scaling/strict_minimum_accuracy` | All three splits and ten context sizes |
| Training dynamics | `scaling/training_dynamics` | Matched model sizes with SIGReg weights 0.09 and 0.01 |

`wm-icl recipes` shows the experiment ID, seed, checkpoint hash and frozen
configuration. The command index also records the evaluation split, planner,
head and context flags where applicable. Use the recorded command for the
specific run you want to reproduce. The CLI uses the original split names in
those commands. In the paper, val corresponds to `validation`, and the
retrospectively analyzed scaling test split corresponds to `development`.

```bash
wm-icl recipes --study icl/mg_pairs
wm-icl commands --study icl/mg_pairs --module train_world_model
wm-icl commands --study icl/mg_pairs --module evaluate_prediction
wm-icl commands --study icl/mg_pairs --module evaluate_navigation
wm-icl commands --study scaling/MG --module train_world_model
wm-icl commands --study scaling/MG --module evaluate_navigation
```

## Train and evaluate

1. **Generate transitions.** Use `wm-icl generate` with the frozen
   configuration, data-owning experiment ID and split recorded for your run.
   Generate train, validation and the registered evaluation split separately.
   Each query or context transition contains a before image, action and after
   image. Preserve the order of context prefixes and the split's map seeds.
2. **Train the world model.** Inspect the recorded `train_world_model` command
   and supply the matching train and validation data. MG and Continuous2D use
   next-latent MSE and SIGReg. KeyDoor adds the recorded supervised loss from
   the successor RGB. PointMass and Reacher use their two-step objective.
3. **Measure prediction.** Run the matching `evaluate_prediction` command at
   the registered context sizes. Use the same test queries at each context
   size. For the MG action- and successor-shift tests, use the recorded
   intervention command and keep the model, queries and tasks fixed.
4. **Measure control.** Run the source-only `train_distance_head` command with
   the WM frozen, then use the registered `evaluate_navigation` command.
   Scalar-CEM uses the trained head. Oracle-CEM and Oracle-greedy decode the
   WM predictions and score them with evaluator-owned distances. Continuous
   experiments use Scalar-CEM. The online variants start at the recorded
   initial context sizes and append observed transitions.
5. **Run the scaling comparisons.** Use the recorded MG and KD model/data
   allocations and their FLOP accounting. Select the minimum terminal training
   loss at each budget before evaluating test scores. The paper displays 14 MG
   and 12 KD budgets. Figures C.5 and C.6 use ten fixed context lengths for
   each of the three discrete planners. The MG comparison uses 320 paired test
   tasks and a 60-action budget per task. Keep the reported prediction,
   navigation and auxiliary confirmation studies separate.

## Replay a recorded command

`reproduce` first prints the command so you can inspect the exact input paths.
For example, the following command displays an MG-pair prediction evaluation.

```bash
wm-icl reproduce --id 25837ab28641014b5184 \
    --output data/runs/mg-pair-prediction.json --device cuda:0
```

To replay it, restore the matching datasets, checkpoints and any companion
manifests at the displayed paths, verify the inputs with `wm-icl verify --deep`,
then run the command with `--execute`. The repository includes configurations
and command metadata. The recorded RGB arrays and weights are separate inputs.
A fresh run or a different hardware stack can produce different checkpoints.
The smoke example exercises the pipeline without those files.
