# Reproducing Scaling to Adapt

| Available inputs | Workflow |
| --- | --- |
| This checkout | Run the small end-to-end example or rebuild plots from the included measurements. |
| This checkout and simulator dependencies | Regenerate the recorded RGB splits from the frozen configurations and seeds. |
| This checkout and the matching experiment archive | Replay evaluation using the original weights, inputs and data manifests. |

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
an alternative on machines with the software renderer installed. Recipes
that use the frozen ResNet-18 backbone also use the standard Torchvision
ImageNet weights.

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

Run the examples from the repository root. By default, `wm-icl reproduce`
prints the exact command with the recorded configuration, inputs and flags.
The examples below cover individual jobs. Use the study filters above to find
the other seeds, budgets, context sizes, and planners in each experiment. The
archived evaluation registrations are bound separately from the training
recipes so the original context interventions and numerical settings follow
each command. [Evaluation configuration bindings](reproducibility/evaluation_bindings.json.gz)

### Recorded replay examples

| Experiment | What the example runs |
| --- | --- |
| MechanismGrid | Test prediction on rule pairs and a held-out repeat value, plus test navigation with three combined rules |
| KeyDoor | Test navigation with one key and held-out combinations of motion rules |
| Continuous2D | Test navigation with a held-out drift or a held-out two-rule combination |
| PointMass and Reacher | Test navigation under held-out actuator gains |
| Context intervention | Test prediction after cyclically shifting actions across otherwise unchanged context records |
| Compute sweeps | One pretraining allocation for each environment, one MG test prediction case, and one KD test navigation evaluation |

```bash
preview_run() {
    wm-icl reproduce --id "$1" --output "data/runs/$2" --device cuda:0
}

# MechanismGrid and KeyDoor
preview_run 25837ab28641014b5184 mg-pair-prediction.json
preview_run 5869b8a5b6d5f53f56aa mg-repeat-prediction.json
preview_run 58dc90f38101ffa6851e mg-three-rule-navigation.json
preview_run b51c2f6167ce0c0e046c kd-one-key-navigation.json

# Continuous2D, PointMass, and Reacher
preview_run 9a0483dd6b15489c6a3a c2d-drift-navigation.json
preview_run 51955139ce70dcc62574 c2d-pair-navigation.json
preview_run 57ccf9ff03aab58e8ba9 pointmass-navigation.json
preview_run d1319ea99683d1160c05 reacher-navigation.json

# Context interventions and compute sweeps
preview_run c3f953c59d6bc5775980 mg-shifted-action-prediction.json
preview_run 4eb83fe02a3f7b0d7720 scaling-mg-wm
preview_run 314859939aa34f3267c9 scaling-kd-wm
preview_run b567b91714c9794eaae3 scaling-mg-test-accuracy
preview_run d15506774bcf81e2abb0 scaling-kd-test-navigation.json
```

### Restore the inputs and execute

The repository includes the frozen configurations, command catalog and
measured figure inputs. Full replays also need the original transition arrays
and, for evaluation, the matching model checkpoint and any distance head.
Use `--inputs` to list explicit command inputs, including mapped dataset arrays
and checkpoint or dataset manifests. It reports relative paths, availability,
byte counts, and recorded digests. Restore the missing files from the matching
experiment archive. Diagnostic registrations may also refer to additional
archived inputs. [Binary artifact manifest](reproducibility/binary_objects.json.gz)

Use `wm-icl verify` for the source checkout and `wm-icl verify --deep` when
you have restored the complete archive.

Training from the registered recipe can produce different weights on a
different hardware stack. To reproduce plots from the retained measurements,
run `bash scripts/rebuild_figures.sh`.

### Verified MechanismGrid replay

This run evaluates one archived world model on 320 environments with unseen
rule pairs, at 0, 64, and 256 context records. It uses 20,480 prediction
queries per context size. The following steps regenerate its test dataset
and run the original evaluation on CPU.

```bash
mkdir -p data/runs
run_dir=$(mktemp -d data/runs/mg-pair-replay.XXXXXX)
wm-icl generate \
    --config data/experiment_result/protocols/recipe_6f04ca0992a54aa7.json.gz \
    --experiment-id FINAL_MG_singles --split final --storage npz \
    --jobs 4 --output "$run_dir/final.npz"
sha256sum "$run_dir/final.npz"
wm-icl reproduce --id 25837ab28641014b5184 --inputs
```

Compare the regenerated dataset digest with the `final.npz` entry from
`--inputs`. The release check matched the archived dataset byte for byte.
Restore the checkpoint and its manifest from the archive. The dataset and
its generated manifest can be copied to the recorded input location for
this run. Then execute the registered evaluation into the fresh run folder.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 wm-icl reproduce \
    --id 25837ab28641014b5184 --output "$run_dir/prediction.json" \
    --device cpu --execute
```

Read `summary` in the resulting JSON for the per-context accuracy and
prediction MSE. The paper aggregates results across seeds. CPU and GPU
evaluation can differ slightly near a nearest-neighbor tie.
[Release replay checks](reproducibility/replay_verification.json)
