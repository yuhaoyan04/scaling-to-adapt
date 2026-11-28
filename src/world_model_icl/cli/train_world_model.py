#!/usr/bin/env python3
"""Train the single registered context-conditioned latent world model."""
from __future__ import annotations

import argparse
import hashlib
from contextlib import contextmanager
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch

from world_model_icl.paths import project_root, ensure_writable_output

ROOT = project_root()

from world_model_icl import (  # noqa: E402
    GenericLatentWorldModel,
    GenericLatentWorldModelConfig,
    KeyDoorPublicStateAuxiliary,
    MechanismGridPublicPositionAuxiliary,
    SIGReg,
    generic_latent_world_model_loss, generic_latent_world_model_rollout_loss,
)
from world_model_icl.data import (  # noqa: E402
    WithoutReplacementTransitionSampler,
    validate_dataset_partitions,
    allowed_training_seeds,
    file_sha256,
    experiment_data_spec, experiment_model_spec, experiment_training_spec,
    world_model_data_source_experiment,
    load_config,
    load_dataset,
    manifest_matches_setting,
    permute_action_vocabulary_per_task_group,
    sample_transition_batch, sample_transition_sequence_batch,
    sample_training_context_count,
    setting_sha256, world_model_setting_sha256,
)
from world_model_icl.compute import ordered_training_context_counts, compute_schedule, scheduled_learning_rate, execution_metadata, configure_execution, configure_module_execution  # noqa: E402
from world_model_icl.checkpoint import save_endpoint_training_auxiliary  # noqa: E402


def allowed_dataset_experiment_ids(config: dict, experiment_id: str) -> set[str]:
    """Accept any registered study ID that resolves to the same raw arrays."""
    source = world_model_data_source_experiment(config, experiment_id)
    candidates = {
        experiment_id, source,
        *config.get("model_studies", {}),
        *config.get("training_studies", {}),
    }
    return {
        candidate for candidate in candidates
        if world_model_data_source_experiment(config, candidate) == source
    }


def loss_options(training: dict, auxiliary) -> dict:
    options = {
        "sigreg_weight": training["sigreg_weight"],
        "prediction_target_gradient": training.get(
            "prediction_target_gradient", "joint",
        ),
    }
    if auxiliary is not None:
        auxiliary_spec = (
            training.get("keydoor_auxiliary")
            or training.get("mechanism_grid_position_auxiliary")
        )
        options.update(
            public_state_auxiliary=auxiliary,
            public_state_auxiliary_weight=auxiliary_spec["weight"],
        )
    return options


def sample_world_model_batch(
    arrays, training, count, rng, device, query_segments=1,
):
    """Use ordinary one-step batches unless a named rollout study requests more."""
    horizon = int(training.get("rollout_horizon", 1))
    sequence_horizon = int(training.get("query_sequence_horizon", horizon))
    if sequence_horizon < horizon:
        raise ValueError('query sequence must cover the recursive objective')
    if sequence_horizon == 1:
        return sample_transition_batch(
            arrays, training["batch_size"], count, rng, device,
            task_groups=training["task_groups_per_batch"],
        )
    batch = sample_transition_sequence_batch(
        arrays, training["batch_size"], count, sequence_horizon, rng, device,
        task_groups=training["task_groups_per_batch"],
        query_segments=query_segments,
    )
    if horizon == 1:
        current, actions, successors, *context = batch
        return current, actions[:, 0], successors[:, 0], *context
    return batch


def world_model_objective(model, batch, sigreg, training, auxiliary):
    """Dispatch the registered one-step objective or one named rollout ablation."""
    horizon = int(training.get("rollout_horizon", 1))
    if horizon == 1:
        return generic_latent_world_model_loss(
            model, *batch, sigreg, **loss_options(training, auxiliary),
        )
    return generic_latent_world_model_rollout_loss(
        model, *batch, sigreg, sigreg_weight=training["sigreg_weight"],
        rollout_discount=float(training.get("rollout_discount", 1.0)),
        prediction_target_gradient=training.get(
            "prediction_target_gradient", "joint",
        ),
        prediction_sigreg_weight=float(
            training.get("prediction_sigreg_weight", 0.0),
        ),
        **({
            "public_state_auxiliary": auxiliary,
            "public_state_auxiliary_weight": (
                training.get("keydoor_auxiliary")
                or training.get("mechanism_grid_position_auxiliary")
            )["weight"],
        } if auxiliary is not None else {}),
    )


def build_training_auxiliary(model, training, experiment, device):
    """Construct the registered source-only decoder for training and FLOP profiling."""
    auxiliary_spec = (
        training.get("keydoor_auxiliary")
        or training.get("mechanism_grid_position_auxiliary")
    )
    auxiliary = None
    if training.get("keydoor_auxiliary") is not None:
        auxiliary = KeyDoorPublicStateAuxiliary(
            model.config.latent_dim,
            int(experiment["num_keys"]),
            position_weight=auxiliary_spec["position_weight"],
            inventory_weight=auxiliary_spec["inventory_weight"],
            key_location_weight=auxiliary_spec["key_location_weight"],
        ).to(device)
    elif auxiliary_spec is not None:
        auxiliary = MechanismGridPublicPositionAuxiliary(
            model.config.latent_dim, tuple(experiment["logical_grid_size"]),
        ).to(device)
    return auxiliary


def build_sigreg(training: dict, latent_dim: int) -> SIGReg:
    """Build the registered collapse regularizer without hidden constants."""
    projection = training.get("sigreg_projection")
    if projection is None:
        return SIGReg()
    if projection.get("policy") != "fixed_deterministic":
        raise ValueError("unsupported SIGReg projection policy")
    return SIGReg(
        latent_dim=latent_dim,
        projection_seed=int(projection["seed"]),
    )


def training_random_streams(
    seed: int, training: dict,
) -> tuple[np.random.Generator, np.random.Generator]:
    """Return sampling and action-relabeling streams for one WM run.

    Historical action-permutation development runs used the sampling stream
    for both purposes.  The registered independent policy leaves every K,
    environment and query draw unchanged when action relabeling is enabled.
    """
    sampling = np.random.default_rng(seed)
    policy = training.get(
        "action_vocabulary_permutation_rng", "shared_training_stream",
    )
    if policy == "shared_training_stream":
        return sampling, sampling
    if policy == "independent":
        permutation = np.random.default_rng(
            np.random.SeedSequence([int(seed), 0x41504354]),
        )
        return sampling, permutation
    raise ValueError("unsupported action-vocabulary permutation RNG policy")


@contextmanager
def validation_torch_random_stream(
    seed: int, training: dict, device: torch.device,
):
    """Optionally keep validation randomness out of the training RNG stream."""
    policy = training.get("validation_torch_rng", "shared_training_stream")
    if policy == "shared_training_stream":
        yield
        return
    if policy != "isolated_deterministic":
        raise ValueError("unsupported validation Torch RNG policy")
    devices = []
    if device.type == "cuda":
        devices = [
            torch.cuda.current_device()
            if device.index is None else int(device.index)
        ]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


@torch.inference_mode()
def validate(
    model, sigreg, auxiliary, arrays, training, device, seed,
    query_segments=1,
):
    model.eval()
    if auxiliary is not None:
        auxiliary.eval()
    count_policy = training.get(
        "validation_context_count_sampling", "registered",
    )
    if count_policy == "registered":
        scheduled_counts = [
            int(count)
            for count in training["context_counts"]
            for _ in range(training["validation_batches_per_k"])
        ]
        pairing = training.get("validation_query_pairing", "independent")
        if pairing == "identical_across_k":
            batch_rngs = {
                int(count): np.random.default_rng(seed)
                for count in training["context_counts"]
            }
        elif pairing == "independent":
            batch_rngs = {
                int(count): np.random.default_rng(seed + int(count) * 1009)
                for count in training["context_counts"]
            }
        else:
            raise ValueError("unsupported validation query pairing policy")
        permutation_rngs = {
            int(count): np.random.default_rng(
                np.random.SeedSequence([int(seed), int(count), 0x56414C]),
            ) for count in training["context_counts"]
        }
    elif count_policy == "match_training":
        if training.get("context_count_sampling", "registered") != "uniform_integer":
            raise ValueError("matched validation K requires uniform-integer training K")
        count_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), 0x4B434E54]),
        )
        scheduled_counts = [
            sample_training_context_count(training, count_rng)
            for _ in range(
                len(training["context_counts"])
                * training["validation_batches_per_k"]
            )
        ]
        batch_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), 0x42415443]),
        )
        permutation_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), 0x56414C]),
        )
        batch_rngs = {count: batch_rng for count in set(scheduled_counts)}
        permutation_rngs = {
            count: permutation_rng for count in set(scheduled_counts)
        }
    else:
        raise ValueError("unsupported validation context-count sampling policy")

    losses_by_count = {}
    for count in scheduled_counts:
        rng = batch_rngs[count]
        # Keep validation-example sampling byte-for-byte independent of the
        # optional action relabeling stream. This makes the registered study
        # change only the public categorical labels seen by validation.
        batch = sample_world_model_batch(
            arrays, training, int(count), rng, device, query_segments,
        )
        validation_permutation = training.get(
            "validation_action_vocabulary_permutation", "none",
        )
        if validation_permutation == "match_training":
            if training.get(
                "action_vocabulary_permutation", "none",
            ) != "per_task_group_random":
                raise ValueError(
                    "matched validation requires training action permutation"
                )
            batch = permute_action_vocabulary_per_task_group(
                batch, permutation_rngs[count], model.config.num_actions,
            )
        elif validation_permutation != "none":
            raise ValueError(
                "unsupported validation action-vocabulary permutation policy"
            )
        values = world_model_objective(
            model, batch, sigreg, training, auxiliary,
        )
        item = {
            name: float(values[name])
            for name in ("loss", "prediction", "sigreg")
        }
        if "prediction_sigreg" in values:
            item["prediction_sigreg"] = float(values["prediction_sigreg"])
        losses_by_count.setdefault(int(count), []).append(item)
    rows = [
        {
            "k": count,
            **{
                name: float(np.mean([item[name] for item in losses]))
                for name in ("loss", "prediction", "sigreg")
            },
            "batches": len(losses),
        }
        for count, losses in sorted(losses_by_count.items())
    ]
    all_values = [
        item for values in losses_by_count.values() for item in values
    ]
    summary = {
        "mean_loss": float(np.mean([item["loss"] for item in all_values])),
        "mean_prediction_mse": float(np.mean([
            item["prediction"] for item in all_values
        ])),
        "mean_sigreg": float(np.mean([item["sigreg"] for item in all_values])),
        "by_k": rows,
    }
    if all("prediction_sigreg" in item for item in all_values):
        summary["mean_prediction_sigreg"] = float(np.mean([
            item["prediction_sigreg"] for item in all_values
        ]))
        for row, (_, losses) in zip(
            summary["by_k"], sorted(losses_by_count.items()), strict=True,
        ):
            row["prediction_sigreg"] = float(np.mean([
                item["prediction_sigreg"] for item in losses
            ]))
    return summary


def checkpoint_selection_value(metrics: dict, training: dict) -> float:
    """Select a checkpoint using only a registered source-validation metric."""
    metric = training.get("checkpoint_selection_metric", "total_objective")
    if metric == "total_objective":
        return float(metrics["mean_loss"])
    if metric == "prediction_mse":
        return float(metrics["mean_prediction_mse"])
    if metric == "max_context_prediction_mse":
        rows = metrics.get("by_k", [])
        if not rows:
            raise ValueError("max-context selection requires per-K validation")
        maximum_k = max(int(row["k"]) for row in rows)
        selected = [row for row in rows if int(row["k"]) == maximum_k]
        if len(selected) != 1:
            raise ValueError("max-context validation row must be unique")
        return float(selected[0]["prediction"])
    raise ValueError("unsupported checkpoint selection metric")


def save_recovery_checkpoint(path: Path, payload: dict) -> None:
    """Atomically save validation-boundary state for infrastructure recovery."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def validate_recovery_identity(payload: dict, expected: dict) -> None:
    """Reject recovery state from another registered run or source dataset."""
    if payload.get("schema") != "world-model-training-recovery-v1":
        raise ValueError("unsupported world-model recovery checkpoint")
    actual = payload.get("identity")
    if actual != expected:
        raise ValueError("recovery checkpoint identity does not match this run")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "src/world_model_icl/configs/strict_mechanism_grid.json")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument('--save-training-auxiliary',action='store_true',
                        help='Save the registered decoder at a complete budget endpoint;training is unchanged')
    parser.add_argument("--initial-world-model", type=Path)
    parser.add_argument("--pause-after-steps", type=int,
                        help="Infrastructure preemption test: save recovery and exit at a validation boundary")
    parser.add_argument(
        "--recovery-checkpoint", type=Path,
        help=(
            "Optional validation-boundary state. If present it is resumed; "
            "otherwise it is atomically created and refreshed until the "
            "canonical checkpoint and manifest are complete."
        ),
    )
    args = parser.parse_args()
    ensure_writable_output(args.output)
    if args.recovery_checkpoint is not None:
        ensure_writable_output(args.recovery_checkpoint)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    config = load_config(args.config)
    if (args.experiment_id.startswith("ISOFLOP_")
            or experiment_data_spec(config, args.experiment_id).get('frozen_model_reference')):
        configure_execution(config)
    experiment = experiment_data_spec(config, args.experiment_id)
    training = experiment_training_spec(config, args.experiment_id)
    if args.save_training_auxiliary and (
            training.get('checkpoint_policy')!='budget_endpoint'
            or training.get('early_stopping')is not None
            or not(training.get('keydoor_auxiliary')or training.get('mechanism_grid_position_auxiliary'))):
        raise ValueError('auxiliary export requires registered auxiliary,fixed endpoint,and no early stopping')
    if (args.experiment_id.startswith("ISOFLOP_")
            and not args.experiment_id.startswith("ISOFLOP_SMOKE_")
            and config["isoflop_scaling"]["status"] != "approved"):
        raise ValueError("IsoFLOP matrix is pending the user's required human review")
    budget_schedule = (
        compute_schedule(training, args.seed) if "compute_budget" in training else None
    )
    if budget_schedule is not None:
        training["steps"] = len(budget_schedule["context_counts"])
    if args.pause_after_steps is not None and (
        args.recovery_checkpoint is None
        or args.pause_after_steps < 1
        or args.pause_after_steps >= training["steps"]
        or args.pause_after_steps % training["validation_interval_steps"]
    ):
        raise ValueError("pause test requires recovery and an internal validation boundary")
    query_segments = int(experiment.get("query_random_start_segments", 1) or 1)
    allowed_seeds = allowed_training_seeds(config, training)
    if args.seed not in allowed_seeds:
        raise ValueError(f"seed must be one of {allowed_seeds}")
    train, train_manifest = load_dataset(args.train, "train")
    validation, validation_manifest = load_dataset(args.validation, "validation")
    validate_dataset_partitions([train_manifest, validation_manifest])
    config_hash = file_sha256(args.config)
    for manifest in (train_manifest, validation_manifest):
        if not manifest_matches_setting(manifest, config, args.experiment_id, args.config):
            raise ValueError("dataset and experiment config do not match")
        if manifest.get("experiment_id", "M0") not in allowed_dataset_experiment_ids(
            config, args.experiment_id,
        ):
            raise ValueError("dataset belongs to another experiment")
        if manifest.get("rules") != experiment["source_rules"]:
            raise ValueError("source rule list does not match experiment")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    rng, action_permutation_rng = training_random_streams(args.seed, training)
    model = GenericLatentWorldModel(
        GenericLatentWorldModelConfig(**experiment_model_spec(config, args.experiment_id))
    ).to(device)
    if (args.experiment_id.startswith("ISOFLOP_")
            or experiment.get('frozen_model_reference')):
        configure_module_execution(model, config)
    initialization_experiment = training.get("initialization_experiment")
    initialization_sha256 = None
    if initialization_experiment is None:
        if args.initial_world_model is not None:
            raise ValueError(
                "initial world model requires a registered initialization experiment"
            )
    else:
        if args.initial_world_model is None:
            raise ValueError("registered initialization requires --initial-world-model")
        initial = torch.load(
            args.initial_world_model, map_location=device, weights_only=True,
        )
        expected_initial_config = experiment_model_spec(
            config, initialization_experiment,
        )
        if initial.get("config") != expected_initial_config:
            raise ValueError("initial world-model checkpoint has the wrong setting")
        incompatible = model.load_state_dict(initial["model"], strict=False)
        current_config = experiment_model_spec(config, args.experiment_id)
        expected_missing = (
            set()
            if current_config == expected_initial_config else {
                "context_summary_query",
                *{
                    f"context_summary_attention.{name}"
                    for name in model.context_summary_attention.state_dict()
                },
            }
        )
        if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
            raise ValueError("initial checkpoint differs beyond the context summary")
        initialization_sha256 = file_sha256(args.initial_world_model)
    sigreg = build_sigreg(training, model.config.latent_dim).to(device)
    auxiliary = build_training_auxiliary(model, training, experiment, device)
    trainable_parameters = training.get("trainable_parameters", "all")
    if trainable_parameters == "context_summary_only":
        if auxiliary is not None or model.context_summary_attention is None:
            raise ValueError("context-summary-only training requires a plain summary model")
        model.requires_grad_(False)
        assert model.context_summary_query is not None
        model.context_summary_query.requires_grad_(True)
        model.context_summary_attention.requires_grad_(True)
    elif trainable_parameters != "all":
        raise ValueError("unsupported trainable parameter subset")
    parameters = [
        *[parameter for parameter in model.parameters() if parameter.requires_grad],
        *(auxiliary.parameters() if auxiliary is not None else ()),
    ]
    optimizer = torch.optim.AdamW(
        parameters, lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    sampler = None
    batch_order=training.get('query_batch_order','sequential')
    if batch_order not in ['sequential','prefix_permutation']:
        raise ValueError('unknown source query batch order')
    if batch_order!='sequential'and training.get('query_sampling')!='topology_interleaved_without_replacement':
        raise ValueError('source batch permutation requires the exact no-repeat prefix sampler')
    if training.get("query_sampling") in ("topology_interleaved_without_replacement","topology_interleaved_repeated_prefix"):
        if max(int(training.get('rollout_horizon', 1)), int(training.get('query_sequence_horizon', 1))) > 1:
            raise ValueError('recursive sequence study requires the registered replacement sampler')
        blocks = experiment.get("train_logical_map_seed_blocks")
        reuse=training.get('source_query_reuse')
        sampler = WithoutReplacementTransitionSampler(
            train, training["batch_size"], training["task_groups_per_batch"],
            len(experiment["source_rules"]), args.seed,
            [end - start + 1 for start, end in blocks] if blocks else None,
            training["topology_tile_size"],
            query_tile_records=training.get("query_tile_records"),
            batch_order_steps=int(training['steps'])if batch_order=='prefix_permutation'else None,
            source_map_limit=reuse['map_limit']if reuse else None,
            epoch_prefix_steps=(reuse.get('prefix_steps', (training['steps']+reuse['epochs']-1)//reuse['epochs'])
                                if reuse else None),
            replay_epochs=reuse['epochs']if reuse else None,
        )
    context_order=training.get('query_batch_context_order','step_sequence')
    if context_order not in ('step_sequence','paired_batch'):
        raise ValueError('unknown source batch/context pairing')
    if context_order=='paired_batch'and (
            budget_schedule is None or sampler is None or sampler.batch_permutation is None
            or training.get('checkpoint_policy')!='budget_endpoint' or training.get('early_stopping')is not None):
        raise ValueError('paired batch/context order requires a complete fixed-budget prefix')
    execution_context_counts=(ordered_training_context_counts(
        budget_schedule['context_counts'],sampler.batch_permutation if sampler is not None else None,context_order)
        if budget_schedule is not None else None)
    execution_context_sha=(hashlib.sha256(np.asarray(execution_context_counts,dtype=np.int64).tobytes()).hexdigest()
        if execution_context_counts is not None else None)
    train_loss_tail = []
    context_count_histogram = {}
    selection_metric = training.get(
        "checkpoint_selection_metric", "total_objective",
    )
    best_selection_value = float("inf")
    material_best_selection_value = float("inf")
    selected_validation = None
    best_state = None
    history = []
    early_stopping = training.get("early_stopping")
    validations_without_material_improvement = 0
    stopped_early = False
    completed_steps = 0
    recovery_identity = {
        "experiment_id": args.experiment_id,
        "seed": int(args.seed),
        "config_sha256": config_hash,
        "setting_sha256": setting_sha256(config, args.experiment_id),
        "train_sha256": train_manifest["dataset_sha256"],
        "validation_sha256": validation_manifest["dataset_sha256"],
        "maximum_training_steps": int(training["steps"]),
        "initialization_checkpoint_sha256": initialization_sha256,
    }
    resumed_from_recovery = False
    recovery_resume_count = 0
    start_step = 1
    elapsed_before_resume = 0.0
    if args.recovery_checkpoint is not None and args.recovery_checkpoint.is_file():
        recovery = torch.load(
            args.recovery_checkpoint, map_location=device, weights_only=False,
        )
        validate_recovery_identity(recovery, recovery_identity)
        model.load_state_dict(recovery["model"])
        optimizer.load_state_dict(recovery["optimizer"])
        if sampler is not None:
            sampler.load_state_dict(recovery["query_sampler"])
        train_loss_tail = list(recovery.get("train_loss_tail", []))
        if auxiliary is None:
            if recovery["auxiliary"] is not None:
                raise ValueError("recovery checkpoint has an unexpected auxiliary")
        else:
            auxiliary.load_state_dict(recovery["auxiliary"])
        rng.bit_generator.state = recovery["sampling_rng_state"]
        independent_action_rng = action_permutation_rng is not rng
        if independent_action_rng != bool(recovery["independent_action_rng"]):
            raise ValueError("recovery action RNG policy does not match")
        if independent_action_rng:
            action_permutation_rng.bit_generator.state = recovery[
                "action_permutation_rng_state"
            ]
        torch.set_rng_state(recovery["torch_cpu_rng_state"].cpu())
        if device.type == "cuda":
            # map_location=device also moves the serialized RNG ByteTensor;
            # CUDA generators require the state tensor to remain on CPU.
            torch.cuda.set_rng_state(recovery["torch_cuda_rng_state"].cpu(), device)
        context_count_histogram = {
            int(key): int(value)
            for key, value in recovery["context_count_histogram"].items()
        }
        best_selection_value = float(recovery["best_selection_value"])
        material_best_selection_value = float(
            recovery["material_best_selection_value"]
        )
        selected_validation = recovery["selected_validation"]
        best_state = recovery["best_state"]
        history = recovery["history"]
        validations_without_material_improvement = int(
            recovery["validations_without_material_improvement"]
        )
        stopped_early = bool(recovery["stopped_early"])
        completed_steps = int(recovery["completed_steps"])
        if (completed_steps % int(training["validation_interval_steps"])
                and completed_steps != int(training["steps"])
                and not (training.get('source_query_reuse', {}).get('prefix_steps')
                         and completed_steps % training['source_query_reuse']['prefix_steps'] == 0)):
            raise ValueError("recovery checkpoint is not at a validation boundary")
        if completed_steps > int(training["steps"]):
            raise ValueError("recovery checkpoint exceeds the training budget")
        start_step = completed_steps + 1
        elapsed_before_resume = float(recovery["elapsed_seconds"])
        recovery_resume_count = int(recovery.get("resume_count", 0)) + 1
        resumed_from_recovery = True
    started = time.time() - elapsed_before_resume
    for step in range(start_step, training["steps"] + 1):
        completed_steps = step
        count = (
            int(execution_context_counts[step - 1])
            if budget_schedule is not None else sample_training_context_count(training, rng)
        )
        context_count_histogram[count] = context_count_histogram.get(count, 0) + 1
        batch = (
            sampler.sample(count, device) if sampler is not None else
            sample_world_model_batch(train, training, count, rng, device, query_segments)
        )
        if "learning_rate_schedule" in training:
            for group in optimizer.param_groups:
                group["lr"] = scheduled_learning_rate(
                    step, training["steps"], training["learning_rate"],
                    training["learning_rate_schedule"],
                )
        action_permutation = training.get(
            "action_vocabulary_permutation", "none",
        )
        if action_permutation == "per_task_group_random":
            batch = permute_action_vocabulary_per_task_group(
                batch, action_permutation_rng, model.config.num_actions,
            )
        elif action_permutation != "none":
            raise ValueError("unsupported action-vocabulary permutation policy")
        model.train()
        if auxiliary is not None:
            auxiliary.train()
        values = world_model_objective(
            model, batch, sigreg, training, auxiliary,
        )
        optimizer.zero_grad(set_to_none=True)
        if not bool(torch.isfinite(values["loss"])):
            raise FloatingPointError("nonfinite source WM objective")
        values["loss"].backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            parameters, training["gradient_clip"]
        )
        optimizer.step()
        train_loss_tail.append(float(values["loss"].detach()))
        train_loss_tail = train_loss_tail[-int(training.get("terminal_loss_window", 100)):]
        if (step % training["validation_interval_steps"] == 0
                or (training.get('source_query_reuse', {}).get('prefix_steps') is not None
                    and step % training['source_query_reuse']['prefix_steps'] == 0)
                or step == training["steps"]):
            with validation_torch_random_stream(
                args.seed + 0x56414C54, training, device,
            ):
                metrics = validate(
                    model, sigreg, auxiliary, validation, training, device,
                    args.seed + 100_000, query_segments,
                )
            row = {
                "step": step,
                "train_k": count,
                "train_loss": float(values["loss"]),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                **{
                    name: float(value)
                    for name, value in values.items()
                    if name != "loss"
                },
                "gradient_norm": float(gradient_norm),
                "validation": metrics,
                "seconds": time.time() - started,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            selection_value = checkpoint_selection_value(metrics, training)
            if selection_value < best_selection_value:
                best_selection_value = selection_value
                selected_validation = dict(metrics)
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
            if (training.get("checkpoint_policy") == "budget_endpoint"
                    and step == training["steps"]):
                selected_validation = dict(metrics)
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
            if early_stopping is not None:
                relative_min_delta = float(
                    early_stopping["relative_min_delta"]
                )
                threshold = material_best_selection_value * (
                    1.0 - relative_min_delta
                )
                if selection_value < threshold:
                    material_best_selection_value = selection_value
                    validations_without_material_improvement = 0
                else:
                    validations_without_material_improvement += 1
                if (
                    step >= int(early_stopping["minimum_steps"])
                    and validations_without_material_improvement
                    >= int(early_stopping["patience_validations"])
                ):
                    stopped_early = True
            if args.recovery_checkpoint is not None and not stopped_early:
                independent_action_rng = action_permutation_rng is not rng
                save_recovery_checkpoint(args.recovery_checkpoint, {
                    "schema": "world-model-training-recovery-v1",
                    "classification": (
                        "transient source-only infrastructure recovery; not a "
                        "selectable model checkpoint"
                    ),
                    "identity": recovery_identity,
                    "completed_steps": completed_steps,
                    "elapsed_seconds": time.time() - started,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "query_sampler": sampler.state_dict() if sampler is not None else None,
                    "train_loss_tail": train_loss_tail,
                    "auxiliary": (
                        auxiliary.state_dict() if auxiliary is not None else None
                    ),
                    "sampling_rng_state": rng.bit_generator.state,
                    "independent_action_rng": independent_action_rng,
                    "action_permutation_rng_state": (
                        action_permutation_rng.bit_generator.state
                        if independent_action_rng else None
                    ),
                    "torch_cpu_rng_state": torch.get_rng_state(),
                    "torch_cuda_rng_state": (
                        torch.cuda.get_rng_state(device)
                        if device.type == "cuda" else None
                    ),
                    "context_count_histogram": context_count_histogram,
                    "best_selection_value": best_selection_value,
                    "material_best_selection_value": (
                        material_best_selection_value
                    ),
                    "selected_validation": selected_validation,
                    "best_state": best_state,
                    "history": history,
                    "validations_without_material_improvement": (
                        validations_without_material_improvement
                    ),
                    "stopped_early": stopped_early,
                    "resume_count": recovery_resume_count,
                })
                if args.pause_after_steps is not None and step >= args.pause_after_steps:
                    print(json.dumps({"infrastructure_paused_at_step": step}), flush=True)
                    return
            if stopped_early:
                break
    if best_state is None:
        raise RuntimeError("training produced no validation checkpoint")
    assert selected_validation is not None
    args.output.mkdir(parents=True)
    checkpoint = args.output / "checkpoint.pt"
    model_spec = experiment_model_spec(config, args.experiment_id)
    torch.save({"model": best_state, "config": model_spec}, checkpoint)
    manifest = {
        "schema": "world-model-icl-checkpoint-v1",
        "classification": "source-only; development cannot select checkpoint",
        "experiment_id": args.experiment_id,
        "config_sha256": config_hash,
        "setting_sha256": setting_sha256(config, args.experiment_id),
        "world_model_setting_sha256": world_model_setting_sha256(
            config, args.experiment_id,
        ),
        "train_sha256": train_manifest["dataset_sha256"],
        "validation_sha256": validation_manifest["dataset_sha256"],
        "seed": args.seed,
        "steps": training["steps"],
        "batch_size": training["batch_size"],
        "learning_rate": training["learning_rate"],
        "weight_decay": training["weight_decay"],
        "initialization_experiment": initialization_experiment,
        "initialization_checkpoint_sha256": initialization_sha256,
        "trainable_parameters": trainable_parameters,
        "validation_interval_steps": training["validation_interval_steps"],
        "rollout_horizon": int(training.get("rollout_horizon", 1)),
        **({'query_sequence_horizon': int(training['query_sequence_horizon'])}
           if 'query_sequence_horizon' in training else {}),
        "rollout_discount": float(training.get("rollout_discount", 1.0)),
        "prediction_target_gradient": training.get(
            "prediction_target_gradient", "joint",
        ),
        "prediction_sigreg_weight": float(
            training.get("prediction_sigreg_weight", 0.0),
        ),
        "context_count_sampling": training.get("context_count_sampling", "registered"),
        "action_vocabulary_permutation": training.get(
            "action_vocabulary_permutation", "none",
        ),
        "action_vocabulary_permutation_rng": training.get(
            "action_vocabulary_permutation_rng", "shared_training_stream",
        ),
        "validation_action_vocabulary_permutation": training.get(
            "validation_action_vocabulary_permutation", "none",
        ),
        "validation_context_count_sampling": training.get(
            "validation_context_count_sampling", "registered",
        ),
        "validation_query_pairing": training.get(
            "validation_query_pairing", "independent",
        ),
        "validation_torch_rng": training.get(
            "validation_torch_rng", "shared_training_stream",
        ),
        "sigreg_projection": training.get(
            "sigreg_projection", {"policy": "resample_each_call"},
        ),
        "action_permutation_scope": (
            "one independent bijection per sampled task group"
            if training.get("action_vocabulary_permutation")
            == "per_task_group_random" else "none"
        ),
        "training_context_count_histogram": context_count_histogram,
        "query_batch_context_order": context_order,
        "executed_training_context_sequence_sha256": execution_context_sha,
        "training_context_records_seen": training["task_groups_per_batch"] * sum(
            count * occurrences for count, occurrences in context_count_histogram.items()),
        "training_context_records_per_query_reference": training["batch_size"] * sum(
            count * occurrences for count, occurrences in context_count_histogram.items()),
        "checkpoint_policy": training.get("checkpoint_policy", "source_validation_best"),
        "terminal_smoothed_train_loss": float(np.mean(train_loss_tail)),
        "unique_query_record_ids_seen": (
            sampler.unique_query_records_seen() if sampler is not None else None
        ),
        **({'query_records_presented':sampler.group_cursor*sampler.per_group,
            'source_query_reuse':dict(**sampler.state_dict()['source_query_reuse'],
                equivalent_epochs=sampler.group_cursor/(sampler.epoch_prefix_steps*sampler.task_groups))}
           if sampler is not None and sampler.epoch_prefix_steps is not None else {}),
        "source_topologies_seen": sampler.topologies_seen() if sampler is not None else None,
        "counted_training_flops": (
            budget_schedule["actual_flops"] if budget_schedule is not None else None
        ),
        "compute_budget": training.get("compute_budget"),
        "query_sampler": sampler.state_dict() if sampler is not None else None,
        "learning_rate_schedule": training.get("learning_rate_schedule"),
        "model": model_spec,
        "objective": training["loss"],
        "execution": execution_metadata(device, model),
        "elapsed_seconds": time.time() - started,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "checkpoint_selection_metric": selection_metric,
        "maximum_training_steps": training["steps"],
        "completed_training_steps": completed_steps,
        "early_stopping": early_stopping,
        "stopped_early": stopped_early,
        "resumed_from_recovery": resumed_from_recovery,
        "recovery_resume_count": recovery_resume_count,
        "best_source_validation_metric": best_selection_value,
        "best_source_validation_loss": selected_validation["mean_loss"],
        "selected_source_validation_loss": selected_validation["mean_loss"],
        "selected_source_validation_prediction_mse": selected_validation[
            "mean_prediction_mse"
        ],
        "selected_source_validation_sigreg": selected_validation["mean_sigreg"],
        "selected_source_validation_prediction_sigreg": selected_validation.get(
            "mean_prediction_sigreg",
        ),
        "context_aggregator": model.config.context_aggregator,
        "all_context_records_enter_aggregator": True,
        "all_context_records_enter_attention": (
            model.config.context_aggregator == "cross_attention"
        ),
        "action_matching_or_context_filtering": False,
        "target_data_used": False,
        "history": history,
        "checkpoint_sha256": file_sha256(checkpoint),
        "command": shlex.join(sys.argv),
        "trainer_sha256": file_sha256(Path(__file__)),
    }
    if args.save_training_auxiliary:
        manifest['training_auxiliary']=save_endpoint_training_auxiliary(
            auxiliary,checkpoint,training,completed_steps,
        )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.recovery_checkpoint is not None:
        args.recovery_checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
