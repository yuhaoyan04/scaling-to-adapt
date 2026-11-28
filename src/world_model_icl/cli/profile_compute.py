#!/usr/bin/env python3
"""Profile grouped-batch training FLOPs for registered scaling model widths.

PyTorch's profiler counts supported tensor operations rather than claiming an
exact hardware FLOP total. Query and context batch axes match the trainer.
"""
from __future__ import annotations

import argparse
import json
import shlex
import numpy as np
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.flop_counter import FlopCounterMode


from world_model_icl.paths import project_root, ensure_writable_output, default_config

ROOT = project_root()

from world_model_icl.cli.train_world_model import build_sigreg, build_training_auxiliary, world_model_objective  # noqa: E402
from world_model_icl.data import (  # noqa: E402
    experiment_data_spec, experiment_model_spec, experiment_training_spec, file_sha256, load_config,
)
from world_model_icl.model import (  # noqa: E402
    GenericLatentWorldModel, GenericLatentWorldModelConfig,
)
from world_model_icl.compute import configure_execution, execution_metadata, configure_module_execution, training_profile_signature  # noqa: E402



def synthetic_batch(
    batch_size: int, context_count: int, device: torch.device,
    task_groups: int, *, action_dim: int | None = None, successor_rgb=None,
    rollout_horizon: int = 1,
):
    if task_groups < 1 or batch_size % task_groups:
        raise ValueError("task groups must divide the training batch")
    if isinstance(rollout_horizon, bool) or rollout_horizon < 1:
        raise ValueError("positive rollout horizon required")

    def images(*shape: int) -> torch.Tensor:
        return torch.zeros(*shape, dtype=torch.uint8, device=device)

    def actions(*shape):
        return (torch.zeros(*shape, dtype=torch.long, device=device) if action_dim is None
                else torch.zeros(*shape, action_dim, dtype=torch.float32, device=device))

    def successor():
        if successor_rgb is None:
            return images(batch_size, 3, 64, 64)
        return torch.as_tensor(np.array(successor_rgb), device=device).unsqueeze(0).repeat(batch_size, 1, 1, 1)

    batch = (
        images(batch_size, 3, 64, 64),
        actions(batch_size),
        successor(),
        images(task_groups, context_count, 3, 64, 64),
        actions(task_groups, context_count),
        images(task_groups, context_count, 3, 64, 64),
    )
    if rollout_horizon == 1:
        return batch
    current, action, following, *context = batch
    return (current, action[:, None].expand(-1, rollout_horizon, *action.shape[1:]).clone(),
            following[:, None].expand(-1, rollout_horizon, -1, -1, -1).clone(), *context)


def count_training_operations(loss_fn, *, use_cuda: bool, modules=None) -> dict:
    """Count major arithmetic, including convolution and attention backward.

    The profiler's own FLOP column omits convolution backward in the installed
    PyTorch build. Keep it as a diagnostic, never as the training budget.
    """
    activities = [ProfilerActivity.CPU]
    if use_cuda:
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, with_flops=True) as profiler:
        with FlopCounterMode(modules,display=False) as counter:
            loss_fn().backward()
            if use_cuda:
                torch.cuda.synchronize()
    operators = {
        str(operator): int(flops)
        for operator, flops in counter.flop_counts["Global"].items()
    }
    return {
        "major_operator_flops": int(counter.get_total_flops()),
        "major_operator_flops_by_operator": operators,
        "major_operator_flops_by_module": {
            name: int(sum(values.values()))
            for name, values in counter.flop_counts.items() if name != "Global"
        },
        "legacy_profiler_supported_flops": int(sum(
            event.flops for event in profiler.key_averages()
        )),
    }


def counted_flops(
    experiment_id: str, config: dict, batch_size: int, context_count: int,
    task_groups: int, device: torch.device, *, module_breakdown: bool = False,
) -> dict:
    torch.manual_seed(0)
    model = GenericLatentWorldModel(GenericLatentWorldModelConfig(
        **experiment_model_spec(config, experiment_id)
    )).to(device)
    configure_module_execution(model, config)
    training = experiment_training_spec(config, experiment_id)
    sigreg = build_sigreg(training, model.config.latent_dim).to(device)
    experiment = experiment_data_spec(config, experiment_id)
    auxiliary = build_training_auxiliary(model, training, experiment, device)
    successor_rgb = None
    if auxiliary is not None:
        from world_model_icl.environment import (public_environment_from_spec, public_render,
                                                  KeyDoorState)
        environment = public_environment_from_spec(experiment["train_logical_map_seed_range"][0], experiment)
        state = KeyDoorState(environment.start) if experiment.get("benchmark") == "keydoor" else environment.start
        successor_rgb = public_render(environment, state)
    batch = synthetic_batch(batch_size, context_count, device, task_groups,
                            action_dim=model.config.action_dim if model.config.action_type == "continuous" else None,
                            successor_rgb=successor_rgb,
                            rollout_horizon=int(training.get('rollout_horizon', 1)))

    # Warm-up is outside the measured region.  No optimizer is needed because
    # the registered objective and its backward pass dominate the N-D scaling
    # estimate and AdamW elementwise updates are not consistently FLOP-counted.
    values = world_model_objective(model, batch, sigreg, training, auxiliary)
    values["loss"].backward()
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return count_training_operations(
        lambda: world_model_objective(
            model, batch, sigreg, training, auxiliary,
        )["loss"],
        use_cuda=device.type == "cuda",
        modules=[model,auxiliary] if module_breakdown and auxiliary is not None else model if module_breakdown else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-id", nargs="+", required=True)
    parser.add_argument("--profile-context-counts", nargs="+", type=int,
                        help="Additional exact K operator measurements;default profile remains unchanged")
    args = parser.parse_args()
    if args.profile_context_counts is not None and (
        len(set(args.profile_context_counts)) != len(args.profile_context_counts)
        or any(not 0 <= count <= 256 for count in args.profile_context_counts)
    ):
        parser.error("profile context counts must be distinct integers between0and256")
    ensure_writable_output(args.output)
    device = torch.device(args.device)
    config_path = args.config
    config = load_config(config_path)
    configure_execution(config)

    rows = []
    if len(args.experiment_id)!=len(set(args.experiment_id)):raise ValueError('Duplicate experiment IDs')
    model_experiments={name:name for name in args.experiment_id}
    for model_name, experiment_id in model_experiments.items():
        training = experiment_training_spec(config, experiment_id)
        batch_size = int(training["batch_size"])
        model_spec = experiment_model_spec(config, experiment_id)
        counted_model = GenericLatentWorldModel(GenericLatentWorldModelConfig(**model_spec))
        parameters = sum(parameter.numel() for parameter in counted_model.parameters())
        trainable_parameters = sum(p.numel() for p in counted_model.parameters() if p.requires_grad)
        auxiliary = build_training_auxiliary(counted_model, training, experiment_data_spec(config, experiment_id), "cpu")
        auxiliary_parameters = sum(p.numel() for p in auxiliary.parameters()) if auxiliary is not None else 0
        del counted_model, auxiliary
        task_groups = int(training["task_groups_per_batch"])
        profile_counts = sorted({0, 128, 256, *(args.profile_context_counts or []), *(
            training["context_counts"]
            if training.get("context_count_sampling") == "registered" else []
        )})
        measurements = {
            context_count: counted_flops(
                experiment_id, config, batch_size, context_count,
                task_groups, device,
            )
            for context_count in profile_counts
        }
        by_k = {
            count: measurement["major_operator_flops"]
            for count, measurement in measurements.items()
        }
        midpoint_residual = by_k[128] - (by_k[0] + by_k[256]) / 2
        rows.append({
            "model_level": model_name,
            "experiment_id": experiment_id,
            "training_profile_signature": training_profile_signature(
                model_spec, training, experiment_data_spec(config, experiment_id)),
            "parameters": parameters,
            "trainable_parameters": trainable_parameters,
            "auxiliary_parameters": auxiliary_parameters,
            "model_spec": model_spec,
            "training_batch_counted_forward_backward_flops_by_k": {
                str(key): value for key, value in by_k.items()
            },
            "measurements_by_k": {
                str(key): value for key, value in measurements.items()
            },
            "batch_size": batch_size,
            "task_groups_per_batch": task_groups,
            "uniform_k_mean_counted_flops_per_training_step": by_k[128],
            "registered_distribution_mean_flops_per_training_step": (
                sum(by_k[k]for k in training['context_counts'])/len(training['context_counts'])
                if training.get('context_count_sampling','registered')=='registered'else by_k[128]),
            "k_affinity_midpoint_relative_residual": (
                midpoint_residual / by_k[128]
            ),
        })
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output = {
        "schema": "joint-scaling-grouped-batch-counted-flops-v3",
        "classification": "development compute diagnostic",
        "config_sha256": file_sha256(config_path),
        "profile_script_sha256": file_sha256(Path(__file__)),
        "command": shlex.join(sys.argv),
        "torch_version": torch.__version__,
        "execution": execution_metadata(device),
        "registered_execution_policy": config["isoflop_scaling"]["execution"],
        "device": str(device),
        "definition": (
            "PyTorch FlopCounterMode major-operator forward-and-backward FLOPs "
            "including convolution_backward and supported attention backward; "
            "multiply-add counts as two FLOPs; excludes elementwise operations, "
            "optimizer, validation, and data loading. The legacy profiler FLOP "
            "column is retained only as a diagnostic."
        ),
        "estimation": (
            "profile the actual registered query batch and task-group count "
            "at K=0/128/256; uniform integer K in [0,256] has mean 128"
        ),
        "rows": rows,
        "maximum_absolute_k_affinity_residual": float(max(
            abs(row["k_affinity_midpoint_relative_residual"]) for row in rows
        )),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
