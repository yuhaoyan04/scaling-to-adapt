#!/usr/bin/env python3
"""Evaluate frozen WM + source distance head navigation."""
from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from world_model_icl.paths import project_root, ensure_writable_output

ROOT = project_root()

from world_model_icl.adaptation import (  # noqa: E402
    adaptation_hyperparameters_for_context, adaptation_update_budget,
    explicitly_adapted_world_model,
)
from world_model_icl.checkpoint import load_distance_head, load_world_model, validate_head_source_identity  # noqa: E402
from world_model_icl.data import (  # noqa: E402
    adaptation_selection_spec, context_intervention_spec, intervened_context_records,
    experiment_data_spec, experiment_distance_head_spec, experiment_model_spec,
    experiment_navigation_task_spec, experiment_planner_spec,
    evaluation_data_source_experiment, evaluation_dataset_owner_matches,
    evaluation_context_counts,
    evaluation_online_initial_context_counts,
    file_sha256, load_config, load_dataset, load_intervention_context_dataset,
    manifest_matches_setting, online_context_tensors, setting_sha256,
    world_model_setting_sha256,
)
from world_model_icl.environment import (  # noqa: E402
    ContinuousLayout, DMControlEnvironment, KeyDoorLayout, keydoor_goal_distances, public_environment_from_spec,
    public_navigation_task,
    public_render, public_rule_from_name, public_states, public_success,
    public_transition,
    goal_reachable_distances,
)
from world_model_icl.distance import FrozenOracleDistanceScorer, GlobalDistanceFieldHead, LatentL2DistanceHead  # noqa: E402
from world_model_icl.metrics import navigation_summaries
from world_model_icl.compute import execution_metadata, configure_execution, configure_module_execution  # noqa: E402
from world_model_icl.planner import (  # noqa: E402
    discrete_beam_rollout_evaluations, select_action_by_distance_beam,
    select_action_by_distance_cem,
    select_continuous_action_by_distance_cem,
    select_action_by_distance_greedy,
)


def search_execution_metadata(search: str, num_actions: int) -> dict:
    """Report effective H1 execution separately from configured CEM settings."""
    if search != "greedy":
        return {}
    return {
        "planner": "exhaustive greedy over all discrete one-step WM predictions",
        "horizon": 1, "population": num_actions, "iterations": 1, "elites": 1,
        "beam_width": None, "rollout_evaluations_per_replan": num_actions,
        "distribution_smoothing": None, "categorical_pseudocount": None,
        "sample_final_action": True,
        "final_action_selection": "uniform_minimum_cost_tie",
        "trajectory_cost_mode": "terminal", "trajectory_discount": 1.0,
        "terminal_distance_weight": 1.0, "auxiliary_terminal_weight": 0.0,
    }


def navigation_branch(distance_mode: str, search: str, head) -> str:
    """Distinguish parameter-free latent costs from learned scalar costs."""
    if distance_mode == "oracle":
        return "oracle_h1" if search == "greedy" else "oracle_cem"
    if isinstance(head, LatentL2DistanceHead):
        return "latent_h1" if search == "greedy" else "latent_cem"
    if isinstance(head, GlobalDistanceFieldHead):
        return "field_cem"
    return "scalar_h1" if search == "greedy" else "scalar_cem"


def online_mode_label(initial_context_records: int, *, explicit: bool) -> str:
    """Name an online protocol without conflating its initial context."""
    if initial_context_records < 0:
        raise ValueError("online initial context count must be nonnegative")
    return f"online@{initial_context_records}" if explicit else "online"


def online_initial_records(
    arrays: dict[str, np.ndarray], environment: int, count: int,
) -> list[tuple[np.ndarray, object, np.ndarray]]:
    """Copy a prefix containing only complete public transition records."""
    capacity = int(arrays["context_action"].shape[1])
    if not 0 <= count <= capacity:
        raise ValueError(
            f"online initial context count must be between 0 and {capacity}"
        )
    return [
        (
            arrays["context_current"][environment, index].copy(),
            arrays["context_action"][environment, index].copy()
            if arrays["context_action"].ndim == 3 else
            int(arrays["context_action"][environment, index]),
            arrays["context_successor"][environment, index].copy(),
        )
        for index in range(count)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--distance-head", type=Path)
    parser.add_argument("--distance-mode", choices=("learned", "oracle"), default="learned")
    parser.add_argument("--search", choices=("cem", "greedy"), default="cem")
    parser.add_argument("--auxiliary-terminal-head", type=Path)
    parser.add_argument("--target-experiment-id", default=None)
    parser.add_argument("--config", type=Path, default=ROOT / "src/world_model_icl/configs/strict_mechanism_grid.json")
    parser.add_argument(
        "--evaluation-data", "--development", dest="evaluation_data", type=Path,
        required=True,
    )
    parser.add_argument(
        "--evaluation-split", choices=("validation", "development", "final"),
        default="development",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context-counts", type=int, nargs="+", default=None)
    parser.add_argument("--context-rule-offset", type=int, default=0)
    parser.add_argument("--context-intervention-id", default=None)
    parser.add_argument("--adaptation-method", choices=("B4", "B5"))
    parser.add_argument("--adaptation-sentinel")
    parser.add_argument("--adaptation-selection", type=Path)
    parser.add_argument("--baseline-confirmation", action="store_true")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--online-only", action="store_true")
    parser.add_argument(
        "--online-initial-context-counts", type=int, nargs="+", default=None,
        help=(
            "Run separately labelled online protocols initialized with each "
            "listed number of complete public transitions"
        ),
    )
    parser.add_argument("--environment-workers", type=int, default=None, help="Execution-only parallel environment shards;1 reproduces serial evaluation")
    parser.add_argument("--environment-offset", type=int, default=0)
    parser.add_argument("--environment-limit", type=int, default=0)
    parser.add_argument("--evaluation-seed", type=int, default=2026093100)
    parser.add_argument("--retrospective", action="store_true", help="Label re-evaluation of previously inspected tasks;does not change actions or tasks")
    args = parser.parse_args()
    ensure_writable_output(args.output)
    started = time.monotonic()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    config = load_config(args.config)
    from world_model_icl.execution import dispatch_navigation_shards
    if dispatch_navigation_shards(args, sys.argv, config):
        return
    if args.target_experiment_id is not None and args.target_experiment_id.startswith("ISOFLOP_"):
        configure_execution(config)
    config_hash = file_sha256(args.config)
    device = torch.device(args.device)
    model, model_manifest = load_world_model(args.world_model, device)
    if args.target_experiment_id is not None and args.target_experiment_id.startswith("ISOFLOP_"):
        configure_module_execution(model, config)
    if (args.distance_mode == "learned") != (args.distance_head is not None):
        parser.error("a distance-head checkpoint is required exactly for learned distance mode")
    if args.distance_mode == "oracle" and args.adaptation_method:
        parser.error("privileged oracle diagnostics require frozen weights")
    head, head_manifest = (load_distance_head(
        args.distance_head, model, args.world_model, device,
    ) if args.distance_head is not None else (None, None))
    auxiliary_head = auxiliary_head_manifest = None
    if args.auxiliary_terminal_head is not None:
        auxiliary_head, auxiliary_head_manifest = load_distance_head(
            args.auxiliary_terminal_head, model, args.world_model, device,
        )
    arrays, manifest = load_dataset(args.evaluation_data, args.evaluation_split)
    experiment_id = model_manifest.get("experiment_id", "M0")
    target_experiment_id = args.target_experiment_id or experiment_id
    intervention = context_intervention_spec(
        config, args.context_intervention_id, target_experiment_id,
    )
    external_context_arrays, external_context_manifest = (
        load_intervention_context_dataset(
            config, intervention, args.evaluation_split, ROOT / "data", args.config,
        )
    )
    if args.context_rule_offset:
        if args.context_intervention_id is not None:
            raise ValueError("registered intervention replaces context-rule offset")
        intervention = {
            "intervention_id": f"legacy_rule_offset_{args.context_rule_offset}",
            "base_experiment": target_experiment_id,
            "mode": "same_layout_wrong_rule",
            "rule_offset": args.context_rule_offset,
        }
    experiment = experiment_data_spec(config, target_experiment_id)
    planner = experiment_planner_spec(config, target_experiment_id)
    auxiliary_terminal_weight = float(
        planner.get("auxiliary_terminal_weight", 0.0)
    )
    if ((auxiliary_head is None) != (auxiliary_terminal_weight == 0.0)):
        raise ValueError(
            "registered auxiliary terminal weight and checkpoint must be supplied together"
        )
    if auxiliary_head is not None and (
        model.config.action_type != "discrete"
        or planner["type"] == "discrete latent beam search"
    ):
        raise ValueError("auxiliary terminal head is registered only for discrete CEM")
    navigation_task = experiment_navigation_task_spec(
        config, target_experiment_id,
    )
    velocity_scale = float(experiment_distance_head_spec(
        config, target_experiment_id,
    ).get("dm_control_angular_velocity_scale", 0.0))
    navigation_task = {
        **navigation_task,
        "dm_control_angular_velocity_scale": velocity_scale,
    }
    head_experiment_id = (head_manifest or {}).get("experiment_id", experiment_id)
    artifacts = [
        (model_manifest, "world model", experiment_id),
        (manifest, f"{args.evaluation_split} dataset", target_experiment_id),
    ]
    if head_manifest is not None:
        artifacts.append((head_manifest, "distance head", head_experiment_id))
    auxiliary_head_experiment_id = None
    if auxiliary_head_manifest is not None:
        auxiliary_head_experiment_id = auxiliary_head_manifest.get(
            "experiment_id", experiment_id,
        )
        artifacts.append((
            auxiliary_head_manifest, "auxiliary terminal head",
            auxiliary_head_experiment_id,
        ))
    for item, label, setting in artifacts:
        if not manifest_matches_setting(item, config, setting, args.config):
            raise ValueError(f"{label} and config do not match")
    if head_manifest is not None:
        validate_head_source_identity(config,head_manifest,model_manifest)
    if world_model_setting_sha256(
        config, head_experiment_id,
    ) != world_model_setting_sha256(config, experiment_id):
        raise ValueError("distance head study changes the world-model setting")
    if auxiliary_head_manifest is not None:
        validate_head_source_identity(config,auxiliary_head_manifest,model_manifest)
        if world_model_setting_sha256(
            config, auxiliary_head_experiment_id,
        ) != world_model_setting_sha256(config, experiment_id):
            raise ValueError(
                "auxiliary terminal head changes the world-model setting"
            )
        if getattr(
            head, "successor_representation", "observation_latent",
        ) != getattr(
            auxiliary_head, "successor_representation", "observation_latent",
        ):
            raise ValueError(
                "primary and auxiliary heads require different successor representations"
            )
    if not evaluation_dataset_owner_matches(config, target_experiment_id, manifest):
        raise ValueError("evaluation data belongs to another experiment")
    if model.config.observation_channels != experiment_model_spec(
        config, target_experiment_id,
    )["observation_channels"]:
        raise ValueError("source WM cannot encode target public observation")
    rules_key = "source_rules" if args.evaluation_split == "validation" else "development_rules"
    if manifest.get("rules") != experiment[rules_key]:
        raise ValueError("target rule list does not match experiment")
    adaptation = None
    adaptation_arguments = (
        args.adaptation_method, args.adaptation_sentinel,
        args.adaptation_selection,
    )
    if any(value is not None for value in adaptation_arguments):
        if any(value is None for value in adaptation_arguments):
            raise ValueError("adaptation method, sentinel, and selection are required")
        if (args.evaluation_split != "development"
                or args.context_rule_offset
                or args.context_intervention_id is not None
                or args.online or args.online_only
                or args.online_initial_context_counts is not None):
            raise ValueError("adaptation screening requires offline development context")
        selection_payload = json.loads(args.adaptation_selection.read_text())
        selection_world_model = (
            ROOT / "runs" / selection_payload["source_experiment"]
            / f"seed{selection_payload['seed']}" / "checkpoint.pt"
        )
        adaptation = adaptation_selection_spec(
            config, selection_payload, args.adaptation_method,
            args.adaptation_sentinel,
            provenance_paths={
                "config_sha256": args.config,
                "world_model_sha256": selection_world_model,
                "source_validation_sha256": (
                    ROOT / "data" / experiment_id / "validation.npz"
                ),
                "selector_sha256": (
                    ROOT / "src/world_model_icl/cli/select_adaptation_baseline.py"
                ),
                "adaptation_module_sha256": (
                    ROOT / "src/world_model_icl/adaptation.py"
                ),
            },
            confirmation_seed=(
                model_manifest["seed"] if args.baseline_confirmation else None
            ),
        )
        if (experiment_id != adaptation["source_experiment"]
                or target_experiment_id != adaptation["target_experiment"]
                or model_manifest["seed"] != adaptation["seed"]):
            raise ValueError("adaptation selection provenance does not match")
    if args.baseline_confirmation and adaptation is None:
        raise ValueError("baseline confirmation flag requires explicit adaptation")
    if args.context_counts is None:
        args.context_counts = evaluation_context_counts(config)
    if (adaptation is not None
            and args.context_counts != adaptation["context_counts"]):
        raise ValueError("adaptation evaluation requires its registered K grid")
    if (args.context_intervention_id is not None
            and args.context_counts != intervention["context_counts"]):
        raise ValueError("context counts must match the registered intervention")
    capacity = arrays["context_action"].shape[1]
    if any(count < 0 or count > capacity for count in args.context_counts):
        raise ValueError(f"context count must be between 0 and {capacity}")
    configured_online_counts = evaluation_online_initial_context_counts(config)
    explicit_online_counts = (
        args.online_initial_context_counts is not None
        or ((args.online or args.online_only)
            and configured_online_counts is not None)
    )
    online_initial_counts = (
        list(args.online_initial_context_counts)
        if args.online_initial_context_counts is not None
        else (
            configured_online_counts
            if explicit_online_counts and configured_online_counts is not None
            else [0]
        )
    )
    if len(set(online_initial_counts)) != len(online_initial_counts):
        raise ValueError("online initial context counts must be unique")
    if any(count < 0 or count > capacity for count in online_initial_counts):
        raise ValueError(
            f"online initial context count must be between 0 and {capacity}"
        )
    if explicit_online_counts:
        args.online = True
    if args.online_only:
        args.online = True
    online_modes = {
        online_mode_label(count, explicit=explicit_online_counts): count
        for count in online_initial_counts
    } if args.online else {}
    modes = [
        *([] if args.online_only else args.context_counts),
        *online_modes,
    ]
    rules = manifest["rules"]
    context_rules = (
        rules if external_context_manifest is None
        else external_context_manifest["rules"]
    )
    if not 0 <= args.context_rule_offset < len(rules):
        raise ValueError("context-rule offset is outside target rule list")
    if args.online and intervention["mode"] != "identity":
        raise ValueError("online evaluation cannot use a context intervention")
    seeds = manifest["logical_map_seeds"]
    context_seeds = (
        seeds if external_context_manifest is None
        else external_context_manifest["logical_map_seeds"]
    )
    total_environments = len(arrays["query_action"])
    if args.environment_offset < 0 or args.environment_offset >= total_environments:
        raise ValueError("environment offset is outside the evaluation set")
    stop = total_environments
    if args.environment_limit:
        stop = min(stop, args.environment_offset + args.environment_limit)
    environment_indices = range(args.environment_offset, stop)
    rows = []
    for completed, environment in enumerate(environment_indices, start=1):
        seed = int(seeds[environment // len(rules)])
        rule_name = str(rules[environment % len(rules)])
        grid = public_environment_from_spec(seed, experiment)
        continuous = isinstance(grid, (ContinuousLayout, DMControlEnvironment))
        if continuous != (model.config.action_type == "continuous"):
            raise ValueError("model action type does not match target environment")
        rule = public_rule_from_name(rule_name, grid)
        # Offline scoring only; neither the codebook nor its indices enter CEM.
        free_states = (
            public_states(grid, rule)
            if args.online and not continuous else []
        )
        code_latent = (
            model.encode(torch.from_numpy(np.stack([
                public_render(grid, free_state) for free_state in free_states
            ])).to(device))
            if args.online and not continuous else None
        )
        start, goal, oracle = public_navigation_task(
            grid, seed, rule_name, navigation_task,
        )
        goal_observation = torch.from_numpy(
            public_render(grid, goal)[None]
        ).to(device)
        if args.distance_mode == "oracle":
            if continuous or not isinstance(grid, (np.ndarray, KeyDoorLayout)):
                raise ValueError("registered exact oracle diagnostics require a discrete public-state graph")
            oracle_states = public_states(grid, rule)
            with torch.inference_mode():
                oracle_codebook = torch.cat([
                    model.encode(torch.from_numpy(np.stack([
                        public_render(grid, value) for value in oracle_states[offset:offset + 64]
                    ])).to(device)) for offset in range(0, len(oracle_states), 64)
                ])
            exact_distances = (keydoor_goal_distances(grid, goal, rule)
                               if isinstance(grid, KeyDoorLayout) else goal_reachable_distances(grid, rule, goal))
            oracle_spec = experiment_distance_head_spec(config, target_experiment_id)
            unreachable = float(oracle_spec.get("unreachable_distance",
                (grid.all_keys + 1) * grid.grid.size if isinstance(grid, KeyDoorLayout) else len(grid) ** 2))
            oracle_costs = torch.tensor([
                exact_distances.get(value, unreachable) / float(oracle_spec["normalization"])
                for value in oracle_states
            ], dtype=torch.float32, device=device)
            head = FrozenOracleDistanceScorer(
                oracle_codebook, oracle_costs,
                compute_mode=config.get("evaluation", {}).get(
                    "nearest_state_distance_compute_mode",
                    "use_mm_for_euclid_dist_if_necessary",
                ),
            ).to(device).eval().requires_grad_(False)
        for count in modes:
            online_initial_count = online_modes.get(count)
            observed = (
                online_initial_records(arrays, environment, online_initial_count)
                if online_initial_count is not None else []
            )
            if online_initial_count is None:
                (context_current, context_action, context_successor,
                 context_environment) = intervened_context_records(
                    arrays, environment, int(count), len(rules), intervention,
                    external_arrays=external_context_arrays,
                    external_rules_per_map=(
                        None if external_context_manifest is None
                        else len(context_rules)
                    ),
                )
                context_tensors = (
                    torch.from_numpy(context_current[None]).to(device),
                    torch.from_numpy(context_action[None]).to(device),
                    torch.from_numpy(context_successor[None]).to(device),
                )
                active_model = model
                adaptation_result = None
                if adaptation is None:
                    tokens = model.encode_context(*context_tensors)
                else:
                    active_model, tokens, adaptation_result = (
                        explicitly_adapted_world_model(
                            adaptation["method_id"], model, *context_tensors,
                            adaptation_hyperparameters_for_context(
                                adaptation, int(count),
                            ),
                        )
                    )
            else:
                context_environment = environment
                active_model = model
                adaptation_result = None
            generator = torch.Generator(device=device)
            generator.manual_seed(args.evaluation_seed + environment * 1_000_003)
            state, actions, predicted_costs, online_predictions = start, [], [], []
            for _ in range(planner["episode_budget"]):
                if public_success(grid, state, goal, velocity_scale):
                    break
                current = torch.from_numpy(
                    public_render(grid, state)[None]
                ).to(device)
                if online_initial_count is not None:
                    tokens = model.encode_context(*online_context_tensors(
                        observed, tuple(current.shape[1:]), device,
                        ((model.config.action_dim,) if continuous else ()),
                    ))
                rollout_objective = {
                    "horizon": planner["horizon"],
                    "trajectory_cost_mode": planner.get(
                        "trajectory_cost_mode", "mean",
                    ),
                    "trajectory_discount": planner.get(
                        "trajectory_discount", 1.0,
                    ),
                }
                if args.search == "greedy":
                    plan = select_action_by_distance_greedy(
                        active_model, head, current, goal_observation, tokens, generator=generator,
                    )
                elif continuous:
                    plan = select_continuous_action_by_distance_cem(
                        active_model, head, current, goal_observation, tokens,
                        population=planner["population"],
                        iterations=planner["iterations"],
                        elites=planner["elites"],
                        distribution_smoothing=planner.get(
                            "distribution_smoothing", 1.0,
                        ),
                        terminal_distance_weight=planner.get(
                            "terminal_distance_weight", 1.0,
                        ),
                        initial_std=planner["initial_std"],
                        minimum_std=planner["minimum_std"],
                        sampling_mode=planner.get(
                            "continuous_sampling_mode", "gaussian",
                        ),
                        action_noise_correlation=planner.get(
                            "continuous_noise_correlation", 0.0,
                        ),
                        final_action_selection=planner.get(
                            "continuous_final_action_selection",
                            "best_sequence",
                        ),
                        generator=generator, **rollout_objective,
                    )
                elif planner["type"] == "discrete latent beam search":
                    plan = select_action_by_distance_beam(
                        active_model, head, current, goal_observation, tokens,
                        beam_width=planner["beam_width"], **rollout_objective,
                    )
                else:
                    plan = select_action_by_distance_cem(
                        active_model, head, current, goal_observation, tokens,
                        population=planner["population"],
                        iterations=planner["iterations"],
                        elites=planner["elites"],
                        categorical_pseudocount=planner.get("categorical_pseudocount", 1e-3),
                        distribution_smoothing=planner.get(
                            "distribution_smoothing", 1.0,
                        ),
                        terminal_distance_weight=planner.get(
                            "terminal_distance_weight", 1.0,
                        ),
                        sample_final_action=planner.get(
                            "sample_final_action", False,
                        ),
                        final_action_selection=planner.get(
                            "final_action_selection",
                        ),
                        action_energy_cost_mode=planner.get(
                            "action_energy_cost_mode", "raw_scalar",
                        ),
                        auxiliary_terminal_head=auxiliary_head,
                        auxiliary_terminal_weight=auxiliary_terminal_weight,
                        generator=generator, **rollout_objective,
                        **{key:planner[key] for key in ("rollout_execution","rollout_cache_entries") if key in planner},
                    )
                actions.append(plan.action)
                predicted_costs.append(plan.predicted_trajectory_cost)
                if online_initial_count is not None:
                    action_tensor = (
                        torch.tensor(
                            [plan.action], dtype=torch.float32, device=device,
                        ) if continuous else
                        torch.tensor(
                            [plan.action], dtype=torch.long, device=device,
                        )
                    )
                    predicted = active_model.predict_latent(
                        active_model.encode(current), action_tensor, tokens,
                    )
                    nearest = (
                        None if continuous else
                        int(torch.cdist(predicted, code_latent).argmin())
                    )
                next_state = public_transition(grid, state, plan.action, rule)
                if online_initial_count is not None:
                    successor_observation = public_render(grid, next_state)
                    latent_mse = float(torch.nn.functional.mse_loss(
                        predicted,
                        active_model.encode(torch.from_numpy(
                            successor_observation[None]
                        ).to(device)),
                    ))
                    online_predictions.append({
                        "online_mode": count,
                        "context_records": len(observed),
                        "correct": (
                            None if continuous else
                            free_states[nearest] == next_state
                        ),
                        "changed": state != next_state,
                        "latent_mse": latent_mse,
                    })
                    observed.append((
                        current[0].cpu().numpy(),
                        np.asarray(plan.action, dtype=np.float32)
                        if continuous else plan.action,
                        successor_observation,
                    ))
                state = next_state
            success = public_success(grid, state, goal, velocity_scale)
            action_array = np.asarray(actions, dtype=np.float32)
            rows.append({
                "environment_index": environment,
                "map_seed": seed,
                "rule_name": rule_name,
                "context_rule_name": str(
                    context_rules[context_environment % len(context_rules)]
                ),
                "context_map_seed": int(
                    context_seeds[context_environment // len(context_rules)]
                ),
                "context_intervention_id": intervention["intervention_id"],
                "input_context_records": (
                    count if online_initial_count is not None else int(count)
                ),
                "online_initial_context_records": online_initial_count,
                "online_final_context_records": (
                    len(observed) if online_initial_count is not None else None
                ),
                "success": success,
                "steps": len(actions),
                "oracle_steps": oracle,
                "spl": float(oracle / max(oracle, len(actions))) if success else 0.0,
                "actions": actions,
                "predicted_trajectory_costs": predicted_costs,
                "adaptation": (
                    asdict(adaptation_result)
                    if adaptation_result is not None else None
                ),
                "online_prediction": (
                    online_predictions if online_initial_count is not None else None
                ),
                "online_context_diagnostics": {
                    "action_counts": (
                        None if continuous else
                        np.bincount(actions, minlength=5).tolist()
                    ),
                    "action_norm": (
                        {
                            "mean": float(np.linalg.norm(
                                action_array, axis=1,
                            ).mean()),
                            "maximum": float(np.linalg.norm(
                                action_array, axis=1,
                            ).max()),
                        } if continuous and len(action_array) else None
                    ),
                    "changed_records": sum(item["changed"] for item in online_predictions),
                    "distinct_context_current_states": len({
                        item[0].tobytes() for item in observed
                    }),
                } if online_initial_count is not None else None,
            })
        print(json.dumps({
            "completed": completed, "total": len(environment_indices),
            "rule": rule_name,
        }), flush=True)
    summary, online_prediction_summary = navigation_summaries(
        rows, modes, online_modes, args.online,
    )
    output = {
        "schema": (
            "strict-generic-latent-distance-cem-adaptation-evaluation-v1"
            if adaptation is not None else
            "strict-generic-latent-distance-planner-evaluation-v3"
            if "beam_width" in planner else
            "strict-generic-latent-distance-cem-evaluation-v2"
        ),
        "classification": (
            "retrospective navigation reevaluation on previously inspected tasks"
            if args.retrospective else
            "privileged evaluator-only WM diagnostic; not deployable navigation"
            if args.distance_mode == "oracle" else
            "source-validation planner diagnosis; not final evaluation"
            if args.evaluation_split == "validation" else
            "development-only planner evaluation"
            if args.evaluation_split == "development" else
            "untouched held-out final planner evaluation"
        ),
        "evaluation_split": args.evaluation_split,
        "world_model_sha256": file_sha256(args.world_model),
        "distance_head_sha256": file_sha256(args.distance_head) if args.distance_head is not None else None,
        "distance_mode": args.distance_mode,
        "execution": execution_metadata(device, model),
        "elapsed_seconds": time.monotonic() - started,
        "evaluation_parallelism": args.evaluation_parallelism,
        "search": args.search,
        "rollout_execution": (planner.get("rollout_execution","eager") if args.search=="cem" and device.type=="cuda" and not continuous else "eager"),
        "branch": navigation_branch(args.distance_mode, args.search, head),
        "oracle_distance_definition": "mechanism_action_distance" if args.distance_mode == "oracle" else None,
        "oracle_nearest_state_distance_compute_mode": (
            head.distance_compute_mode if args.distance_mode == "oracle" else None
        ),
        "predicted_latents_snapped_to_codebook_in_rollouts": False,
        "auxiliary_terminal_head_sha256": (
            file_sha256(args.auxiliary_terminal_head)
            if args.auxiliary_terminal_head is not None else None
        ),
        "config_sha256": config_hash,
        "setting_sha256": setting_sha256(config, experiment_id),
        "adaptation": (
            None if adaptation is None else {
                **adaptation,
                "selection_path": str(args.adaptation_selection),
                "selection_sha256": file_sha256(args.adaptation_selection),
            }
        ),
        "command": shlex.join(sys.argv),
        "evaluator_sha256": file_sha256(Path(__file__)),
        "environment_sha256": file_sha256(ROOT / "src/world_model_icl/environment.py"),
        "planner_sha256": file_sha256(ROOT / "src/world_model_icl/planner.py"),
        "distance_module_sha256": file_sha256(ROOT / "src/world_model_icl/distance.py"),
        "evaluation_data_sha256": file_sha256(args.evaluation_data),
        "checkpoint_seed": model_manifest["seed"],
        "experiment_id": experiment_id,
        "distance_head_experiment_id": head_experiment_id,
        "auxiliary_terminal_head_experiment_id": (
            auxiliary_head_experiment_id
        ),
        "target_experiment_id": target_experiment_id,
        "target_setting_sha256": setting_sha256(config, target_experiment_id),
        "benchmark": experiment.get("benchmark", "mechanism_grid"),
        "context_rule_offset": args.context_rule_offset,
        "context_intervention": intervention,
        "context_data_experiment_id": (
            None if external_context_manifest is None
            else external_context_manifest["experiment_id"]
        ),
        "context_data_sha256": (
            None if external_context_manifest is None else file_sha256(
                ROOT / "data" / external_context_manifest["experiment_id"]
                / f"{args.evaluation_split}.npz"
            )
        ),
        "evaluation_seed": args.evaluation_seed,
        "planner": (
            "CEM over continuous action vectors and recursively predicted WM latents"
            if model.config.action_type == "continuous" else
            planner["type"]
        ),
        "navigation_task": navigation_task,
        "planner_inputs": (
            "current public observation, public goal observation, and an "
            "explicitly adapted WM fitted from K raw context transitions"
            if adaptation is not None else
            "current public observation, public goal observation, and all K "
            "raw context transitions"
        ),
        "distance_head_input": (
            "predicted successor WM latent and frozen-encoded public goal "
            "observation latent"
        ),
        "true_transition_inside_rollouts": False,
        "state_enumeration": False,
        "map_graph_or_shortest_path_search": False,
        "collision_tabu_or_failure_memory": False,
        "action_matching_or_context_filtering": False,
        "test_weight_updates": (
            adaptation_update_budget(adaptation)
            if adaptation is not None else 0
        ),
        "test_weight_update_scope": (
            "fresh successor-predictor copy per environment and K"
            if adaptation is not None
            and adaptation["method_id"] == "B4" else "none"
        ),
        "online_initial_context_counts": (
            online_initial_counts if args.online else []
        ),
        "horizon": planner["horizon"],
        "population": planner.get("population") if "beam_width" not in planner else None,
        "iterations": planner.get("iterations") if "beam_width" not in planner else None,
        "elites": planner.get("elites") if "beam_width" not in planner else None,
        "beam_width": planner.get("beam_width"),
        "rollout_evaluations_per_replan": (
            planner["iterations"] * planner["population"] * planner["horizon"]
            * (model.config.num_actions if planner.get(
                "action_energy_cost_mode", "raw_scalar",
            ) == "within_state_nll" else 1)
            if "beam_width" not in planner else
            discrete_beam_rollout_evaluations(
                model.config.num_actions, planner["horizon"],
                planner["beam_width"],
            )
        ),
        "distribution_smoothing": planner.get(
            "distribution_smoothing", 1.0,
        ),
        "sample_final_action": planner.get("sample_final_action", False),
        "categorical_pseudocount": planner.get("categorical_pseudocount", 1e-3) if not continuous else None,
        "action_energy_cost_mode": planner.get(
            "action_energy_cost_mode", "raw_scalar",
        ) if not continuous else None,
        "continuous_sampling_mode": planner.get(
            "continuous_sampling_mode", "gaussian",
        ) if continuous else None,
        "continuous_noise_correlation": planner.get(
            "continuous_noise_correlation", 0.0,
        ) if continuous else None,
        "final_action_selection": (
            planner.get(
                "continuous_final_action_selection", "best_sequence",
            ) if continuous else planner.get(
                "final_action_selection",
                ("distribution_sample" if planner.get(
                    "sample_final_action", False,
                ) else "best_sequence"),
            )
        ),
        "trajectory_cost_mode": planner.get("trajectory_cost_mode", "mean"),
        "terminal_distance_weight": planner.get(
            "terminal_distance_weight", 1.0,
        ),
        "auxiliary_terminal_weight": planner.get(
            "auxiliary_terminal_weight", 0.0,
        ),
        "trajectory_discount": planner.get("trajectory_discount", 1.0),
        "episode_budget": planner["episode_budget"],
        "environment_offset": args.environment_offset,
        "environment_limit": len(environment_indices),
        "summary": summary,
        "online_prediction_summary": online_prediction_summary,
        "rows": rows,
    }
    output["configured_planner"] = planner
    output.update(search_execution_metadata(args.search, model.config.num_actions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
