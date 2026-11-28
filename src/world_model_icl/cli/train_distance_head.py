#!/usr/bin/env python3
"""Train one source-only scalar head on frozen WM successor predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
import torch.nn.functional as F

from world_model_icl.paths import project_root, ensure_writable_output

ROOT = project_root()

from world_model_icl.checkpoint import (  # noqa: E402
    load_distance_head, load_world_model,
)
from world_model_icl.data import (  # noqa: E402
    collect_source_policy_occupancy, data_setting_sha256,
    distance_head_setting_sha256, evenly_spaced_environment_indices,
    experiment_data_spec,
    experiment_distance_head_spec, file_sha256,
    head_data_source_experiment, head_training_data_experiment,
    head_validation_data_experiment,
    load_config, load_dataset,
    manifest_matches_setting, sample_distance_batch,
    sample_mechanism_action_group_batch,
    sample_training_context_count, setting_sha256,
    world_model_setting_sha256, validate_dataset_partitions,
)
from world_model_icl.distance import (  # noqa: E402
    EndpointContextDistanceHead, MixtureEndpointDistanceHead,
    JointEndpointActionValueHead,
    JointActionEnergyHead, JointOrdinalActionValueHead,
    LatentL2DistanceHead, LatentTokenDistanceHead, ResidualContextDistanceHead,
    OrdinalDistanceHead, ProjectedGoalMetricHead,
    PairwiseEndpointPreferenceHead, ResidualEndpointDecisionHead,
    RolloutTreeActionHead, ScalarDistanceHead,
    GlobalDistanceFieldHead,
    action_value_distribution_loss, binary_distance_loss,
    multi_optimal_action_energy_loss, pairwise_distance_order_loss,
    scalar_distance_loss, score_distance_head,
)
from world_model_icl.environment import public_environment_from_spec  # noqa: E402
from world_model_icl.compute import execution_metadata, configure_execution, configure_module_execution  # noqa: E402


def source_subset(
    arrays: dict, count: int, *, complete_rule_sets: int | None = None,
    hybrid_complete_maps: int = 0,
    first_complete_maps: bool = False,
    query_records: int | None = None,
) -> tuple[dict, np.ndarray]:
    if complete_rule_sets is None:
        indices = evenly_spaced_environment_indices(
            len(arrays["query_action"]), count,
        )
    elif not hybrid_complete_maps:
        total = len(arrays["query_action"])
        if (complete_rule_sets < 2 or total % complete_rule_sets
                or count % complete_rule_sets):
            raise ValueError(
                "mechanism-contrast subsets require complete source rule sets"
            )
        maps = (np.arange(count // complete_rule_sets) if first_complete_maps else
                evenly_spaced_environment_indices(total // complete_rule_sets, count // complete_rule_sets))
        indices = (
            maps[:, None] * complete_rule_sets
            + np.arange(complete_rule_sets)[None]
        ).reshape(-1)
    else:
        total = len(arrays["query_action"])
        if (total % complete_rule_sets or hybrid_complete_maps < 1
                or hybrid_complete_maps * complete_rule_sets >= count):
            raise ValueError("invalid hybrid mechanism-contrast subset")
        map_count = total // complete_rule_sets
        maps = evenly_spaced_environment_indices(
            map_count, hybrid_complete_maps,
        )
        required = set((
            maps[:, None] * complete_rule_sets
            + np.arange(complete_rule_sets)[None]
        ).reshape(-1).tolist())
        base_count = count - len(required)
        required.update(map(int, evenly_spaced_environment_indices(
            total, base_count,
        )))
        for candidate in evenly_spaced_environment_indices(total, total):
            if len(required) >= count:
                break
            required.add(int(candidate))
        indices = np.asarray(sorted(required), dtype=np.int64)
        if len(indices) != count:
            raise ValueError("could not construct hybrid contrast subset")
    if query_records is not None:
        if (not isinstance(query_records, int) or isinstance(query_records, bool)
                or not 1 <= query_records <= arrays["query_action"].shape[1]):
            raise ValueError("head query prefix exceeds available source records")
    # Complete first-map subsets are contiguous; keep memory-mapped RGB views.
    contiguous = np.array_equal(indices, np.arange(len(indices)))
    selected = {}
    for name, value in arrays.items():
        view = value[:, :query_records] if query_records is not None and name.startswith("query_") else value
        selected[name] = view[:len(indices)] if contiguous else view[indices]
    return selected, indices


def original_environment_indices(
    manifest: dict, selected_indices: np.ndarray,
) -> np.ndarray:
    """Resolve execution-cache rows back to immutable source-data rows."""
    mapping = manifest.get("source_environment_indices")
    if mapping is None:
        return np.asarray(selected_indices, dtype=np.int64)
    mapping = np.asarray(mapping, dtype=np.int64)
    if mapping.ndim != 1 or len(mapping) < len(selected_indices):
        raise ValueError("invalid source-environment index mapping")
    return mapping[np.asarray(selected_indices, dtype=np.int64)]


def source_environments(manifest, indices, experiment):
    """Evaluator metadata used only to construct source rollout labels."""
    cache = {}
    rules_per_map = len(manifest["rules"])
    seeds = manifest["logical_map_seeds"]
    environments = []
    for index in indices:
        original = int(index)
        seed = int(seeds[original // rules_per_map])
        if seed not in cache:
            cache[seed] = public_environment_from_spec(seed, experiment)
        environments.append(cache[seed])
    return environments


def source_environment_seeds(manifest, indices) -> list[int]:
    """Map selected environment rows to their immutable logical map seeds."""
    rules_per_map = len(manifest["rules"])
    seeds = manifest["logical_map_seeds"]
    return [int(seeds[int(index) // rules_per_map]) for index in indices]


def save_parameter_free_latent_l2(
    args, sidecar: Path, config: dict, counts: list[int], model,
    model_manifest: dict, model_experiment_id: str, experiment_id: str,
    spec: dict,
) -> None:
    """Materialize the registered L2 interface without loading label data.

    Latent L2 has no learned parameters and consumes no source labels.  Loading
    multi-layout source arrays merely to report a validation number can require
    tens of gigabytes while changing neither the checkpoint nor any decision.
    Its manifest therefore records the absence of source-data use explicitly.
    """
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "distance_head": {},
        "latent_dim": model.config.latent_dim,
        "normalization": spec["normalization"],
        "head_type": "latent_l2_goal_distance_v1",
    }, args.output)
    supervision = {"type": "latent_l2"}
    training_counts = list(spec.get("training_context_counts", counts))
    manifest = {
        "schema": "strict-scalar-predicted-successor-goal-distance-v1",
        "classification": "parameter-free downstream diagnostic cost",
        "head_id": spec["head_id"],
        "resolved_head_spec_sha256": hashlib.sha256(json.dumps(
            spec, sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest(),
        "experiment_id": experiment_id,
        "world_model_experiment_id": model_experiment_id,
        "config_sha256": file_sha256(args.config),
        "setting_sha256": setting_sha256(config, experiment_id),
        "distance_head_setting_sha256": distance_head_setting_sha256(
            config, experiment_id,
        ),
        "world_model_sha256": file_sha256(args.world_model),
        "world_model_seed": model_manifest["seed"],
        "source_data_used": False,
        "source_train_sha256": None,
        "source_validation_sha256": None,
        "seed": args.seed,
        "input": (
            "frozen WM predicted successor latent and independently encoded "
            "public goal observation latent"
        ),
        "true_successor_as_head_input": False,
        "context_or_action_as_direct_head_input": False,
        "current_latent_as_direct_head_input": False,
        "public_action_as_direct_head_input": False,
        "successor_representation": "observation_latent",
        "transition_conditioning": "none",
        "head_output": "independent_scalar",
        "context_conditioning": "none",
        "coordinate_or_collision_as_head_input": False,
        "objective": spec["loss"],
        "supervision": supervision,
        "label_fraction": 1.0,
        "pairwise_order_weight": 0.0,
        "normalization": spec["normalization"],
        "context_counts": counts,
        "training_context_counts": training_counts,
        "training_context_count_sampling": spec.get(
            "context_count_sampling", "registered",
        ),
        "sampled_training_context_count_histogram": {},
        "sampled_training_context_count_mean": None,
        "source_label_rollout_horizons": [],
        "true_source_rollout_used_for_labels_only": False,
        "configured_full_label_steps": 0,
        "planned_steps": 0,
        "steps": 0,
        "early_stopping": None,
        "stopped_early": False,
        "best_source_validation_loss": None,
        "history": [],
        "checkpoint_sha256": file_sha256(args.output),
        "command": shlex.join(sys.argv),
        "trainer_sha256": file_sha256(Path(__file__)),
    }
    sidecar.write_text(json.dumps(manifest, indent=2) + "\n")


@torch.no_grad()
def frozen_latents(model, batch, successor_representation="observation_latent"):
    (current, action, context_current, context_action,
     context_successor, goal, target) = batch
    one_step_ndim = 1 if model.config.action_type == "discrete" else 2
    rollout_ndim = one_step_ndim + 1
    tokens = model.encode_context(
        context_current, context_action, context_successor,
    )
    if action.ndim == one_step_ndim:
        current_latent = model.encode(current)
        _, successor = model.predict_latent_and_representation(
            current_latent, action, tokens,
            representation=successor_representation,
        )
    elif action.ndim == rollout_ndim and action.shape[1] >= 1:
        latent = model.encode(current)
        successor = None
        for step_action in action.unbind(dim=1):
            latent, successor = model.predict_latent_and_representation(
                latent, step_action, tokens,
                representation=successor_representation,
            )
        assert successor is not None
    else:
        suffix = "" if model.config.action_type == "discrete" else ",A"
        raise ValueError(
            f"source head actions must be [B{suffix}] or nonempty [B,H{suffix}]"
        )
    return (
        successor.detach(), model.encode(goal).detach(), target,
        tokens.detach(),
    )


@torch.no_grad()
def frozen_grouped_action_latents(
    model, batch, successor_representation="observation_latent",
    transition_conditioning="none", include_bellman_current=False,
    decision_rollout_depth=0,
):
    """Predict all public action successors without exposing source labels."""
    if len(batch) == 6:
        (current, context_current, context_action, context_successor,
         goal, optimal_action_mask) = batch
        prefix_start = prefix_actions = None
    elif len(batch) == 8:
        (current, context_current, context_action, context_successor,
         goal, optimal_action_mask, prefix_start, prefix_actions) = batch
    else:
        raise ValueError("invalid grouped latent batch")
    if model.config.action_type != "discrete" or model.config.num_actions != 5:
        raise ValueError("action-energy supervision requires five discrete actions")
    tokens = model.encode_context(
        context_current, context_action, context_successor,
    )
    current_latent = model.encode(
        current if prefix_start is None else prefix_start
    )
    if prefix_actions is not None:
        for offset in range(prefix_actions.shape[1]):
            current_latent = model.predict_latent(
                current_latent, prefix_actions[:, offset], tokens,
            )
    actions = torch.arange(5, device=current.device).repeat(len(current))
    rollout_levels = ()
    if decision_rollout_depth:
        if (decision_rollout_depth != 2
                or successor_representation != "observation_latent"):
            raise ValueError("decision rollout requires depth-two observation latents")
        rollout_levels = model.predict_discrete_action_tree(
            current_latent, tokens, depth=decision_rollout_depth,
        )
        successor_state = rollout_levels[0].reshape(len(current) * 5, -1)
        successor = successor_state
    else:
        successor_state, successor = model.predict_latent_and_representation(
            current_latent.repeat_interleave(5, dim=0), actions, tokens,
            representation=successor_representation,
        )
    goal_latent = model.encode(goal).repeat_interleave(5, dim=0)
    result = (
        successor.detach(), goal_latent.detach(), optimal_action_mask,
        tokens.detach(),
    )
    if transition_conditioning in (
        "current_latent", "current_latent_and_action",
    ):
        result += (current_latent.repeat_interleave(5, dim=0).detach(),)
    if transition_conditioning == "current_latent_and_action":
        result += (actions.detach(),)
    if decision_rollout_depth:
        result += (tuple(level.detach() for level in rollout_levels),)
    if (include_bellman_current
            and transition_conditioning == "current_latent_and_action"):
        selected_action = (
            optimal_action_mask.to(torch.int64).argmax(dim=1)
            if optimal_action_mask.dtype == torch.bool else
            optimal_action_mask.argmin(dim=1)
        )
        selected_state = successor_state.reshape(
            len(current), 5, -1,
        )[torch.arange(len(current), device=current.device), selected_action]
        second_actions = torch.arange(
            5, device=current.device,
        ).repeat(len(current))
        _, second_successor = model.predict_latent_and_representation(
            selected_state.repeat_interleave(5, dim=0), second_actions,
            tokens, representation=successor_representation,
        )
        result += (
            second_successor.detach(),
            selected_state.repeat_interleave(5, dim=0).detach(),
            second_actions.detach(),
            selected_action.detach(),
        )
    elif include_bellman_current:
        result += (current_latent.detach(),)
    return result


class FrozenGroupedLatentCache:
    """Memoize deterministic frozen-WM features without changing sampling.

    The cache keys contain only public RGB bytes plus loader environment
    indices.  They are execution metadata and are never passed to either the
    head or planner.  Labels and RNG draws remain owned by the data sampler.
    """

    def __init__(
        self, model, successor_representation="observation_latent",
        transition_conditioning="none", include_bellman_current=False,
        decision_rollout_depth=0,
    ) -> None:
        self.model = model
        self.successor_representation = successor_representation
        self.transition_conditioning = transition_conditioning
        self.include_bellman_current = bool(include_bellman_current)
        self.decision_rollout_depth = int(decision_rollout_depth)
        if self.decision_rollout_depth not in (0, 2):
            raise ValueError("cached decision rollout depth must be zero or two")
        if self.decision_rollout_depth and self.include_bellman_current:
            raise ValueError("decision rollout and Bellman cache are exclusive")
        self.context: dict[tuple[int, int], torch.Tensor] = {}
        self.observation: dict[bytes, torch.Tensor] = {}
        self.successor: dict[tuple[int, int, bytes], torch.Tensor] = {}
        self.successor_state: dict[tuple[int, int, bytes], torch.Tensor] = {}
        self.second_successor: dict[tuple[int, int, bytes], torch.Tensor] = {}
        self.current: dict[tuple[int, int, bytes], torch.Tensor] = {}
        self.goal: dict[bytes, torch.Tensor] = {}

    @staticmethod
    def _image_key(image: torch.Tensor) -> bytes:
        return image.detach().cpu().numpy().tobytes()

    @torch.no_grad()
    def __call__(self, batch):
        if len(batch) == 7:
            (current, context_current, context_action, context_successor,
             goal, optimal_action_mask, environment_indices) = batch
            prefix_start = prefix_actions = None
        elif len(batch) == 9:
            (current, context_current, context_action, context_successor,
             goal, optimal_action_mask, prefix_start, prefix_actions,
             environment_indices) = batch
        else:
            raise ValueError("invalid cached grouped latent batch")
        batch_size = len(current)
        groups, context_count = context_action.shape[:2]
        if groups < 1 or batch_size % groups:
            raise ValueError("cached grouped batch has invalid task groups")
        per_group = batch_size // groups
        group_environments = np.asarray(environment_indices)[::per_group]
        if not np.array_equal(
            np.repeat(group_environments, per_group), environment_indices,
        ):
            raise ValueError("cached grouped batch is not environment contiguous")

        for offset, environment_value in enumerate(group_environments):
            environment = int(environment_value)
            key = (environment, int(context_count))
            if key in self.context:
                continue
            available = sorted(
                count for candidate, count in self.context
                if candidate == environment
            )
            larger = next(
                (count for count in available if count > context_count), None,
            )
            if larger is not None:
                self.context[key] = self.context[
                    (environment, larger)
                ][:context_count]
                continue
            previous = available[-1] if available else 0
            suffix = self.model.encode_context(
                context_current[offset:offset + 1, previous:context_count],
                context_action[offset:offset + 1, previous:context_count],
                context_successor[offset:offset + 1, previous:context_count],
            )[0]
            prefix = (
                self.context[(environment, previous)]
                if previous else suffix.new_empty((0, suffix.shape[-1]))
            )
            self.context[key] = torch.cat((prefix, suffix), dim=0).detach()
        tokens = torch.stack([
            self.context[(int(environment), int(context_count))]
            for environment in group_environments
        ])

        latent_inputs = current if prefix_start is None else prefix_start
        observation_keys = [self._image_key(image) for image in latent_inputs]
        current_keys = [
            image_key + (
                b"" if prefix_actions is None else
                prefix_actions[offset].detach().cpu().numpy().tobytes()
            )
            for offset, image_key in enumerate(observation_keys)
        ]
        missing: dict[tuple[int, int, bytes], int] = {}
        for offset, (environment, image_key) in enumerate(zip(
            environment_indices, current_keys, strict=True,
        )):
            key = (int(environment), int(context_count), image_key)
            missing.setdefault(key, offset)
        missing = {
            key: offset for key, offset in missing.items()
            if key not in self.successor
        }
        if missing:
            keys = list(missing)
            offsets = [missing[key] for key in keys]
            offset_tensor = torch.as_tensor(
                offsets, dtype=torch.long, device=current.device,
            )
            missing_observations: dict[bytes, int] = {}
            for offset in offsets:
                image_key = observation_keys[offset]
                if image_key not in self.observation:
                    missing_observations.setdefault(image_key, offset)
            if missing_observations:
                image_keys = list(missing_observations)
                image_offsets = torch.as_tensor(
                    [missing_observations[value] for value in image_keys],
                    dtype=torch.long, device=current.device,
                )
                encoded = self.model.encode(latent_inputs[image_offsets])
                for image_key, value in zip(
                    image_keys, encoded, strict=True,
                ):
                    self.observation[image_key] = value.detach()
            current_latent = torch.stack([
                self.observation[observation_keys[offset]]
                for offset in offsets
            ])
            if prefix_actions is not None:
                selected_prefix_actions = prefix_actions[offset_tensor]
                for prefix_offset in range(selected_prefix_actions.shape[1]):
                    current_latent = self.model.predict_latent(
                        current_latent,
                        selected_prefix_actions[:, prefix_offset],
                        torch.stack([
                            self.context[(environment, context_count)]
                            for environment, context_count, _ in keys
                        ]),
                    )
            actions = torch.arange(
                5, dtype=torch.long, device=current.device,
            ).repeat(len(keys))
            context_for_states = torch.stack([
                self.context[(environment, context_count)]
                for environment, context_count, _ in keys
            ])
            predicted_state, predicted = self.model.predict_latent_and_representation(
                current_latent.repeat_interleave(5, dim=0), actions,
                context_for_states,
                representation=self.successor_representation,
            )
            predicted = predicted.reshape(len(keys), 5, -1)
            predicted_state = predicted_state.reshape(len(keys), 5, -1)
            second_state = None
            if self.decision_rollout_depth:
                second_actions = torch.arange(
                    5, dtype=torch.long, device=current.device,
                ).repeat(len(keys) * 5)
                second_state = self.model.predict_latent(
                    predicted_state.reshape(len(keys) * 5, -1)
                    .repeat_interleave(5, dim=0),
                    second_actions, context_for_states,
                ).reshape(len(keys), 5, 5, -1)
            for key, value, state_value, current_value in zip(
                keys, predicted, predicted_state, current_latent, strict=True,
            ):
                self.successor[key] = value.detach()
                self.successor_state[key] = state_value.detach()
                self.current[key] = current_value.detach()
            if second_state is not None:
                for key, value in zip(keys, second_state, strict=True):
                    self.second_successor[key] = value.detach()
        successor = torch.stack([
            self.successor[(int(environment), int(context_count), image_key)]
            for environment, image_key in zip(
                environment_indices, current_keys, strict=True,
            )
        ]).reshape(batch_size * 5, -1)

        goal_keys = [self._image_key(image) for image in goal]
        missing_goals: dict[bytes, int] = {}
        for offset, key in enumerate(goal_keys):
            if key not in self.goal:
                missing_goals.setdefault(key, offset)
        if missing_goals:
            keys = list(missing_goals)
            offsets = [missing_goals[key] for key in keys]
            encoded = self.model.encode(goal[torch.as_tensor(
                offsets, dtype=torch.long, device=goal.device,
            )])
            for key, value in zip(keys, encoded, strict=True):
                self.goal[key] = value.detach()
        goal_latent = torch.stack([self.goal[key] for key in goal_keys])
        result = (
            successor, goal_latent.repeat_interleave(5, dim=0),
            optimal_action_mask, tokens,
        )
        if self.transition_conditioning in (
            "current_latent", "current_latent_and_action",
        ):
            current_latent = torch.stack([
                self.current[(int(environment), int(context_count), image_key)]
                for environment, image_key in zip(
                    environment_indices, current_keys, strict=True,
                )
            ]).repeat_interleave(5, dim=0)
            result += (current_latent,)
        if self.transition_conditioning == "current_latent_and_action":
            result += (torch.arange(
                5, dtype=torch.long, device=current.device,
            ).repeat(batch_size),)
        if self.decision_rollout_depth:
            first_level = torch.stack([
                self.successor_state[
                    (int(environment), int(context_count), image_key)
                ]
                for environment, image_key in zip(
                    environment_indices, current_keys, strict=True,
                )
            ])
            second_level = torch.stack([
                self.second_successor[
                    (int(environment), int(context_count), image_key)
                ]
                for environment, image_key in zip(
                    environment_indices, current_keys, strict=True,
                )
            ])
            result += ((first_level, second_level),)
        if (self.include_bellman_current
                and self.transition_conditioning
                == "current_latent_and_action"):
            first_states = torch.stack([
                self.successor_state[
                    (int(environment), int(context_count), image_key)
                ]
                for environment, image_key in zip(
                    environment_indices, current_keys, strict=True,
                )
            ])
            selected_action = (
                optimal_action_mask.to(torch.int64).argmax(dim=1)
                if optimal_action_mask.dtype == torch.bool else
                optimal_action_mask.argmin(dim=1)
            )
            selected_state = first_states[
                torch.arange(batch_size, device=current.device),
                selected_action,
            ]
            second_action = torch.arange(
                5, dtype=torch.long, device=current.device,
            ).repeat(batch_size)
            _, second_successor = self.model.predict_latent_and_representation(
                selected_state.repeat_interleave(5, dim=0), second_action,
                tokens, representation=self.successor_representation,
            )
            result += (
                second_successor.detach(),
                selected_state.repeat_interleave(5, dim=0).detach(),
                second_action, selected_action,
            )
        elif self.include_bellman_current:
            current_latent = torch.stack([
                self.current[(int(environment), int(context_count), image_key)]
                for environment, image_key in zip(
                    environment_indices, current_keys, strict=True,
                )
            ])
            result += (current_latent,)
        return result

    def statistics(self) -> dict[str, int]:
        statistics = {
            "context_entries": len(self.context),
            "observation_entries": len(self.observation),
            "successor_state_entries": len(self.successor),
            "goal_image_entries": len(self.goal),
        }
        if (self.transition_conditioning in (
                "current_latent", "current_latent_and_action",
        ) or self.include_bellman_current):
            statistics["current_state_entries"] = len(self.current)
        if self.decision_rollout_depth:
            statistics["second_successor_entries"] = len(self.second_successor)
        return statistics


def head_prediction(
    head, successor, goal, target, context_tokens=None,
    current_latent=None, action=None, decision_rollout_levels=None,
):
    """Return one score per grouped candidate without applying supervision."""
    ordinal_logits = None
    if getattr(head, "rollout_tree_action_policy", False):
        if (decision_rollout_levels is None or current_latent is None
                or action is None):
            raise ValueError("rollout-tree policy requires complete frozen rollouts")
        groups, actions = target.shape
        prediction = head.forward_tree(
            current_latent.reshape(groups, actions, -1)[:, 0],
            decision_rollout_levels,
            goal.reshape(groups, actions, -1)[:, 0],
            context_tokens,
        )
    elif getattr(head, "ordinal_action_value", False):
        ordinal_logits = head.forward_logits(
            successor, goal, context_tokens,
            current_latent=current_latent, action=action,
        )
        prediction = head.expected_value(ordinal_logits)
    else:
        prediction = (
            head(
                successor, goal, context_tokens,
                current_latent=current_latent,
                action=(
                    action if getattr(
                        head, "transition_conditioning", "none",
                    ) == "current_latent_and_action" else None
                ),
            )
            if getattr(head, "transition_conditioning", "none") in (
                "current_latent", "current_latent_and_action",
            ) else head(successor, goal, context_tokens)
        )
    return prediction, ordinal_logits


def source_successor_perturbation(successor, scale):
    """Training-only frozen-feature robustness;zero preserves tensor/RNG exactly."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or not 0 <= scale <= 1:
        raise ValueError("source successor noise scale must be finite in [0,1]")
    if not scale:
        return successor
    if successor.ndim != 2:
        raise ValueError("successor noise supports ordinary two-input scalar batches only")
    value = successor.detach()
    spread = value.std(dim=0, unbiased=False)
    return value + float(scale) * spread * torch.randn_like(value)


def head_loss(
    head, successor, goal, target, context_tokens=None, pairwise_order_weight=0.0,
    supervision_type="geodesic", grouped_action_order_weight=0.0,
    grouped_action_temperature=1.0, current_latent=None,
    action=None, grouped_action_focal_gamma=0.0,
    bellman_consistency_weight=0.0, bellman_current_latent=None,
    normalization=1.0, bellman_second_successor=None,
    bellman_second_current=None, bellman_second_action=None,
    bellman_selected_action=None,
    decision_rollout_levels=None,
    underestimation_weight=1.0,
):
    if isinstance(head, GlobalDistanceFieldHead):
        return head.supervised_loss(successor, goal, target)
    prediction, ordinal_logits = head_prediction(
        head, successor, goal, target, context_tokens,
        current_latent=current_latent, action=action,
        decision_rollout_levels=decision_rollout_levels,
    )
    if supervision_type == "mechanism_action_ranking":
        return multi_optimal_action_energy_loss(
            prediction.reshape(target.shape), target,
            grouped_action_temperature, grouped_action_focal_gamma,
        )
    if supervision_type == "mechanism_action_distribution":
        return action_value_distribution_loss(
            prediction.reshape(target.shape), target,
            grouped_action_temperature,
        )
    if supervision_type in (
        "mechanism_grouped_value", "mechanism_grouped_advantage",
    ):
        grouped = prediction.reshape(target.shape)
        if ordinal_logits is not None:
            if supervision_type != "mechanism_grouped_value":
                raise ValueError("ordinal output requires absolute grouped values")
            thresholds = torch.arange(
                head.ordinal_thresholds, device=target.device,
                dtype=target.dtype,
            )
            ordinal_target = (
                target.reshape(-1, 1) * float(normalization)
                > thresholds[None]
            ).to(ordinal_logits.dtype)
            loss = F.binary_cross_entropy_with_logits(
                ordinal_logits, ordinal_target,
            )
        else:
            loss = scalar_distance_loss(
                grouped.reshape(-1), target.reshape(-1),
                underestimation_weight,
            )
        if grouped_action_order_weight:
            optimal = target == target.min(dim=1, keepdim=True).values
            loss = loss + grouped_action_order_weight * (
                multi_optimal_action_energy_loss(
                    grouped, optimal, grouped_action_temperature,
                    grouped_action_focal_gamma,
                )
            )
        if bellman_consistency_weight:
            if supervision_type != "mechanism_grouped_value":
                raise ValueError("Bellman loss requires absolute grouped values")
            conditioning = getattr(head, "transition_conditioning", "none")
            if conditioning not in ("none", "current_latent_and_action"):
                raise ValueError(
                    "unsupported Bellman grouped-value head conditioning"
                )
            if normalization <= 0:
                raise ValueError("Bellman normalization must be positive")
            if conditioning == "current_latent_and_action":
                if any(value is None for value in (
                    bellman_second_successor, bellman_second_current,
                    bellman_second_action, bellman_selected_action,
                )):
                    raise ValueError(
                        "Q Bellman consistency requires second-step public "
                        "WM predictions"
                    )
                second_prediction = head(
                    bellman_second_successor,
                    goal.reshape(target.shape[0], 5, -1)[:, 0]
                    .repeat_interleave(5, dim=0),
                    context_tokens,
                    current_latent=bellman_second_current,
                    action=bellman_second_action,
                ).reshape(-1, 5)
                backed_up = second_prediction.detach().min(dim=1).values + (
                    1.0 / float(normalization)
                )
                selected_target = target.gather(
                    1, bellman_selected_action[:, None],
                ).squeeze(1)
                backed_up = torch.where(
                    selected_target == 0,
                    torch.zeros_like(backed_up), backed_up,
                )
                selected_prediction = grouped.gather(
                    1, bellman_selected_action[:, None],
                ).squeeze(1)
                loss = loss + bellman_consistency_weight * (
                    scalar_distance_loss(selected_prediction, backed_up)
                )
            else:
                if bellman_current_latent is None:
                    raise ValueError(
                        "value Bellman consistency requires public current latent"
                    )
                groups = target.shape[0]
                grouped_goal = goal.reshape(groups, 5, -1)[:, 0]
                current_value = head(
                    bellman_current_latent, grouped_goal, context_tokens,
                )
                goal_value = head(grouped_goal, grouped_goal, context_tokens)
                # Public action 4 is the no-op. Its zero source label identifies
                # current == goal without exposing coordinates to the learner.
                terminal = target[:, 4] == 0
                backed_up = grouped.detach().min(dim=1).values + (
                    1.0 / float(normalization)
                )
                backed_up = torch.where(
                    terminal, torch.zeros_like(backed_up), backed_up,
                )
                bellman = scalar_distance_loss(current_value, backed_up)
                boundary = scalar_distance_loss(
                    goal_value, torch.zeros_like(goal_value),
                )
                loss = loss + bellman_consistency_weight * (
                    bellman + boundary
                )
        return loss
    loss = (
        binary_distance_loss(prediction, target)
        if supervision_type == "binary_temporal_contrast"
        else scalar_distance_loss(prediction, target)
    )
    if pairwise_order_weight:
        loss = loss + pairwise_order_weight * pairwise_distance_order_loss(
            prediction, target,
        )
    return loss


@torch.no_grad()
def validation_loss(
    head, batches, pairwise_order_weight=0.0,
    supervision_type="geodesic", grouped_action_order_weight=0.0,
    grouped_action_temperature=1.0,
    grouped_action_focal_gamma=0.0,
    bellman_consistency_weight=0.0, normalization=1.0,
    transition_conditioning="none", decision_rollout_depth=0,
    underestimation_weight=1.0,
):
    head.eval()
    return float(np.mean([
        head_loss(
            head, successor, goal, target, context_tokens,
            pairwise_order_weight,
            supervision_type, grouped_action_order_weight,
            grouped_action_temperature,
            current_latent=current_latent,
            action=(
                extra[1]
                if transition_conditioning == "current_latent_and_action"
                else None
            ),
            grouped_action_focal_gamma=grouped_action_focal_gamma,
            bellman_consistency_weight=bellman_consistency_weight,
            bellman_current_latent=(
                extra[-1]
                if (bellman_consistency_weight
                    and transition_conditioning == "none") else None
            ),
            normalization=normalization,
            bellman_second_successor=(
                extra[2]
                if (bellman_consistency_weight
                    and transition_conditioning
                    == "current_latent_and_action") else None
            ),
            bellman_second_current=(
                extra[3]
                if (bellman_consistency_weight
                    and transition_conditioning
                    == "current_latent_and_action") else None
            ),
            bellman_second_action=(
                extra[4]
                if (bellman_consistency_weight
                    and transition_conditioning
                    == "current_latent_and_action") else None
            ),
            bellman_selected_action=(
                extra[5]
                if (bellman_consistency_weight
                    and transition_conditioning
                    == "current_latent_and_action") else None
            ),
            decision_rollout_levels=(
                extra[2] if decision_rollout_depth else None
            ),
            underestimation_weight=underestimation_weight,
        ).item()
        for successor, goal, target, context_tokens, *extra in batches
        for current_latent in [
            extra[0] if transition_conditioning != "none" else None
        ]
    ]))


@torch.no_grad()
def validation_optimal_action_tie_rate(
    head, batches, transition_conditioning="none", decision_rollout_depth=0,
):
    """Source-validation decision metric used only for checkpoint selection."""
    head.eval()
    correct = total = 0
    for successor, goal, target, context_tokens, *extra in batches:
        current_latent = (
            extra[0] if transition_conditioning != "none" else None
        )
        prediction, _ = head_prediction(
            head, successor, goal, target, context_tokens,
            current_latent=current_latent,
            action=(
                extra[1]
                if transition_conditioning == "current_latent_and_action"
                else None
            ),
            decision_rollout_levels=(
                extra[2] if decision_rollout_depth else None
            ),
        )
        prediction = prediction.reshape(target.shape)
        optimal = (
            target if target.dtype == torch.bool else
            target == target.min(dim=1, keepdim=True).values
        )
        selected = prediction.argmin(dim=1)
        correct += int(optimal.gather(1, selected[:, None]).sum())
        total += int(target.shape[0])
    if not total:
        raise ValueError("action-ranking validation requires nonempty batches")
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument(
        "--base-distance-head", type=Path,
        help="Frozen context-free geometric head for a registered residual study",
    )
    parser.add_argument(
        "--initial-distance-head", type=Path,
        help="Frozen behavior head used to initialize a registered DAgger stage",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "src/world_model_icl/configs/strict_mechanism_grid.json")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--cache-frozen-grouped-latents", action="store_true",
        help=(
            "Memoize deterministic frozen-WM features for grouped mechanism "
            "supervision; changes execution only, not batches or labels"
        ),
    )
    parser.add_argument(
        "--head-study-id", default=None,
        help="Registered source-only head study applied to the frozen WM",
    )
    args = parser.parse_args()
    ensure_writable_output(args.output)
    sidecar = args.output.with_suffix(args.output.suffix + ".manifest.json")
    if args.output.exists() or sidecar.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    config = load_config(args.config)
    head_execution_id = (
        head_data_source_experiment(config, args.head_study_id)
        if args.head_study_id is not None else ""
    )
    if head_execution_id.startswith("ISOFLOP_"):
        configure_execution(config)
    counts = config["training"]["context_counts"]
    device = torch.device(args.device)
    model, model_manifest = load_world_model(args.world_model, device)
    execution_experiment_id = (
        head_execution_id or model_manifest.get("experiment_id", "")
    )
    is_scaling_head = execution_experiment_id.startswith("ISOFLOP_")
    if is_scaling_head:
        configure_module_execution(model, config)
    model_experiment_id = model_manifest.get("experiment_id", "M0")
    experiment_id = args.head_study_id or model_experiment_id
    spec = experiment_distance_head_spec(config, experiment_id)
    counts = list(spec.get("validation_context_counts", counts))
    head_training_data_id = head_training_data_experiment(
        config, experiment_id,
    )
    head_validation_data_id = head_validation_data_experiment(
        config, experiment_id,
    )
    experiment = experiment_data_spec(config, head_training_data_id)
    validation_experiment = experiment_data_spec(
        config, head_validation_data_id,
    )
    if not manifest_matches_setting(
        model_manifest, config, model_experiment_id, args.config,
    ):
        raise ValueError("world model and config do not match")
    if world_model_setting_sha256(
        config, experiment_id,
    ) != world_model_setting_sha256(config, model_experiment_id):
        raise ValueError("head study changes the frozen world-model setting")
    if spec.get("supervision", {}).get("type") == "latent_l2":
        save_parameter_free_latent_l2(
            args, sidecar, config, counts, model, model_manifest,
            model_experiment_id, experiment_id, spec,
        )
        return
    train, train_manifest = load_dataset(args.train, "train")
    validation, validation_manifest = load_dataset(args.validation, "validation")
    for manifest, expected_data_id in (
        (train_manifest, head_training_data_id),
        (validation_manifest, head_validation_data_id),
    ):
        data_experiment_id = manifest.get("experiment_id", "M0")
        if (not manifest_matches_setting(
                manifest, config, data_experiment_id, args.config,
            ) or data_setting_sha256(config, data_experiment_id)
                != data_setting_sha256(config, expected_data_id)):
            raise ValueError("distance-head source data and config do not match")
    if head_validation_data_id != head_training_data_id:
        validate_dataset_partitions([train_manifest, validation_manifest])
    goal_sampling = spec.get("grouped_goal_sampling", {"type": "uniform"})
    contrast_rules = (
        len(train_manifest["rules"])
        if spec.get("source_subset_policy") == "complete_rule_sets" or goal_sampling.get("type") in (
            "mechanism_contrast", "mechanism_contrast_mixture",
            "source_policy_occupancy_contrast_mixture",
        ) else None
    )
    hybrid_complete_maps = int(goal_sampling.get("complete_maps", 0))
    if spec["train_environments"] > len(train["query_action"]):
        raise ValueError(
            "registered train_environments exceeds the supplied source data"
        )
    if spec["validation_environments"] > len(validation["query_action"]):
        raise ValueError(
            "registered validation_environments exceeds the supplied source data"
        )
    train_query_records = spec.get("training_query_records_per_environment")
    if execution_experiment_id.startswith("ISOFLOP_SMOKE_") and train_query_records is not None:
        train_query_records = min(train_query_records, train["query_action"].shape[1])
    full_train_query_records = train["query_action"].shape[1]
    train, train_indices = source_subset(train, spec["train_environments"],
       complete_rule_sets=contrast_rules,
       hybrid_complete_maps=hybrid_complete_maps,
       first_complete_maps=is_scaling_head,
       query_records=train_query_records)
    validation, validation_indices = source_subset(
        validation, spec["validation_environments"],
        complete_rule_sets=(
            len(validation_manifest["rules"])
            if contrast_rules is not None else None
        ),
        hybrid_complete_maps=hybrid_complete_maps,
        first_complete_maps=is_scaling_head,
    )
    train_indices = original_environment_indices(train_manifest, train_indices)
    validation_indices = original_environment_indices(
        validation_manifest, validation_indices,
    )
    train_environments = source_environments(
        train_manifest, train_indices, experiment,
    )
    validation_environments = source_environments(
        validation_manifest, validation_indices, validation_experiment,
    )
    train_map_seeds = source_environment_seeds(train_manifest, train_indices)
    validation_map_seeds = source_environment_seeds(
        validation_manifest, validation_indices,
    )
    train_rules = [train_manifest["rules"][int(index) % len(train_manifest["rules"])]
                   for index in train_indices]
    validation_rules = [validation_manifest["rules"][int(index) % len(validation_manifest["rules"])]
                        for index in validation_indices]
    horizons = spec.get("rollout_horizons", [1])
    supervision = spec.get("supervision", {"type": "geodesic"})
    supervision_type = supervision["type"]
    head_output = spec.get("head_output", "independent_scalar")
    decision_rollout_depth = (
        2 if (head_output == "rollout_tree_action_policy"
              or int(spec.get("residual_rollout_depth", 0)) == 2) else 0
    )
    residual_base = spec.get("residual_base")
    if (residual_base is None) != (args.base_distance_head is None):
        parser.error(
            "--base-distance-head is required exactly for a residual-base study"
        )
    base_head = base_manifest = base_checkpoint_payload = None
    if args.base_distance_head is not None:
        base_head, base_manifest = load_distance_head(
            args.base_distance_head, model, args.world_model, device,
        )
        base_experiment_id = base_manifest.get(
            "experiment_id", model_experiment_id,
        )
        valid_base_interface = (
            isinstance(base_head, ScalarDistanceHead)
            and not base_head.context_dim
            if residual_base == "frozen_geometric_metric" else
            isinstance(base_head, EndpointContextDistanceHead)
            and not isinstance(base_head, (
                JointEndpointActionValueHead, ResidualEndpointDecisionHead,
            ))
            and base_head.transition_conditioning == "current_latent"
            if residual_base in (
                "frozen_endpoint_value", "frozen_endpoint_preferences",
            ) else False
        )
        if (not valid_base_interface
                or not manifest_matches_setting(
                    base_manifest, config, base_experiment_id, args.config,
                )
                or world_model_setting_sha256(
                    config, base_experiment_id,
                ) != world_model_setting_sha256(
                    config, model_experiment_id,
                )):
            raise ValueError(
                "residual base must match its registered frozen interface"
            )
        base_checkpoint_payload = torch.load(
            args.base_distance_head, map_location="cpu", weights_only=True,
        )
    label_fraction = float(spec.get("label_fraction", 1.0))
    successor_representation = spec.get(
        "successor_representation", "observation_latent",
    )
    successor_dim = model.successor_representation_dim(
        successor_representation,
    )
    transition_conditioning = spec.get("transition_conditioning", "none")
    bellman_consistency_weight = float(
        spec.get("bellman_consistency_weight", 0.0)
    )
    if (transition_conditioning != "none"
            and supervision_type not in {
                "mechanism_action_ranking", "mechanism_grouped_value",
                "mechanism_grouped_advantage", "mechanism_action_distribution",
            }):
        raise ValueError(
            "transition-conditioned head requires grouped mechanism supervision"
        )
    if bellman_consistency_weight and (
        supervision_type != "mechanism_grouped_value"
        or transition_conditioning not in (
            "none", "current_latent_and_action",
        )
    ):
        raise ValueError(
            "Bellman consistency requires grouped-value supervision with a "
            "value or complete-action Q interface"
        )
    training_counts = list(spec.get("training_context_counts", counts))
    imagined_prefix_horizons = list(spec.get("imagined_prefix_horizons", []))
    if (imagined_prefix_horizons
            and spec.get(
                "grouped_goal_sampling", {"type": "uniform"},
            ).get("type") not in (
                "uniform", "oracle_trajectory_mixture",
            )):
        raise ValueError(
            "imagined-prefix training requires uniform or oracle-trajectory "
            "goal sampling"
        )
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    validation_rng = np.random.default_rng(args.seed + 1)
    train_cache: dict = {}
    validation_cache: dict = {}
    # Execution cache only: the full RNG before/after state is preserved; labels
    # and public RGB must be identical to the uncached source constructor.
    source_label_cache=ROOT/'data/cache/source_label_pools'
    train_cache[('public_label_pool_cache_directory',)]=str(source_label_cache)
    validation_cache[('public_label_pool_cache_directory',)]=str(source_label_cache)
    train_grouped_latent_cache = (
        FrozenGroupedLatentCache(
            model, successor_representation, transition_conditioning,
            include_bellman_current=bool(bellman_consistency_weight),
            decision_rollout_depth=decision_rollout_depth,
        )
        if args.cache_frozen_grouped_latents else None
    )
    validation_grouped_latent_cache = (
        FrozenGroupedLatentCache(
            model, successor_representation, transition_conditioning,
            include_bellman_current=bool(bellman_consistency_weight),
            decision_rollout_depth=decision_rollout_depth,
        )
        if args.cache_frozen_grouped_latents else None
    )
    started = time.time()
    def make_batch(
        arrays, count, batch_rng, cache, environments, rules,
        grouped_feature_cache, map_seeds, forced_prefix_horizon=None,
    ):
        if supervision_type in {
            "mechanism_action_ranking", "mechanism_grouped_value",
            "mechanism_grouped_advantage", "mechanism_action_distribution",
        }:
            sampled = sample_mechanism_action_group_batch(
                    arrays, spec["batch_size"], count, batch_rng, device,
                    cache,
                    task_groups=config["training"]["task_groups_per_batch"],
                    environments=environments, source_rule_names=rules,
                    source_map_seeds=map_seeds,
                    supervision_type=supervision_type,
                    normalization=spec["normalization"],
                    grouped_goal_sampling=spec.get("grouped_goal_sampling"),
                    return_environment_indices=(
                        grouped_feature_cache is not None
                    ),
                    imagined_prefix_horizon=(
                        forced_prefix_horizon
                        if forced_prefix_horizon is not None else
                        int(batch_rng.choice(imagined_prefix_horizons))
                        if imagined_prefix_horizons else None
                    ),
                )
            return (
                grouped_feature_cache(sampled)
                if grouped_feature_cache is not None else
                frozen_grouped_action_latents(
                    model, sampled, successor_representation,
                    transition_conditioning,
                    include_bellman_current=bool(
                        bellman_consistency_weight
                    ),
                    decision_rollout_depth=decision_rollout_depth,
                )
            )
        horizon = int(batch_rng.choice(horizons)) if len(horizons) > 1 else int(horizons[0])
        return frozen_latents(model, sample_distance_batch(
            arrays, spec["batch_size"], count, batch_rng, device,
            spec["normalization"], cache,
            task_groups=config["training"]["task_groups_per_batch"],
            environments=environments,
            rollout_horizon=horizon, source_rule_names=rules,
            supervision=(
                {"type": "geodesic"}
                if supervision_type == "latent_l2" else supervision
            ),
            dm_control_angular_velocity_scale=float(
                spec.get("dm_control_angular_velocity_scale", 0.0)
            ),
            global_field=head_output == "global_distance_field",
            unreachable_distance=int(spec.get("unreachable_distance", 289)),
            mechanism_label_backend=spec.get("mechanism_label_backend", "pointwise"),
        ), successor_representation)

    output_activation = spec.get("output_activation", (
        "sigmoid" if supervision_type == "binary_temporal_contrast"
        else "softplus"
    ))
    context_conditioning = spec.get("context_conditioning", "none")
    context_dim = (
        model.config.context_dim
        if context_conditioning != "none" else 0
    )
    if (head_output in (
            "joint_action_energies", "joint_ordinal_action_values",
            "joint_endpoint_action_values", "rollout_tree_action_policy",
    )
            and (supervision_type not in {
                "mechanism_action_ranking", "mechanism_grouped_value",
                "mechanism_grouped_advantage", "mechanism_action_distribution",
            }
                 or transition_conditioning != "current_latent_and_action")):
        raise ValueError(
            "joint action outputs require grouped mechanism supervision with "
            "current-latent-and-action conditioning"
        )
    if (head_output in (
            "joint_ordinal_action_values", "ordinal_scalar_values",
    )
            and supervision_type != "mechanism_grouped_value"):
        raise ValueError(
            "joint ordinal action values require grouped-value supervision"
        )
    if (head_output == "projected_goal_metric"
            and (supervision_type != "mechanism_action_ranking"
                 or transition_conditioning != "none"
                 or context_dim)):
        raise ValueError(
            "projected goal metric requires grouped action-ranking supervision "
            "and context carried only by the WM successor representation"
        )
    learned_head_class = (
        JointOrdinalActionValueHead
        if head_output == "joint_ordinal_action_values" else
        OrdinalDistanceHead
        if head_output == "ordinal_scalar_values" else
        JointActionEnergyHead
        if head_output == "joint_action_energies" else ScalarDistanceHead
    )
    if head_output == "latent_token_scalar":
        learned_head_class = LatentTokenDistanceHead
    elif head_output == "endpoint_context_scalar":
        learned_head_class = EndpointContextDistanceHead
    elif head_output == "mixture_endpoint_context_scalar":
        learned_head_class = MixtureEndpointDistanceHead
    elif head_output == "joint_endpoint_action_values":
        learned_head_class = JointEndpointActionValueHead
    elif head_output == "rollout_tree_action_policy":
        learned_head_class = RolloutTreeActionHead
    head = (
        GlobalDistanceFieldHead(
            model.config.latent_dim, int(spec["hidden_dim"]),
            spec["grid_shape"], float(spec["position_loss_weight"]),
        )
        if head_output == "global_distance_field" else
        LatentL2DistanceHead()
        if supervision_type == "latent_l2" else
        ResidualEndpointDecisionHead(
            base_head, model.config.latent_dim, spec.get("hidden_dim"),
            int(spec.get("hidden_layers", 1)),
            spec.get("pair_features", "concat"), context_dim,
            context_conditioning=context_conditioning,
            context_attention_heads=model.config.attention_heads,
            context_attention_layers=int(spec.get("context_attention_layers", 1)),
            context_self_attention_layers=int(spec.get(
                "context_self_attention_layers", 0,
            )),
            endpoint_reasoning_layers=int(spec.get(
                "endpoint_reasoning_layers", 1,
            )),
            endpoint_global_context_token=bool(spec.get(
                "endpoint_global_context_token", False,
            )),
            num_actions=model.config.num_actions,
            uncertainty_gate_power=float(spec.get(
                "uncertainty_gate_power", 0.0,
            )),
            advantage_bound=float(spec.get("advantage_bound", 0.0)),
            candidate_action_embedding=bool(spec.get(
                "candidate_action_embedding", True,
            )),
            reuse_base_features=bool(spec.get("reuse_base_features", False)),
            residual_rollout_depth=int(spec.get(
                "residual_rollout_depth", 0,
            )),
        )
        if residual_base == "frozen_endpoint_value" else
        PairwiseEndpointPreferenceHead(
            base_head, model.config.latent_dim, spec.get("hidden_dim"),
            model.config.num_actions,
        )
        if residual_base == "frozen_endpoint_preferences" else
        ResidualContextDistanceHead(
            base_head, model.config.latent_dim, spec.get("hidden_dim"),
            int(spec.get("hidden_layers", 1)),
            spec.get("pair_features", "concat"), context_dim,
            context_conditioning=context_conditioning,
            context_attention_heads=model.config.attention_heads,
        )
        if residual_base == "frozen_geometric_metric" else
        ProjectedGoalMetricHead(
            latent_dim=model.config.latent_dim,
            hidden_dim=spec.get("hidden_dim"),
            hidden_layers=int(spec.get("hidden_layers", 1)),
            successor_dim=successor_dim,
            successor_representation=successor_representation,
        )
        if head_output == "projected_goal_metric" else learned_head_class(
            latent_dim=model.config.latent_dim,
            hidden_dim=spec.get("hidden_dim"),
            hidden_layers=int(spec.get("hidden_layers", 1)),
            pair_features=spec.get("pair_features", "concat"),
            output_activation=output_activation,
            context_dim=context_dim,
            context_conditioning=(
                context_conditioning if context_dim
                else "mean_encoded_transition"
            ),
            context_attention_heads=model.config.attention_heads,
            context_attention_layers=int(spec.get("context_attention_layers", 1)),
            context_self_attention_layers=int(spec.get(
                "context_self_attention_layers", 0,
            )),
            successor_dim=successor_dim,
            successor_representation=successor_representation,
            transition_conditioning=transition_conditioning,
            num_actions=(
                model.config.num_actions
                if transition_conditioning == "current_latent_and_action" else 0
            ),
            **({"ordinal_thresholds": int(spec.get("ordinal_thresholds", 32))}
               if head_output in (
                   "joint_ordinal_action_values", "ordinal_scalar_values",
               ) else {}),
            **({"endpoint_reasoning_layers": int(spec.get(
                "endpoint_reasoning_layers", 1,
            )), "endpoint_global_context_token": bool(spec.get(
                "endpoint_global_context_token", False,
            ))} if head_output in (
                "endpoint_context_scalar", "mixture_endpoint_context_scalar",
                "joint_endpoint_action_values",
            ) else {}),
            **({"candidate_action_embedding": bool(spec.get(
                "candidate_action_embedding", True,
            ))} if head_output == "joint_endpoint_action_values" else {}),
            **({"mixture_experts": int(spec.get("mixture_experts", 4))}
               if head_output == "mixture_endpoint_context_scalar" else {}),
        )
    ).to(device)
    occupancy_training = (
        goal_sampling.get("type") in {
            "source_policy_occupancy_mixture",
            "source_policy_occupancy_contrast_mixture",
        }
    )
    initialization = spec.get("initialization")
    warm_start = initialization in (
        "matching_frozen_head", "endpoint_value_expert_clones",
    )
    requires_initial_head = occupancy_training or warm_start
    if requires_initial_head != (args.initial_distance_head is not None):
        parser.error(
            "--initial-distance-head is required exactly for registered "
            "source-policy occupancy or matching-head initialization"
        )
    initial_manifest = None
    if requires_initial_head:
        behavior_head, initial_manifest = load_distance_head(
            args.initial_distance_head, model, args.world_model, device,
        )
        if initialization == "endpoint_value_expert_clones":
            if (not isinstance(head, MixtureEndpointDistanceHead)
                    or not isinstance(behavior_head, EndpointContextDistanceHead)
                    or isinstance(behavior_head, MixtureEndpointDistanceHead)):
                raise ValueError(
                    "expert-clone initialization requires endpoint heads"
                )
            head.initialize_from_endpoint_head(behavior_head)
        else:
            try:
                head.load_state_dict(behavior_head.state_dict(), strict=True)
            except RuntimeError as error:
                raise ValueError(
                    "initial head must match the trained head architecture"
                ) from error
    if occupancy_training:
        context_count = int(goal_sampling["context_count"])
        if context_count > train["context_action"].shape[1]:
            raise ValueError("DAgger context count exceeds source capacity")
        if context_count > validation["context_action"].shape[1]:
            raise ValueError("DAgger context count exceeds validation capacity")

        def source_action_selector(arrays):
            behavior_tokens: dict[int, torch.Tensor] = {}

            @torch.inference_mode()
            def select(environment_indices, current, goal):
                selected = []
                for start in range(0, len(environment_indices), 16):
                    stop = min(len(environment_indices), start + 16)
                    rows = [
                        int(value)
                        for value in environment_indices[start:stop]
                    ]
                    missing = [
                        row for row in rows if row not in behavior_tokens
                    ]
                    for offset in range(0, len(missing), 4):
                        batch_rows = missing[offset:offset + 4]
                        tokens = model.encode_context(
                            torch.from_numpy(arrays[
                                "context_current"
                            ][batch_rows, :context_count]).to(device),
                            torch.from_numpy(arrays[
                                "context_action"
                            ][batch_rows, :context_count]).to(device),
                            torch.from_numpy(arrays[
                                "context_successor"
                            ][batch_rows, :context_count]).to(device),
                        )
                        for row, value in zip(
                            batch_rows, tokens, strict=True,
                        ):
                            behavior_tokens[row] = value.detach()
                    tokens = torch.stack([
                        behavior_tokens[row] for row in rows
                    ])
                    current_image = torch.from_numpy(
                        current[start:stop]
                    ).to(device)
                    goal_image = torch.from_numpy(goal[start:stop]).to(device)
                    current_latent = model.encode(current_image)
                    goal_latent = model.encode(goal_image)
                    actions = torch.arange(
                        model.config.num_actions, dtype=torch.long,
                        device=device,
                    ).repeat(len(rows))
                    repeated_current = current_latent.repeat_interleave(
                        model.config.num_actions, dim=0,
                    )
                    _, successor = model.predict_latent_and_representation(
                        repeated_current, actions, tokens,
                        representation=successor_representation,
                    )
                    values = score_distance_head(
                        behavior_head, successor,
                        goal_latent.repeat_interleave(
                            model.config.num_actions, dim=0,
                        ),
                        tokens, current_latent=repeated_current,
                        action=actions,
                    ).reshape(len(rows), model.config.num_actions)
                    selected.extend(values.argmin(dim=1).cpu().tolist())
                return np.asarray(selected, dtype=np.int64)

            return select

        occupancy = collect_source_policy_occupancy(
            train_environments, train_rules, train_map_seeds,
            goal_sampling["oracle_step_range"], int(
                goal_sampling["episode_budget"]
            ), source_action_selector(train),
        )
        for environment_index, pairs in occupancy.items():
            train_cache[
                ("source_policy_occupancy", environment_index,
                 train_rules[environment_index])
            ] = pairs
        validation_occupancy = collect_source_policy_occupancy(
            validation_environments, validation_rules, validation_map_seeds,
            goal_sampling["oracle_step_range"], int(
                goal_sampling["episode_budget"]
            ), source_action_selector(validation),
        )
        for environment_index, pairs in validation_occupancy.items():
            validation_cache[
                ("source_policy_occupancy", environment_index,
                 validation_rules[environment_index])
            ] = pairs
    validation_prefix_horizons = imagined_prefix_horizons or [None]
    validation_batches = [
        make_batch(
            validation, count, validation_rng,
            validation_cache, validation_environments,
            validation_rules, validation_grouped_latent_cache,
            validation_map_seeds, prefix_horizon,
        )
        for count in counts
        for prefix_horizon in validation_prefix_horizons
        for _ in range(spec["validation_batches_per_k"])
    ]
    optimizer = (
        None if supervision_type == "latent_l2" else torch.optim.AdamW(
            (parameter for parameter in head.parameters()
             if parameter.requires_grad), lr=spec["learning_rate"],
            weight_decay=spec["weight_decay"],
        )
    )
    checkpoint_selection_metric = spec.get(
        "checkpoint_selection_metric", "validation_loss",
    )
    ranking_selection_metrics = {
        "optimal_action_tie_rate",
        "max_context_optimal_action_tie_rate",
    }
    grouped_supervision = supervision_type in {
        "mechanism_action_ranking", "mechanism_grouped_value",
        "mechanism_grouped_advantage", "mechanism_action_distribution",
    }
    if (checkpoint_selection_metric in ranking_selection_metrics
            and not grouped_supervision):
        raise ValueError(
            "optimal-action checkpoint selection requires grouped supervision"
        )
    checkpoint_selection_tiebreaker = spec.get(
        "checkpoint_selection_tiebreaker",
    )
    if (checkpoint_selection_tiebreaker is not None
            and (checkpoint_selection_metric not in ranking_selection_metrics
                 or checkpoint_selection_tiebreaker != "validation_loss")):
        raise ValueError(
            "ranking checkpoint ties may only break on validation loss"
        )
    best, best_selection, best_state, history = (
        float("inf"), float("-inf"), None, []
    )
    selection_batches = (
        validation_batches[-int(
            spec["validation_batches_per_k"]
            * len(validation_prefix_horizons)
        ):]
        if checkpoint_selection_metric
        == "max_context_optimal_action_tie_rate" else validation_batches
    )
    head_context_sampling = {
        "context_counts": training_counts,
        "context_count_sampling": spec.get(
            "context_count_sampling", "registered",
        ),
    }
    sampled_context_histogram = np.zeros(max(counts) + 1, dtype=np.int64)
    pairwise_order_weight = float(spec.get("pairwise_order_weight", 0.0))
    grouped_action_order_weight = float(
        spec.get("grouped_action_order_weight", 0.0)
    )
    grouped_action_temperature = float(
        spec.get("grouped_action_temperature", 1.0)
    )
    grouped_action_focal_gamma = float(
        spec.get("grouped_action_focal_gamma", 0.0)
    )
    underestimation_weight = float(spec.get("underestimation_weight", 1.0))
    effective_steps = (
        0 if supervision_type == "latent_l2" else
        max(1, int(round(spec["steps"] * label_fraction)))
    )
    early_stopping = spec.get("early_stopping")
    stopping_best = (
        float("-inf") if checkpoint_selection_metric
        in ranking_selection_metrics else float("inf")
    )
    stale_validations = 0
    stopped_early = False
    completed_steps = 0
    if warm_start or residual_base is not None:
        best = validation_loss(
            head, validation_batches, pairwise_order_weight,
            supervision_type, grouped_action_order_weight,
            grouped_action_temperature, grouped_action_focal_gamma,
            bellman_consistency_weight, spec["normalization"],
            transition_conditioning, decision_rollout_depth,
            underestimation_weight,
        )
        best_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in head.state_dict().items()
        }
        best_selection = (
            validation_optimal_action_tie_rate(
                head, selection_batches, transition_conditioning,
                decision_rollout_depth,
            ) if checkpoint_selection_metric in ranking_selection_metrics
            else float("-inf")
        )
        stopping_best = (
            best_selection if checkpoint_selection_metric
            in ranking_selection_metrics else best
        )
        warm_row = {
            "step": 0, "train_loss": None,
            "validation_loss": best, "seconds": time.time() - started,
        }
        if checkpoint_selection_metric in ranking_selection_metrics:
            warm_row[checkpoint_selection_metric] = best_selection
        history.append(warm_row)
        print(json.dumps(history[-1]), flush=True)
    if supervision_type == "latent_l2":
        best = validation_loss(
            head, validation_batches,
            grouped_action_order_weight=grouped_action_order_weight,
            bellman_consistency_weight=bellman_consistency_weight,
            normalization=spec["normalization"],
            transition_conditioning=transition_conditioning,
            decision_rollout_depth=decision_rollout_depth,
        )
        best_state = {}
        history.append({
            "step": 0, "train_loss": None, "validation_loss": best,
            "seconds": time.time() - started,
        })
    first_step_flops = None
    step_counter = None
    for step in range(1, effective_steps + 1):
        completed_steps = step
        if step == 1 and is_scaling_head:
            step_counter = FlopCounterMode(display=False)
            step_counter.__enter__()
        count = sample_training_context_count(head_context_sampling, rng)
        sampled_context_histogram[count] += 1
        successor, goal, target, context_tokens, *extra = make_batch(
            train, count, rng, train_cache, train_environments,
            train_rules, train_grouped_latent_cache, train_map_seeds,
        )
        head.train()
        successor = source_successor_perturbation(
            successor, spec.get("source_successor_noise_scale", 0.0),
        )
        loss = head_loss(
            head, successor, goal, target, context_tokens,
            pairwise_order_weight,
            supervision_type, grouped_action_order_weight,
            grouped_action_temperature,
            current_latent=(
                extra[0] if transition_conditioning != "none" else None
            ),
            action=(
                extra[1]
                if transition_conditioning == "current_latent_and_action"
                else None
            ),
            grouped_action_focal_gamma=grouped_action_focal_gamma,
            bellman_consistency_weight=bellman_consistency_weight,
            bellman_current_latent=(
                extra[-1]
                if (bellman_consistency_weight
                    and transition_conditioning == "none") else None
            ),
            normalization=spec["normalization"],
            bellman_second_successor=(
                extra[2]
                if (bellman_consistency_weight
                    and transition_conditioning
                    == "current_latent_and_action") else None
            ),
            bellman_second_current=(
                extra[3]
                if (bellman_consistency_weight
                    and transition_conditioning
                    == "current_latent_and_action") else None
            ),
            bellman_second_action=(
                extra[4]
                if (bellman_consistency_weight
                    and transition_conditioning
                    == "current_latent_and_action") else None
            ),
            bellman_selected_action=(
                extra[5]
                if (bellman_consistency_weight
                    and transition_conditioning
                    == "current_latent_and_action") else None
            ),
            decision_rollout_levels=(
                extra[2] if decision_rollout_depth else None
            ),
            underestimation_weight=underestimation_weight,
        )
        assert optimizer is not None
        optimizer.zero_grad(set_to_none=True)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite source distance-head objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        if step_counter is not None:
            step_counter.__exit__(None, None, None)
            first_step_flops = int(step_counter.get_total_flops())
            step_counter = None
        if (step % spec["validation_interval_steps"] == 0
                or step == effective_steps):
            value = validation_loss(
                head, validation_batches, pairwise_order_weight,
                supervision_type, grouped_action_order_weight,
                grouped_action_temperature,
                grouped_action_focal_gamma,
                bellman_consistency_weight,
                spec["normalization"],
                transition_conditioning, decision_rollout_depth,
                underestimation_weight,
            )
            row = {
                "step": step, "train_loss": float(loss.detach()),
                "validation_loss": value, "seconds": time.time() - started,
            }
            selection_value = None
            if checkpoint_selection_metric in ranking_selection_metrics:
                selection_value = validation_optimal_action_tie_rate(
                    head, selection_batches, transition_conditioning,
                    decision_rollout_depth,
                )
                row[checkpoint_selection_metric] = selection_value
            history.append(row)
            print(json.dumps(row), flush=True)
            improved = (
                (
                    selection_value > best_selection
                    or (
                        checkpoint_selection_tiebreaker == "validation_loss"
                        and selection_value == best_selection
                        and value < best
                    )
                )
                if selection_value is not None else value < best
            )
            if improved:
                best = value
                if selection_value is not None:
                    best_selection = selection_value
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in head.state_dict().items()
                }
            if early_stopping is not None:
                relative_delta = float(
                    early_stopping["relative_min_delta"]
                )
                stopping_value = (
                    selection_value
                    if selection_value is not None else value
                )
                stopping_improved = (
                    stopping_value > stopping_best * (1.0 + relative_delta)
                    if selection_value is not None else
                    stopping_value < stopping_best * (1.0 - relative_delta)
                )
                if stopping_improved:
                    stopping_best = stopping_value
                    stale_validations = 0
                elif step >= int(early_stopping["minimum_steps"]):
                    stale_validations += 1
                if (step >= int(early_stopping["minimum_steps"])
                        and stale_validations >= int(
                            early_stopping["patience_validations"]
                        )):
                    stopped_early = True
                    break
    assert best_state is not None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    residual_base_payload = None
    if base_checkpoint_payload is not None:
        residual_base_payload = (
            base_checkpoint_payload
            if residual_base in (
                "frozen_endpoint_value", "frozen_endpoint_preferences",
            ) else {
            "distance_head": base_checkpoint_payload["distance_head"],
            "hidden_dim": base_checkpoint_payload.get("hidden_dim"),
            "hidden_layers": int(base_checkpoint_payload.get("hidden_layers", 1)),
            "pair_features": base_checkpoint_payload.get("pair_features", "concat"),
            "output_activation": base_checkpoint_payload.get(
                "output_activation", "softplus",
            ),
            "context_dim": int(base_checkpoint_payload.get("context_dim", 0)),
            }
        )
    torch.save({
        "distance_head": best_state,
        "latent_dim": model.config.latent_dim,
        "grid_shape": spec.get("grid_shape"),
        "position_loss_weight": spec.get("position_loss_weight"),
        "normalization": spec["normalization"],
        "hidden_dim": spec.get("hidden_dim"),
        "hidden_layers": int(spec.get("hidden_layers", 1)),
        "pair_features": spec.get("pair_features", "concat"),
        "context_dim": context_dim,
        "context_conditioning": context_conditioning,
        "context_attention_heads": model.config.attention_heads,
        "context_attention_layers": int(spec.get("context_attention_layers", 1)),
        "context_self_attention_layers": int(spec.get(
            "context_self_attention_layers", 0,
        )),
        "successor_dim": successor_dim,
        "successor_representation": successor_representation,
        "transition_conditioning": transition_conditioning,
        "num_actions": (
            model.config.num_actions
            if transition_conditioning == "current_latent_and_action" else 0
        ),
        "ordinal_thresholds": (
            int(spec.get("ordinal_thresholds", 32))
            if head_output in (
                "joint_ordinal_action_values", "ordinal_scalar_values",
            ) else None
        ),
        "endpoint_reasoning_layers": (
            int(spec.get("endpoint_reasoning_layers", 1))
            if head_output in (
                "endpoint_context_scalar", "mixture_endpoint_context_scalar",
                "joint_endpoint_action_values",
            ) else None
        ),
        "endpoint_global_context_token": (
            bool(spec.get("endpoint_global_context_token", False))
            if head_output in (
                "endpoint_context_scalar", "mixture_endpoint_context_scalar",
                "joint_endpoint_action_values",
            ) else None
        ),
        "mixture_experts": (
            int(spec.get("mixture_experts", 4))
            if head_output == "mixture_endpoint_context_scalar" else None
        ),
        "uncertainty_gate_power": (
            float(spec.get("uncertainty_gate_power", 0.0))
            if residual_base == "frozen_endpoint_value" else None
        ),
        "advantage_bound": (
            float(spec.get("advantage_bound", 0.0))
            if residual_base == "frozen_endpoint_value" else None
        ),
        "candidate_action_embedding": (
            bool(spec.get("candidate_action_embedding", True))
            if (residual_base == "frozen_endpoint_value"
                or head_output == "joint_endpoint_action_values") else None
        ),
        "reuse_base_features": (
            bool(spec.get("reuse_base_features", False))
            if residual_base == "frozen_endpoint_value" else None
        ),
        "residual_rollout_depth": (
            int(spec.get("residual_rollout_depth", 0))
            if residual_base == "frozen_endpoint_value" else None
        ),
        "head_type": (
            "global_successor_goal_distance_field_v1"
            if head_output == "global_distance_field" else
            "latent_l2_goal_distance_v1"
            if supervision_type == "latent_l2" else
            "endpoint_value_joint_decision_residual_v1"
            if residual_base == "frozen_endpoint_value" else
            "endpoint_pairwise_preference_policy_v1"
            if residual_base == "frozen_endpoint_preferences" else
            "scalar_geometric_base_context_residual_v1"
            if residual_base == "frozen_geometric_metric" else
            "joint_predicted_successor_action_energies_v1"
            if head_output == "joint_action_energies" else
            "joint_ordinal_successor_action_values_v1"
            if head_output == "joint_ordinal_action_values" else
            "ordinal_successor_goal_value_v1"
            if head_output == "ordinal_scalar_values" else
            "latent_token_successor_goal_value_v1"
            if head_output == "latent_token_scalar" else
            "endpoint_context_successor_goal_value_v1"
            if head_output == "endpoint_context_scalar" else
            "mixture_endpoint_context_successor_goal_value_v1"
            if head_output == "mixture_endpoint_context_scalar" else
            "joint_endpoint_successor_action_values_v1"
            if head_output == "joint_endpoint_action_values" else
            "rollout_tree_action_policy_v1"
            if head_output == "rollout_tree_action_policy" else
            "projected_successor_goal_metric_v1"
            if head_output == "projected_goal_metric" else
            "scalar_predicted_successor_goal_context_latents_v1"
            if context_dim else
            "scalar_predicted_successor_goal_latents_v1"
        ),
        "output_activation": output_activation,
        "residual_base_head": residual_base_payload,
    }, args.output)
    manifest = {
        "schema": (
            "strict-global-predicted-successor-goal-distance-field-v1"
            if head_output == "global_distance_field" else
            "strict-predicted-rollout-action-head-v1"
            if decision_rollout_depth else
            "strict-scalar-predicted-successor-goal-distance-v1"
        ),
        "classification": "source-only downstream head",
        "source_successor_noise_scale": spec.get("source_successor_noise_scale", 0.0),
        "source_successor_noise_scope": "training-only;clean source validation and inference;targets and WM unchanged",
        "execution": execution_metadata(device, model),
        "counted_training_flops": first_step_flops * completed_steps if first_step_flops is not None else None,
        "counted_flops_per_step": first_step_flops,
        "compute_definition": "major operator frozen-WM feature forward plus head forward/backward; constant registered K and batch; excludes label construction and source validation",
        "head_parameter_count": sum(parameter.numel() for parameter in head.parameters()),
        "elapsed_seconds": time.time() - started,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "head_id": spec["head_id"],
        "resolved_head_spec_sha256": hashlib.sha256(json.dumps(
            spec, sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest(),
        "experiment_id": experiment_id,
        "world_model_experiment_id": model_experiment_id,
        "head_training_data_experiment_id": head_training_data_id,
        "head_training_data_setting_sha256": data_setting_sha256(
            config, head_training_data_id,
        ),
        "head_validation_data_experiment_id": head_validation_data_id,
        "execution_experiment_id": execution_experiment_id,
        "head_validation_data_setting_sha256": data_setting_sha256(
            config, head_validation_data_id,
        ),
        "config_sha256": file_sha256(args.config),
        "setting_sha256": setting_sha256(config, experiment_id),
        "distance_head_setting_sha256": distance_head_setting_sha256(
            config, experiment_id,
        ),
        "world_model_sha256": file_sha256(args.world_model),
        "world_model_seed": model_manifest["seed"],
        "source_train_sha256": train_manifest["dataset_sha256"],
        "source_validation_sha256": validation_manifest["dataset_sha256"],
        "source_train_query_records_available_per_environment": full_train_query_records,
        "source_train_query_records_used_per_environment": train["query_action"].shape[1],
        "source_train_query_selection": "fixed prefix" if train_query_records is not None else "all available",
        "source_validation_query_records_per_environment": validation["query_action"].shape[1],
        "seed": args.seed,
        "input": (
            "frozen WM predicted successor latent, independently encoded public "
            "goal observation latent, and a permutation-invariant summary of "
            "all frozen WM public context tokens"
            if context_dim else
            "frozen WM predicted observation latent plus its public-context "
            "cross-attention delta, and independently encoded public goal "
            "observation latent"
            if successor_representation == (
                "observation_latent_and_context_delta"
            ) else
            "frozen WM predicted successor latent and independently encoded "
            "public goal observation latent"
        ),
        "true_successor_as_head_input": False,
        "context_or_action_as_direct_head_input": bool(context_dim),
        "current_latent_as_direct_head_input": (
            transition_conditioning in (
                "current_latent", "current_latent_and_action",
            )
        ),
        "public_action_as_direct_head_input": (
            transition_conditioning == "current_latent_and_action"
        ),
        "successor_representation": successor_representation,
        "transition_conditioning": transition_conditioning,
        "head_output": head_output,
        "decision_rollout_depth": decision_rollout_depth,
        "context_conditioning": context_conditioning,
        "residual_base": residual_base,
        "advantage_bound": (
            float(spec.get("advantage_bound", 0.0))
            if residual_base == "frozen_endpoint_value" else None
        ),
        "residual_base_head_sha256": (
            file_sha256(args.base_distance_head)
            if args.base_distance_head is not None else None
        ),
        "initial_distance_head_sha256": (
            file_sha256(args.initial_distance_head)
            if args.initial_distance_head is not None else None
        ),
        "initial_distance_head_experiment_id": (
            initial_manifest.get("experiment_id")
            if initial_manifest is not None else None
        ),
        "coordinate_or_collision_as_head_input": False,
        "objective": spec["loss"],
        "supervision": supervision,
        "label_fraction": label_fraction,
        "pairwise_order_weight": pairwise_order_weight,
        "grouped_action_order_weight": grouped_action_order_weight,
        "grouped_action_temperature": grouped_action_temperature,
        "grouped_action_focal_gamma": grouped_action_focal_gamma,
        "underestimation_weight": underestimation_weight,
        "bellman_consistency_weight": bellman_consistency_weight,
        "grouped_goal_sampling": spec.get(
            "grouped_goal_sampling", {"type": "uniform"},
        ),
        "grouped_goal_sampling_statistics": train_cache.get(
            ("grouped_goal_sampling_statistics",),
        ),
        "normalization": spec["normalization"],
        "context_counts": counts,
        "training_context_counts": training_counts,
        "training_context_count_sampling": head_context_sampling[
            "context_count_sampling"
        ],
        "sampled_training_context_count_histogram": {
            str(index): int(value)
            for index, value in enumerate(sampled_context_histogram)
            if value
        },
        "sampled_training_context_count_mean": float(
            np.dot(np.arange(len(sampled_context_histogram)),
                   sampled_context_histogram) / sampled_context_histogram.sum()
        ) if sampled_context_histogram.sum() else None,
        "frozen_grouped_latent_cache": ({
            "train": train_grouped_latent_cache.statistics(),
            "validation": validation_grouped_latent_cache.statistics(),
        } if train_grouped_latent_cache is not None else None),
        "source_label_pool_cache": {
            "directory":str(source_label_cache),
            "train":train_cache.get(('public_label_pool_cache_statistics',),{}),
            "validation":validation_cache.get(('public_label_pool_cache_statistics',),{}),
            "changes_source_distribution_or_rng":False,
        },
        "source_label_rollout_horizons": horizons,
        "imagined_prefix_horizons": imagined_prefix_horizons,
        "imagined_prefix_true_states_used_for_labels_only": bool(
            imagined_prefix_horizons
        ),
        "true_source_rollout_used_for_labels_only": (
            supervision_type != "latent_l2"
        ),
        "configured_full_label_steps": spec["steps"],
        "planned_steps": effective_steps,
        "steps": completed_steps,
        "early_stopping": early_stopping,
        "stopped_early": stopped_early,
        "checkpoint_selection_metric": checkpoint_selection_metric,
        "checkpoint_selection_tiebreaker": checkpoint_selection_tiebreaker,
        "best_source_validation_loss": best,
        "best_source_validation_optimal_action_tie_rate": (
            best_selection
            if checkpoint_selection_metric in ranking_selection_metrics
            else None
        ),
        "history": history,
        "checkpoint_sha256": file_sha256(args.output),
        "command": shlex.join(sys.argv),
        "trainer_sha256": file_sha256(Path(__file__)),
    }
    sidecar.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
