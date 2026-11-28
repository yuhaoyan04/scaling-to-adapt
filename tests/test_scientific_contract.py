from __future__ import annotations


import inspect


import json


import subprocess


import sys


from copy import deepcopy


from pathlib import Path


import numpy as np


import pytest


import torch


from world_model_icl import (
    KeyDoorPublicStateAuxiliary, MechanismGridPublicPositionAuxiliary,
    LatentL2DistanceHead,
    JointActionEnergyHead, JointOrdinalActionValueHead,
    ProjectedGoalMetricHead,
    ResidualContextDistanceHead,
    RolloutTreeActionHead,
    ScalarDistanceHead,
    GenericLatentWorldModel,
    GenericLatentWorldModelConfig,
    SIGReg,
    generic_latent_world_model_loss, generic_latent_world_model_rollout_loss,
    action_value_distribution_loss, binary_distance_loss,
    multi_optimal_action_energy_loss,
    select_action_by_distance_beam,
    select_action_by_distance_cem,
    select_continuous_action_by_distance_cem,
    scalar_distance_loss,
)


from world_model_icl.data import (
    adaptation_selection_spec, baseline_comparison_spec,
    baseline_confirmation_spec,
    CONTEXT_INTERVENTION_MODES,
    collect_source_policy_occupancy, context_intervention_spec,
    intervened_context_records,
    evaluation_context_counts, evaluation_data_source_experiment,
    evaluation_online_initial_context_counts,
    FIELDS, evenly_spaced_environment_indices, experiment_data_spec,
    experiment_training_spec, experiment_distance_head_spec,
    experiment_navigation_task_spec, experiment_planner_spec,
    experiment_model_spec,
    file_sha256, load_config, online_context_tensors,
    mechanism_goal_candidate_sets, mechanism_oracle_path_candidate_indices,
    paired_context_environment,
    permute_action_vocabulary_per_task_group,
    sample_distance_batch, sample_mechanism_action_group_batch,
    sample_transition_batch,
    sample_transition_sequence_batch,
    sample_training_context_count,
    data_setting_sha256, distance_head_setting_sha256, setting_sha256,
    world_model_setting_sha256,
    world_model_data_source_experiment, head_training_data_experiment,
)


from world_model_icl.planner import _predict_successor_for_distance


from world_model_icl.checkpoint import _canonical_joint_endpoint_state


from world_model_icl.distance import (
    EndpointContextDistanceHead, MixtureEndpointDistanceHead,
    JointEndpointActionValueHead, PairwiseEndpointPreferenceHead,
    ResidualEndpointDecisionHead,
    pairwise_distance_order_loss,
)


from world_model_icl.adaptation import (
    adaptation_hyperparameters_for_context, adaptation_update_budget,
    gradient_adapted_world_model, ridge_adapted_world_model,
)


from world_model_icl.environment import (
    WALL_RGB, ContinuousLayout, KeyDoorState, continuous_free,
    continuous_free_position, continuous_layout, continuous_oracle_rollout, continuous_rule_from_name,
    continuous_shortest_path, continuous_shortest_path_distance,
    continuous_transition, DMControlEnvironment, DMControlState,
    dm_control_environment, dm_control_goal_distance,
    dm_control_random_state, dm_control_rule_from_name,
    decode_continuous_state, decode_keydoor_state, distance_field,
    fixed_navigation_task, goal_reachable_distances, keydoor_goal_distances,
    keydoor_grid, keydoor_reachable_distances, keydoor_transition,
    mechanism_grid, public_environment_from_spec, public_navigation_task, public_success,
    public_observation_state, public_render, public_state_id, public_transition,
    reachable_distances,
    render_continuous_observation, render_keydoor_observation,
    render_observation, rule_from_name,
    transition,
)


from world_model_icl.cli.generate_data import generate_one,trajectory


from world_model_icl.cli.train_distance_head import frozen_latents


from world_model_icl.paths import project_root


def small_model() -> GenericLatentWorldModel:
    return GenericLatentWorldModel(GenericLatentWorldModelConfig(
        observation_channels=3,
        height=64,
        width=64,
        hidden_channels=16,
        latent_dim=32,
        num_actions=5,
        attention_heads=4,
        attention_layers=1,
        feedforward_dim=64,
        dropout=0.0,
    ))


def raw_batch(batch: int = 8, groups: int = 2, count: int = 4):
    current = torch.rand(batch, 3, 64, 64)
    action = torch.randint(0, 5, (batch,))
    successor = torch.rand(batch, 3, 64, 64)
    context_current = torch.rand(groups, count, 3, 64, 64)
    context_action = torch.randint(0, 5, (groups, count))
    context_successor = torch.rand(groups, count, 3, 64, 64)
    return current, action, successor, context_current, context_action, context_successor


def test_cardinal_wind_family_is_symmetric_and_composable() -> None:
    import pytest
    grid = np.zeros((7, 7), dtype=np.uint8)
    grid[[0, -1], :] = 1
    grid[:, [0, -1]] = 1
    expected = {
        "wind_north": (2, 3), "wind_south": (4, 3),
        "wind_west": (3, 2), "wind_east": (3, 4),
    }
    for name, successor in expected.items():
        assert transition(grid, (3, 3), 4, rule_from_name(name)) == successor
        assert transition(
            grid, (3, 3), 4, rule_from_name(f"{name}+row_gate"),
        ) == successor
    with pytest.raises(ValueError, match="only one constant-wind"):
        rule_from_name("wind_north+wind_south")


def test_metric_pair_feature_head_keeps_the_same_scalar_latent_interface() -> None:
    import pytest
    current = torch.randn(5, 32, requires_grad=True)
    goal = torch.randn(5, 32, requires_grad=True)
    baseline = ScalarDistanceHead(32, pair_features="concat")
    metric = ScalarDistanceHead(32, pair_features="concat_abs_product")
    assert baseline.network[0].in_features == 64
    assert metric.network[0].in_features == 128
    values = metric(current, goal)
    assert values.shape == (5,)
    assert bool((values >= 0).all())
    values.sum().backward()
    assert current.grad is not None and goal.grad is not None
    with pytest.raises(ValueError, match="unsupported distance-head pair features"):
        ScalarDistanceHead(32, pair_features="coordinates")


def test_multistart_context_keeps_every_record_raw_and_unfiltered() -> None:
    current, action, successor = trajectory(
        222000, "wind_south", 17, 16, segments=4,
    )
    assert current.shape == successor.shape == (16, 3, 64, 64)
    assert action.shape == (16,)
    assert current.dtype == successor.dtype == np.uint8
    grid = mechanism_grid(222000)
    rule = rule_from_name("wind_south")
    for before, value, after in zip(current, action, successor, strict=True):
        state = public_observation_state(before, grid)
        following = transition(grid, state, int(value), rule)
        assert public_observation_state(after, grid) == following


def test_world_model_raw_interface_and_objective() -> None:
    model = small_model()
    values = raw_batch()
    prediction = model(values[0], values[1], *values[3:])
    assert prediction.shape == (8, 32)
    losses = generic_latent_world_model_loss(
        model, *values, SIGReg(knots=5, num_proj=16), sigreg_weight=0.09
    )
    assert set(losses) == {"loss", "prediction", "sigreg"}
    assert torch.isfinite(losses["loss"])


def test_recursive_world_model_objective_uses_public_successor_sequence() -> None:
    model = small_model()
    values = raw_batch()
    actions = torch.randint(0, model.config.num_actions, (8, 3))
    successors = torch.randint(0, 256, (8, 3, 3, 64, 64), dtype=torch.uint8)
    losses = generic_latent_world_model_rollout_loss(
        model, values[0], actions, successors, *values[3:],
        SIGReg(knots=5, num_proj=16), sigreg_weight=0.09,
    )
    assert set(losses) == {
        "loss", "prediction", "sigreg", "prediction_depth_1",
        "prediction_depth_2", "prediction_depth_3",
    }
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    discounted = generic_latent_world_model_rollout_loss(
        model, values[0], actions, successors, *values[3:],
        SIGReg(knots=5, num_proj=16), sigreg_weight=0.09,
        rollout_discount=0.5,
    )
    assert torch.isfinite(discounted["loss"])
    prediction_regularized = generic_latent_world_model_rollout_loss(
        model, values[0], actions, successors, *values[3:],
        SIGReg(knots=5, num_proj=16), sigreg_weight=0.09,
        prediction_sigreg_weight=0.09,
    )
    assert set(prediction_regularized) == {
        "loss", "prediction", "sigreg", "prediction_sigreg",
        "prediction_depth_1", "prediction_depth_2", "prediction_depth_3",
    }
    assert torch.isfinite(prediction_regularized["prediction_sigreg"])
    with pytest.raises(ValueError, match="prediction SIGReg weight"):
        generic_latent_world_model_rollout_loss(
            model, values[0], actions, successors, *values[3:],
            SIGReg(knots=5, num_proj=16), prediction_sigreg_weight=-0.1,
        )


def test_recursive_world_model_stop_target_changes_only_prediction_gradient() -> None:
    class RecordingWorldModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.offset = torch.nn.Parameter(torch.tensor(0.25))
            self.encoded: list[torch.Tensor] = []

        def encode(self, observation: torch.Tensor) -> torch.Tensor:
            latent = observation.float().flatten(1)[:, :2] * self.scale
            latent.retain_grad()
            self.encoded.append(latent)
            return latent

        def encode_context(
            self, current: torch.Tensor, action: torch.Tensor,
            successor: torch.Tensor,
        ) -> torch.Tensor:
            del action, successor
            return torch.zeros(current.shape[0], current.shape[1], 2)

        def predict_latent(
            self, current: torch.Tensor, action: torch.Tensor,
            context: torch.Tensor,
        ) -> torch.Tensor:
            del action, context
            return current + self.offset

    class ZeroSIGReg(torch.nn.Module):
        def forward(self, embedding: torch.Tensor) -> torch.Tensor:
            return embedding.sum() * 0.0

    def target_gradient(policy: str) -> torch.Tensor | None:
        model = RecordingWorldModel()
        batch = 2
        horizon = 3
        current = torch.zeros(batch, 1, 1, 2)
        actions = torch.zeros(batch, horizon, dtype=torch.long)
        successors = torch.ones(batch, horizon, 1, 1, 2)
        context_current = torch.zeros(batch, 1, 1, 1, 2)
        context_action = torch.zeros(batch, 1, dtype=torch.long)
        context_successor = torch.zeros(batch, 1, 1, 1, 2)
        losses = generic_latent_world_model_rollout_loss(
            model, current, actions, successors,
            context_current, context_action, context_successor,
            ZeroSIGReg(), sigreg_weight=0.0,
            prediction_target_gradient=policy,
        )
        losses["loss"].backward()
        return model.encoded[1].grad

    joint_gradient = target_gradient("joint")
    stopped_gradient = target_gradient("stop")
    assert joint_gradient is not None
    assert torch.count_nonzero(joint_gradient) > 0
    assert stopped_gradient is None or torch.count_nonzero(stopped_gradient) == 0
    with pytest.raises(ValueError, match="prediction target gradient"):
        target_gradient("invalid")


def test_fixed_sigreg_projection_is_local_deterministic_and_reused() -> None:
    embedding = torch.randn(3, 8, 32)
    torch.manual_seed(11)
    expected_next = torch.rand(4)
    torch.manual_seed(11)
    first = SIGReg(
        knots=5, num_proj=16, latent_dim=32, projection_seed=20261008,
    )
    assert torch.equal(torch.rand(4), expected_next)
    torch.rand(100)
    second = SIGReg(
        knots=5, num_proj=16, latent_dim=32, projection_seed=20261008,
    )
    assert torch.equal(first.fixed_projection, second.fixed_projection)
    assert torch.equal(first(embedding), first(embedding))
    assert torch.equal(first(embedding), second(embedding))


def test_fixed_sigreg_projection_rejects_incomplete_specification() -> None:
    import pytest

    with pytest.raises(ValueError, match="latent_dim and projection_seed"):
        SIGReg(latent_dim=32)
    with pytest.raises(ValueError, match="latent_dim and projection_seed"):
        SIGReg(projection_seed=7)


def test_keydoor_auxiliary_uses_only_visible_successor_rgb() -> None:
    layout = keydoor_grid(222000, 2)
    states = (
        KeyDoorState(layout.start),
        KeyDoorState(layout.start, 1),
    )
    observations = torch.from_numpy(np.stack([
        render_keydoor_observation(layout, state) for state in states
    ]))
    auxiliary = KeyDoorPublicStateAuxiliary(32, 2)
    position, inventory, keys = auxiliary.targets(observations)
    expected_position = layout.start[0] * 15 + layout.start[1]
    assert position.tolist() == [expected_position, expected_position]
    assert inventory.tolist() == [0, 1]
    assert keys[0].tolist() == [
        layout.keys[0][0] * 15 + layout.keys[0][1], 225,
    ]
    assert keys[1].tolist() == [
        layout.keys[1][0] * 15 + layout.keys[1][1],
        layout.keys[1][0] * 15 + layout.keys[1][1],
    ]
    predicted = torch.randn(2, 32, requires_grad=True)
    losses = auxiliary(predicted, observations)
    assert set(losses) == {
        "keydoor_auxiliary", "keydoor_position", "keydoor_inventory",
        "keydoor_key_location",
    }
    losses["keydoor_auxiliary"].backward()
    assert predicted.grad is not None


def test_context_is_a_set_and_no_action_filter_exists() -> None:
    model = small_model().eval()
    values = raw_batch(batch=2, groups=2, count=5)
    with torch.no_grad():
        original = model(values[0], values[1], *values[3:])
        order = torch.tensor([3, 0, 4, 1, 2])
        permuted = model(
            values[0], values[1],
            values[3][:, order], values[4][:, order], values[5][:, order],
        )
    assert torch.allclose(original, permuted, atol=1e-6)
    names = set(model.predict_latent.__code__.co_names)
    assert "filter" not in names
    assert "same_action" not in names


def test_k0_prediction_is_independent_of_context_values() -> None:
    model = small_model().eval()
    values = raw_batch(batch=2, groups=2, count=5)
    other = raw_batch(batch=2, groups=2, count=5)
    with torch.no_grad():
        first = model(
            values[0], values[1], values[3][:, :0], values[4][:, :0],
            values[5][:, :0],
        )
        second = model(
            values[0], values[1], other[3][:, :0], other[4][:, :0],
            other[5][:, :0],
        )
    assert torch.equal(first, second)


def test_distance_cem_uses_only_frozen_model_and_head() -> None:
    import pytest
    from world_model_icl.planner import _DiscreteCEMRolloutScorer,_evaluate_discrete_rollouts
    # The same sequence objective now has one owning module;check the complete
    # call path as well as the existing dynamic head/successor assertions.
    functions=[select_action_by_distance_cem,_DiscreteCEMRolloutScorer.forward,_evaluate_discrete_rollouts]
    source = '\n'.join(inspect.getsource(function) for function in functions)
    names = set().union(*(set(getattr(function,'__wrapped__',function).__code__.co_names) for function in functions))
    forbidden = {
        "transition", "shortest_path", "state_codebook", "collision",
        "tabu", "revisit",
    }
    assert names.isdisjoint(forbidden)
    assert "_predict_successor_for_distance" in source
    assert "goal_latent = model.encode(goal_observation)" in source
    assert "successor_representation" in source
    model = small_model().eval().requires_grad_(False)
    head = ScalarDistanceHead(32).eval().requires_grad_(False)
    values = raw_batch(batch=1, groups=1, count=4)
    tokens = model.encode_context(*values[3:])
    goal = torch.rand_like(values[0])
    assert head(torch.zeros(1, 32), torch.ones(1, 32)).shape == (1,)
    assert scalar_distance_loss(torch.ones(1), torch.zeros(1)).isfinite()
    assert scalar_distance_loss(
        torch.zeros(1), torch.ones(1), 4.0,
    ) == 4 * scalar_distance_loss(torch.ones(1), torch.zeros(1), 4.0)
    with pytest.raises(ValueError, match="underestimation weight"):
        scalar_distance_loss(torch.ones(1), torch.zeros(1), 0.5)
    calls = []
    original_forward = head.forward
    def counted_forward(latent, goal_latent, context_tokens=None):
        calls.append((latent.shape[0], goal_latent.shape[0]))
        return original_forward(latent, goal_latent, context_tokens)
    head.forward = counted_forward
    plan = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        generator=torch.Generator().manual_seed(7),
    )
    assert 0 <= plan.action < 5
    assert np.isfinite(plan.predicted_trajectory_cost)
    assert calls == [(12, 12)] * 4
    calls.clear()
    normalized = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        action_energy_cost_mode="within_state_nll",
        generator=torch.Generator().manual_seed(7),
    )
    assert 0 <= normalized.action < 5
    assert np.isfinite(normalized.predicted_trajectory_cost)
    assert len(calls) == 4
    assert calls[0] == (5, 5)
    assert all(left == right and left % 5 == 0 for left, right in calls)
    auxiliary = ScalarDistanceHead(32).eval().requires_grad_(False)
    policy_value = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        action_energy_cost_mode="within_state_nll",
        auxiliary_terminal_head=auxiliary,
        auxiliary_terminal_weight=4.0,
        generator=torch.Generator().manual_seed(7),
    )
    assert 0 <= policy_value.action < 5
    assert np.isfinite(policy_value.predicted_trajectory_cost)
    with pytest.raises(ValueError, match="supplied together"):
        select_action_by_distance_cem(
            model, head, values[0], goal, tokens,
            auxiliary_terminal_head=auxiliary,
        )
    with pytest.raises(ValueError, match="supplied together"):
        select_action_by_distance_cem(
            model, head, values[0], goal, tokens,
            auxiliary_terminal_weight=1.0,
        )
    with pytest.raises(ValueError, match="action-energy cost mode"):
        select_action_by_distance_cem(
            model, head, values[0], goal, tokens,
            action_energy_cost_mode="unknown",
        )
    terminal = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        trajectory_cost_mode="terminal",
        generator=torch.Generator().manual_seed(7),
    )
    assert np.isfinite(terminal.predicted_trajectory_cost)
    combined = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        trajectory_cost_mode="mean_plus_terminal",
        terminal_distance_weight=4.0,
        generator=torch.Generator().manual_seed(7),
    )
    assert np.isfinite(combined.predicted_trajectory_cost)
    minimum = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        trajectory_cost_mode="minimum",
        generator=torch.Generator().manual_seed(7),
    )
    assert np.isfinite(minimum.predicted_trajectory_cost)
    mean_minimum = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        trajectory_cost_mode="mean_plus_minimum",
        minimum_distance_weight=0.5,
        generator=torch.Generator().manual_seed(7),
    )
    assert np.isfinite(mean_minimum.predicted_trajectory_cost)
    default_generator = torch.Generator().manual_seed(19)
    default_discount = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        generator=default_generator,
    )
    explicit_discount = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        trajectory_discount=1.0,
        generator=torch.Generator().manual_seed(19),
    )
    assert default_discount == explicit_discount
    discounted = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        trajectory_discount=0.7,
        generator=torch.Generator().manual_seed(19),
    )
    assert np.isfinite(discounted.predicted_trajectory_cost)
    with pytest.raises(ValueError, match="trajectory discount"):
        select_action_by_distance_cem(
            model, head, values[0], goal, tokens, trajectory_discount=0.0,
        )
    mode = select_action_by_distance_cem(
        model, head, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        final_action_selection="distribution_mode",
        generator=torch.Generator().manual_seed(7),
    )
    assert 0 <= mode.action < 5

    joint = JointActionEnergyHead(
        latent_dim=32, hidden_dim=64, pair_features="concat_abs_product",
        context_dim=model.config.context_dim,
        context_conditioning="successor_goal_cross_attention",
        context_attention_heads=4,
        transition_conditioning="current_latent_and_action",
        num_actions=5,
    ).eval().requires_grad_(False)
    joint_plan = select_action_by_distance_cem(
        model, joint, values[0], goal, tokens,
        horizon=2, population=12, iterations=2, elites=3,
        generator=torch.Generator().manual_seed(7),
    )
    assert 0 <= joint_plan.action < 5
    assert np.isfinite(joint_plan.predicted_trajectory_cost)


def test_continuous_cem_uses_only_frozen_model_and_head() -> None:
    source = inspect.getsource(select_continuous_action_by_distance_cem)
    helper_source = inspect.getsource(_predict_successor_for_distance)
    names = set(
        select_continuous_action_by_distance_cem.__wrapped__.__code__.co_names
    )
    assert names.isdisjoint({
        "transition", "shortest_path", "state_codebook", "collision",
        "tabu", "revisit",
    })
    assert "_predict_successor_for_distance" in source
    assert "model.predict_latent_and_representation" in helper_source
    model = GenericLatentWorldModel(GenericLatentWorldModelConfig(
        observation_channels=3, height=64, width=64,
        hidden_channels=16, latent_dim=32, num_actions=5,
        action_type="continuous", action_dim=2,
        attention_heads=4, attention_layers=1,
        feedforward_dim=64, dropout=0.0,
    )).eval().requires_grad_(False)
    head = ScalarDistanceHead(32).eval().requires_grad_(False)
    current = torch.rand(1, 3, 64, 64)
    goal = torch.rand_like(current)
    context_current = torch.rand(1, 3, 3, 64, 64)
    context_action = torch.rand(1, 3, 2).mul(2).sub(1)
    context_successor = torch.rand(1, 3, 3, 64, 64)
    tokens = model.encode_context(
        context_current, context_action, context_successor,
    )
    plan = select_continuous_action_by_distance_cem(
        model, head, current, goal, tokens,
        horizon=2, population=8, iterations=2, elites=2,
        generator=torch.Generator().manual_seed(11),
    )
    assert len(plan.action) == 2
    assert all(-1 <= value <= 1 for value in plan.action)
    assert np.isfinite(plan.predicted_trajectory_cost)
    minimum = select_continuous_action_by_distance_cem(
        model, head, current, goal, tokens,
        horizon=2, population=8, iterations=2, elites=2,
        trajectory_cost_mode="minimum",
        generator=torch.Generator().manual_seed(11),
    )
    assert np.isfinite(minimum.predicted_trajectory_cost)
    sobol_a = select_continuous_action_by_distance_cem(
        model, head, current, goal, tokens,
        horizon=2, population=8, iterations=2, elites=2,
        sampling_mode="sobol",
        generator=torch.Generator().manual_seed(1),
    )
    sobol_b = select_continuous_action_by_distance_cem(
        model, head, current, goal, tokens,
        horizon=2, population=8, iterations=2, elites=2,
        sampling_mode="sobol",
        generator=torch.Generator().manual_seed(999),
    )
    assert sobol_a == sobol_b
    with pytest.raises(ValueError, match="sampling mode"):
        select_continuous_action_by_distance_cem(
            model, head, current, goal, tokens, sampling_mode="invalid",
        )
    smooth = select_continuous_action_by_distance_cem(
        model, head, current, goal, tokens,
        horizon=3, population=8, iterations=2, elites=2,
        action_noise_correlation=0.7,
        generator=torch.Generator().manual_seed(11),
    )
    assert len(smooth.action) == 2
    with pytest.raises(ValueError, match="correlation"):
        select_continuous_action_by_distance_cem(
            model, head, current, goal, tokens,
            action_noise_correlation=1.0,
        )
    mean_action = select_continuous_action_by_distance_cem(
        model, head, current, goal, tokens,
        horizon=2, population=8, iterations=2, elites=2,
        final_action_selection="distribution_mean",
        generator=torch.Generator().manual_seed(11),
    )
    assert len(mean_action.action) == 2
    assert all(-1 <= value <= 1 for value in mean_action.action)
    with pytest.raises(ValueError, match="final action"):
        select_continuous_action_by_distance_cem(
            model, head, current, goal, tokens,
            final_action_selection="invalid",
        )


def test_distance_labels_are_successor_to_public_goal() -> None:
    grid = mechanism_grid(222000)
    current = render_observation(grid, (1, 2))
    successor_observation = render_observation(grid, (1, 1))
    arrays = {
        "context_current": np.tile(current, (4, 2, 1, 1, 1)),
        "context_action": np.zeros((4, 2), dtype=np.int64),
        "context_successor": np.tile(successor_observation, (4, 2, 1, 1, 1)),
        "query_current": np.tile(current, (4, 1, 1, 1, 1)),
        "query_action": np.zeros((4, 1), dtype=np.int64),
        "query_successor": np.tile(successor_observation, (4, 1, 1, 1, 1)),
    }
    batch = sample_distance_batch(
        arrays, 4, 2, np.random.default_rng(17), torch.device("cpu"), 32.0,
        {}, task_groups=4, environments=[grid] * 4,
    )
    assert len(batch) == 7
    assert batch[5].shape == (4, 3, 64, 64)
    assert batch[6].shape == (4,)
    model = small_model().eval().requires_grad_(False)
    successor, goal_latent, target, tokens = frozen_latents(model, batch)
    assert successor.shape == goal_latent.shape == (4, 32)
    assert target.shape == (4,)
    assert tokens.shape[:2] == (4, 2)
    for index, observation in enumerate(batch[5].numpy()):
        goal = public_observation_state(observation, grid)
        assert target[index] >= 0
        assert np.array_equal(observation, render_observation(grid, goal))
        assert target[index].item() == distance_field(grid, goal)[1, 1] / 32.0
    assert not any(name in frozen_latents.__wrapped__.__code__.co_names
                   for name in ("distance_field", "query_successor"))


@pytest.mark.parametrize(
    "supervision",
    [
        {"type": "temporal_distance", "maximum_future_steps": 4},
        {
            "type": "binary_temporal_contrast",
            "maximum_future_steps": 4,
            "positive_fraction": 0.5,
        },
    ],
)
def test_source_future_head_labels_keep_learner_batch_strict(
    supervision: dict,
) -> None:
    grid = mechanism_grid(222000)
    state = tuple(map(int, np.argwhere(grid == 0)[0]))
    current = render_observation(grid, state)
    following = transition(grid, state, 4, rule_from_name("repeat_1"))
    successor = render_observation(grid, following)
    varied_successors = np.stack([
        render_observation(grid, tuple(map(int, cell)))
        for cell in np.argwhere(grid == 0)[:8]
    ])
    arrays = {
        "context_current": np.tile(current, (4, 8, 1, 1, 1)),
        "context_action": np.zeros((4, 8), dtype=np.int64),
        "context_successor": np.tile(successor, (4, 8, 1, 1, 1)),
        "query_current": np.tile(varied_successors[None], (4, 1, 1, 1, 1)),
        "query_action": np.zeros((4, 8), dtype=np.int64),
        "query_successor": np.tile(varied_successors[None], (4, 1, 1, 1, 1)),
    }
    batch = sample_distance_batch(
        arrays, 32, 8, np.random.default_rng(29), torch.device("cpu"),
        32.0, {}, task_groups=4, environments=[grid] * 4,
        rollout_horizon=4, source_rule_names=["repeat_1"] * 4,
        supervision=supervision,
    )
    assert len(batch) == 7
    assert batch[0].shape == batch[5].shape == (32, 3, 64, 64)
    assert batch[1].shape == (32, 4)
    assert batch[6].shape == (32,)
    assert bool(((0 <= batch[6]) & (batch[6] <= 1)).all())
    if supervision["type"] == "binary_temporal_contrast":
        assert set(batch[6].tolist()) == {0.0, 1.0}


def test_mechanism_action_distance_labels_use_source_rule_only() -> None:
    grid = np.ones((9, 9), dtype=np.uint8)
    grid[1:8, 1:8] = 0
    rule = rule_from_name("repeat_3")
    current_state, successor_state = (3, 1), transition(
        grid, (3, 1), 3, rule,
    )
    current = render_observation(grid, current_state)
    successor = render_observation(grid, successor_state)
    arrays = {
        "context_current": np.tile(current, (4, 2, 1, 1, 1)),
        "context_action": np.full((4, 2), 3, dtype=np.int64),
        "context_successor": np.tile(successor, (4, 2, 1, 1, 1)),
        "query_current": np.tile(current, (4, 2, 1, 1, 1)),
        "query_action": np.full((4, 2), 3, dtype=np.int64),
        "query_successor": np.tile(successor, (4, 2, 1, 1, 1)),
    }
    batch = sample_distance_batch(
        arrays, 16, 2, np.random.default_rng(31), torch.device("cpu"),
        32.0, {}, task_groups=4, environments=[grid] * 4,
        source_rule_names=["repeat_3"] * 4,
        supervision={"type": "mechanism_action_distance"},
    )
    distances = reachable_distances(grid, rule, successor_state)
    for goal_observation, label in zip(batch[5].numpy(), batch[6], strict=True):
        goal = public_observation_state(goal_observation, grid)
        assert goal in distances
        assert label.item() == distances[goal] / 32.0


def test_keydoor_generator_stores_only_raw_public_transitions() -> None:
    row = generate_one((222000, "repeat_1", 0, 4, 3, "keydoor", 2, 12, (15, 38)))
    assert len(row) == 7
    assert row[1].shape == row[3].shape == (4, 3, 64, 64)
    assert row[4].shape == row[6].shape == (3, 3, 64, 64)
    assert np.array_equal(row[3][:-1], row[1][1:])
    for observation in row[1]:
        state = decode_keydoor_state(observation)
        assert render_keydoor_observation(keydoor_grid(222000, 2), state).shape == observation.shape


def test_training_k_sampler_preserves_baseline_rng_and_covers_all_integer_counts():
    from world_model_icl.data import sample_training_context_count
    training = {'context_counts': [0, 1, 2, 4, 8, 16]}
    before, after = np.random.default_rng(42), np.random.default_rng(42)
    for _ in range(100):
        assert sample_training_context_count(training, before) == int(after.choice(training['context_counts']))
    uniform = {**training, 'context_count_sampling': 'uniform_integer'}
    rng = np.random.default_rng(43)
    histogram = np.bincount([sample_training_context_count(uniform, rng) for _ in range(17000)], minlength=17)
    assert histogram.min() > 850 and histogram.max() < 1150
    assert histogram[0] > 0 and histogram[16] > 0
    assert uniform['context_counts'] == training['context_counts']


def test_action_vocabulary_permutation_is_groupwise_bijective_and_observation_safe():
    batch = list(raw_batch(batch=8, groups=2, count=5))
    batch[1] = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    batch[4] = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
    original = tuple(value.clone() for value in batch)
    first = permute_action_vocabulary_per_task_group(
        tuple(batch), np.random.default_rng(91), 5,
    )
    second = permute_action_vocabulary_per_task_group(
        tuple(batch), np.random.default_rng(91), 5,
    )
    assert all(torch.equal(left, right) for left, right in zip(first, second))
    for index in (0, 2, 3, 5):
        assert torch.equal(first[index], original[index])
    for group in range(2):
        assert sorted(first[4][group].tolist()) == list(range(5))
        start = group * 4
        for offset in range(4):
            source_action = int(original[1][start + offset])
            assert first[1][start + offset] == first[4][group, source_action]
    assert not torch.equal(first[1], original[1])


def test_independent_action_permutation_rng_preserves_sampling_stream():
    import world_model_icl.cli.train_world_model as trainer

    baseline = np.random.default_rng(2026092881)
    sampling, permutation = trainer.training_random_streams(
        2026092881, {
            'action_vocabulary_permutation_rng': 'independent',
        },
    )
    for _ in range(64):
        assert int(sampling.integers(257)) == int(baseline.integers(257))
        assert np.array_equal(
            sampling.choice(128, size=16, replace=False),
            baseline.choice(128, size=16, replace=False),
        )
        permutation.permutation(5)
    assert permutation is not sampling


def test_geometric_optimal_action_can_stall_while_true_action_distance_requires_detour():
    from world_model_icl.metrics import actual_dynamics_goal_distances, actual_dynamics_action_metrics
    grid = np.ones((9, 9), dtype=np.uint8); grid[1:8, 1:8] = 0
    rule = rule_from_name('repeat_3'); start, goal = (3, 3), (4, 4)
    states = [tuple(map(int, p)) for p in np.argwhere(grid == 0)]
    true = actual_dynamics_goal_distances(grid, rule, states, goal)
    successors = [transition(grid, start, a, rule) for a in range(5)]
    geometric = distance_field(grid, goal)
    geometric_action = min(range(5), key=lambda a: geometric[successors[a]])
    assert geometric_action == 4
    metrics = actual_dynamics_action_metrics(start, successors, geometric_action, true)
    assert true[start] == 4
    assert metrics['actual_dynamics_optimal_action'] == 0
    assert metrics['actual_dynamics_strict_progress'] == 0
    best_action = min(range(5), key=lambda a: true[successors[a]])
    assert geometric[successors[best_action]] > geometric[start]
    assert actual_dynamics_action_metrics(start, successors, best_action, true)['actual_dynamics_optimal_action'] == 1
    assert actual_dynamics_action_metrics(goal, [goal]*5, 4, true) == {}
