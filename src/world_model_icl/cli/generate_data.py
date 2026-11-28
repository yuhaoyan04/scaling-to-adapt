#!/usr/bin/env python3
"""Generate the canonical raw-transition MechanismGrid datasets."""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from world_model_icl.paths import project_root, ensure_writable_output

ROOT = project_root()

from world_model_icl.environment import (  # noqa: E402
    HEIGHT, WIDTH, ContinuousLayout, DMControlEnvironment, KeyDoorState,
    continuous_free_position, continuous_rule_from_name, continuous_transition,
    keydoor_reachable_distances, public_environment,
    public_environment_from_spec,
    keydoor_transition, public_state_id, render_keydoor_observation,
    mechanism_grid,
    render_observation,
    render_continuous_observation,
    dm_control_rule_from_name, dm_control_transition_records,
    public_render, public_layout_sha256,
    transition,
    rule_from_name,
)
from world_model_icl.data import (  # noqa: E402
    FIELDS, data_setting_sha256, experiment_data_spec, file_sha256, logical_seeds_for_split,
    load_config, setting_sha256,
    storage_signature,
    copy_transition_prefix,
    extend_transition_queries, query_records_for_split, load_dataset,
)


def inclusive(values: list[int]) -> list[int]:
    return list(range(int(values[0]), int(values[1]) + 1))


def rule_stream_id(rule_name: str, canonical_rules: list[str]) -> int:
    """Keep random streams paired for the same rule across matrix conditions."""
    if rule_name in canonical_rules:
        return canonical_rules.index(rule_name)
    return 1_000_000 + int.from_bytes(
        sha256(rule_name.encode()).digest()[:4], "little"
    )


def trajectory(seed: int, rule_name: str, stream: int, count: int,
               benchmark: str = "mechanism_grid", num_keys: int = 0,
               mechanism_grid_interior_obstacle_range: tuple[int, int] = (24, 48),
               mechanism_grid_topology: str = "random_cells",
               mechanism_grid_wall_count: int = 2,
               mechanism_grid_wall_gap_width: int = 3,
               logical_grid_size: tuple[int, int] = (HEIGHT, WIDTH),
               keydoor_interior_obstacles: int | None = None,
               keydoor_oracle_step_range: tuple[int, int] | None = None,
               continuous_obstacle_count: int = 5,
               continuous_agent_radius: float = 0.025,
               continuous_step_size: float = 0.065,
               continuous_goal_radius: float = 0.055,
               dm_control_domain: str | None = None,
               dm_control_task: str = "easy",
               dm_control_camera_id: int = 0,
               dm_control_action_repeat: int = 1,
               observation_history_frames: int = 2,
               dm_control_camera_crop_zoom: float = 1.0,
               segments: int = 1, *, keydoor_task_placement: str = "uniform"):
    if segments < 1 or count % segments:
        raise ValueError("context count must be divisible by positive segments")
    if benchmark == "keydoor":
        if segments != 1:
            raise ValueError("KeyDoor context must remain one continuous episode")
        layout = public_environment(
            seed, benchmark, num_keys,
            keydoor_interior_obstacles=keydoor_interior_obstacles,
            keydoor_oracle_step_range=keydoor_oracle_step_range,
            keydoor_task_placement=keydoor_task_placement,
        )
        rule = rule_from_name(rule_name)
        rng = np.random.default_rng(seed * 1000 + stream)
        state = KeyDoorState(layout.start)
        current, action, successor = [], [], []
        for _ in range(count):
            value = int(rng.integers(5))
            following = keydoor_transition(layout, state, value, rule)
            current.append(render_keydoor_observation(layout, state))
            action.append(value)
            successor.append(render_keydoor_observation(layout, following))
            state = following
        return (np.asarray(current, dtype=np.uint8),
                np.asarray(action, dtype=np.int64),
                np.asarray(successor, dtype=np.uint8))
    if benchmark == "continuous_2d":
        layout = public_environment(
            seed, benchmark,
            continuous_obstacle_count=continuous_obstacle_count,
            continuous_agent_radius=continuous_agent_radius,
            continuous_step_size=continuous_step_size,
            continuous_goal_radius=continuous_goal_radius,
        )
        rule = continuous_rule_from_name(rule_name)
        rng = np.random.default_rng(seed * 1000 + stream)
        segment_records = []
        for _ in range(segments):
            state = continuous_free_position(layout, rng)
            records = []
            for _ in range(count // segments):
                value = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                following = continuous_transition(layout, state, value, rule)
                records.append((
                    render_continuous_observation(layout, state), value,
                    render_continuous_observation(layout, following),
                ))
                state = following
            segment_records.append(records)
        ordered = [
            segment_records[segment][step]
            for step in range(count // segments)
            for segment in range(segments)
        ]
        return (
            np.asarray([row[0] for row in ordered], dtype=np.uint8),
            np.asarray([row[1] for row in ordered], dtype=np.float32),
            np.asarray([row[2] for row in ordered], dtype=np.uint8),
        )
    if benchmark == "dm_control":
        layout = public_environment(
            seed, benchmark, dm_control_domain=dm_control_domain,
            dm_control_task=dm_control_task,
            dm_control_camera_id=dm_control_camera_id,
            dm_control_action_repeat=dm_control_action_repeat,
            observation_history_frames=observation_history_frames,
            dm_control_camera_crop_zoom=dm_control_camera_crop_zoom,
        )
        rule = dm_control_rule_from_name(rule_name)
        records = dm_control_transition_records(
            layout, rule, seed, rule_name, count, segments, "context",
        )
        return (
            np.asarray([public_render(layout, row[0]) for row in records], dtype=np.uint8),
            np.asarray([row[1] for row in records], dtype=np.float32),
            np.asarray([public_render(layout, row[2]) for row in records], dtype=np.uint8),
        )
    if benchmark != "mechanism_grid":
        raise ValueError(f"unknown benchmark {benchmark!r}")
    grid = mechanism_grid(
        seed, mechanism_grid_interior_obstacle_range,
        topology=mechanism_grid_topology,
        wall_count=mechanism_grid_wall_count,
        wall_gap_width=mechanism_grid_wall_gap_width,
        logical_grid_size=logical_grid_size,
    )
    rule = rule_from_name(rule_name)
    free = [tuple(map(int, value)) for value in np.argwhere(grid == 0)]
    rng = np.random.default_rng(seed * 1000 + stream)
    segment_records = []
    for _ in range(segments):
        state = free[int(rng.integers(len(free)))]
        records = []
        for _ in range(count // segments):
            value = int(rng.integers(5))
            following = transition(grid, state, value, rule)
            records.append((
                render_observation(grid, state), value,
                render_observation(grid, following),
            ))
            state = following
        segment_records.append(records)
    # Round-robin ordering gives every unfiltered prefix generic spatial
    # coverage. No transition is selected, rejected, or annotated.
    ordered = [
        segment_records[segment][step]
        for step in range(count // segments)
        for segment in range(segments)
    ]
    current = [record[0] for record in ordered]
    action = [record[1] for record in ordered]
    successor = [record[2] for record in ordered]
    return (
        np.asarray(current, dtype=np.uint8),
        np.asarray(action, dtype=np.int64),
        np.asarray(successor, dtype=np.uint8),
    )


def queries(seed: int, rule_name: str, stream: int, count: int,
            benchmark: str = "mechanism_grid", num_keys: int = 0,
            mechanism_grid_interior_obstacle_range: tuple[int, int] = (24, 48),
            mechanism_grid_topology: str = "random_cells",
            mechanism_grid_wall_count: int = 2,
            mechanism_grid_wall_gap_width: int = 3,
            logical_grid_size: tuple[int, int] = (HEIGHT, WIDTH),
            keydoor_interior_obstacles: int | None = None,
            keydoor_oracle_step_range: tuple[int, int] | None = None,
            continuous_obstacle_count: int = 5,
            continuous_agent_radius: float = 0.025,
            continuous_step_size: float = 0.065,
            continuous_goal_radius: float = 0.055,
            dm_control_domain: str | None = None,
            dm_control_task: str = "easy",
            dm_control_camera_id: int = 0,
            dm_control_action_repeat: int = 1,
            observation_history_frames: int = 2,
            dm_control_camera_crop_zoom: float = 1.0, *, keydoor_task_placement: str = "uniform"):
    if benchmark == "keydoor":
        layout = public_environment(
            seed, benchmark, num_keys,
            keydoor_interior_obstacles=keydoor_interior_obstacles,
            keydoor_oracle_step_range=keydoor_oracle_step_range,
            keydoor_task_placement=keydoor_task_placement,
        )
        rule = rule_from_name(rule_name)
        reachable = keydoor_reachable_distances(
            layout, KeyDoorState(layout.start), rule,
        )
        goal = KeyDoorState(layout.goal, layout.all_keys)
        if goal not in reachable:
            raise ValueError("Keydoor goal is unreachable under registered rule")
        pairs = [(state, action)
                 for state in sorted(reachable, key=public_state_id)
                 for action in range(5)]
        rng = np.random.default_rng(seed * 1000 + stream)
        indices = rng.choice(len(pairs), size=count, replace=False)
        current, action, successor = [], [], []
        for index in indices:
            state, value = pairs[int(index)]
            following = keydoor_transition(layout, state, value, rule)
            current.append(render_keydoor_observation(layout, state))
            action.append(value)
            successor.append(render_keydoor_observation(layout, following))
        return (np.asarray(current, dtype=np.uint8),
                np.asarray(action, dtype=np.int64),
                np.asarray(successor, dtype=np.uint8))
    if benchmark == "continuous_2d":
        layout = public_environment(
            seed, benchmark,
            continuous_obstacle_count=continuous_obstacle_count,
            continuous_agent_radius=continuous_agent_radius,
            continuous_step_size=continuous_step_size,
            continuous_goal_radius=continuous_goal_radius,
        )
        rule = continuous_rule_from_name(rule_name)
        rng = np.random.default_rng(seed * 1000 + stream)
        current, action, successor = [], [], []
        for _ in range(count):
            state = continuous_free_position(layout, rng)
            value = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            following = continuous_transition(layout, state, value, rule)
            current.append(render_continuous_observation(layout, state))
            action.append(value)
            successor.append(render_continuous_observation(layout, following))
        return (
            np.asarray(current, dtype=np.uint8),
            np.asarray(action, dtype=np.float32),
            np.asarray(successor, dtype=np.uint8),
        )
    if benchmark == "dm_control":
        layout = public_environment(
            seed, benchmark, dm_control_domain=dm_control_domain,
            dm_control_task=dm_control_task,
            dm_control_camera_id=dm_control_camera_id,
            dm_control_action_repeat=dm_control_action_repeat,
            observation_history_frames=observation_history_frames,
            dm_control_camera_crop_zoom=dm_control_camera_crop_zoom,
        )
        rule = dm_control_rule_from_name(rule_name)
        records = dm_control_transition_records(
            layout, rule, seed, rule_name, count, 1, "query",
        )
        return (
            np.asarray([public_render(layout, row[0]) for row in records], dtype=np.uint8),
            np.asarray([row[1] for row in records], dtype=np.float32),
            np.asarray([public_render(layout, row[2]) for row in records], dtype=np.uint8),
        )
    if benchmark != "mechanism_grid":
        raise ValueError(f"unknown benchmark {benchmark!r}")
    grid = mechanism_grid(
        seed, mechanism_grid_interior_obstacle_range,
        topology=mechanism_grid_topology,
        wall_count=mechanism_grid_wall_count,
        wall_gap_width=mechanism_grid_wall_gap_width,
        logical_grid_size=logical_grid_size,
    )
    rule = rule_from_name(rule_name)
    pairs = [
        (tuple(map(int, position)), action)
        for position in np.argwhere(grid == 0)
        for action in range(5)
    ]
    rng = np.random.default_rng(seed * 1000 + stream)
    indices = rng.choice(len(pairs), size=count, replace=False)
    current, action, successor = [], [], []
    for index in indices:
        state, value = pairs[int(index)]
        following = transition(grid, state, value, rule)
        current.append(render_observation(grid, state))
        action.append(value)
        successor.append(render_observation(grid, following))
    return (
        np.asarray(current, dtype=np.uint8),
        np.asarray(action, dtype=np.int64),
        np.asarray(successor, dtype=np.uint8),
    )


def generate_one(item):
    task_placement = "uniform"
    query_stream = None
    if isinstance(item,dict):
        task_placement = item["keydoor_task_placement"]
        query_stream = item.get("query_stream_id")
        item = item["arguments"]
    logical_seed, rule_name, stream_id, context_count, query_count = item[:5]
    continuous_parameters = (5, 0.025, 0.065, 0.055)
    dm_control_parameters = (None, "easy", 0, 1, 2, 1.0)
    query_segments = 0
    if len(item) in (25, 26):
        context_segments, query_segments = map(int, item[5:7])
        (benchmark, num_keys, mechanism_grid_interior_obstacle_range,
         mechanism_grid_topology, mechanism_grid_wall_count,
         mechanism_grid_wall_gap_width, logical_grid_size,
         keydoor_interior_obstacles, keydoor_oracle_step_range,
         continuous_obstacle_count, continuous_agent_radius,
         continuous_step_size, continuous_goal_radius,
         dm_control_domain, dm_control_task, dm_control_camera_id,
         dm_control_action_repeat, observation_history_frames,
         *optional_camera_crop_zoom) = item[7:]
        dm_control_camera_crop_zoom = (
            float(optional_camera_crop_zoom[0])
            if optional_camera_crop_zoom else 1.0
        )
        continuous_parameters = (
            continuous_obstacle_count, continuous_agent_radius,
            continuous_step_size, continuous_goal_radius,
        )
        dm_control_parameters = (
            dm_control_domain, dm_control_task, dm_control_camera_id,
            dm_control_action_repeat, observation_history_frames,
            dm_control_camera_crop_zoom,
        )
    elif len(item) == 20:
        context_segments, query_segments = map(int, item[5:7])
        (benchmark, num_keys, mechanism_grid_interior_obstacle_range,
         mechanism_grid_topology, mechanism_grid_wall_count,
         mechanism_grid_wall_gap_width, logical_grid_size,
         keydoor_interior_obstacles, keydoor_oracle_step_range,
         continuous_obstacle_count, continuous_agent_radius,
         continuous_step_size, continuous_goal_radius) = item[7:]
        continuous_parameters = (
            continuous_obstacle_count, continuous_agent_radius,
            continuous_step_size, continuous_goal_radius,
        )
    elif len(item) == 19:
        context_segments = int(item[5])
        (benchmark, num_keys, mechanism_grid_interior_obstacle_range,
         mechanism_grid_topology, mechanism_grid_wall_count,
         mechanism_grid_wall_gap_width, logical_grid_size,
         keydoor_interior_obstacles, keydoor_oracle_step_range,
         continuous_obstacle_count, continuous_agent_radius,
         continuous_step_size, continuous_goal_radius) = item[6:]
        continuous_parameters = (
            continuous_obstacle_count, continuous_agent_radius,
            continuous_step_size, continuous_goal_radius,
        )
    elif len(item) == 15:
        context_segments = int(item[5])
        (benchmark, num_keys, mechanism_grid_interior_obstacle_range,
         mechanism_grid_topology, mechanism_grid_wall_count,
         mechanism_grid_wall_gap_width, logical_grid_size,
         keydoor_interior_obstacles,
         keydoor_oracle_step_range) = item[6:]
    elif len(item) == 14:
        context_segments = int(item[5])
        (benchmark, num_keys, mechanism_grid_interior_obstacle_range,
         mechanism_grid_topology, mechanism_grid_wall_count,
         mechanism_grid_wall_gap_width,
         keydoor_interior_obstacles,
         keydoor_oracle_step_range) = item[6:]
        logical_grid_size = (HEIGHT, WIDTH)
    elif len(item) == 11:
        context_segments = int(item[5])
        (benchmark, num_keys, mechanism_grid_interior_obstacle_range,
         keydoor_interior_obstacles,
         keydoor_oracle_step_range) = item[6:]
        mechanism_grid_topology = "random_cells"
        mechanism_grid_wall_count, mechanism_grid_wall_gap_width = 2, 3
        logical_grid_size = (HEIGHT, WIDTH)
    elif len(item) == 10:
        context_segments = int(item[5])
        (benchmark, num_keys, keydoor_interior_obstacles,
         keydoor_oracle_step_range) = item[6:]
        mechanism_grid_interior_obstacle_range = (24, 48)
        mechanism_grid_topology = "random_cells"
        mechanism_grid_wall_count, mechanism_grid_wall_gap_width = 2, 3
        logical_grid_size = (HEIGHT, WIDTH)
    elif len(item) > 5:
        context_segments = 1
        (benchmark, num_keys, keydoor_interior_obstacles,
         keydoor_oracle_step_range) = item[5:]
        mechanism_grid_interior_obstacle_range = (24, 48)
        mechanism_grid_topology = "random_cells"
        mechanism_grid_wall_count, mechanism_grid_wall_gap_width = 2, 3
        logical_grid_size = (HEIGHT, WIDTH)
    else:
        context_segments = 1
        benchmark, num_keys = "mechanism_grid", 0
        mechanism_grid_interior_obstacle_range = (24, 48)
        mechanism_grid_topology = "random_cells"
        mechanism_grid_wall_count, mechanism_grid_wall_gap_width = 2, 3
        logical_grid_size = (HEIGHT, WIDTH)
        keydoor_interior_obstacles = keydoor_oracle_step_range = None
    seed = logical_seed
    context = trajectory(seed, rule_name, stream_id, context_count,
                         benchmark, num_keys,
                         mechanism_grid_interior_obstacle_range,
                         mechanism_grid_topology,
                         mechanism_grid_wall_count,
                         mechanism_grid_wall_gap_width,
                         logical_grid_size,
                         keydoor_interior_obstacles,
                         keydoor_oracle_step_range, *continuous_parameters,
                         *dm_control_parameters,
                         context_segments, keydoor_task_placement=task_placement)
    if query_segments:
        if benchmark not in ("mechanism_grid", "continuous_2d", "dm_control", "keydoor"):
            raise ValueError(
                "trajectory query sampling is unsupported for this benchmark"
            )
        query = trajectory(
            seed, rule_name, stream_id + 200_000, query_count,
            benchmark, num_keys, mechanism_grid_interior_obstacle_range,
            mechanism_grid_topology, mechanism_grid_wall_count,
            mechanism_grid_wall_gap_width, logical_grid_size,
            keydoor_interior_obstacles, keydoor_oracle_step_range,
            *continuous_parameters, *dm_control_parameters, query_segments, keydoor_task_placement=task_placement,
        )
    else:
        query = queries(seed, rule_name, stream_id + 200_000 if query_stream is None else query_stream, query_count,
                        benchmark, num_keys,
                        mechanism_grid_interior_obstacle_range,
                        mechanism_grid_topology,
                        mechanism_grid_wall_count,
                        mechanism_grid_wall_gap_width,
                        logical_grid_size,
                        keydoor_interior_obstacles,
                        keydoor_oracle_step_range, *continuous_parameters,
                        *dm_control_parameters, keydoor_task_placement=task_placement)
    return seed, *context, *query


def validate_partition(spec: dict) -> None:
    source = set(spec["source_rules"])
    development = set(spec["development_rules"])
    if spec.get("evaluation_rule_source") == "source_rules":
        if source != development:
            raise ValueError(
                "seen-mechanism evaluation must use exactly the source rules"
            )
        return
    if (spec.get("benchmark") == "dm_control"
            and "source dynamics" in spec.get("setting_role", "")):
        if source != development:
            raise ValueError("dm_control source experiment must evaluate its source rules")
        return
    held_out_combinations = {rule for rule in development if "+" in rule}
    if held_out_combinations & source:
        raise ValueError("held-out development combinations overlap source")


def final_map_registration(config, config_path, experiment_id, split, registration):
    """Admit only an explicitly frozen, hash-registered IsoFLOP map confirmation."""
    required = experiment_id.startswith('ISOFLOP_') and split == 'final'
    if not required:
        if registration is not None:
            raise ValueError('final-map registration is exclusive to IsoFLOP final generation')
        return None
    if registration is None:
        raise ValueError('a new untouched IsoFLOP final split requires its separately frozen registration')
    registration = registration.resolve()
    ledger = json.loads((ROOT/'scaling/protocols/research_revision.json').read_text())
    digest = file_sha256(registration)
    if not any(row.get('path') is not None and row.get('new_sha256') == digest
               and Path(row['path']).resolve() == registration
               for row in ledger.get('scoped_study_registrations', [])):
        raise ValueError('unregistered fresh-map confirmation')
    study = json.loads(registration.read_text()); policy = study.get('policy', {})
    if (study.get('schema')!='prospective-frozen-WM-new-map-confirmation-v1'
            or study.get('objective_or_training_changes') is not False
            or policy.get('sealed_evaluation') is not True
            or policy.get('no_final_score_selection_or_retuning') is not True):
        raise ValueError('fresh-map confirmation must freeze its source and evaluation policy')
    scopes = {policy.get('target_experiment_id'):('primary',policy.get('final_map_seed_range')),
              policy.get('smoke_target_experiment_id'):('smoke',policy.get('smoke_final_map_seed_range'))}
    role, seeds = scopes.get(experiment_id,(None,None))
    bindings = study.get('source_checkpoint_bindings', [])
    if (role is None or experiment_data_spec(config,experiment_id).get('final_map_seed_range')!=seeds
            or not any(Path(row['confirmation_config']).resolve()==config_path.resolve()
                       and row['confirmation_config_sha256']==file_sha256(config_path)
                       for row in bindings)):
        raise ValueError('fresh-map confirmation configuration or seed scope differs')
    layout_policy=policy.get('layout_sampling_policy','unique_layouts')
    if layout_policy not in {'unique_layouts','iid_episode_seeds'}:
        raise ValueError('unknown registered layout sampling policy')
    if layout_policy=='iid_episode_seeds' and experiment_data_spec(config,experiment_id).get('benchmark')!='keydoor':
        raise ValueError('episode layout repetition is registered only for KeyDoor')
    return {'path':str(registration),'sha256':digest,'role':role,
            'scope':('independent episode-seed confirmation;not unseen static topologies'
                     if layout_policy=='iid_episode_seeds' else
                     'separately frozen target-only fresh-map confirmation;no source training changes'),
            **({'layout_sampling_policy':layout_policy}if layout_policy=='iid_episode_seeds'else{})}


def validate_layout_uniqueness(unique_count, expected_count, benchmark, registration):
    if not 0 < unique_count <= expected_count:
        raise RuntimeError('invalid generated layout count')
    if unique_count==expected_count:
        return
    if (benchmark=='keydoor' and registration is not None
            and registration.get('layout_sampling_policy')=='iid_episode_seeds'):
        return
    raise RuntimeError('unexpected exact layout reuse')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "src/world_model_icl/configs/strict_mechanism_grid.json")
    parser.add_argument(
        "--split", choices=("train", "validation", "development", "final"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument('--final-map-registration',type=Path,
                        help='Exact hash-registered frozen-WM fresh-map confirmation')
    parser.add_argument("--storage", choices=("npz", "npy"), default="npz")
    parser.add_argument("--reuse-prefix", type=Path)
    parser.add_argument("--reuse-prefix-config", type=Path)
    parser.add_argument("--reuse-prefix-launch", type=Path)
    parser.add_argument('--reuse-full-arrays', action='store_true',
                        help='Reuse exact complete NPY array objects read-only after prefix compatibility checks')
    parser.add_argument("--extend-queries", action="store_true",
                        help="Preserve frozen source queries and append uniform unused state-action pairs")
    args = parser.parse_args()
    ensure_writable_output(args.output)
    if args.extend_queries and args.reuse_prefix is None:
        raise ValueError("query extension requires its immutable source dataset")
    if args.reuse_full_arrays and (args.reuse_prefix is None or args.extend_queries):
        raise ValueError('full-array reuse requires a frozen prefix and cannot extend queries')
    sidecar = args.output.with_suffix(args.output.suffix + ".manifest.json")
    if args.output.exists() or sidecar.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    config = load_config(args.config)
    spec = experiment_data_spec(config, args.experiment_id)
    split_query_records = query_records_for_split(spec, args.split)
    final_registration = final_map_registration(
        config,args.config,args.experiment_id,args.split,args.final_map_registration)
    if (args.experiment_id.startswith("ISOFLOP_")
            and not args.experiment_id.startswith("ISOFLOP_SMOKE_")
            and config["isoflop_scaling"]["status"] != "approved"):
        raise ValueError("IsoFLOP data generation is pending the required human review")
    validate_partition(spec)
    source = args.split in {"train", "validation"}
    seed_key = (f"{args.split}_logical_map_seed_range" if source else
                f"{args.split}_map_seed_range")
    seeds = logical_seeds_for_split(spec, args.split)
    rules = list(
        spec["source_rules"] if source else
        spec["development_rules"]
    )
    canonical_rules = config["data"]["source_rules" if source else "development_rules"]
    context_segments = int(spec.get("context_random_start_segments", 1))
    query_segments = int(spec.get("query_random_start_segments", 0))
    work = [
        (
            seed, rule, rule_stream_id(rule, canonical_rules), int(spec["context_capacity"]),
            split_query_records, context_segments, query_segments,
            spec.get("benchmark", "mechanism_grid"),
            int(spec.get("num_keys", 0)),
            tuple(spec.get(
                "mechanism_grid_interior_obstacle_range", (24, 48),
            )),
            spec.get("mechanism_grid_topology", "random_cells"),
            int(spec.get("mechanism_grid_wall_count", 2)),
            int(spec.get("mechanism_grid_wall_gap_width", 3)),
            tuple(spec.get("logical_grid_size", (HEIGHT, WIDTH))),
            spec.get("keydoor_interior_obstacles"),
            tuple(spec["keydoor_oracle_step_range"])
            if "keydoor_oracle_step_range" in spec else None,
            int(spec.get("continuous_obstacle_count", 5)),
            float(spec.get("continuous_agent_radius", 0.025)),
            float(spec.get("continuous_step_size", 0.065)),
            float(spec.get("continuous_goal_radius", 0.055)),
            spec.get("dm_control_domain"),
            spec.get("dm_control_task", "easy"),
            int(spec.get("dm_control_camera_id", 0)),
            int(spec.get("dm_control_action_repeat", 1)),
            int(spec.get("observation_history_frames", 2)),
            float(spec.get("dm_control_camera_crop_zoom", 1.0)),
        )
        for seed in seeds for rule in rules
    ]
    work = [{"arguments":row,"keydoor_task_placement":spec.get("keydoor_task_placement","uniform")} for row in work]
    shared_train_queries = args.split == "train" and spec.get("train_query_stream_policy") == "shared_uniform"
    if shared_train_queries:
        if spec.get("benchmark", "mechanism_grid") != "mechanism_grid" or query_segments:
            raise ValueError("shared training query streams require ordinary MechanismGrid queries")
        for item in work:
            item["query_stream_id"] = 200_000
    if args.jobs < 1:
        raise ValueError("data workers must be positive")
    if args.storage == "npy":
        args.output.mkdir(parents=True)
    names = ("context_current", "context_action", "context_successor",
             "query_current", "query_action", "query_successor")
    arrays = {}
    # Bound outstanding results: list(pool.map(...)) retained the entire RGB
    # dataset and could exhaust host RAM before an NPZ was ever written.
    reuse = None
    original_manifest = None
    if args.reuse_prefix is not None:
        if (args.storage != "npy" or (args.split != "train" and not args.extend_queries)
                or args.reuse_prefix_config is None or args.reuse_prefix_launch is None):
            raise ValueError("prefix reuse requires NPY train data and its frozen config and launch manifest")
        # Historical frozen configs may predate current execution-only keys.
        # Validate their exact hash and resolved generation spec below.
        original = json.loads(args.reuse_prefix_config.read_text())
        old_spec = experiment_data_spec(original, args.experiment_id)
        ignored = {"train_seed_blocks", "train_logical_map_seed_blocks", "train_logical_map_seed_range",
                   "validation_logical_map_seed_range", "validation_logical_map_seed_blocks",
                   "development_map_seed_range", "final_map_seed_range"}
        if args.extend_queries:
            ignored.add("train_query_records")
        if ({k: v for k, v in old_spec.items() if k not in ignored}
                != {k: v for k, v in spec.items() if k not in ignored}
                or original["data"]["source_rules"] != config["data"]["source_rules"]):
            raise ValueError("prefix reuse changed physics, records, rules or canonical RNG streams")
        old_seeds = ([seed for block in old_spec["train_logical_map_seed_blocks"] for seed in inclusive(block)]
                     if args.split == "train" else inclusive(old_spec[seed_key]))
        if seeds != old_seeds[:len(seeds)]:
            raise ValueError("requested maps are not the original registered topology prefix")
        launch = json.loads(args.reuse_prefix_launch.read_text())
        if launch["config_sha256"] != file_sha256(args.reuse_prefix_config):
            raise ValueError("prefix source launch and frozen config differ")
        if launch["implementation_sha256"]["src/world_model_icl/environment.py"] != file_sha256(ROOT / "src/world_model_icl/environment.py"):
            raise ValueError("prefix source used a different environment implementation")
        if args.extend_queries:
            original_arrays, original_manifest = load_dataset(args.reuse_prefix, args.split)
            if (original_manifest["logical_map_seeds"] != seeds or original_manifest["rules"] != rules
                    or original_manifest["environment_sha256"] != file_sha256(ROOT / "src/world_model_icl/environment.py")
                    or original_manifest["config_sha256"] != file_sha256(args.reuse_prefix_config)
                    and original_manifest.get("data_setting_sha256") != data_setting_sha256(original, args.experiment_id)):
                raise ValueError("query extension source is not the frozen data setting")
            arrays, reuse = extend_transition_queries(
                args.reuse_prefix, args.output, original_manifest, spec, split_query_records, args.jobs,
                int(config["isoflop_scaling"]["diagnostic"]["query_extension"]["seed"]),
            )
        else:
            arrays, reuse = copy_transition_prefix(
                args.reuse_prefix, args.output, len(work), int(spec["context_capacity"]), split_query_records,
                reuse_full_arrays=args.reuse_full_arrays,
            )
        reuse.update(source_config_sha256=file_sha256(args.reuse_prefix_config),
                     source_launch_sha256=file_sha256(args.reuse_prefix_launch),
                     source_generator_sha256=launch["implementation_sha256"]["src/world_model_icl/cli/generate_data.py"],
                     source_status="frozen prefix reused; full QC required")
        if args.extend_queries:
            reuse["source_manifest_sha256"] = file_sha256(args.reuse_prefix.with_suffix(args.reuse_prefix.suffix + ".manifest.json"))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            iterator = iter(work)
            pending = deque()
            for _ in range(min(len(work), 2 * args.jobs)):
                pending.append(pool.submit(generate_one, next(iterator)))
            for index in range(len(work)):
                item = pending.popleft().result()
                for name, value in zip(names, item[1:], strict=True):
                    if name not in arrays:
                        shape = (len(work), *value.shape)
                        arrays[name] = (
                            np.lib.format.open_memmap(args.output / f"{name}.npy", mode="w+",
                                                    dtype=value.dtype, shape=shape)
                            if args.storage == "npy" else np.empty(shape, dtype=value.dtype)
                        )
                    arrays[name][index] = value
                following = next(iterator, None)
                if following is not None:
                    pending.append(pool.submit(generate_one, following))
    if args.storage == "npy":
        for value in arrays.values():
            value.flush()
    if set(arrays) != FIELDS:
        raise RuntimeError("generated fields do not match the strict contract")
    if context_segments == 1 and any(not np.array_equal(
        arrays["context_successor"][row, :-1], arrays["context_current"][row, 1:]
    ) for row in range(len(work))):
        raise RuntimeError("context is not one continuous trajectory")
    if query_segments == 1 and any(not np.array_equal(
        arrays["query_successor"][row, :-1], arrays["query_current"][row, 1:]
    ) for row in range(len(work))):
        raise RuntimeError("queries are not the registered continuous trajectory")
    benchmark = spec.get("benchmark", "mechanism_grid")
    if benchmark == "keydoor":
        mechanism_grid_obstacle_counts = None
        fingerprints = {
            public_layout_sha256(public_environment_from_spec(seed, spec))
            for seed in seeds
        }
    elif benchmark == "continuous_2d":
        mechanism_grid_obstacle_counts = None
        layouts = [public_environment_from_spec(seed, spec) for seed in seeds]
        if not all(isinstance(layout, ContinuousLayout) for layout in layouts):
            raise RuntimeError("continuous spec did not construct continuous layouts")
        fingerprints = {
            tuple(
                (rectangle.x0, rectangle.y0, rectangle.x1, rectangle.y1)
                for rectangle in layout.obstacles
            ) for layout in layouts
        }
    elif benchmark == "dm_control":
        mechanism_grid_obstacle_counts = None
        layouts = [public_environment_from_spec(seed, spec) for seed in seeds]
        if not all(isinstance(layout, DMControlEnvironment) for layout in layouts):
            raise RuntimeError("dm_control spec did not construct public tasks")
        fingerprints = {
            (layout.domain, layout.task, layout.target_xy) for layout in layouts
        }
    else:
        generated_grids = [
            mechanism_grid(
                seed, tuple(spec["mechanism_grid_interior_obstacle_range"]),
                topology=spec.get(
                    "mechanism_grid_topology", "random_cells",
                ),
                wall_count=int(spec.get("mechanism_grid_wall_count", 2)),
                wall_gap_width=int(spec.get(
                    "mechanism_grid_wall_gap_width", 3,
                )),
                logical_grid_size=tuple(spec.get(
                    "logical_grid_size", (HEIGHT, WIDTH),
                )),
            ) for seed in seeds
        ]
        fingerprints = {
            sha256(grid.tobytes()).hexdigest() for grid in generated_grids
        }
        height, width = generated_grids[0].shape
        boundary_walls = 2 * height + 2 * (width - 2)
        mechanism_grid_obstacle_counts = [
            int(grid.sum()) - boundary_walls for grid in generated_grids
        ]
    # Pendulum has one standard geometry and no task target/layout parameter.
    # Its logical seeds index independent initial states and random trajectories;
    # PointMass and Reacher seeds continue to index distinct hidden targets.
    expected_unique = (
        1 if benchmark == "dm_control"
        and spec.get("dm_control_domain") == "pendulum" else len(seeds)
    )
    validate_layout_uniqueness(len(fingerprints), expected_unique, benchmark, final_registration)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.storage == "npz":
        np.savez_compressed(args.output, **arrays)
    changed_fraction = (original_manifest["context_statistics"]["changed_record_fraction"]
                        if original_manifest is not None else float(np.mean([
        np.not_equal(arrays["context_current"][row], arrays["context_successor"][row])
        .any(axis=(1, 2, 3)).mean() for row in range(len(work))
    ])))
    continuous_actions = arrays["context_action"].dtype == np.float32
    action_counts = (
        None if continuous_actions else
        np.bincount(arrays["context_action"].reshape(-1), minlength=5).tolist()
    )
    action_statistics = (
        {
            "component_minimum": arrays["context_action"].min(axis=(0, 1)).tolist(),
            "component_mean": arrays["context_action"].mean(axis=(0, 1)).tolist(),
            "component_maximum": arrays["context_action"].max(axis=(0, 1)).tolist(),
        } if continuous_actions else None
    )
    array_hashes = (
        {name: (original_manifest["array_sha256"][name]
                if original_manifest is not None and (args.output / f"{name}.npy").is_symlink()
                else file_sha256(args.output / f"{name}.npy")) for name in sorted(FIELDS)}
        if args.storage == "npy" else None
    )
    dataset_hash = (
        sha256(json.dumps(array_hashes, sort_keys=True).encode()).hexdigest()
        if array_hashes is not None else file_sha256(args.output)
    )
    manifest = {
        "schema": "world-model-icl-rgb-transition-dataset-v2",
        "classification": (
            "fresh-map interface smoke;not final confirmation evidence"
            if final_registration is not None and final_registration['role']=='smoke' else
            "source-only" if source else
            ("development target; not final test" if args.split == "development"
             else "untouched held-out final target")
        ),
        **({'final_map_confirmation_registration':final_registration}
           if final_registration is not None else {}),
        "benchmark": spec.get("benchmark", "mechanism_grid"),
        "num_keys": int(spec.get("num_keys", 0)),
        "split": args.split,
        "experiment_id": args.experiment_id,
        "config_sha256": file_sha256(args.config),
        "setting_sha256": setting_sha256(config, args.experiment_id),
        "data_setting_sha256": data_setting_sha256(
            config, args.experiment_id,
        ),
        "generator_sha256": file_sha256(Path(__file__)),
        "environment_sha256": file_sha256(ROOT / "src/world_model_icl/environment.py"),
        "dataset_sha256": dataset_hash,
        "storage_format": args.storage,
        **({"array_sha256": array_hashes,
            "array_signatures": {name: storage_signature(args.output / f"{name}.npy")
                                 for name in sorted(FIELDS)}} if array_hashes is not None else {}),
        "command": shlex.join(sys.argv),
        "generation_reuse": reuse,
        "logical_map_seeds": seeds,
        "actual_map_seed_policy": "one shared logical seed across rules",
        "rules": rules,
        "rule_factor_counts": {
            rule: sum(
                token not in {"identity", "repeat_1"}
                for token in rule.split("+")
            )
            for rule in rules
        },
        "rules_per_logical_map": len(rules),
        "environment_count": len(work),
        "unique_layout_count": len(fingerprints),
        "topology_sha256_by_seed": (
            {str(seed): sha256(grid.tobytes()).hexdigest()
             for seed, grid in zip(seeds, generated_grids, strict=True)}
            if benchmark == "mechanism_grid" else (
                {str(seed): public_layout_sha256(public_environment_from_spec(seed, spec)) for seed in seeds}
                if benchmark == "keydoor" else None
            )
        ),
        "context_records": int(spec["context_capacity"]),
        "query_records": split_query_records,
        "context_policy": (
            "unfiltered_round_robin_prefix_of_uniform_random_action_trajectories"
            if context_segments > 1 else
            "unfiltered_prefix_of_continuous_uniform_random_actions"
        ),
        "context_random_start_segments": context_segments,
        "random_stream_policy": "canonical_rule_index_else_stable_rule_name_hash",
        "context_records_individually_valid": True,
        "context_selection_or_rejection": False,
        "context_reads_query_action_goal_rule_collision_or_event": False,
        "query_policy": (
            "shared_uniform_public_state_action_pairs_across_source_rules"
            if shared_train_queries else
            "unfiltered_round_robin_uniform_random_action_trajectories"
            if query_segments > 1 else
            "unfiltered_uniform_random_action_trajectory"
            if query_segments == 1 else
            "independent_uniform_free_position_and_bounded_action"
            if continuous_actions else
            "uniform_reachable_public_state_action_pairs_without_replacement"
        ),
        "query_random_start_segments": query_segments,
        "action_type": "continuous" if continuous_actions else "discrete",
        "action_shape": list(arrays["context_action"].shape[2:]),
        "context_action_counts": action_counts,
        "context_action_statistics": action_statistics,
        "context_statistics": {"changed_record_fraction": changed_fraction},
        "stored_fields": sorted(arrays),
        "contains_forbidden_model_inputs": False,
        "contains_field_map_or_mechanism_metadata_in_arrays": False,
        "observation_encoding": "uint8 RGB PNG-compatible raster [3,64,64]",
        "logical_grid_size": (
            list(spec.get("logical_grid_size", (HEIGHT, WIDTH)))
            if mechanism_grid_obstacle_counts is not None else
            None if benchmark in ("continuous_2d", "dm_control") else [HEIGHT, WIDTH]
        ),
        "mechanism_grid_interior_obstacle_range": (
            list(spec["mechanism_grid_interior_obstacle_range"])
            if mechanism_grid_obstacle_counts is not None else None
        ),
        "mechanism_grid_topology": (
            spec.get("mechanism_grid_topology", "random_cells")
            if mechanism_grid_obstacle_counts is not None else None
        ),
        "mechanism_grid_wall_count": (
            int(spec.get("mechanism_grid_wall_count", 2))
            if mechanism_grid_obstacle_counts is not None else None
        ),
        "mechanism_grid_wall_gap_width": (
            int(spec.get("mechanism_grid_wall_gap_width", 3))
            if mechanism_grid_obstacle_counts is not None else None
        ),
        "actual_interior_obstacle_count_summary": (
            {
                "minimum": min(mechanism_grid_obstacle_counts),
                "maximum": max(mechanism_grid_obstacle_counts),
                "mean": float(np.mean(mechanism_grid_obstacle_counts)),
            } if mechanism_grid_obstacle_counts is not None else None
        ),
        "continuous_geometry": (
            {
                "coordinate_domain": [0.0, 1.0],
                "obstacle_count": int(spec["continuous_obstacle_count"]),
                "agent_radius": float(spec["continuous_agent_radius"]),
                "step_size": float(spec["continuous_step_size"]),
                "goal_radius": float(spec["continuous_goal_radius"]),
            } if benchmark == "continuous_2d" else None
        ),
        "dm_control": (
            {
                "domain": spec["dm_control_domain"],
                "task": spec.get("dm_control_task", "easy"),
                "camera_id": int(spec["dm_control_camera_id"]),
                "action_repeat": int(spec["dm_control_action_repeat"]),
                "camera_crop_zoom": float(spec.get(
                    "dm_control_camera_crop_zoom", 1.0,
                )),
                "observation_history_frames": int(spec["observation_history_frames"]),
                "mosaic": "previous frame above current frame",
                "target_hidden_from_transition_observations": True,
            } if benchmark == "dm_control" else None
        ),
    }
    sidecar.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        key: value for key, value in manifest.items()
        if key not in {"logical_map_seeds", "rules"}
    }, indent=2))


if __name__ == "__main__":
    main()
