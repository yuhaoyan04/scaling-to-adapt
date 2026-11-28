"""Dataset contracts and the one registered source-training sampler."""
from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from world_model_icl.environment import (
    ContinuousLayout, DMControlEnvironment, KeyDoorLayout, KeyDoorState,
    continuous_free_position, continuous_rule_from_name,
    continuous_shortest_path_distance, distance_field,
    dm_control_goal_distance, dm_control_random_state,
    dm_control_rule_from_name, fixed_navigation_task,
    keydoor_goal_distances, public_observation_state, public_transition,
    rule_from_name,
    public_render, render_continuous_observation, render_keydoor_observation,
    reachable_distances, render_observation,
    public_environment_from_spec, public_states, public_layout_sha256,
)


FIELDS = {
    "context_current", "context_action", "context_successor",
    "query_current", "query_action", "query_successor",
}


def query_records_for_split(spec, split):
    return int(spec.get("train_query_records", spec["query_records"])) if split == "train" else int(spec["query_records"])


def logical_seeds_for_split(spec, split):
    """Resolve explicit disjoint layout banks, retaining historical range defaults."""
    prefix = split + ('_logical_map_seed' if split in ('train', 'validation') else '_map_seed')
    blocks = spec.get(prefix + '_blocks')
    if blocks is None:
        low, high = spec[prefix + '_range']
        return list(range(low, high + 1))
    if not blocks or any(len(block) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in block)
                         or block[0] > block[1] for block in blocks):
        raise ValueError('invalid explicit logical seed blocks')
    seeds = [seed for low, high in blocks for seed in range(low, high + 1)]
    if len(seeds) != len(set(seeds)):
        raise ValueError('overlapping explicit logical seed blocks')
    return seeds


def isoflop_prefix_setting_compatible(previous, current, old_id, new_id, manifest):
    """Require identical model/optimizer semantics and an unchanged training prefix."""
    old_model, new_model = experiment_model_spec(previous, old_id), experiment_model_spec(current, new_id)
    for model in (old_model, new_model):
        model.setdefault("normalization_group_cap", 8)
    if (previous["schema"] != current["schema"] or previous["strict_contract"] != current["strict_contract"]
            or old_model != new_model):
        return False
    old_data, new_data = experiment_data_spec(previous, old_id), experiment_data_spec(current, new_id)
    old_records, new_records = query_records_for_split(old_data, "train"), query_records_for_split(new_data, "train")
    if new_records < old_records:
        return False
    for data in (old_data, new_data):
        data.pop("train_query_records", None)
    if old_data != new_data:
        return False
    old_training, new_training = experiment_training_spec(previous, old_id), experiment_training_spec(current, new_id)
    # Process concurrency changes scheduling only; precision and kernel policy
    # remain part of the strict training comparison.
    for training in (old_training, new_training):
        training["execution_policy"].pop("gpu_jobs_per_device", None)
    old_tile = old_training.pop("query_tile_records", old_records)
    new_tile = new_training.pop("query_tile_records", new_records)
    if (old_tile != new_tile or old_records % old_tile or new_records % new_tile
            or old_training != new_training):
        return False
    maps = sum(end - start + 1 for start, end in old_data["train_logical_map_seed_blocks"])
    return manifest["unique_query_record_ids_seen"] <= maps * len(old_data["source_rules"]) * old_records


def audit_public_transition_environment(arrays, environment, grid, rule_name, segments):
    """Exhaustively check an RGB environment using evaluator-only physics.

    Hashes identify complete canonical public RGB images, so an extra marker,
    wrong wall, missing agent, or target annotation cannot silently pass a
    position-only decoder. Coordinates stay inside this auditor, never inputs.
    """
    states = public_states(grid, rule_from_name(rule_name))
    state_index = {state: index for index, state in enumerate(states)}
    image_index = {hashlib.sha256(public_render(grid, state).tobytes()).digest(): index
                   for index, state in enumerate(states)}
    if len(image_index) != len(states):
        raise ValueError("public state raster is not one-to-one")
    rule = rule_from_name(rule_name)
    dynamics = np.asarray([[state_index[public_transition(grid, state, action, rule)]
                            for action in range(5)] for state in states])
    result = {"rule": rule_name, "transitions": 0, "rgb_images": 0}
    for kind in ("context", "query"):
        actions = np.asarray(arrays[f"{kind}_action"][environment])
        if actions.dtype != np.int64 or np.any(actions < 0) or np.any(actions >= 5):
            raise ValueError(f"{kind}: invalid public discrete actions")
        decoded = []
        for suffix in ("current", "successor"):
            images = arrays[f"{kind}_{suffix}"][environment]
            if images.dtype != np.uint8 or images.shape != (len(actions), 3, 64, 64):
                raise ValueError(f"{kind}: invalid public RGB shape/dtype")
            try:
                decoded.append(np.fromiter((image_index[hashlib.sha256(image.tobytes()).digest()]
                                            for image in images), dtype=np.int64, count=len(images)))
            except KeyError as error:
                raise ValueError(f"{kind}: image differs from every canonical public state raster") from error
        current, successor = decoded
        if not np.array_equal(dynamics[current, actions], successor):
            raise ValueError(f"{kind}: successor does not match the registered real transition")
        if kind == "context":
            if segments < 1 or len(actions) % segments or not np.array_equal(
                successor[:-segments], current[segments:],
            ):
                raise ValueError("context: broken round-robin trajectory continuity")
        elif len(set(zip(current.tolist(), actions.tolist()))) != len(actions):
            raise ValueError("query: repeated state-action pair")
        result[f"{kind}_action_counts"] = np.bincount(actions, minlength=5).tolist()
        result[f"{kind}_changed"] = int(np.count_nonzero(current != successor))
        result[f"{kind}_unique_current_states"] = len(set(current.tolist()))
        result[f"{kind}_records"] = len(actions)
        result["transitions"] += len(actions)
        result["rgb_images"] += 2 * len(actions)
    return result


_AUDIT_ARRAYS = None


def _initialize_dataset_audit(directory):
    global _AUDIT_ARRAYS
    _AUDIT_ARRAYS = {name: np.load(Path(directory) / f"{name}.npy", mmap_mode="r") for name in FIELDS}


def _audit_dataset_topology(task):
    topology_index, seed, rules, spec, segments = task
    grid = public_environment_from_spec(seed, spec)
    rows, failures = [], []
    if spec.get("train_query_stream_policy") == "shared_uniform":
        # Only training banks couple queries. Validation keeps legacy streams.
        shared_inputs = spec.get("_audit_shared_training_queries", False)
        if shared_inputs:
            start = topology_index * len(rules)
            for slot in range(1, len(rules)):
                if any(not np.array_equal(_AUDIT_ARRAYS[field][start], _AUDIT_ARRAYS[field][start + slot])
                       for field in ("query_current", "query_action")):
                    failures.append({"environment": start + slot, "map_seed": seed,
                                     "rule": rules[slot], "error": "shared source query inputs differ"})
    for slot, rule in enumerate(rules):
        environment = topology_index * len(rules) + slot
        try:
            rows.append(audit_public_transition_environment(_AUDIT_ARRAYS, environment, grid, rule, segments))
        except (ValueError, IndexError) as error:
            failures.append({"environment": environment, "map_seed": seed, "rule": rule, "error": str(error)})
    return {"topology_sha256": public_layout_sha256(grid), "rows": rows, "failures": failures}


def audit_mechanism_grid_dataset(directory, expected_split, spec, workers):
    """Validate every stored transition, with bounded per-map worker results."""
    arrays, manifest = load_dataset(directory, expected_split)
    if spec.get("train_query_stream_policy") == "shared_uniform":
        spec = {**spec, "_audit_shared_training_queries": expected_split == "train"}
    if manifest["benchmark"] not in ("mechanism_grid", "keydoor") or not Path(directory).is_dir():
        raise ValueError("the registered exhaustive audit requires mapped discrete public RGB")
    rules = spec["source_rules"] if expected_split in ("train", "validation") else spec["development_rules"]
    seeds = manifest["logical_map_seeds"]
    expected_seeds = logical_seeds_for_split(spec, expected_split)
    if seeds != expected_seeds or manifest["rules"] != rules:
        raise ValueError("dataset map/rule coverage differs from the registered split")
    expected_environments = len(seeds) * len(rules)
    for kind, records in (("context", spec["context_capacity"]), ("query", query_records_for_split(spec, expected_split))):
        if arrays[f"{kind}_action"].shape != (expected_environments, records):
            raise ValueError("dataset record counts differ from the registered split")
    by_rule = {rule: {"environments": 0, "transitions": 0, "rgb_images": 0,
                      "context_action_counts": np.zeros(5, dtype=np.int64),
                      "query_action_counts": np.zeros(5, dtype=np.int64),
                      "context_changed": 0, "query_changed": 0,
                      "context_unique_states": [], "query_unique_states": []} for rule in rules}
    failures, topologies = [], []
    tasks = ((index, seed, rules, spec, int(spec["context_random_start_segments"]))
             for index, seed in enumerate(seeds))
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_dataset_audit,
                             initargs=(str(directory),)) as pool:
        for seed, result in zip(seeds, pool.map(_audit_dataset_topology, tasks), strict=True):
            topologies.append(result["topology_sha256"])
            if result["topology_sha256"] != manifest["topology_sha256_by_seed"][str(seed)]:
                failures.append({"map_seed": seed, "error": "topology does not match its generation manifest"})
            failures.extend(result["failures"])
            for row in result["rows"]:
                totals = by_rule[row["rule"]]
                totals["environments"] += 1
                for key in ("transitions", "rgb_images", "context_action_counts", "query_action_counts",
                            "context_changed", "query_changed"):
                    totals[key] += row[key]
                for kind in ("context", "query"):
                    totals[f"{kind}_unique_states"].append(row[f"{kind}_unique_current_states"])
    for totals in by_rule.values():
        for kind in ("context", "query"):
            values = totals.pop(f"{kind}_unique_states")
            totals[f"{kind}_unique_state_quantiles"] = np.quantile(values, [0, .5, 1]).tolist() if values else None
            totals[f"{kind}_action_counts"] = totals[f"{kind}_action_counts"].tolist()
    return {"schema": "mechanism-grid-public-rgb-dynamics-quality-v1", "split": expected_split,
            "dataset_sha256": manifest["dataset_sha256"], "data_setting_sha256": manifest["data_setting_sha256"],
            "audit_module_sha256": file_sha256(Path(__file__)), "coverage": "all records; no sampled-only pass",
            "passed": not failures and len(set(topologies)) == len(seeds), "failures": failures,
            "topologies": len(seeds), "environments": expected_environments,
            "transitions_checked": sum(row["transitions"] for row in by_rule.values()),
            "rgb_images_checked": sum(row["rgb_images"] for row in by_rule.values()), "by_rule": by_rule}


def audit_expanded_public_bank(datasets, previous, *, chunk_environments=4):
    """Compare all old public records and unchanged eval arrays in a larger bank.

    New manifests legitimately have a different setting signature. Comparing
    their public arrays,seed order and rule order does not counterfeit a manifest.
    Dynamics and cross-split topology checks remain separate mandatory audits.
    """
    if chunk_environments<1:raise ValueError('positive audit chunk required')
    results={}
    for split in ('train','validation','development'):
        current,manifest=load_dataset(Path(datasets[split]),split)
        old,old_manifest=load_dataset(Path(previous[split]),split)
        count=old_manifest['environment_count']
        if (manifest['rules']!=old_manifest['rules'] or
                manifest['logical_map_seeds'][:len(old_manifest['logical_map_seeds'])]!=old_manifest['logical_map_seeds']):
            raise ValueError('old source prefix or evaluation rule/map order changed')
        if split!='train' and manifest['environment_count']!=count:
            raise ValueError('evaluation map count changed')
        checked={}
        for name in sorted(FIELDS):
            if current[name].shape[1:]!=old[name].shape[1:] or current[name].dtype!=old[name].dtype:
                raise ValueError('public record interface changed: '+name)
            for start in range(0,count,chunk_environments):
                stop=min(count,start+chunk_environments)
                if not np.array_equal(current[name][start:stop],old[name][start:stop]):
                    raise ValueError(f'old public bytes changed: {split}/{name}/{start}:{stop}')
            checked[name]={'environments_checked':count,'identical':True}
        results[split]={'old_dataset_sha256':old_manifest['dataset_sha256'],
            'new_dataset_sha256':manifest['dataset_sha256'],'public_arrays':checked}
    return {'passed':True,'coverage':'all previous public array elements,not a sampled comparison','splits':results}


def evenly_spaced_environment_indices(total: int, count: int) -> np.ndarray:
    """Cover the stored source map/rule order without preferring early maps."""
    if not 1 <= count <= total:
        raise ValueError("environment count must be in [1,total]")
    return np.linspace(0, total - 1, count, dtype=np.int64)


def online_context_tensors(
    records: list[tuple[np.ndarray, object, np.ndarray]],
    observation_shape: tuple[int, int, int],
    device: torch.device,
    action_shape: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack observed complete transitions without selecting individual records."""
    if not records:
        empty = torch.empty((1, 0, *observation_shape), device=device)
        action_dtype = torch.float32 if action_shape else torch.long
        action = torch.empty(
            (1, 0, *action_shape), dtype=action_dtype, device=device,
        )
        return empty, action, empty
    current = torch.from_numpy(np.stack([row[0] for row in records])[None]).to(device)
    raw_action = np.asarray([row[1] for row in records])
    action = torch.from_numpy(raw_action[None]).to(device)
    successor = torch.from_numpy(np.stack([row[2] for row in records])[None]).to(device)
    return current, action, successor


def paired_context_environment(environment: int, rules_per_map: int, offset: int) -> int:
    """Select a same-layout rule record for evaluator-only controls."""
    if rules_per_map < 1 or not 0 <= offset < rules_per_map:
        raise ValueError("invalid rule offset")
    return (
        environment // rules_per_map * rules_per_map
        + (environment % rules_per_map + offset) % rules_per_map
    )


CONTEXT_INTERVENTION_MODES = {
    "different_layout_same_rule",
    "same_layout_wrong_rule",
    "action_cyclic_shift",
    "successor_cyclic_shift",
    "record_order_reverse",
    "duplicate_first_record",
}


def context_intervention_spec(
    config: dict, intervention_id: str | None, target_experiment_id: str,
) -> dict:
    """Resolve one registered evaluator-only context intervention."""
    if intervention_id is None:
        return {
            "intervention_id": "correct_same_layout",
            "base_experiment": target_experiment_id,
            "mode": "identity",
        }
    study = config.get("context_intervention_studies", {}).get(intervention_id)
    if study is None:
        raise ValueError(f"unregistered context intervention {intervention_id!r}")
    if study["base_experiment"] != target_experiment_id:
        raise ValueError("context intervention does not belong to the evaluation target")
    return {"intervention_id": intervention_id, **study}


def intervened_context_records(
    arrays: dict[str, np.ndarray], environment: int, count: int,
    rules_per_map: int, intervention: dict, *,
    external_arrays: dict[str, np.ndarray] | None = None,
    external_rules_per_map: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return exactly K public records after a registered causal intervention.

    This function cannot inspect query records, goals, mechanisms, collisions,
    or environment state. Relation-breaking modes are evaluator controls and
    are explicitly recorded as corrupted rather than valid transitions.
    """
    source_arrays = arrays
    source_rules = rules_per_map
    external = "context_experiment" in intervention
    if external:
        if (intervention["mode"] != "same_layout_wrong_rule"
                or external_arrays is None
                or external_rules_per_map is None
                or external_rules_per_map < 1):
            raise ValueError("invalid external wrong-rule context source")
        source_arrays = external_arrays
        source_rules = external_rules_per_map
    elif external_arrays is not None or external_rules_per_map is not None:
        raise ValueError("unexpected external context arrays")
    capacity = int(source_arrays["context_action"].shape[1])
    total = int(source_arrays["context_action"].shape[0])
    if not 0 <= environment < total or not 0 <= count <= capacity:
        raise ValueError("context intervention index or count is out of range")
    if rules_per_map < 1 or total % source_rules:
        raise ValueError("context arrays do not contain complete map-rule groups")
    maps = total // source_rules
    mode = intervention["mode"]
    source_environment = environment
    if external:
        layout = environment // rules_per_map
        rule_index = int(intervention["context_rule_index"])
        if layout >= maps or not 0 <= rule_index < source_rules:
            raise ValueError("external context source does not cover target layout")
        source_environment = layout * source_rules + rule_index
    elif mode == "different_layout_same_rule":
        if maps < 2:
            raise ValueError("different-layout control requires at least two layouts")
        layout_offset = int(intervention["layout_offset"])
        source_environment = (
            ((environment // rules_per_map + layout_offset) % maps) * rules_per_map
            + environment % rules_per_map
        )
    elif mode == "same_layout_wrong_rule":
        source_environment = paired_context_environment(
            environment, rules_per_map, int(intervention["rule_offset"]),
        )
    elif mode not in CONTEXT_INTERVENTION_MODES | {"identity"}:
        raise ValueError(f"unsupported context intervention mode {mode!r}")

    current = source_arrays["context_current"][source_environment, :count].copy()
    action = source_arrays["context_action"][source_environment, :count].copy()
    successor = source_arrays["context_successor"][source_environment, :count].copy()
    if count > 1 and mode == "action_cyclic_shift":
        action = np.roll(action, 1, axis=0)
    elif count > 1 and mode == "successor_cyclic_shift":
        successor = np.roll(successor, 1, axis=0)
    elif mode == "record_order_reverse":
        current, action, successor = (
            value[::-1].copy() for value in (current, action, successor)
        )
    elif count and mode == "duplicate_first_record":
        current = np.repeat(current[:1], count, axis=0)
        action = np.repeat(action[:1], count, axis=0)
        successor = np.repeat(successor[:1], count, axis=0)
    return current, action, successor, source_environment


def file_sha256(path: Path) -> str:
    if path.is_dir():
        sidecar = path.with_suffix(path.suffix + ".manifest.json")
        manifest = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        hashes = {}
        for name in sorted(FIELDS):
            array_path = path / f"{name}.npy"
            stored = manifest.get("array_signatures", {}).get(name)
            hashes[name] = (
                manifest["array_sha256"][name]
                if stored == storage_signature(array_path) else file_sha256(array_path)
            )
        return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def storage_signature(path: Path) -> list[int]:
    """Invalidate verified immutable-array hashes whenever local file metadata changes."""
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def bind_verified_dataset_alias(source: Path, destination: Path, proof: dict) -> dict:
    """Bind a local immutable-array hash cache after full-byte verification.

    Array files are the exact same filesystem objects. Only a new sidecar's
    local stat signatures change; producer manifests and scientific settings
    remain untouched. A remote host's st_dev alone cannot fund this admission.
    """
    from world_model_icl.paths import ensure_writable_output
    source=Path(source).resolve();destination=ensure_writable_output(Path(destination))
    sidecar=source.with_suffix(source.suffix+'.manifest.json')
    raw=sidecar.read_bytes();manifest=json.loads(raw)
    if not proof.get('passed') or not source.is_dir():
        raise ValueError('completed full-array verification required for a dataset alias')
    if destination.exists() or destination.with_suffix(destination.suffix+'.manifest.json').exists():
        raise FileExistsError(destination)
    verified={str(Path(r['path']).resolve()):r for r in proof['arrays']}
    for name in sorted(FIELDS):
        path=source/(name+'.npy');record=verified.get(str(path.resolve()))
        if (record is None or record['sha256']!=manifest['array_sha256'][name]
                or record['current_signature']!=storage_signature(path)):
            raise ValueError('verified immutable array changed or missing: '+name)
    destination.mkdir(parents=True)
    for name in sorted(FIELDS):
        (destination/(name+'.npy')).symlink_to(source/(name+'.npy'))
    bound=json.loads(raw)
    bound['array_signatures']={}
    for name in sorted(FIELDS):
        current=storage_signature(destination/(name+'.npy'))
        if current!=verified[str((source/(name+'.npy')).resolve())]['current_signature']:
            raise ValueError('verified immutable array changed during alias binding: '+name)
        bound['array_signatures'][name]=current
    if sidecar.read_bytes()!=raw:
        raise ValueError('source dataset manifest changed during alias binding')
    bound['execution_alias']={
        'source':str(source),'source_manifest_sha256':hashlib.sha256(raw).hexdigest(),
        'verification_sha256':hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest(),
        'scope':'exact original arrays and dataset/settings SHA;fresh verified local stat cache only',
    }
    target=destination.with_suffix(destination.suffix+'.manifest.json')
    with target.open('x') as stream:json.dump(bound,stream,indent=2);stream.write('\n')
    if file_sha256(destination)!=manifest['dataset_sha256']:
        raise ValueError('dataset alias changed the aggregate public-array digest')
    return {'source':str(source),'destination':str(destination),
        'dataset_sha256':manifest['dataset_sha256'],'source_manifest_sha256':hashlib.sha256(raw).hexdigest(),
        'alias_manifest_sha256':file_sha256(target),'same_array_objects':True}


def resolve_isoflop_family(payload: dict) -> dict:
    """Select registered family overrides while keeping one shared implementation.

    The frozen JSON retains the shared table and every prospective family. Only
    explicitly registered top-level protocol sections are replaced; no script
    invents model, data, loss or distance settings.
    """
    protocol = payload.get("isoflop_scaling", {})
    family = protocol.get("active_family")
    if family is None:
        return payload
    families = protocol.get("environment_families", {})
    if not isinstance(family, str) or family not in families:
        raise ValueError("unknown registered IsoFLOP environment family")
    entry = families[family]
    if set(entry) != {"classification", "protocol_overrides"} or not isinstance(entry["protocol_overrides"], dict):
        raise ValueError("malformed IsoFLOP environment-family setting")
    overrides = entry["protocol_overrides"]
    allowed = {"environment", "phases", "head", "diagnostic", "continuation", "supervision", "model_defaults", "widths", "evaluation_targets", "smoke", "training", "navigation", "parameter_scope", "budgets", "conditional_budgets", "pilot"}
    if set(overrides) - allowed:
        raise ValueError("environment family cannot replace an undeclared protocol section")
    protocol.update(overrides)
    return payload


def load_config(path: Path) -> dict:
    from world_model_icl.json_io import read_json
    payload = resolve_isoflop_family(read_json(path))
    if payload.get("schema") != "world-model-icl-strict-visual-v2":
        raise ValueError("unexpected experiment config schema")
    contract = payload.get("strict_contract", {})
    if contract.get("context_record_fields") != [
        "observation", "action", "next_observation"
    ]:
        raise ValueError("config violates the raw-transition contract")
    for name in ("all_context_records_enter_attention",):
        if contract.get(name) is not True:
            raise ValueError(f"strict contract requires {name}")
    for name in (
        "action_matching_or_context_filtering",
        "true_transition_inside_planner_rollouts",
        "state_enumeration_or_graph_search",
        "tabu_or_failure_memory",
    ):
        if contract.get(name) is not False:
            raise ValueError(f"strict contract forbids {name}")
    if contract.get("test_weight_updates") != 0:
        raise ValueError("strict contract forbids test-time weight updates")
    if contract.get("observation") != (
        "uint8 RGB raster only; no semantic planes or privileged state arrays"
    ):
        raise ValueError(
            "strict protocol requires public uint8 RGB rasters and forbids "
            "logical-grid or semantic-plane learner inputs"
        )
    model = payload.get("model", {})
    if (
        model.get("observation_channels"),
        model.get("height"),
        model.get("width"),
    ) != (3, 64, 64):
        raise ValueError(
            "strict protocol requires uint8 RGB observations with shape [3,64,64]"
        )
    distance_head = payload.get("distance_head", {})
    if distance_head.get("head_id") != (
        "scalar_predicted_successor_goal_latents_v1"
    ):
        raise ValueError("strict protocol requires the registered scalar latent-pair head")
    if distance_head.get("input") != (
        "frozen WM predicted successor latent and frozen-encoded public goal "
        "observation latent"
    ):
        raise ValueError(
            "strict distance head must compare predicted-successor and public-goal latents"
        )
    if distance_head.get("output") != (
        "one nonnegative normalized source successor-to-goal geodesic distance scalar"
    ):
        raise ValueError("strict distance head must output one scalar goal distance")
    if payload.get("ablations"):
        raise ValueError("superseded model ablations must not be registered")
    if payload.get("head_ablations"):
        raise ValueError("superseded distance-head ablations must not be registered")
    evaluation = payload.get("evaluation", {})
    if set(evaluation) - {
        "context_counts", "online_initial_context_counts",
        "random_policy_trials_per_task",
        "nearest_state_distance_compute_mode",
    }:
        raise ValueError("evaluation contains an unsupported setting")
    if evaluation.get("nearest_state_distance_compute_mode", "use_mm_for_euclid_dist_if_necessary") not in (
        "use_mm_for_euclid_dist_if_necessary", "donot_use_mm_for_euclid_dist",
    ):
        raise ValueError("unsupported nearest-state distance compute mode")
    capacity = int(payload["data"]["context_capacity"])
    for field in ("context_counts", "online_initial_context_counts"):
        counts = evaluation.get(field)
        if counts is None:
            continue
        if (not counts
                or any(isinstance(value, bool) or not isinstance(value, int)
                       for value in counts)
                or counts != sorted(set(counts))
                or counts[0] < 0 or counts[-1] > capacity):
            raise ValueError(
                f"evaluation {field} must be distinct sorted integers "
                f"in [0,{capacity}]"
            )
    trials = evaluation.get("random_policy_trials_per_task")
    if trials is not None and (
        isinstance(trials, bool) or not isinstance(trials, int) or trials < 1
    ):
        raise ValueError("evaluation random-policy trials must be positive")
    model_studies = payload.get("model_studies", {})
    training_studies = payload.get("training_studies", {})

    def base_model_spec(experiment_id: str, visited: set[str]) -> dict:
        if experiment_id in visited:
            raise ValueError(f"cyclic model/training study: {experiment_id}")
        visited = {*visited, experiment_id}
        if experiment_id in payload["experiments"]:
            return {
                **payload["model"],
                **payload["experiments"][experiment_id].get("model_override", {}),
            }
        if experiment_id in model_studies:
            study = model_studies[experiment_id]
            return {
                **base_model_spec(study["base_experiment"], visited),
                **{key: value for key, value in study.items()
                   if key != "base_experiment"},
            }
        if experiment_id in training_studies:
            return base_model_spec(
                training_studies[experiment_id]["base_experiment"], visited,
            )
        raise ValueError(f"invalid model-study root: {experiment_id}")

    for study_id, study in model_studies.items():
        fields = set(study) - {"base_experiment"}
        base = study.get("base_experiment")
        conflicts = any(study_id in payload.get(group, {}) for group in (
            "experiments", "training_studies", "planner_studies", "head_studies",
            "navigation_studies", "context_sampling_studies",
        ))
        base_model = base_model_spec(base, {study_id})
        coordinated_width_fields = {
            "hidden_channels", "attention_dim", "feedforward_dim",
        }
        compound_model_scale_fields = {
            "hidden_channels", "latent_dim", "attention_dim",
            "attention_heads", "attention_layers", "feedforward_dim",
        }
        coordinated_width = fields == coordinated_width_fields
        compound_model_scale = fields == compound_model_scale_fields
        context_summary_factor = fields == {
            "context_summary", "context_summary_fusion",
        }
        valid_factor = fields in (
            {"spatial_latent_channels"}, {"attention_layers"}, {"spatial_size"},
            {"dropout"}, {"context_aggregator"}, {"predictor_fusion"},
            {"visual_backbone"},
        ) or coordinated_width or compound_model_scale or context_summary_factor
        value = (
            None if coordinated_width or compound_model_scale or not valid_factor
            else study[next(iter(fields))]
        )
        if compound_model_scale:
            scale_values = [study[field] for field in compound_model_scale_fields]
            valid_integer = all(
                not isinstance(item, bool) and isinstance(item, int) and item >= 1
                for item in scale_values
            )
            valid_coordinated_width = (
                valid_integer
                and study["hidden_channels"] % 8 == 0
                and study["attention_dim"] % study["attention_heads"] == 0
                and any(
                    study[field] != base_model.get(field)
                    for field in compound_model_scale_fields
                )
            )
        elif coordinated_width:
            widths = [
                study["hidden_channels"], study["attention_dim"],
                study["feedforward_dim"],
            ]
            base_context = base_model.get("attention_dim") or base_model["latent_dim"]
            base_widths = [
                base_model["hidden_channels"], base_context,
                base_model["feedforward_dim"],
            ]
            scale_numerator = study["hidden_channels"]
            scale_denominator = base_model["hidden_channels"]
            valid_integer = all(
                not isinstance(item, bool) and isinstance(item, int) and item >= 1
                for item in widths
            )
            valid_coordinated_width = (
                valid_integer
                and study["hidden_channels"] % 8 == 0
                and study["attention_dim"] % int(base_model["attention_heads"]) == 0
                and scale_numerator != scale_denominator
                and all(
                    value * scale_denominator == base * scale_numerator
                    for value, base in zip(widths, base_widths, strict=True)
                )
            )
        else:
            valid_integer = (
                fields in (
                    {"dropout"}, {"context_aggregator"},
                    {"predictor_fusion"}, {"visual_backbone"},
                )
                or context_summary_factor
                or (not isinstance(value, bool) and isinstance(value, int) and value >= 1)
            )
            valid_coordinated_width = True
        valid_dropout = (
            fields != {"dropout"}
            or (not isinstance(value, bool) and isinstance(value, (int, float))
                and 0 <= value < 1)
        )
        valid_spatial_width = (
            fields != {"spatial_latent_channels"}
            or value * int(base_model.get("spatial_size", 8)) ** 2
            == int(base_model["latent_dim"])
        )
        valid_spatial_size = fields != {"spatial_size"} or value <= 16
        valid_aggregator = (
            fields != {"context_aggregator"}
            or value in ("deepsets", "cadm_global_latent")
        )
        valid_predictor_fusion = (
            fields != {"predictor_fusion"} or value in ("attended_only", "base_and_attended")
        )
        valid_context_summary = (
            not context_summary_factor
            or (
                (study["context_summary"] == "learned_cross_attention"
                 and study["context_summary_fusion"] in ("append_memory", "query_residual"))
                or (study["context_summary"] == "none"
                    and study["context_summary_fusion"] == "append_memory")
            )
        )
        valid_visual_backbone = (
            fields != {"visual_backbone"}
            or value in ("resnet18_imagenet_v1_frozen_stem_spatial", "learned_cnn")
        )
        if (conflicts or base not in (
                    payload["experiments"] | model_studies | training_studies
                )
                or not valid_factor or not valid_integer
                or not valid_coordinated_width or not valid_spatial_width
                or not valid_spatial_size or not valid_dropout
                or not valid_aggregator or not valid_predictor_fusion
                or not valid_context_summary
                or not valid_visual_backbone
                or (not coordinated_width
                    and value == base_model.get(next(iter(fields)), None))):
            raise ValueError(f"invalid single-factor model study: {study_id}")

    def validate_training_study_chain(study_id: str) -> None:
        """Reject cycles while allowing a registered one-factor dose change."""
        visited: set[str] = set()
        current = training_studies[study_id].get("base_experiment")
        while current in training_studies:
            if current in visited:
                raise ValueError(f"cyclic training study: {study_id}")
            visited.add(current)
            ancestor = training_studies[current]
            current = ancestor.get("base_experiment")
        if (current not in payload["experiments"]
                and current not in payload.get("model_studies", {})):
            raise ValueError(f"invalid training-study root: {study_id}")

    for study_id, study in training_studies.items():
        validate_training_study_chain(study_id)
        fields = set(study) - {"base_experiment"}
        base_id = study.get("base_experiment")
        base_is_experiment = base_id in payload["experiments"]
        base_is_model_study = base_id in payload.get("model_studies", {})
        base_is_training_study = base_id in payload.get("training_studies", {})
        if (study_id in payload["experiments"]
                or "base_experiment" not in study
                or fields not in (
                    {"steps"}, {"batch_size"}, {"task_groups_per_batch"},
                    {"learning_rate"}, {"validation_interval_steps"},
                    {"learning_rate_schedule"},
                    {"early_stopping"},
                    {"sigreg_weight"},
                    {"context_count_sampling"},
                    {"context_counts"},
                    {"action_vocabulary_permutation"},
                    {"action_vocabulary_permutation_rng"},
                    {"validation_action_vocabulary_permutation"},
                    {"validation_context_count_sampling"},
                    {"checkpoint_selection_metric"},
                    {"checkpoint_policy"},
                    {"validation_torch_rng"},
                    {"sigreg_projection"},
                    {"rollout_horizon"},
                    {"query_sequence_horizon"},
                    {"rollout_discount"},
                    {"prediction_target_gradient"},
                    {"prediction_sigreg_weight"},
                    {"mechanism_grid_position_auxiliary"},
                    {"initialization_experiment"},
                    {"trainable_parameters"},
                )
                or not (
                    base_is_experiment or base_is_model_study
                    or base_is_training_study
                )
                or any(isinstance(study[field], bool)
                       or not isinstance(study[field], int)
                       or study[field] < 1 for field in fields
                       if field not in (
                           "sigreg_weight", "learning_rate", "early_stopping",
                           "learning_rate_schedule",
                           "context_count_sampling", "context_counts", "action_vocabulary_permutation",
                           "action_vocabulary_permutation_rng",
                           "validation_action_vocabulary_permutation",
                           "validation_context_count_sampling",
                           "checkpoint_selection_metric",
                           "checkpoint_policy",
                           "validation_torch_rng",
                           "sigreg_projection",
                           "rollout_discount",
                           "prediction_target_gradient",
                           "prediction_sigreg_weight",
                           "mechanism_grid_position_auxiliary",
                           "initialization_experiment",
                           "trainable_parameters",
                       ))
                or ("sigreg_weight" in fields
                    and (isinstance(study["sigreg_weight"], bool)
                         or not isinstance(study["sigreg_weight"], (int, float))
                         or not 0 <= study["sigreg_weight"] < 1))
                or ("context_count_sampling" in fields
                    and study["context_count_sampling"] not in (
                        "registered", "uniform_integer", "endpoints",
                    ))
                or ("context_counts" in fields and (
                    not isinstance(study["context_counts"], list)
                    or len(study["context_counts"]) != 1
                    or type(study["context_counts"][0]) is not int
                    or not 0 <= study["context_counts"][0] <= experiment_data_spec(
                        payload, base_id,
                    )["context_capacity"]
                ))
                or ("action_vocabulary_permutation" in fields
                    and study["action_vocabulary_permutation"]
                    != "per_task_group_random")
                or ("action_vocabulary_permutation_rng" in fields
                    and (study["action_vocabulary_permutation_rng"]
                         != "independent"
                         or experiment_training_spec(payload, base_id).get(
                             "action_vocabulary_permutation", "none",
                         ) != "per_task_group_random"))
                or ("validation_action_vocabulary_permutation" in fields
                    and study["validation_action_vocabulary_permutation"]
                    != "match_training")
                or ("validation_action_vocabulary_permutation" in fields
                    and experiment_training_spec(payload, base_id).get(
                        "action_vocabulary_permutation", "none",
                    ) != "per_task_group_random")
                or ("checkpoint_selection_metric" in fields
                    and study["checkpoint_selection_metric"]
                    not in (
                        "prediction_mse", "max_context_prediction_mse", "total_objective",
                    ))
                or ('checkpoint_policy' in fields and study['checkpoint_policy'] != 'budget_endpoint')
                or ("validation_torch_rng" in fields
                    and study["validation_torch_rng"]
                    != "isolated_deterministic")
                or ("sigreg_projection" in fields
                    and (not isinstance(study["sigreg_projection"], dict)
                         or set(study["sigreg_projection"])
                         != {"policy", "seed"}
                         or study["sigreg_projection"]["policy"]
                         != "fixed_deterministic"
                         or isinstance(study["sigreg_projection"]["seed"], bool)
                         or not isinstance(
                             study["sigreg_projection"]["seed"], int,
                         )
                         or study["sigreg_projection"]["seed"] < 0))):
            raise ValueError(f"invalid training-budget study: {study_id}")
        if "learning_rate_schedule" in fields:
            schedule = study["learning_rate_schedule"]
            if (not isinstance(schedule, dict)
                    or set(schedule) != {"kind", "warmup_fraction",
                                         "maximum_warmup_steps", "minimum_ratio"}
                    or schedule["kind"] != "cosine"
                    or isinstance(schedule["maximum_warmup_steps"], bool)
                    or not isinstance(schedule["maximum_warmup_steps"], int)
                    or schedule["maximum_warmup_steps"] < 1
                    or any(isinstance(schedule[key], bool)
                           or not isinstance(schedule[key], (int, float))
                           or not 0 < schedule[key] <= 1
                           for key in ("warmup_fraction", "minimum_ratio"))):
                raise ValueError(f"invalid training learning-rate schedule: {study_id}")
        if "initialization_experiment" in fields:
            initialization_id = study["initialization_experiment"]
            valid_initialization_roots = {
                *payload["experiments"], *payload.get("model_studies", {}),
                *payload.get("training_studies", {}),
            }
            if (
                not isinstance(initialization_id, str)
                or initialization_id not in valid_initialization_roots
            ):
                raise ValueError(
                    f"invalid world-model initialization: {study_id}"
                )
            base_model = experiment_model_spec(payload, base_id)
            initialization_model = experiment_model_spec(
                payload, initialization_id,
            )
            differing = {
                name for name in {*base_model, *initialization_model}
                if base_model.get(name) != initialization_model.get(name)
            }
            same_source = (
                world_model_data_source_experiment(
                    payload, initialization_id,
                ) == world_model_data_source_experiment(payload, base_id)
            )
            if not (
                not differing
                or (
                    same_source
                    and differing
                    == {"context_summary", "context_summary_fusion"}
                )
            ):
                raise ValueError(
                    "initialization must either match the full model or differ "
                    f"only by an in-domain context summary: {study_id}"
                )
        if "trainable_parameters" in fields and (
            study["trainable_parameters"] != "context_summary_only"
            or experiment_training_spec(payload, base_id).get(
                "initialization_experiment"
            ) is None
        ):
            raise ValueError(
                f"invalid trainable-parameter subset: {study_id}"
            )
        if ("prediction_target_gradient" in fields
                and study["prediction_target_gradient"] != "stop"):
            raise ValueError(
                f"invalid prediction target gradient study: {study_id}"
            )
        if ("prediction_sigreg_weight" in fields and (
                isinstance(study["prediction_sigreg_weight"], bool)
                or not isinstance(
                    study["prediction_sigreg_weight"], (int, float),
                )
                or not 0 < study["prediction_sigreg_weight"] < 1
                or int(experiment_training_spec(
                    payload, base_id,
                ).get("rollout_horizon", 1)) <= 1)):
            raise ValueError(
                f"prediction SIGReg requires a recursive training study: {study_id}"
            )
        if "mechanism_grid_position_auxiliary" in fields:
            auxiliary = study["mechanism_grid_position_auxiliary"]
            if (
                experiment_data_spec(payload, base_id).get(
                    "benchmark", "mechanism_grid",
                ) != "mechanism_grid"
                or not isinstance(auxiliary, dict)
                or set(auxiliary) != {"id", "weight"}
                or auxiliary["id"] != "public_agent_cell_v1"
                or isinstance(auxiliary["weight"], bool)
                or not isinstance(auxiliary["weight"], (int, float))
                or not 0 < auxiliary["weight"] < 1
            ):
                raise ValueError(
                    f"invalid MechanismGrid public-position auxiliary: {study_id}"
                )
        if "learning_rate" in fields and (
            isinstance(study["learning_rate"], bool)
            or not isinstance(study["learning_rate"], (int, float))
            or not 0 < study["learning_rate"] <= 1
        ):
            raise ValueError(f"invalid training learning rate: {study_id}")
        if "early_stopping" in fields:
            early = study["early_stopping"]
            if (
                not isinstance(early, dict)
                or set(early) != {
                    "minimum_steps", "patience_validations",
                    "relative_min_delta",
                }
                or any(
                    isinstance(early[name], bool)
                    or not isinstance(early[name], int)
                    or early[name] < 1
                    for name in ("minimum_steps", "patience_validations")
                )
                or isinstance(early["relative_min_delta"], bool)
                or not isinstance(early["relative_min_delta"], (int, float))
                or not 0 <= early["relative_min_delta"] < 1
            ):
                raise ValueError(f"invalid training early stop: {study_id}")
        if ("validation_context_count_sampling" in fields
                and (study["validation_context_count_sampling"] != "match_training"
                     or experiment_training_spec(payload, base_id).get(
                         "context_count_sampling", "registered",
                     ) != "uniform_integer")):
            raise ValueError(f"invalid training-budget study: {study_id}")
        rollout_data = experiment_data_spec(payload, base_id)
        rollout_benchmark = rollout_data.get("benchmark", "mechanism_grid")
        has_sequential_queries = (
            rollout_benchmark == "dm_control"
            or (
                rollout_benchmark in ("mechanism_grid", "keydoor")
                and int(rollout_data.get("query_random_start_segments", 0)) > 0
            )
        )
        if ("query_sequence_horizon" in fields
                and (not has_sequential_queries
                     or not 2 <= study["query_sequence_horizon"] <= 16)):
            raise ValueError(f'query sequence study requires sequential queries: {study_id}')
        if ("rollout_horizon" in fields
                and (not has_sequential_queries
                     or not 2 <= study["rollout_horizon"] <= 16)):
            raise ValueError(
                f"recursive rollout study requires sequential queries: {study_id}"
            )
        if ("rollout_discount" in fields and (
                isinstance(study["rollout_discount"], bool)
                or not isinstance(study["rollout_discount"], (int, float))
                or not 0 < study["rollout_discount"] <= 1
                or int(experiment_training_spec(
                    payload, base_id,
                ).get("rollout_horizon", 1)) <= 1)):
            raise ValueError(
                f"rollout discount requires a recursive training study: {study_id}"
            )
        if ("task_groups_per_batch" in fields
                and payload["training"]["batch_size"] % study["task_groups_per_batch"]):
            raise ValueError(f"invalid task grouping in training study: {study_id}")
        if ("batch_size" in fields
                and study["batch_size"] % experiment_training_spec(
                    payload, base_id,
                )["task_groups_per_batch"]):
            raise ValueError(f"invalid batch size in training study: {study_id}")
    for study_id, study in payload.get("planner_studies", {}).items():
        fields = set(study) - {"base_experiment"}
        base_id = study.get("base_experiment")
        base_is_experiment = base_id in payload["experiments"]
        base_is_model_study = base_id in payload.get("model_studies", {})
        base_is_training_study = base_id in payload.get("training_studies", {})
        base_is_head_study = base_id in payload.get("head_studies", {})
        base_is_navigation_study = base_id in payload.get(
            "navigation_studies", {}
        )
        base_is_planner_study = base_id in payload.get("planner_studies", {})
        base_is_final_study = base_id in payload.get("final_evaluation_studies", {})
        if base_is_final_study:
            # A planner-only comparison may reuse an exact frozen final split.
            # Resolve the whole chain before any recursive spec lookup so a
            # final->planner->final cycle is rejected explicitly.
            visited = {study_id}
            current = base_id
            namespaces = ("planner_studies", "final_evaluation_studies",
                          "head_studies", "model_studies", "training_studies",
                          "navigation_studies", "context_sampling_studies")
            while current not in payload["experiments"]:
                if current in visited:
                    raise ValueError(f"cyclic final/planner study: {study_id}")
                visited.add(current)
                ancestors = [payload.get(group, {}).get(current) for group in namespaces]
                ancestor = next((value for value in ancestors if value is not None), None)
                if ancestor is None:
                    raise ValueError(f"invalid final/planner study root: {study_id}")
                current = ancestor.get("base_experiment")
        if (study_id in payload["experiments"]
                or study_id in payload.get("training_studies", {})
                or "base_experiment" not in study
                or fields not in (
                    {"trajectory_cost_mode"}, {"sample_final_action"},
                    {"horizon"}, {"population"}, {"iterations"},
                    {"episode_budget"},
                    {"final_action_selection"}, {"distribution_smoothing"},
                    {"action_energy_cost_mode"},
                    {"auxiliary_terminal_weight"},
                    {"trajectory_discount"}, {"continuous_sampling_mode"},
                    {"continuous_noise_correlation"},
                    {"continuous_final_action_selection"},
                    {"type", "beam_width"},
                )
                or not (
                    base_is_experiment or base_is_training_study
                    or base_is_navigation_study or base_is_planner_study
                    or base_is_head_study
                    or base_is_final_study
                )
                or ("trajectory_cost_mode" in fields
                    and study["trajectory_cost_mode"] not in (
                        "mean", "terminal", "mean_plus_terminal", "minimum",
                        "mean_plus_minimum",
                    ))
                or ("sample_final_action" in fields
                    and not isinstance(study["sample_final_action"], bool))
                or ("final_action_selection" in fields
                    and study["final_action_selection"]
                    != "distribution_mode")
                or ("distribution_smoothing" in fields and (
                    isinstance(study["distribution_smoothing"], bool)
                    or not isinstance(
                        study["distribution_smoothing"], (int, float),
                    )
                    or not 0 < study["distribution_smoothing"] <= 1))
                or ("action_energy_cost_mode" in fields
                    and study["action_energy_cost_mode"]
                    not in ("raw_scalar", "within_state_nll"))
                or ("auxiliary_terminal_weight" in fields and (
                    isinstance(study["auxiliary_terminal_weight"], bool)
                    or not isinstance(
                        study["auxiliary_terminal_weight"], (int, float),
                    )
                    or study["auxiliary_terminal_weight"] <= 0))
                or ("trajectory_discount" in fields and (
                    isinstance(study["trajectory_discount"], bool)
                    or not isinstance(
                        study["trajectory_discount"], (int, float),
                    )
                    or not 0 < study["trajectory_discount"] <= 1))
                or ("continuous_sampling_mode" in fields
                    and study["continuous_sampling_mode"] not in (
                        "gaussian", "sobol",
                    ))
                or ("continuous_noise_correlation" in fields and (
                    isinstance(study["continuous_noise_correlation"], bool)
                    or not isinstance(
                        study["continuous_noise_correlation"], (int, float),
                    )
                    or not 0 < study["continuous_noise_correlation"] < 1))
                or ("continuous_final_action_selection" in fields
                    and study["continuous_final_action_selection"]
                    != "distribution_mean")
                or ("type" in fields and (
                    study["type"] != "discrete latent beam search"
                    or isinstance(study["beam_width"], bool)
                    or not isinstance(study["beam_width"], int)
                    or study["beam_width"] < 1
                    or experiment_planner_spec(payload, base_id).get(
                        "trajectory_cost_mode", "mean",
                    ) != "mean"))
                or ("horizon" in fields and (
                    isinstance(study["horizon"], bool)
                    or not isinstance(study["horizon"], int) or study["horizon"] < 1))
                or ("iterations" in fields and (
                    isinstance(study["iterations"], bool)
                    or not isinstance(study["iterations"], int)
                    or study["iterations"] < 1))
                or ("episode_budget" in fields and (
                    isinstance(study["episode_budget"], bool)
                    or not isinstance(study["episode_budget"], int)
                    or study["episode_budget"] < 1))
                or ("population" in fields and (
                    isinstance(study["population"], bool)
                    or not isinstance(study["population"], int)
                    or study["population"] < max(
                        2, experiment_planner_spec(payload, base_id)["elites"],
                    )))):
            raise ValueError(f"invalid single-factor planner study: {study_id}")
    for study_id, study in payload.get("navigation_studies", {}).items():
        oracle_range = study.get("oracle_step_range")
        base_id = study.get("base_experiment")
        conflicts = any(study_id in payload.get(group, {}) for group in (
            "experiments", "model_studies", "training_studies",
            "planner_studies", "head_studies", "context_sampling_studies",
        ))
        if (conflicts
                or set(study) != {"base_experiment", "oracle_step_range"}
                or (base_id not in payload["experiments"]
                    and base_id not in payload.get("training_studies", {}))
                or not isinstance(oracle_range, list)
                or len(oracle_range) != 2
                or any(isinstance(value, bool) or not isinstance(value, int)
                       for value in oracle_range)
                or oracle_range[0] < 1
                or oracle_range[0] > oracle_range[1]):
            raise ValueError(
                f"invalid single-factor navigation study: {study_id}"
            )
    head_studies = payload.get("head_studies", {})

    def native_head_base(experiment_id: str) -> bool:
        # Resolve the actual registered WM cell; do not manufacture a base
        # experiment alias or accept DATA banks as checkpoint identities.
        if (not isinstance(experiment_id, str) or re.fullmatch(
                r"ISOFLOP_(?:A|B|SMOKE)_(?!DATA(?:_|$))[A-Z][A-Z0-9]*(?:_C[0-9]+)?",
                experiment_id,
        ) is None):
            return False
        isoflop_experiment_spec(payload, experiment_id)
        return True

    def validate_head_study_chain(study_id: str) -> None:
        visited = set()
        current = study_id
        while current in head_studies:
            if current in visited:
                raise ValueError(f"cyclic distance-head study: {study_id}")
            visited.add(current)
            current = head_studies[current].get("base_experiment")
        valid_roots = {
            *payload["experiments"], *payload.get("model_studies", {}),
            *payload.get("training_studies", {}),
        }
        if current not in valid_roots and not native_head_base(current):
            raise ValueError(f"invalid distance-head study root: {study_id}")

    for study_id, study in head_studies.items():
        validate_head_study_chain(study_id)
        horizons = study.get("rollout_horizons")
        fields = set(study) - {"base_experiment"}
        base_id = study.get("base_experiment")
        base_is_experiment = base_id in payload["experiments"]
        base_is_model_study = base_id in payload.get("model_studies", {})
        base_is_training_study = base_id in payload.get("training_studies", {})
        base_is_head_study = base_id in payload.get("head_studies", {})
        base_is_native_cell = native_head_base(base_id)
        supervision = study.get("supervision")
        goal_sampling = study.get("grouped_goal_sampling")
        valid_goal_sampling = (
            isinstance(goal_sampling, dict)
            and (
                (
                    goal_sampling == {"type": "mechanism_contrast"}
                )
                or
                (
                    set(goal_sampling) == {
                        "type", "contrast_fraction", "complete_maps",
                    }
                    and goal_sampling.get("type")
                    == "mechanism_contrast_mixture"
                    and not isinstance(
                        goal_sampling.get("contrast_fraction"), bool,
                    )
                    and isinstance(
                        goal_sampling.get("contrast_fraction"), (int, float),
                    )
                    and 0 < goal_sampling["contrast_fraction"] < 1
                    and not isinstance(
                        goal_sampling.get("complete_maps"), bool,
                    )
                    and isinstance(goal_sampling.get("complete_maps"), int)
                    and goal_sampling["complete_maps"] >= 1
                )
                or
                (
                    set(goal_sampling) == {
                        "type", "critical_fraction", "trap_fraction",
                    }
                    and goal_sampling.get("type") == "critical_mixture"
                    and all(
                        not isinstance(goal_sampling.get(name), bool)
                        and isinstance(goal_sampling.get(name), (int, float))
                        and 0 <= goal_sampling[name] <= 1
                        for name in ("critical_fraction", "trap_fraction")
                    )
                )
                or (
                    set(goal_sampling) == {"type", "maximum_distance"}
                    and goal_sampling.get("type") in {
                        "navigation_distance_balanced",
                        "goal_first_navigation_occupancy",
                    }
                    and not isinstance(
                        goal_sampling.get("maximum_distance"), bool,
                    )
                    and isinstance(
                        goal_sampling.get("maximum_distance"), int,
                    )
                    and goal_sampling["maximum_distance"] >= 1
                )
                or (
                    set(goal_sampling) == {
                        "type", "maximum_distance", "curriculum_fraction",
                    }
                    and goal_sampling.get("type")
                    == "navigation_distance_mixture"
                    and not isinstance(
                        goal_sampling.get("maximum_distance"), bool,
                    )
                    and isinstance(
                        goal_sampling.get("maximum_distance"), int,
                    )
                    and goal_sampling["maximum_distance"] >= 1
                    and not isinstance(
                        goal_sampling.get("curriculum_fraction"), bool,
                    )
                    and isinstance(
                        goal_sampling.get("curriculum_fraction"),
                        (int, float),
                    )
                    and 0 <= goal_sampling["curriculum_fraction"] <= 1
                )
                or (
                    set(goal_sampling) == {
                        "type", "oracle_step_range", "curriculum_fraction",
                    }
                    and goal_sampling.get("type")
                    == "oracle_trajectory_mixture"
                    and isinstance(
                        goal_sampling.get("oracle_step_range"), list,
                    )
                    and len(goal_sampling["oracle_step_range"]) == 2
                    and all(
                        not isinstance(value, bool)
                        and isinstance(value, int)
                        for value in goal_sampling["oracle_step_range"]
                    )
                    and goal_sampling["oracle_step_range"][0] >= 1
                    and goal_sampling["oracle_step_range"][0]
                    <= goal_sampling["oracle_step_range"][1]
                    and not isinstance(
                        goal_sampling.get("curriculum_fraction"), bool,
                    )
                    and isinstance(
                        goal_sampling.get("curriculum_fraction"),
                        (int, float),
                    )
                    and 0 <= goal_sampling["curriculum_fraction"] <= 1
                )
                or (
                    set(goal_sampling) == {
                        "type", "oracle_step_range", "curriculum_fraction",
                        "episode_budget", "context_count",
                    }
                    and goal_sampling.get("type")
                    == "source_policy_occupancy_mixture"
                    and isinstance(
                        goal_sampling.get("oracle_step_range"), list,
                    )
                    and len(goal_sampling["oracle_step_range"]) == 2
                    and all(
                        not isinstance(value, bool) and isinstance(value, int)
                        for value in goal_sampling["oracle_step_range"]
                    )
                    and goal_sampling["oracle_step_range"][0] >= 1
                    and goal_sampling["oracle_step_range"][0]
                    <= goal_sampling["oracle_step_range"][1]
                    and not isinstance(
                        goal_sampling.get("curriculum_fraction"), bool,
                    )
                    and isinstance(
                        goal_sampling.get("curriculum_fraction"),
                        (int, float),
                    )
                    and 0 <= goal_sampling["curriculum_fraction"] <= 1
                    and not isinstance(
                        goal_sampling.get("episode_budget"), bool,
                    )
                    and isinstance(goal_sampling.get("episode_budget"), int)
                    and goal_sampling["episode_budget"] >= 1
                    and not isinstance(goal_sampling.get("context_count"), bool)
                    and isinstance(goal_sampling.get("context_count"), int)
                    and goal_sampling["context_count"] >= 1
                )
                or (
                    set(goal_sampling) == {
                        "type", "oracle_step_range", "curriculum_fraction",
                        "episode_budget", "context_count",
                        "contrast_fraction", "complete_maps",
                    }
                    and goal_sampling.get("type")
                    == "source_policy_occupancy_contrast_mixture"
                    and isinstance(
                        goal_sampling.get("oracle_step_range"), list,
                    )
                    and len(goal_sampling["oracle_step_range"]) == 2
                    and all(
                        not isinstance(value, bool) and isinstance(value, int)
                        for value in goal_sampling["oracle_step_range"]
                    )
                    and goal_sampling["oracle_step_range"][0] >= 1
                    and goal_sampling["oracle_step_range"][0]
                    <= goal_sampling["oracle_step_range"][1]
                    and not isinstance(
                        goal_sampling.get("curriculum_fraction"), bool,
                    )
                    and isinstance(
                        goal_sampling.get("curriculum_fraction"),
                        (int, float),
                    )
                    and 0 <= goal_sampling["curriculum_fraction"] <= 1
                    and not isinstance(
                        goal_sampling.get("episode_budget"), bool,
                    )
                    and isinstance(goal_sampling.get("episode_budget"), int)
                    and goal_sampling["episode_budget"] >= 1
                    and not isinstance(goal_sampling.get("context_count"), bool)
                    and isinstance(goal_sampling.get("context_count"), int)
                    and goal_sampling["context_count"] >= 1
                    and not isinstance(
                        goal_sampling.get("contrast_fraction"), bool,
                    )
                    and isinstance(
                        goal_sampling.get("contrast_fraction"), (int, float),
                    )
                    and 0 < goal_sampling["contrast_fraction"] < 1
                    and not isinstance(
                        goal_sampling.get("complete_maps"), bool,
                    )
                    and isinstance(goal_sampling.get("complete_maps"), int)
                    and goal_sampling["complete_maps"] >= 1
                )
            )
        )
        if (study_id in payload["experiments"]
                or study_id in payload.get("training_studies", {})
                or study_id in payload.get("planner_studies", {})
                or fields not in (
                    {"rollout_horizons"}, {"hidden_layers"},
                    {"hidden_dim"},
                    {"context_count_sampling"}, {"pair_features"},
                    {"pairwise_order_weight"}, {"supervision"},
                    {"label_fraction"}, {"training_context_counts"},
                    {"validation_context_counts"},
                    {"imagined_prefix_horizons"},
                    {"context_conditioning"},
                    {"context_attention_layers"},
                    {"context_self_attention_layers"},
                    {"endpoint_reasoning_layers"},
                    {"endpoint_global_context_token"},
                    {"grouped_action_order_weight"},
                    {"grouped_action_temperature"},
                    {"grouped_action_focal_gamma"},
                    {"underestimation_weight"},
                    {"bellman_consistency_weight"},
                    {"grouped_goal_sampling"},
                    {"residual_base"},
                    {"uncertainty_gate_power"},
                    {"advantage_bound"},
                    {"candidate_action_embedding"},
                    {"reuse_base_features"},
                    {"residual_rollout_depth"},
                    {"successor_representation"},
                    {"transition_conditioning"},
                    {"head_output"},
                    {"ordinal_thresholds"},
                    {"output_activation"},
                    {"learning_rate"}, {"early_stopping"},
                    {"checkpoint_selection_metric"},
                    {"checkpoint_selection_tiebreaker"},
                    {"training_data_experiment"},
                    {"validation_data_experiment"},
                    {"train_environments"}, {"validation_environments"},
                    {"initialization"},
                )
                or not (base_is_experiment or base_is_model_study
                        or base_is_training_study or base_is_head_study
                        or base_is_native_cell)
                or ("training_data_experiment" in fields and (
                    not isinstance(study["training_data_experiment"], str)
                    or (study["training_data_experiment"]
                        not in payload["experiments"]
                        and re.fullmatch(
                            r"ISOFLOP_(?:SMOKE|A|B)_DATA(?:_C\d+)?",
                            study["training_data_experiment"],
                        ) is None)
                    or experiment_data_spec(
                        payload, study["training_data_experiment"],
                    ).get("benchmark", "mechanism_grid")
                    != experiment_data_spec(
                        payload, base_id,
                    ).get("benchmark", "mechanism_grid")
                    or experiment_data_spec(
                        payload, study["training_data_experiment"],
                    )["context_capacity"]
                    != experiment_data_spec(
                        payload, base_id,
                    )["context_capacity"]
                ))
                or ("validation_data_experiment" in fields and (
                    not isinstance(study["validation_data_experiment"], str)
                    or (study["validation_data_experiment"]
                        not in payload["experiments"]
                        and re.fullmatch(
                            r"ISOFLOP_(?:SMOKE|A|B)_DATA(?:_C\d+)?",
                            study["validation_data_experiment"],
                        ) is None)
                    or experiment_data_spec(
                        payload, study["validation_data_experiment"],
                    ).get("benchmark", "mechanism_grid")
                    != experiment_data_spec(
                        payload, base_id,
                    ).get("benchmark", "mechanism_grid")
                    or experiment_data_spec(
                        payload, study["validation_data_experiment"],
                    )["context_capacity"]
                    != experiment_data_spec(
                        payload, base_id,
                    )["context_capacity"]
                ))
                or ("train_environments" in fields and (
                    isinstance(study["train_environments"], bool)
                    or not isinstance(study["train_environments"], int)
                    or study["train_environments"] < 1
                ))
                or ("validation_environments" in fields and (
                    isinstance(study["validation_environments"], bool)
                    or not isinstance(study["validation_environments"], int)
                    or study["validation_environments"] < 1
                ))
                or ("initialization" in fields
                    and study["initialization"] not in (
                        "matching_frozen_head",
                        "endpoint_value_expert_clones",
                    ))
                or ("rollout_horizons" in fields and (
                not isinstance(horizons, list) or not horizons
                or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons)
                or horizons != sorted(set(horizons))))
                or ("imagined_prefix_horizons" in fields and (
                    not isinstance(study["imagined_prefix_horizons"], list)
                    or not study["imagined_prefix_horizons"]
                    or any(
                        isinstance(horizon, bool)
                        or not isinstance(horizon, int)
                        or not 0 <= horizon <= 8
                        for horizon in study["imagined_prefix_horizons"]
                    )
                    or study["imagined_prefix_horizons"]
                    != sorted(set(study["imagined_prefix_horizons"]))
                    or max(study["imagined_prefix_horizons"]) < 1))
                or ("hidden_layers" in fields and (
                    isinstance(study["hidden_layers"], bool)
                    or not isinstance(study["hidden_layers"], int)
                    or study["hidden_layers"] < 1))
                or ("hidden_dim" in fields and (
                    isinstance(study["hidden_dim"], bool)
                    or not isinstance(study["hidden_dim"], int)
                    or not 16 <= study["hidden_dim"] <= 4096))
                or ("context_count_sampling" in fields
                    and study["context_count_sampling"] not in (
                        "registered", "uniform_integer",
                    ))
                or ("pair_features" in fields
                    and study["pair_features"] not in (
                        "concat", "concat_abs_product",
                    ))
                or ("context_conditioning" in fields
                    and study["context_conditioning"]
                    not in (
                        "mean_encoded_transition", "learned_cross_attention",
                        "successor_goal_cross_attention",
                    ))
                or ("context_attention_layers" in fields and (
                    isinstance(study["context_attention_layers"], bool)
                    or not isinstance(study["context_attention_layers"], int)
                    or not 1 <= study["context_attention_layers"] <= 8))
                or ("context_self_attention_layers" in fields and (
                    isinstance(study["context_self_attention_layers"], bool)
                    or not isinstance(
                        study["context_self_attention_layers"], int,
                    )
                    or not 0 <= study["context_self_attention_layers"] <= 4))
                or ("endpoint_reasoning_layers" in fields and (
                    isinstance(study["endpoint_reasoning_layers"], bool)
                    or not isinstance(study["endpoint_reasoning_layers"], int)
                    or not 1 <= study["endpoint_reasoning_layers"] <= 4))
                or ("endpoint_global_context_token" in fields
                    and not isinstance(
                        study["endpoint_global_context_token"], bool,
                    ))
                or ("pairwise_order_weight" in fields and (
                    isinstance(study["pairwise_order_weight"], bool)
                    or not isinstance(
                        study["pairwise_order_weight"], (int, float),
                    )
                    or not 0 < study["pairwise_order_weight"] <= 1))
                or ("grouped_action_order_weight" in fields and (
                    isinstance(study["grouped_action_order_weight"], bool)
                    or not isinstance(
                        study["grouped_action_order_weight"], (int, float),
                    )
                    or not 0 < study["grouped_action_order_weight"] <= 10))
                or ("grouped_action_temperature" in fields and (
                    isinstance(study["grouped_action_temperature"], bool)
                    or not isinstance(
                        study["grouped_action_temperature"], (int, float),
                    )
                    or not 0 < study["grouped_action_temperature"] <= 1))
                or ("grouped_action_focal_gamma" in fields and (
                    isinstance(study["grouped_action_focal_gamma"], bool)
                    or not isinstance(
                        study["grouped_action_focal_gamma"], (int, float),
                    )
                    or not 0 < study["grouped_action_focal_gamma"] <= 5))
                or ("underestimation_weight" in fields and (
                    isinstance(study["underestimation_weight"], bool)
                    or not isinstance(
                        study["underestimation_weight"], (int, float),
                    )
                    or not 1 < study["underestimation_weight"] <= 16))
                or ("bellman_consistency_weight" in fields and (
                    isinstance(study["bellman_consistency_weight"], bool)
                    or not isinstance(
                        study["bellman_consistency_weight"], (int, float),
                    )
                    or not 0 < study["bellman_consistency_weight"] <= 10))
                or ("grouped_goal_sampling" in fields
                    and not valid_goal_sampling)
                or ("residual_base" in fields
                    and study["residual_base"] not in (
                        "frozen_geometric_metric", "frozen_endpoint_value",
                        "frozen_endpoint_preferences",
                    ))
                or ("uncertainty_gate_power" in fields and (
                    isinstance(study["uncertainty_gate_power"], bool)
                    or not isinstance(
                        study["uncertainty_gate_power"], (int, float)
                    )
                    or not 0 < study["uncertainty_gate_power"] <= 16))
                or ("advantage_bound" in fields and (
                    isinstance(study["advantage_bound"], bool)
                    or not isinstance(
                        study["advantage_bound"], (int, float)
                    )
                    or not 0 < study["advantage_bound"] <= 1))
                or ("candidate_action_embedding" in fields
                    and study["candidate_action_embedding"] is not False)
                or ("reuse_base_features" in fields
                    and study["reuse_base_features"] is not True)
                or ("residual_rollout_depth" in fields and (
                    isinstance(study["residual_rollout_depth"], bool)
                    or study["residual_rollout_depth"] != 2))
                or ("successor_representation" in fields
                    and study["successor_representation"] not in (
                        "observation_latent_and_context_delta",
                        "observation_latent_and_context_summary",
                    ))
                or ("transition_conditioning" in fields
                    and study["transition_conditioning"] not in (
                        "none", "current_latent", "current_latent_and_action",
                    ))
                or ("head_output" in fields
                    and study["head_output"] not in (
                        "joint_action_energies", "joint_ordinal_action_values",
                        "ordinal_scalar_values", "projected_goal_metric",
                        "latent_token_scalar", "endpoint_context_scalar",
                        "mixture_endpoint_context_scalar",
                        "joint_endpoint_action_values",
                        "rollout_tree_action_policy",
                    ))
                or ("ordinal_thresholds" in fields and (
                    isinstance(study["ordinal_thresholds"], bool)
                    or not isinstance(study["ordinal_thresholds"], int)
                    or study["ordinal_thresholds"] < 2
                    or study["ordinal_thresholds"] > 256))
                or ("output_activation" in fields
                    and study["output_activation"] != "identity")
                or ("learning_rate" in fields and (
                    isinstance(study["learning_rate"], bool)
                    or not isinstance(study["learning_rate"], (int, float))
                    or not 0 < study["learning_rate"] <= 0.01))
                or ("checkpoint_selection_metric" in fields
                    and study["checkpoint_selection_metric"]
                    not in (
                        "optimal_action_tie_rate",
                        "max_context_optimal_action_tie_rate",
                    ))
                or ("checkpoint_selection_tiebreaker" in fields
                    and study["checkpoint_selection_tiebreaker"]
                    != "validation_loss")
                or ("early_stopping" in fields and (
                    not isinstance(study["early_stopping"], dict)
                    or set(study["early_stopping"]) != {
                        "minimum_steps", "patience_validations",
                        "relative_min_delta",
                    }
                    or isinstance(
                        study["early_stopping"].get("minimum_steps"), bool,
                    )
                    or not isinstance(
                        study["early_stopping"].get("minimum_steps"), int,
                    )
                    or study["early_stopping"]["minimum_steps"] < 1
                    or isinstance(
                        study["early_stopping"].get(
                            "patience_validations"
                        ), bool,
                    )
                    or not isinstance(
                        study["early_stopping"].get(
                            "patience_validations"
                        ), int,
                    )
                    or study["early_stopping"]["patience_validations"] < 1
                    or isinstance(
                        study["early_stopping"].get("relative_min_delta"),
                        bool,
                    )
                    or not isinstance(
                        study["early_stopping"].get("relative_min_delta"),
                        (int, float),
                    )
                    or not 0 <= study["early_stopping"][
                        "relative_min_delta"
                    ] < 1))
                or ("supervision" in fields and not (
                    supervision == {"type": "latent_l2"}
                    or supervision == {"type": "mechanism_action_distance"}
                    or supervision == {"type": "geodesic_mechanism_reachable"}
                    or supervision == {"type": "mechanism_action_ranking"}
                    or supervision == {"type": "mechanism_action_distribution"}
                    or supervision == {"type": "mechanism_grouped_value"}
                    or supervision == {"type": "mechanism_grouped_advantage"}
                    or (
                        isinstance(supervision, dict)
                        and set(supervision) == {
                            "type", "maximum_future_steps",
                        }
                        and supervision.get("type") == "temporal_distance"
                        and isinstance(
                            supervision.get("maximum_future_steps"), int,
                        )
                        and not isinstance(
                            supervision.get("maximum_future_steps"), bool,
                        )
                        and supervision["maximum_future_steps"] >= 1
                    )
                    or (
                        isinstance(supervision, dict)
                        and set(supervision) == {
                            "type", "maximum_future_steps", "positive_fraction",
                        }
                        and supervision.get("type")
                        == "binary_temporal_contrast"
                        and isinstance(
                            supervision.get("maximum_future_steps"), int,
                        )
                        and not isinstance(
                            supervision.get("maximum_future_steps"), bool,
                        )
                        and supervision["maximum_future_steps"] >= 1
                        and isinstance(
                            supervision.get("positive_fraction"), (int, float),
                        )
                        and not isinstance(
                            supervision.get("positive_fraction"), bool,
                        )
                        and 0 < supervision["positive_fraction"] < 1
                    )
                ))
                or ("label_fraction" in fields and (
                    isinstance(study["label_fraction"], bool)
                    or not isinstance(study["label_fraction"], (int, float))
                    or study["label_fraction"] not in (
                        0.01, 0.02, 0.04, 0.1, 0.3, 1.0,
                    )
                ))
                or ("training_context_counts" in fields and (
                    not isinstance(study["training_context_counts"], list)
                    or not study["training_context_counts"]
                    or study["training_context_counts"]
                    not in ([0], [256])
                ))
                or ("validation_context_counts" in fields and (
                    not isinstance(study["validation_context_counts"], list)
                    or len(study["validation_context_counts"]) != 1
                    or type(study["validation_context_counts"][0]) is not int
                    or study["validation_context_counts"] != experiment_training_spec(
                        payload, base_id,
                    )["context_counts"]
                ))):
            raise ValueError(f"invalid single-factor distance-head study: {study_id}")
    head_ablation = payload.get("head_ablation_protocol")
    if head_ablation is not None:
        if set(head_ablation) != {
            "classification", "sentinels", "seeds",
            "evaluation_context_counts", "learned_label_fractions",
            "matched_learned_head_architecture", "frozen_world_model",
            "planner_unchanged", "oracle_true_successor_role",
            "primary_hypotheses",
        }:
            raise ValueError("head ablation protocol contains unsupported fields")
        if head_ablation["classification"] != (
            "development-only named head ablation; never final method selection"
        ):
            raise ValueError("head ablation must remain development-only")
        if (head_ablation["seeds"] != payload["training"]["seeds"]
                or head_ablation["evaluation_context_counts"] != [0, 64, 256]
                or head_ablation["learned_label_fractions"] != [0.01, 0.1, 1.0]
                or head_ablation["matched_learned_head_architecture"] is not True
                or head_ablation["frozen_world_model"] is not True
                or head_ablation["planner_unchanged"] is not True
                or head_ablation["oracle_true_successor_role"] != (
                    "evaluator-only action-ranking ceiling; never a planner input"
                )
                or not isinstance(head_ablation["primary_hypotheses"], list)
                or len(head_ablation["primary_hypotheses"]) != 4
                or any(not isinstance(value, str) or not value
                       for value in head_ablation["primary_hypotheses"])):
            raise ValueError("invalid head ablation protocol")
        core_methods = {
            "latent_l2", "temporal_100", "temporal_10", "temporal_1",
            "binary_100", "binary_10", "binary_1", "geodesic_100",
            "geodesic_10", "geodesic_1", "geodesic_k0", "geodesic_k256",
        }
        sentinels = head_ablation["sentinels"]
        if set(sentinels) != {"MG_pairs", "MG_field", "KD4", "C2D_complex"}:
            raise ValueError("head ablation requires four registered family sentinels")
        all_ids = {
            *payload["experiments"], *payload.get("model_studies", {}),
            *payload.get("training_studies", {}), *head_studies,
            *payload.get("planner_studies", {}),
        }
        for sentinel_id, sentinel in sentinels.items():
            expected_methods = set(core_methods)
            if sentinel_id in {"MG_pairs", "MG_field"}:
                expected_methods.add("geodesic_concat")
            if (set(sentinel) != {
                    "world_model_source", "main_head_source",
                    "target_experiment", "head_studies",
                }
                    or set(sentinel["head_studies"]) != expected_methods
                    or any(identifier not in all_ids for identifier in (
                        sentinel["world_model_source"],
                        sentinel["main_head_source"],
                        sentinel["target_experiment"],
                        *sentinel["head_studies"].values(),
                    ))):
                raise ValueError(f"invalid head ablation sentinel: {sentinel_id}")
            methods = sentinel["head_studies"]
            resolved = {
                name: experiment_distance_head_spec(payload, identifier)
                for name, identifier in methods.items()
            }
            matched_fields = (
                "head_id", "hidden_dim", "hidden_layers", "pair_features",
                "learning_rate", "weight_decay", "batch_size", "steps",
                "validation_batches_per_k", "validation_interval_steps",
                "train_environments", "validation_environments",
                "normalization", "pairwise_order_weight", "rollout_horizons",
            )
            main_head = resolved["geodesic_100"]
            learned_methods = core_methods - {"latent_l2"}
            if any(
                any(spec.get(field) != main_head.get(field)
                    for field in matched_fields)
                for name, spec in resolved.items() if name in learned_methods
            ):
                raise ValueError(
                    f"learned head architectures are not matched: {sentinel_id}"
                )
            if ("geodesic_concat" in resolved
                    and resolved["geodesic_concat"].get("pair_features")
                    != "concat"):
                raise ValueError(
                    f"invalid plain-concat head control: {sentinel_id}"
                )
            if (resolved["latent_l2"].get("supervision")
                    != {"type": "latent_l2"}
                    or resolved["temporal_100"].get("supervision", {}).get("type")
                    != "temporal_distance"
                    or resolved["binary_100"].get("supervision", {}).get("type")
                    != "binary_temporal_contrast"
                    or any(resolved[name].get("label_fraction") != fraction
                           for name, fraction in (
                               ("temporal_10", 0.1), ("temporal_1", 0.01),
                               ("binary_10", 0.1), ("binary_1", 0.01),
                               ("geodesic_10", 0.1), ("geodesic_1", 0.01),
                           ))
                    or resolved["geodesic_k0"].get("training_context_counts")
                    != [0]
                    or resolved["geodesic_k256"].get("training_context_counts")
                    != [256]):
                raise ValueError(
                    f"head ablation factors do not match protocol: {sentinel_id}"
                )
    representation = payload.get("representation_protocol")
    if representation is not None:
        expected_fields = {
            "classification", "sentinels", "seeds", "context_counts",
            "analysis_labels", "learner_access_to_analysis_labels",
            "sigreg_control_weight", "metrics", "predictive_sufficiency",
            "completion_gate",
        }
        if (set(representation) != expected_fields
                or representation["classification"]
                != "development-only preregistered representation analysis"
                or representation["seeds"] != payload["training"]["seeds"]
                or representation["context_counts"] != [0, 64, 256]
                or representation["learner_access_to_analysis_labels"] is not False
                or representation["sigreg_control_weight"] != 0
                or set(representation["sentinels"])
                != {"MG_pairs", "MG_field", "KD4", "C2D_complex"}
                or not representation["analysis_labels"]
                or not representation["metrics"]
                or not representation["completion_gate"]):
            raise ValueError("invalid representation protocol")
        for sentinel, spec in representation["sentinels"].items():
            if (set(spec) != {
                    "main_world_model_experiment", "main_navigation_experiment",
                    "no_sigreg_world_model_experiment",
                    "no_sigreg_navigation_experiment", "target_experiment",
                    "comparison_aggregators",
                }
                    or spec["main_world_model_experiment"] not in {
                        *payload["experiments"], *payload.get("training_studies", {}),
                        *payload.get("model_studies", {}),
                    }
                    or spec["main_navigation_experiment"] not in {
                        *payload["experiments"], *payload.get("training_studies", {}),
                        *payload.get("model_studies", {}),
                        *payload.get("head_studies", {}),
                    }
                    or spec["no_sigreg_world_model_experiment"] not in training_studies
                    or spec["no_sigreg_navigation_experiment"] not in {
                        *payload["training_studies"], *payload.get("head_studies", {}),
                    }
                    or experiment_training_spec(
                        payload, spec["no_sigreg_world_model_experiment"],
                    )["sigreg_weight"] != 0
                    or experiment_training_spec(
                        payload, spec["no_sigreg_navigation_experiment"],
                    )["sigreg_weight"] != 0
                    or experiment_distance_head_spec(
                        payload, spec["main_navigation_experiment"],
                    ) != experiment_distance_head_spec(
                        payload, spec["no_sigreg_navigation_experiment"],
                    )
                    or spec["target_experiment"] not in {
                        *payload["experiments"], *payload.get("training_studies", {}),
                        *payload.get("model_studies", {}),
                        *payload.get("head_studies", {}),
                        *payload.get("planner_studies", {}),
                        *payload.get("navigation_studies", {}),
                    }
                    or spec["comparison_aggregators"]
                    != ["cross_attention", "deepsets", "cadm_global_latent"]):
                raise ValueError(
                    f"invalid representation sentinel: {sentinel}"
                )
    public = payload.get("public_control_protocol")
    if public is not None:
        if (public.get("classification")
                != "preregistered public-suite development protocol"
                or public.get("suite") != "dm_control"
                or public.get("protocol_revision") != 33
                or public.get("retained_negative_evidence") != (
                    "results/development/public_control_followup.json"
                )
                or public.get("training_context_count_sampling") != "registered"
                or public.get("encoder_spatial_size") != 16
                or public.get("successor_parameterization") != (
                    "standard residual latent prediction restored after the "
                    "rejected revision-7 direct predictor"
                )
                or public.get("causal_change_from_revision_6") != (
                    "revision 8 prediction interval plus a revision-9 second "
                    "standard cross-attention layer after the mechanism-probe failure"
                )
                or public.get("context_attention_layers") != 2
                or public.get("causal_change_from_revision_9") != (
                    "source-validation checkpoint selection metric only: "
                    "total objective to next-latent prediction MSE"
                )
                or public.get("checkpoint_selection_metric") != "prediction_mse"
                or public.get("causal_change_from_revision_10") != (
                    "source trajectory diversity only: train trajectories per "
                    "rule 8 to 32 and validation trajectories per rule 2 to 8"
                )
                or public.get("source_train_trajectories_per_rule") != 32
                or public.get("source_validation_trajectories_per_rule") != 8
                or public.get("causal_change_from_revision_11") != (
                    "Reacher mechanism contrast only: widen source rotation, "
                    "gain, and damping ranges while preserving single-factor "
                    "sources and held-out target regimes"
                )
                or public.get("reacher_source_rotation_degrees")
                != [-135.0, -67.5, 0.0, 67.5, 135.0]
                or public.get("reacher_source_gain_range") != [0.4, 1.6]
                or public.get("reacher_source_damping_range") != [0.4, 1.6]
                or public.get("reacher_composition_random_floor_screen") != (
                    "retain only the separately seen high-damping factor because "
                    "low damping made uniform random exceed 60% before WM training"
                )
                or public.get("causal_change_from_revision_12") != (
                    "predictor fusion only: replace concatenated base and attended "
                    "query with the ordinary cross-attention output"
                )
                or public.get("predictor_fusion") != "attended_only"
                or public.get("causal_change_from_revision_13") != (
                    "context aggregation only: add one learned query that "
                    "cross-attends to every transition token and append its "
                    "summary to the unchanged prediction memory"
                )
                or public.get("context_summary") != "learned_cross_attention"
                or public.get("causal_change_from_revision_14") != (
                    "context summary fusion only: add the learned all-record "
                    "summary residually to the prediction query before ordinary "
                    "cross-attention over every raw transition token"
                )
                or public.get("context_summary_fusion") != "query_residual"
                or public.get("causal_change_from_revision_15") != (
                    "public observation field of view only: use a fixed centered "
                    "2x Reacher camera crop while retaining the native PointMass "
                    "view before the unchanged two-frame RGB mosaic"
                )
                or public.get("camera_crop_zoom")
                != {"point_mass": 1.0, "reacher": 2.0}
                or public.get("causal_change_from_revision_17") != (
                    "source validation pairing only: every K evaluates identical "
                    "environments and query transitions while changing only the "
                    "unfiltered context prefix length"
                )
                or public.get("validation_query_pairing")
                != "identical_across_k"
                or public.get("causal_change_from_revision_18") != (
                    "experiment factorization only: train the Reacher rotation "
                    "extrapolation in its own model without gain or damping "
                    "distractor mechanisms"
                )
                or public.get("causal_change_from_revision_19") != (
                    "rotation-pilot transition interval only: increase Reacher "
                    "action repeat from 4 to 8 while preserving dynamics factors, "
                    "RGB crop, learner, and prediction evaluator"
                )
                or public.get("causal_change_from_revision_20") != (
                    "rotation-pilot batching only: increase independent task "
                    "groups per batch from 4 to 16 while retaining batch size 64"
                )
                or public.get("causal_parent_revision") != 32
                or public.get("causal_change_from_parent") != (
                    "PointMass source batching only: increase independent task "
                    "groups per batch from 4 to 16 while retaining batch size, "
                    "RGB data, model, context records, recursive objective, and "
                    "planner"
                )
                or public.get("observation") != (
                    "uint8[3,64,64] RGB temporal mosaic of two consecutive "
                    "public camera frames with the registered fixed domain crop"
                )
                or public.get("observation_history_frames") != 2
                or public.get("target_visible_in_transition_observation") is not False
                or public.get("context_record_fields")
                != ["observation", "action", "next_observation"]
                or public.get("learner_reward_input") is not False
                or public.get("learner_state_input") is not False
                or set(public.get("tasks", {}))
                != {"point_mass", "reacher", "pendulum"}
                or public.get("pilot_seeds") != [payload["training"]["seeds"][0]]
                or public.get("development_seeds") != payload["training"]["seeds"]
                or public.get("pilot_context_counts") != [0, 64, 256]
                or public.get("confirmation_context_counts")
                != payload["evaluation"]["context_counts"]):
            raise ValueError("invalid public-control protocol")
        rotation_screen = public.get("rotation_only_screen", {})
        if (rotation_screen.get("source") != "DMC_RE_rotation_source"
                or rotation_screen.get("target") != "DMC_RE_rotation_unseen"
                or rotation_screen.get("source_rotation_degrees")
                != [-135.0, -67.5, 0.0, 67.5, 135.0]
                or rotation_screen.get("target_rotation_degrees")
                != [-170.0, 170.0]
                or rotation_screen.get("action_repeat") != 12
                or rotation_screen.get("status")
                != "retired_failed_after_revision_27"):
            raise ValueError("invalid public rotation-only screen")
        pendulum_screen = public.get("pendulum_polarity_screen", {})
        if (pendulum_screen.get("source") != "DMC_PE_polarity_source"
                or pendulum_screen.get("target") != "DMC_PE_polarity_unseen"
                or pendulum_screen.get("source_signed_gains")
                != [-3.0, -2.0, 2.0, 3.0]
                or pendulum_screen.get("target_signed_gains") != [-4.0, 4.0]
                or pendulum_screen.get("action_repeat") != 12
                or pendulum_screen.get("camera_crop_zoom") != 2.0
                or pendulum_screen.get("visual_backbone")
                != "resnet18_imagenet_v1_frozen"
                or pendulum_screen.get("pretrained_weight_id")
                != "torchvision ResNet18 IMAGENET1K_V1 f37072fd"
                or pendulum_screen.get("pretrained_weight_sha256") != (
                    "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
                )
                or pendulum_screen.get("latent_dim") != 512
                or pendulum_screen.get("attention_dim") != 128):
            raise ValueError("invalid public Pendulum polarity screen")
        reacher_interval = public.get("reacher_interval_screen", {})
        if reacher_interval != {
            "native_source": "DMC_RE_polarity_diverse_source",
            "native_target": "DMC_RE_polarity_unseen",
            "screen_source": "DMC_RE_polarity_ar20_source",
            "screen_target": "DMC_RE_polarity_ar20_unseen",
            "native_action_repeat": 12,
            "screen_action_repeat": 20,
            "changed_factor": "public transition interval only",
            "all_other_data_model_objective_head_and_planner_fields_matched": True,
            "selection_gate": (
                "source-validation prediction context gain before held-out "
                "development navigation"
            ),
        }:
            raise ValueError("invalid public Reacher interval screen")
        spatial_screen = public.get(
            "pointmass_spatial_representation_screen", {},
        )
        if (spatial_screen.get("base_source")
                != "DMC_PM_polarity_ar25_source"
                or spatial_screen.get("model_study")
                != "DMC_PM_polarity_ar25_spatial"
                or spatial_screen.get("training_study")
                != "DMC_PM_polarity_ar25_spatial_rollout2"
                or spatial_screen.get("changed_factor") != "visual_backbone"
                or spatial_screen.get("base_visual_backbone")
                != "resnet18_imagenet_v1_frozen"
                or spatial_screen.get("screen_visual_backbone")
                != "resnet18_imagenet_v1_frozen_stem_spatial"
                or spatial_screen.get("latent_dim") != 512
                or spatial_screen.get("spatial_lattice") != [16, 16]
                or spatial_screen.get("projected_channels") != 2
                or spatial_screen.get("selection_gate") != (
                    "source-validation prediction context gain before held-out "
                    "development navigation"
                )):
            raise ValueError("invalid public PointMass spatial screen")
        batch_screen = public.get("pointmass_batch_diversity_screen", {})
        if (batch_screen.get("base_training_study")
                != "DMC_PM_polarity_ar25_rollout2"
                or batch_screen.get("screen_training_study")
                != "DMC_PM_polarity_ar25_rollout2_groups16"
                or batch_screen.get("base_task_groups_per_batch") != 4
                or batch_screen.get("screen_task_groups_per_batch") != 16
                or batch_screen.get("batch_size") != 64
                or batch_screen.get("selection_gate") != (
                    "source-validation prediction context gain before held-out "
                    "development navigation"
                )):
            raise ValueError("invalid public PointMass batch-diversity screen")
        context_sampling_followup = public.get(
            "pointmass_context_sampling_followup", {},
        )
        if context_sampling_followup != {
            "classification": (
                "development-only single-factor follow-up after retained "
                "final-v2 failure"
            ),
            "base_training_study": (
                "DMC_PM_polarity_ar25_rollout2_groups16"
            ),
            "screen_training_study": (
                "DMC_PM_polarity_ar25_rollout2_groups16_uniform_k"
            ),
            "changed_factor": "training context-count sampling only",
            "base_context_count_sampling": "registered",
            "screen_context_count_sampling": "uniform_integer",
            "screen_seed": 2026092880,
            "selection_data": (
                "source validation and pre-existing development split only; "
                "final-v2 is retained and cannot select a checkpoint"
            ),
            "prediction_gate": (
                "development K256-K0 nearest-state accuracy gain at least "
                "10 percentage points"
            ),
            "navigation_gate": (
                "development K256-K0 success-rate gain at least 20 percentage "
                "points with positive map-cluster 95% lower bound"
            ),
        }:
            raise ValueError("invalid public PointMass context-sampling follow-up")
        followup_training = experiment_training_spec(
            payload, context_sampling_followup["screen_training_study"],
        )
        base_training = experiment_training_spec(
            payload, context_sampling_followup["base_training_study"],
        )
        changed_training_fields = {
            key for key in followup_training
            if followup_training.get(key) != base_training.get(key)
        } | {
            key for key in base_training
            if followup_training.get(key) != base_training.get(key)
        }
        if (changed_training_fields != {"context_count_sampling"}
                or base_training.get("context_count_sampling") != "registered"
                or followup_training.get("context_count_sampling")
                != "uniform_integer"):
            raise ValueError(
                "PointMass context-sampling follow-up is not single-factor"
            )
        endpoint_followup = public.get(
            "pointmass_endpoint_sampling_followup", {},
        )
        if endpoint_followup != {
            "classification": (
                "development-only single-factor follow-up after the retained "
                "uniform-integer prediction miss"
            ),
            "base_training_study": (
                "DMC_PM_polarity_ar25_rollout2_groups16"
            ),
            "screen_training_study": (
                "DMC_PM_polarity_ar25_rollout2_groups16_endpoints"
            ),
            "changed_factor": "training context-count sampling only",
            "base_context_count_sampling": "registered",
            "screen_context_count_sampling": "endpoints",
            "screen_seed": 2026092880,
            "hypothesis": (
                "task-group diversity enables context use and direct balanced "
                "K0/K256 exposure removes endpoint dilution"
            ),
            "selection_data": (
                "source validation and pre-existing development split only; "
                "all frozen results remain immutable"
            ),
            "prediction_gate": (
                "development K256-K0 nearest-state accuracy gain at least "
                "10 percentage points"
            ),
            "navigation_gate": (
                "development K256-K0 success-rate gain at least 20 percentage "
                "points with positive map-cluster 95% lower bound"
            ),
        }:
            raise ValueError("invalid public PointMass endpoint-sampling follow-up")
        endpoint_training = experiment_training_spec(
            payload, endpoint_followup["screen_training_study"],
        )
        endpoint_base_training = experiment_training_spec(
            payload, endpoint_followup["base_training_study"],
        )
        endpoint_changed_fields = {
            key for key in set(endpoint_training) | set(endpoint_base_training)
            if endpoint_training.get(key) != endpoint_base_training.get(key)
        }
        if (endpoint_changed_fields != {"context_count_sampling"}
                or endpoint_base_training.get("context_count_sampling")
                != "registered"
                or endpoint_training.get("context_count_sampling")
                != "endpoints"):
            raise ValueError(
                "PointMass endpoint-sampling follow-up is not single-factor"
            )
        active_candidate = public.get("active_development_candidate", {})
        expected_candidate = {
            "classification": (
                "development-selected public continuous candidate; final "
                "split untouched"
            ),
            "task": "point_mass/easy",
            "source_data_experiment": "DMC_PM_polarity_ar25_source",
            "source_training_study": (
                "DMC_PM_polarity_ar25_rollout2_groups16"
            ),
            "one_step_objective_control_study": (
                "DMC_PM_polarity_ar25_source"
            ),
            "batch_diversity_control_study": (
                "DMC_PM_polarity_ar25_rollout2"
            ),
            "target_experiment": "DMC_PM_polarity_ar25_unseen",
            "final_target_experiment": "FINAL_DMC_PM_polarity_ar25",
            "final_map_seed_range": [326000, 326031],
            "action_repeat": 25,
            "rollout_horizon": 2,
            "task_groups_per_batch": 16,
            "static_context_counts": [0, 1, 2, 4, 8, 16, 32, 64, 128, 256],
            "online_initial_context_counts": [0, 64],
            "primary_context_count": 64,
            "wrong_rule_context_offset": 1,
            "random_policy_artifact": (
                "results/development/"
                "DMC_PM_polarity_ar25_unseen_random.json"
            ),
            "selection_data": (
                "source validation plus held-out development; never final"
            ),
            "final_split_evaluated": False,
        }
        if active_candidate != expected_candidate:
            raise ValueError("invalid active public PointMass candidate")
        candidate_data = experiment_data_spec(
            payload, active_candidate["target_experiment"],
        )
        candidate_training = experiment_training_spec(
            payload, active_candidate["source_training_study"],
        )
        if (candidate_data.get("dm_control_action_repeat") != 25
                or candidate_training.get("rollout_horizon") != 2
                or candidate_training.get("task_groups_per_batch") != 16):
            raise ValueError("active public PointMass candidate does not resolve")
        rotation_source = payload["experiments"][rotation_screen["source"]]
        rotation_target = payload["experiments"][rotation_screen["target"]]
        expected_source_rules = {
            "rot_m1350+gain_100+damp_100",
            "rot_m675+gain_100+damp_100",
            "rot_p000+gain_100+damp_100",
            "rot_p675+gain_100+damp_100",
            "rot_p1350+gain_100+damp_100",
        }
        if (set(rotation_source.get("source_rules", [])) != expected_source_rules
                or rotation_source.get("development_rules")
                != rotation_source.get("source_rules")
                or set(rotation_target.get("source_rules", []))
                != expected_source_rules
                or set(rotation_target.get("development_rules", [])) != {
                    "rot_m1700+gain_100+damp_100",
                    "rot_p1700+gain_100+damp_100",
                }):
            raise ValueError("invalid public rotation-only mechanism split")
        pendulum_source = payload["experiments"][pendulum_screen["source"]]
        pendulum_target = payload["experiments"][pendulum_screen["target"]]
        expected_pendulum_source = {
            "rot_p000+gain_m300+damp_100",
            "rot_p000+gain_m200+damp_100",
            "rot_p000+gain_p200+damp_100",
            "rot_p000+gain_p300+damp_100",
        }
        if (set(pendulum_source.get("source_rules", []))
                != expected_pendulum_source
                or pendulum_source.get("development_rules")
                != pendulum_source.get("source_rules")
                or set(pendulum_target.get("source_rules", []))
                != expected_pendulum_source
                or set(pendulum_target.get("development_rules", [])) != {
                    "rot_p000+gain_m400+damp_100",
                    "rot_p000+gain_p400+damp_100",
                }):
            raise ValueError("invalid public Pendulum mechanism split")
        for task in public["experiments"]:
            spec = public["tasks"][task]
            expected_regimes = (
                {"unseen_parameter"} if task == "pendulum" else
                {"unseen_parameter", "two_factor_composition", "online_switch"}
            )
            expected_crop = {
                "point_mass": 1.0, "reacher": 2.0, "pendulum": 2.0,
            }[task]
            expected_repeat = {
                "point_mass": 15, "reacher": 4, "pendulum": 12,
            }[task]
            if (set(spec.get("target_regimes", {})) != expected_regimes
                    or spec.get("camera_id") != 0
                    or spec.get("camera_crop_zoom") != expected_crop
                    or spec.get("action_repeat") != expected_repeat
                    or not isinstance(spec.get("planning_horizon"), int)
                    or spec["planning_horizon"] < 1):
                raise ValueError(f"invalid public task protocol: {task}")
        studies = payload.get("public_control_evaluation_studies", {})
        flattened = {
            experiment
            for task in public.get("experiments", {}).values()
            for role, experiment in task.items() if role != "source"
        }
        if flattened != set(studies):
            raise ValueError("public-control experiment registry is incomplete")
        for target, study in studies.items():
            if (target not in payload["experiments"]
                    or study.get("source_experiment") not in payload["experiments"]
                    or study.get("task") not in public["tasks"]
                    or study.get("regime") not in public["tasks"][study["task"]][
                        "target_regimes"
                    ]):
                raise ValueError(f"invalid public-control study: {target}")
        for task, registry in public["experiments"].items():
            source_spec = payload["experiments"][registry["source"]]
            expected_train_range = (
                [318000, 318031] if task == "pendulum" else [310000, 310031]
            )
            expected_validation_range = (
                [319000, 319007] if task == "pendulum" else [311000, 311007]
            )
            if (source_spec.get("train_logical_map_seed_range")
                    != expected_train_range
                    or source_spec.get("validation_logical_map_seed_range")
                    != expected_validation_range):
                raise ValueError(
                    f"public-control source diversity does not match protocol: {task}"
                )
            if any(
                experiment_model_spec(payload, experiment_id).get(
                    "residual_prediction"
                ) is not True
                or experiment_model_spec(payload, experiment_id).get(
                    "attention_layers"
                ) != public["context_attention_layers"]
                or experiment_model_spec(payload, experiment_id).get(
                    "predictor_fusion"
                ) != public["predictor_fusion"]
                or experiment_model_spec(payload, experiment_id).get(
                    "context_summary"
                ) != public["context_summary"]
                or experiment_model_spec(payload, experiment_id).get(
                    "context_summary_fusion"
                ) != public["context_summary_fusion"]
                for experiment_id in registry.values()
            ):
                raise ValueError(
                    f"public-control successor is not residual prediction: {task}"
                )
            if any(
                experiment_training_spec(payload, experiment_id).get(
                    "context_count_sampling", "registered"
                ) != public["training_context_count_sampling"]
                for experiment_id in registry.values()
            ):
                raise ValueError(
                    f"public-control K sampling does not match protocol: {task}"
                )
            if task == "pendulum":
                continue
            composition_spec = payload["experiments"][
                registry["two_factor_composition"]
            ]
            source_rules = {
                rule: dm_control_rule_from_name(rule)
                for rule in source_spec["source_rules"]
            }
            if task == "reacher" and set(source_rules) != {
                "rot_m1350+gain_100+damp_100",
                "rot_m675+gain_100+damp_100",
                "rot_p000+gain_040+damp_100",
                "rot_p000+gain_100+damp_040",
                "rot_p000+gain_100+damp_100",
                "rot_p000+gain_100+damp_160",
                "rot_p000+gain_160+damp_100",
                "rot_p675+gain_100+damp_100",
                "rot_p1350+gain_100+damp_100",
            }:
                raise ValueError("public Reacher source contrast is not registered")
            composition_rules = {
                rule: dm_control_rule_from_name(rule)
                for rule in composition_spec["development_rules"]
            }
            factors = public["tasks"][task].get("composition_factors")
            identities = {
                "action_rotation_degrees": 0.0,
                "actuator_gain": 1.0,
                "joint_damping_scale": 1.0,
            }
            if (not isinstance(factors, list) or len(factors) != 2
                    or len(set(factors)) != 2
                    or not set(factors) <= set(identities)):
                raise ValueError(f"invalid public composition factors: {task}")
            source_pairs = {
                tuple(getattr(rule, factor) for factor in factors)
                for rule in source_rules.values()
            }
            composition_pairs = {
                tuple(getattr(rule, factor) for factor in factors)
                for rule in composition_rules.values()
            }
            separately_seen = all(
                any(source[index] == pair[index] for source in source_pairs)
                for pair in composition_pairs for index in range(2)
            )
            source_is_single_factor = all(
                sum(value != identities[factor]
                    for value, factor in zip(pair, factors, strict=True)) <= 1
                for pair in source_pairs
            )
            if (not source_is_single_factor or not separately_seen
                    or source_pairs & composition_pairs
                    or not all(
                        all(value != identities[factor]
                            for value, factor in zip(pair, factors, strict=True))
                        for pair in composition_pairs
                    )):
                raise ValueError(
                    f"public-control composition is not a held-out pairing: {task}"
                )
    final_v2 = payload.get("final_v2_protocol")
    if final_v2 is not None:
        targets = final_v2.get("targets")
        ranges = final_v2.get("final_map_seed_ranges")
        if (final_v2.get("status") != "planned_not_frozen"
                or final_v2.get("seeds")
                != [2026092880, 2026092881, 2026092882, 2026092883, 2026092884]
                or final_v2.get("requires_tag_before_data")
                != "cvpr-full-matrix-v2"
                or final_v2.get("development_may_select_final_rows") is not False
                or final_v2.get("retain_all_seeds_and_weak_rows") is not True
                or not isinstance(targets, list) or len(targets) != 14
                or len(set(targets)) != len(targets)
                or not set(targets) <= set(payload["final_evaluation_studies"])
                or final_v2.get("acceptance") != {
                    "condition_count": 14,
                    "minimum_pooled_navigation_gain": 0.2,
                    "require_positive_navigation_gain_for_every_seed": True,
                    "require_positive_map_cluster_95ci_lower_bound": True,
                    "minimum_rule_fraction_with_positive_navigation_gain": 0.8,
                    "minimum_pooled_prediction_gain": 0.1,
                    "online_results_are_reported_but_non_gating": True,
                }
                or ranges != {
                    "mechanism_grid_and_keydoor": [426000, 426031],
                    "continuous_2d": [427000, 427031],
                    "dm_control_pointmass": [526000, 526031],
                }):
            raise ValueError("invalid final-v2 protocol")
    for study_id, study in payload.get("context_sampling_studies", {}).items():
        segments = study.get("context_random_start_segments")
        base = study.get("base_experiment")
        valid_bases = {
            *payload["experiments"],
            *payload.get("model_studies", {}),
            *payload.get("training_studies", {}),
            *payload.get("planner_studies", {}),
            *payload.get("head_studies", {}),
            *payload.get("navigation_studies", {}),
        }
        if (set(study) != {"base_experiment", "context_random_start_segments"}
                or base not in valid_bases
                or any(study_id in payload.get(group, {}) for group in (
                    "experiments", "model_studies", "training_studies",
                    "planner_studies", "head_studies", "navigation_studies",
                ))
                or isinstance(segments, bool) or not isinstance(segments, int)
                or segments < 1):
            raise ValueError(f"invalid context-sampling study: {study_id}")
        spec = experiment_data_spec(payload, base)
        if (spec.get("benchmark", "mechanism_grid") != "mechanism_grid"
                or spec["context_capacity"] % segments):
            raise ValueError(f"invalid context-sampling segments: {study_id}")
    for study_id, study in payload.get("context_control_studies", {}).items():
        if (set(study) != {"base_experiment", "context_rule_offset", "context_counts"}
                or study.get("base_experiment") not in payload["experiments"]):
            raise ValueError(f"invalid context-control study: {study_id}")
        offset = study["context_rule_offset"]
        counts = study["context_counts"]
        rule_count = len(experiment_data_spec(payload, study["base_experiment"])["development_rules"])
        if (isinstance(offset, bool) or not isinstance(offset, int)
                or not 0 < offset < rule_count
                or not isinstance(counts, list)
                or any(isinstance(k, bool) or not isinstance(k, int) for k in counts)
                or counts != [0, max(payload["training"]["context_counts"])]):
            raise ValueError(f"invalid context-control pairing: {study_id}")
    intervention_bases = {
        *payload["experiments"], *payload.get("model_studies", {}),
        *payload.get("training_studies", {}),
        *payload.get("planner_studies", {}), *payload.get("head_studies", {}),
        *payload.get("navigation_studies", {}),
        *payload.get("context_sampling_studies", {}),
        *payload.get("final_evaluation_studies", {}),
    }
    intervention_evaluation = payload.get("context_intervention_evaluation", {})
    if (set(intervention_evaluation) != {
            "prediction_rollout_starts_per_environment",
            "prediction_rollout_seed",
        }
            or isinstance(
                intervention_evaluation.get(
                    "prediction_rollout_starts_per_environment"
                ), bool,
            )
            or not isinstance(intervention_evaluation.get(
                "prediction_rollout_starts_per_environment"
            ), int)
            or intervention_evaluation[
                "prediction_rollout_starts_per_environment"
            ] < 1
            or isinstance(intervention_evaluation.get("prediction_rollout_seed"), bool)
            or not isinstance(
                intervention_evaluation.get("prediction_rollout_seed"), int,
            )
            or intervention_evaluation["prediction_rollout_seed"] < 0):
        raise ValueError("invalid context intervention evaluation protocol")
    dense_interventions = payload.get("icl_followup", {}).get("dense_context_review_20261108")
    if dense_interventions is not None and dense_interventions != {
        "classification": "retrospective dense context evaluation",
        "context_counts": [0, 1, 2, 4, 8, 16, 32, 64, 128, 256],
        "missing_context_counts": [1, 2, 4, 8, 16, 32, 128],
        "existing_context_counts": [0, 64, 256],
        "intervention_ids": ["DENSE_identity", "DENSE_duplicate_first_record",
                             "DENSE_action_cyclic_shift", "DENSE_successor_cyclic_shift"],
    }:
        raise ValueError("invalid dense context evaluation registration")
    for study_id, study in payload.get(
        "context_intervention_studies", {}
    ).items():
        mode = study.get("mode")
        fields = set(study)
        expected = {
            "condition_id", "environment_family", "coverage",
            "base_experiment", "source_experiment", "mode", "context_counts",
        }
        if mode == "different_layout_same_rule":
            expected.add("layout_offset")
        elif mode == "same_layout_wrong_rule":
            expected.add(
                "context_experiment" if "context_experiment" in study
                else "rule_offset"
            )
            if "context_experiment" in study:
                expected.add("context_rule_index")
        counts = study.get("context_counts")
        base = study.get("base_experiment")
        source = study.get("source_experiment")
        if (study_id in intervention_bases
                or fields != expected
                or base not in intervention_bases
                or source not in intervention_bases
                or study.get("environment_family") not in {
                    "mechanism_grid", "keydoor", "continuous_2d", "dm_control",
                }
                or study.get("coverage") not in {"primary", "detailed"}
                or not isinstance(study.get("condition_id"), str)
                or mode not in CONTEXT_INTERVENTION_MODES | {"identity"}
                or (counts != [0, 64, 256] and not (
                    dense_interventions is not None
                    and study_id in dense_interventions["intervention_ids"]
                    and counts in [dense_interventions["context_counts"],
                                   dense_interventions["missing_context_counts"]]
                ))):
            raise ValueError(f"invalid context intervention: {study_id}")
        spec = experiment_data_spec(payload, base)
        if mode == "different_layout_same_rule" and (
            isinstance(study["layout_offset"], bool)
            or not isinstance(study["layout_offset"], int)
            or study["layout_offset"] < 1
        ):
            raise ValueError(f"invalid context intervention: {study_id}")
        if mode == "same_layout_wrong_rule":
            context_experiment = study.get("context_experiment")
            if context_experiment is None:
                invalid_wrong_rule = (
                    isinstance(study["rule_offset"], bool)
                    or not isinstance(study["rule_offset"], int)
                    or not 0 < study["rule_offset"]
                    < len(spec["development_rules"])
                )
            else:
                context_spec = experiment_data_spec(payload, context_experiment)
                context_index = study["context_rule_index"]
                invalid_wrong_rule = (
                    context_experiment not in intervention_bases
                    or context_spec.get("benchmark", "mechanism_grid")
                    != spec.get("benchmark", "mechanism_grid")
                    or context_spec.get("logical_grid_size")
                    != spec.get("logical_grid_size")
                    or context_spec.get("num_keys") != spec.get("num_keys")
                    or context_spec["development_map_seed_range"]
                    != spec["development_map_seed_range"]
                    or isinstance(context_index, bool)
                    or not isinstance(context_index, int)
                    or not 0 <= context_index
                    < len(context_spec["development_rules"])
                )
            if invalid_wrong_rule:
                raise ValueError(f"invalid context intervention: {study_id}")
    # A confirmation split is a target-only view of an already frozen setting.
    # Keeping it in a separate namespace prevents a fresh map range from
    # changing the hashes of the source checkpoint and distance head.
    final_studies = payload.get("final_evaluation_studies", {})
    all_regular_ids = {
        *payload["experiments"], *payload.get("model_studies", {}),
        *payload.get("training_studies", {}),
        *payload.get("planner_studies", {}), *payload.get("head_studies", {}),
        *payload.get("navigation_studies", {}),
        *payload.get("context_sampling_studies", {}),
    }
    occupied_ranges = []
    for experiment_id in payload["experiments"]:
        spec = experiment_data_spec(payload, experiment_id)
        occupied_ranges.extend(
            tuple(spec[field]) for field in (
                "train_logical_map_seed_range",
                "validation_logical_map_seed_range",
                "development_map_seed_range", "final_map_seed_range",
            )
        )
    for study_id, study in final_studies.items():
        values = study.get("final_map_seed_range")
        fields = {
            "base_experiment", "source_experiment", "final_map_seed_range",
        }
        seen_mechanism_control = (
            study.get("evaluation_rule_source") == "source_rules"
        )
        if seen_mechanism_control:
            fields.add("evaluation_rule_source")
        if (study_id in all_regular_ids
                or set(study) != fields
                or study.get("base_experiment") not in all_regular_ids
                or study.get("source_experiment") not in all_regular_ids
                or not isinstance(values, list) or len(values) != 2
                or any(isinstance(value, bool) or not isinstance(value, int)
                       for value in values)
                or values[0] > values[1]):
            raise ValueError(f"invalid final-evaluation study: {study_id}")
        if any(not (values[1] < low or high < values[0])
               for low, high in occupied_ranges):
            raise ValueError(
                f"final-evaluation seed range is not fresh: {study_id}"
            )
        source_data = experiment_data_spec(
            payload, study["source_experiment"],
        )
        target_data = experiment_data_spec(
            payload, study["base_experiment"],
        )
        public_protocol = payload.get("release_public_control_validation",payload.get("public_control_protocol", {}))
        active_public = public_protocol.get(
            "active_development_candidate", {}
        )
        reacher_public = public_protocol.get("reacher_polarity_screen", {})
        public_candidates = [active_public]
        if reacher_public.get("final_target_experiment"):
            public_candidates.append({
                "final_target_experiment": reacher_public[
                    "final_target_experiment"
                ],
                "target_experiment": reacher_public[
                    "selected_navigation_target"
                ],
                "source_training_study": reacher_public[
                    "selected_checkpoint_study"
                ],
                "final_map_seed_range": reacher_public[
                    "final_map_seed_range"
                ],
            })
        public_candidate = next((
            candidate for candidate in public_candidates
            if (candidate.get("final_target_experiment") == study_id
                or (study_id in (final_v2 or {}).get("targets", [])
                    and study["base_experiment"]
                    == candidate.get("target_experiment")
                    and study["source_experiment"]
                    == candidate.get("source_training_study")))
        ), {})
        public_confirmation = (
            bool(public_candidate)
            and study["base_experiment"]
            == public_candidate.get("target_experiment")
            and study["source_experiment"]
            == public_candidate.get("source_training_study")
            and (values == public_candidate.get("final_map_seed_range")
                 or (study_id in (final_v2 or {}).get("targets", [])
                     and values == (final_v2 or {})["final_map_seed_ranges"][
                         "dm_control_pointmass"
                     ]))
        )
        source_data.pop("final_map_seed_range", None)
        target_data.pop("final_map_seed_range", None)
        seen_mechanism_data_compatible = False
        if seen_mechanism_control:
            expected_target_data = dict(source_data)
            source_rules = list(source_data["source_rules"])
            expected_target_data.update({
                "evaluation_rule_source": "source_rules",
                "development_rules": source_rules,
                "development_tiers": {
                    "seen_source_rule": [0, len(source_rules) - 1],
                },
            })
            seen_mechanism_data_compatible = (
                len(source_rules) >= 2 and target_data == expected_target_data
            )
        same_model = experiment_model_spec(
            payload, study["source_experiment"],
        ) == experiment_model_spec(payload, study["base_experiment"])
        public_data_compatible = (
            public_confirmation
            and source_data.get("benchmark") == target_data.get("benchmark")
            == "dm_control"
            and source_data.get("dm_control_domain")
            == target_data.get("dm_control_domain")
            and source_data.get("dm_control_task")
            == target_data.get("dm_control_task")
            and source_data.get("dm_control_action_repeat")
            == target_data.get("dm_control_action_repeat")
            and source_data.get("source_rules") == target_data.get("source_rules")
        )
        if (not same_model or not (
                public_data_compatible or seen_mechanism_data_compatible
            ) and (
                source_data != target_data
                or experiment_training_spec(
                    payload, study["source_experiment"],
                ) != experiment_training_spec(payload, study["base_experiment"]))):
            raise ValueError(
                f"final-evaluation source changes learner setting: {study_id}"
            )
    screening = payload.get("baseline_screening")
    if screening is not None:
        expected_screening_fields = {
            "classification", "seed", "context_counts",
            "parameter_tolerance_fraction", "methods", "sentinels",
            "confirmation_conditions",
            "public_control_confirmation", "source_validation_selection",
            "confirmation_source_validation_selection",
            "adaptation_selector_sha256s",
            "confirmation_neural_evaluator_sha256",
            "confirmation_navigation_module_sha256",
        }
        if set(screening) - {"retrospective_replays"} != expected_screening_fields:
            raise ValueError("baseline screening contains unsupported fields")
        replays = screening.get("retrospective_replays", {})
        required_replay_fields = {
            "classification", "method_id", "sentinel_id", "evaluation_split",
            "target_experiment", "evaluation_data_sha256", "WM_sha256_by_seed",
            "selection_sha256", "source_selection_world_model", "source_validation",
            "selector", "adaptation_module",
        }
        if not isinstance(replays, dict) or any(
                not isinstance(name, str) or not isinstance(replay, dict)
                or set(replay) != required_replay_fields
                or replay.get("classification") != "registered retrospective adaptation replay"
                or replay.get("method_id") not in ("B4", "B5")
                or replay.get("evaluation_split") not in ("development", "final")
                or replay.get("sentinel_id") not in screening.get("confirmation_conditions", {})
                for name, replay in replays.items()):
            raise ValueError("invalid registered retrospective adaptation replay")
        if screening.get("classification") != (
            "development-only baseline screening; never final selection"
        ):
            raise ValueError("baseline screening must remain development-only")
        if screening.get("seed") not in payload["training"]["seeds"]:
            raise ValueError("baseline screening seed is not registered")
        if screening.get("context_counts") != [0, 64, 256]:
            raise ValueError("baseline screen must use K=0,64,256")
        tolerance = screening.get("parameter_tolerance_fraction")
        if (isinstance(tolerance, bool)
                or not isinstance(tolerance, (int, float))
                or not 0 <= tolerance <= 0.1):
            raise ValueError("baseline parameter tolerance must be at most 10%")
        methods = screening.get("methods", {})
        if set(methods) != {"B2", "B3", "B4", "B5"}:
            raise ValueError("baseline screening requires B2-B5")
        neural_methods = {
            "B2": ("DeepSets system identifier", "deepsets"),
            "B3": ("CaDM-style global system latent", "cadm_global_latent"),
        }
        for method_id, (name, aggregator) in neural_methods.items():
            if methods.get(method_id) != {
                "name": name,
                "context_aggregator": aggregator,
                "test_weight_updates": 0,
            }:
                raise ValueError(f"invalid neural baseline: {method_id}")
        b4 = methods["B4"]
        if (set(b4) != {
                "name", "adapted_module", "learning_rate_candidates",
                "gradient_step_candidates", "optimizer", "adaptation_loss",
                "inference_context_policy",
                "restart_from_frozen_checkpoint_each_k",
            }
                or b4.get("adapted_module") != "predictor"
                or b4.get("optimizer") != "sgd"
                or b4.get("adaptation_loss") != "next-latent MSE"
                or b4.get("inference_context_policy") != "empty_after_fitting"
                or b4.get("restart_from_frozen_checkpoint_each_k") is not True
                or not b4.get("learning_rate_candidates")
                or any(isinstance(value, bool)
                       or not isinstance(value, (int, float)) or value <= 0
                       for value in b4["learning_rate_candidates"])
                or not b4.get("gradient_step_candidates")
                or any(isinstance(value, bool) or not isinstance(value, int)
                       or value < 1 for value in b4["gradient_step_candidates"])
                or b4["learning_rate_candidates"] != sorted(set(
                    b4["learning_rate_candidates"]
                ))
                or b4["gradient_step_candidates"] != sorted(set(
                    b4["gradient_step_candidates"]
                ))):
            raise ValueError("invalid B4 adaptation search space")
        b5 = methods["B5"]
        if (set(b5) != {
                "name", "features", "target", "regularization_candidates",
                "base_prediction_context_records", "inference_context_policy",
            }
                or b5.get("features") != [
                    "current_latent", "public_action_embedding", "constant",
                ]
                or b5.get("target")
                != "successor_minus_frozen_k0_prediction"
                or b5.get("base_prediction_context_records") != 0
                or b5.get("inference_context_policy")
                != "empty_after_fitting"
                or not b5.get("regularization_candidates")
                or any(isinstance(value, bool)
                       or not isinstance(value, (int, float)) or value <= 0
                       for value in b5["regularization_candidates"])
                or b5["regularization_candidates"] != sorted(set(
                    b5["regularization_candidates"]
                ))):
            raise ValueError("invalid B5 ridge search space")
        valid_screen_ids = {
            *all_regular_ids, *payload.get("final_evaluation_studies", {}),
        }
        sentinels = screening.get("sentinels", {})
        if not sentinels:
            raise ValueError("baseline screening requires sentinels")
        for sentinel_id, sentinel in sentinels.items():
            if set(sentinel) != {
                "main_source", "target_experiment", "baseline_sources",
            } or set(sentinel.get("baseline_sources", {})) != {"B2", "B3"}:
                raise ValueError(f"invalid baseline sentinel: {sentinel_id}")
            source_ids = {
                sentinel["main_source"], sentinel["target_experiment"],
                *sentinel["baseline_sources"].values(),
            }
            if not source_ids <= valid_screen_ids:
                raise ValueError(f"unregistered baseline sentinel: {sentinel_id}")
            main_data = experiment_data_spec(payload, sentinel["main_source"])
            target_data = experiment_data_spec(
                payload, sentinel["target_experiment"],
            )
            for method_id, source_id in sentinel["baseline_sources"].items():
                if experiment_data_spec(payload, source_id) != main_data:
                    raise ValueError(
                        f"baseline source data differs from main: {sentinel_id}"
                    )
                model_spec = experiment_model_spec(payload, source_id)
                if model_spec.get("context_aggregator") != neural_methods[
                    method_id
                ][1]:
                    raise ValueError(
                        f"baseline aggregator mismatch: {sentinel_id}/{method_id}"
                    )
                target_model = experiment_model_spec(
                    payload, sentinel["target_experiment"],
                )
                for field in (
                    "observation_channels", "height", "width", "action_type",
                    "num_actions", "action_dim",
                ):
                    if model_spec.get(field) != target_model.get(field):
                        raise ValueError(
                            f"baseline cannot encode target: {sentinel_id}/{method_id}"
                        )
            if main_data.get("benchmark", "mechanism_grid") != target_data.get(
                "benchmark", "mechanism_grid"
            ):
                raise ValueError(f"baseline benchmark mismatch: {sentinel_id}")
        confirmation = screening.get("confirmation_conditions", {})
        expected_conditions = {
            study["condition_id"]
            for study in payload.get("context_intervention_studies", {}).values()
        }
        # The historical baseline sentinel calls the multi-rule MG_singles
        # condition MG_pairs. Keep the artifact identifier stable.
        if "MG_singles" in expected_conditions:
            expected_conditions.remove("MG_singles")
            expected_conditions.add("MG_pairs")
        if set(confirmation) != expected_conditions:
            raise ValueError("baseline confirmation must cover every core condition")
        for condition_id, condition in confirmation.items():
            if (set(condition) != {
                    "main_source", "target_experiment", "baseline_sources",
                }
                    or set(condition.get("baseline_sources", {})) != {"B3"}):
                raise ValueError(
                    f"invalid baseline confirmation condition: {condition_id}"
                )
            source_ids = {
                condition["main_source"], condition["target_experiment"],
                condition["baseline_sources"]["B3"],
            }
            if not source_ids <= valid_screen_ids:
                raise ValueError(
                    f"unregistered baseline confirmation condition: {condition_id}"
                )
            main_data = experiment_data_spec(payload, condition["main_source"])
            target_data = experiment_data_spec(
                payload, condition["target_experiment"],
            )
            baseline_id = condition["baseline_sources"]["B3"]
            if (experiment_data_spec(payload, baseline_id) != main_data
                    or experiment_model_spec(payload, baseline_id).get(
                        "context_aggregator"
                    ) != "cadm_global_latent"
                    or main_data.get("benchmark", "mechanism_grid")
                    != target_data.get("benchmark", "mechanism_grid")):
                raise ValueError(
                    f"unfair B3 confirmation condition: {condition_id}"
                )
        for sentinel_id, sentinel in sentinels.items():
            registered = confirmation.get(sentinel_id)
            if (registered is None
                    or registered["main_source"] != sentinel["main_source"]
                    or registered["target_experiment"]
                    != sentinel["target_experiment"]
                    or registered["baseline_sources"]["B3"]
                    != sentinel["baseline_sources"]["B3"]):
                raise ValueError(
                    f"screen/confirmation mismatch: {sentinel_id}"
                )
        public_baseline = screening.get("public_control_confirmation", {})
        if (set(public_baseline) != {
                "classification", "method_id", "changed_model_field",
                "main_context_aggregator", "baseline_context_aggregator",
                "test_weight_updates", "screen_seed", "extension_seeds",
                "context_counts", "sentinels", "screen_gate",
                "selection_data",
        }
                or public_baseline.get("classification") != (
                    "development-only staged public-control baseline confirmation"
                )
                or public_baseline.get("method_id") != "B3"
                or public_baseline.get("changed_model_field")
                != "context_aggregator"
                or public_baseline.get("main_context_aggregator")
                != "cross_attention"
                or public_baseline.get("baseline_context_aggregator")
                != "cadm_global_latent"
                or public_baseline.get("test_weight_updates") != 0
                or public_baseline.get("screen_seed")
                not in payload["training"]["seeds"]
                or public_baseline.get("context_counts") != [0, 64, 256]
                or public_baseline.get("screen_gate") != (
                    "extend only if K256 target prediction MSE is lower than K0 "
                    "and K256 navigation SR is not lower than K0"
                )
                or public_baseline.get("selection_data") != (
                    "source validation selects checkpoints; the existing development "
                    "split screens transfer; no final artifact is used"
                )):
            raise ValueError("invalid public-control baseline protocol")
        extension_seeds = public_baseline.get("extension_seeds")
        if (not isinstance(extension_seeds, list)
                or len(extension_seeds) != len(set(extension_seeds))
                or not extension_seeds
                or public_baseline["screen_seed"] in extension_seeds
                or not set(extension_seeds) <= set(payload["training"]["seeds"])):
            raise ValueError("invalid public-control baseline extension seeds")
        public_sentinels = public_baseline.get("sentinels", {})
        if set(public_sentinels) != {
                "dm_control_point_mass", "dm_control_reacher",
        }:
            raise ValueError("public-control baseline requires PointMass and Reacher")
        for sentinel_id, sentinel in public_sentinels.items():
            if set(sentinel) != {
                    "source_experiment", "prediction_target_experiment",
                    "navigation_target_experiment", "train_data",
                    "validation_data", "development_data",
            }:
                raise ValueError(
                    f"invalid public-control baseline sentinel: {sentinel_id}"
                )
            source_id = sentinel["source_experiment"]
            prediction_id = sentinel["prediction_target_experiment"]
            navigation_id = sentinel["navigation_target_experiment"]
            if not {source_id, prediction_id, navigation_id} <= valid_screen_ids:
                raise ValueError(
                    f"unregistered public-control baseline: {sentinel_id}"
                )
            source_model = experiment_model_spec(payload, source_id)
            prediction_model = experiment_model_spec(payload, prediction_id)
            source_data = experiment_data_spec(payload, source_id)
            prediction_data = experiment_data_spec(payload, prediction_id)
            navigation_data = experiment_data_spec(payload, navigation_id)
            if (source_model.get("context_aggregator") != "cadm_global_latent"
                    or source_model.get("visual_backbone")
                    != "resnet18_imagenet_v1_frozen"
                    or source_model.get("latent_dim") != 512
                    or source_data.get("benchmark") != "dm_control"
                    or prediction_data.get("benchmark") != "dm_control"
                    or navigation_data.get("benchmark") != "dm_control"):
                raise ValueError(
                    f"invalid public-control baseline learner: {sentinel_id}"
                )
            for field in (
                "observation_channels", "height", "width", "action_type",
                "action_dim", "visual_backbone", "latent_dim",
            ):
                if source_model.get(field) != prediction_model.get(field):
                    raise ValueError(
                        f"public baseline cannot encode target: "
                        f"{sentinel_id}/{field}"
                    )
            for target_data in (prediction_data, navigation_data):
                for field in (
                    "dm_control_domain", "dm_control_task",
                    "dm_control_action_repeat",
                ):
                    if source_data.get(field) != target_data.get(field):
                        raise ValueError(
                            f"public baseline target mismatch: "
                            f"{sentinel_id}/{field}"
                        )
        if screening.get("source_validation_selection") != {
            "environment_count": 32,
            "queries_per_environment": 64,
            "context_counts": [64, 256],
            "metric": "mean next-latent MSE",
            "tie_break": (
                "lowest adaptation compute then smallest hyperparameter"
            ),
        }:
            raise ValueError("invalid baseline source-validation selection")
        if screening.get("confirmation_source_validation_selection") != {
            "environment_count": 32,
            "queries_per_environment": 64,
            "context_counts": [1, 2, 4, 8, 16, 32, 64, 128, 256],
            "metric": "mean next-latent MSE",
            "selection_scope": (
                "independent setting for each nonzero context count"
            ),
            "tie_break": (
                "lowest adaptation compute then smallest hyperparameter"
            ),
        }:
            raise ValueError(
                "invalid baseline confirmation source-validation selection"
            )
        selector_hashes = screening.get("adaptation_selector_sha256s")
        if (not isinstance(selector_hashes, list)
                or len(selector_hashes) != len(set(selector_hashes))
                or not selector_hashes
                or any(not isinstance(value, str) or len(value) != 64
                       or any(character not in "0123456789abcdef"
                              for character in value)
                       for value in selector_hashes)):
            raise ValueError("invalid adaptation selector provenance hashes")
        if screening.get("confirmation_neural_evaluator_sha256") != {
            "prediction": [
                "695433b810c452b9f6c03b9a8e532d8becf12cb6c96f555f5d02c155bf785967",
                "28cb992cc35c426f2a3d4056d3ded8f477f89829816c31c01fc2bc6d9e153cb9",
            ],
            "navigation": [
                "957b32ee7a2ac857fa4661f7c191487219ac94623d84b53dbfc68a71c8e54638",
                "c924a7044246e9b6ef9a01658cd9e780e6d4baaaedd19582e27e4ebfea805105",
            ],
        }:
            raise ValueError("invalid frozen neural baseline evaluator hashes")
        if screening.get("confirmation_navigation_module_sha256") != {
            "planner": [
                "caef4745242aab15770626102268c1a27d69b3a29f63a806e71b74f686543d71",
            ],
            "distance": [
                "bbb5ab5627bcc61ecd625d6c7cd2624ca76d4dbb8846f945c4d6d7c51f80a3ce",
            ],
        }:
            raise ValueError("invalid frozen navigation module hashes")
    if payload.get("distance_head", {}).get("pair_features") not in (
        "concat", "concat_abs_product",
    ):
        raise ValueError("unsupported scalar distance-head latent-pair features")
    registered = {
        **payload.get("experiments", {}), **payload.get("ablations", {}),
    }
    active = payload.get("active_experiments", list(payload["experiments"]))
    if (not isinstance(active, list) or not active
            or len(active) != len(set(active))):
        raise ValueError("active_experiments must be distinct registered conditions")
    for experiment_id in active:
        # Released recipes include observed model/training studies and computed
        # IsoFLOP IDs,all resolved by the same canonical registry owner.
        registered_experiment_spec(payload,experiment_id)
    minimum_oracle = payload.get("data", {}).get(
        "navigation_minimum_oracle_steps",
    )
    if (minimum_oracle is not None
            and (isinstance(minimum_oracle, bool)
                 or not isinstance(minimum_oracle, int)
                 or minimum_oracle < 1)):
        raise ValueError("navigation_minimum_oracle_steps must be positive")
    navigation_range = payload.get("data", {}).get(
        "navigation_oracle_step_range",
    )
    if (navigation_range is not None
            and (not isinstance(navigation_range, list)
                 or len(navigation_range) != 2
                 or any(isinstance(value, bool) or not isinstance(value, int)
                        for value in navigation_range)
                 or navigation_range[0] < 1
                 or navigation_range[0] > navigation_range[1])):
        raise ValueError("invalid navigation oracle step range")
    navigation = payload.get("navigation_task", {})
    navigation_range = navigation.get("oracle_step_range")
    if (navigation_range is not None
            and (not isinstance(navigation_range, list)
                 or len(navigation_range) != 2
                 or any(isinstance(value, bool) or not isinstance(value, int)
                        for value in navigation_range)
                 or navigation_range[0] < 1
                 or navigation_range[0] > navigation_range[1])):
        raise ValueError("invalid navigation-task oracle step range")
    logical_grid_size = payload.get("data", {}).get("logical_grid_size", [15, 15])
    if (not isinstance(logical_grid_size, list) or len(logical_grid_size) != 2
            or any(isinstance(value, bool) or not isinstance(value, int)
                   for value in logical_grid_size)
            or any(value < 9 or value > 64 for value in logical_grid_size)):
        raise ValueError("invalid MechanismGrid logical grid size")
    obstacle_range = payload.get("data", {}).get(
        "mechanism_grid_interior_obstacle_range", [24, 48],
    )
    if (not isinstance(obstacle_range, list) or len(obstacle_range) != 2
            or any(isinstance(value, bool) or not isinstance(value, int)
                   for value in obstacle_range)
            or not 0 <= obstacle_range[0] <= obstacle_range[1]
            or obstacle_range[1] > ((logical_grid_size[0] - 4)
                                    * (logical_grid_size[1] - 4))):
        raise ValueError("invalid MechanismGrid interior obstacle range")
    topology = payload.get("data", {}).get(
        "mechanism_grid_topology", "random_cells",
    )
    if topology not in ("random_cells", "random_walls"):
        raise ValueError("invalid MechanismGrid topology")
    for name, lower in (
        ("mechanism_grid_wall_count", 1),
        ("mechanism_grid_wall_gap_width", 1),
    ):
        default = 2 if "count" in name else 3
        value = payload.get("data", {}).get(name, default)
        if (isinstance(value, bool) or not isinstance(value, int)
                or value < lower):
            raise ValueError(f"invalid {name}")
    for experiment_id, override in registered.items():
        query_stream_policy = override.get("train_query_stream_policy")
        if query_stream_policy is not None and (
                query_stream_policy != "shared_uniform"
                or override.get("benchmark", "mechanism_grid") != "mechanism_grid"
                or override.get("query_random_start_segments", 0)):
            raise ValueError(f"{experiment_id}: invalid shared training query policy")
        if {
            "observation_channels", "height", "width",
        } & set(override.get("model_override", {})):
            raise ValueError(
                f"{experiment_id}: public RGB observation shape cannot be overridden"
            )
        experiment_grid_size = override.get("logical_grid_size", logical_grid_size)
        if (not isinstance(experiment_grid_size, list)
                or len(experiment_grid_size) != 2
                or any(isinstance(value, bool) or not isinstance(value, int)
                       for value in experiment_grid_size)
                or any(value < 9 or value > 64 for value in experiment_grid_size)):
            raise ValueError(f"{experiment_id}: invalid logical grid size")
        experiment_obstacles = override.get(
            "mechanism_grid_interior_obstacle_range", obstacle_range,
        )
        if (not isinstance(experiment_obstacles, list)
                or len(experiment_obstacles) != 2
                or any(isinstance(value, bool) or not isinstance(value, int)
                       for value in experiment_obstacles)
                or not 0 <= experiment_obstacles[0] <= experiment_obstacles[1]
                or experiment_obstacles[1] > (
                    (experiment_grid_size[0] - 4)
                    * (experiment_grid_size[1] - 4)
                )):
            raise ValueError(f"{experiment_id}: invalid interior obstacle range")
        if override.get("benchmark", "mechanism_grid") == "mechanism_grid":
            query_segments = override.get("query_random_start_segments", 0)
            if (isinstance(query_segments, bool)
                    or not isinstance(query_segments, int)
                    or query_segments < 0
                    or (query_segments and int(override.get(
                        "query_records", payload["data"]["query_records"],
                    )) % query_segments)):
                raise ValueError(
                    f"{experiment_id}: invalid MechanismGrid query segments"
                )
        distance_override = override.get("distance_head_override", {})
        if distance_override:
            allowed_pendulum_metric = (
                override.get("benchmark") == "dm_control"
                and override.get("dm_control_domain") == "pendulum"
                and set(distance_override) == {
                    "dm_control_angular_velocity_scale",
                }
                and distance_override["dm_control_angular_velocity_scale"] == 0.2
            )
            if not allowed_pendulum_metric:
                raise ValueError(
                    f"{experiment_id}: distance-head overrides are superseded"
                )
        navigation_override = override.get("navigation_task_override", {})
        if set(navigation_override) - {
            "oracle_step_range", "episode_horizon",
            "enforce_oracle_step_range",
        }:
            raise ValueError(f"{experiment_id}: unsupported navigation-task override")
        if navigation_override:
            value = navigation_override.get("oracle_step_range")
            horizon = navigation_override.get("episode_horizon")
            if value is not None and (not isinstance(value, list) or len(value) != 2
                    or any(isinstance(item, bool) or not isinstance(item, int)
                           for item in value)
                    or value[0] < 1 or value[0] > value[1]):
                raise ValueError(
                    f"{experiment_id}: invalid navigation-task oracle step range"
                )
            if horizon is not None and (
                isinstance(horizon, bool) or not isinstance(horizon, int)
                or horizon < 1
            ):
                raise ValueError(f"{experiment_id}: invalid episode horizon")
            if ("enforce_oracle_step_range" in navigation_override
                    and not isinstance(
                        navigation_override["enforce_oracle_step_range"], bool,
                    )):
                raise ValueError(
                    f"{experiment_id}: invalid oracle-range enforcement flag"
                )
            if (navigation_override.get("enforce_oracle_step_range")
                    and value is None):
                raise ValueError(
                    f"{experiment_id}: enforced oracle range is missing"
                )
        planner_override = override.get("planner_override", {})
        if set(planner_override) - {
            "type", "horizon", "trajectory_cost_mode", "distribution_smoothing",
            "sample_final_action", "episode_budget", "terminal_distance_weight",
            "minimum_distance_weight",
            "trajectory_discount", "population", "iterations", "elites",
            "initial_std", "minimum_std", "continuous_sampling_mode",
            "continuous_final_action_selection",
            "action_energy_cost_mode",
            "auxiliary_terminal_weight",
        }:
            raise ValueError(f"{experiment_id}: unsupported planner override")
        if planner_override:
            if ("type" in planner_override
                    and (not isinstance(planner_override["type"], str)
                         or not planner_override["type"])):
                raise ValueError(f"{experiment_id}: invalid planner type")
            if planner_override.get(
                "continuous_sampling_mode", "gaussian",
            ) not in ("gaussian", "sobol"):
                raise ValueError(
                    f"{experiment_id}: invalid continuous CEM sampling mode"
                )
            if planner_override.get(
                "continuous_final_action_selection", "best_sequence",
            ) not in ("best_sequence", "distribution_mean"):
                raise ValueError(
                    f"{experiment_id}: invalid continuous CEM final action"
                )
            if planner_override.get(
                "action_energy_cost_mode", "raw_scalar",
            ) not in ("raw_scalar", "within_state_nll"):
                raise ValueError(
                    f"{experiment_id}: invalid action-energy cost mode"
                )
            auxiliary_weight = planner_override.get(
                "auxiliary_terminal_weight", 0.0,
            )
            if (isinstance(auxiliary_weight, bool)
                    or not isinstance(auxiliary_weight, (int, float))
                    or auxiliary_weight < 0):
                raise ValueError(
                    f"{experiment_id}: invalid auxiliary terminal weight"
                )
            smoothing = planner_override.get(
                "distribution_smoothing",
                payload["planner"].get("distribution_smoothing", 1.0),
            )
            if (isinstance(smoothing, bool)
                    or not isinstance(smoothing, (int, float))
                    or not 0 < smoothing <= 1):
                raise ValueError(f"{experiment_id}: invalid CEM smoothing")
            if ("horizon" in planner_override
                    and (isinstance(planner_override["horizon"], bool)
                         or not isinstance(planner_override["horizon"], int)
                         or planner_override["horizon"] < 1)):
                raise ValueError(f"{experiment_id}: invalid CEM horizon")
            for field in ("population", "iterations", "elites"):
                if (field in planner_override
                        and (isinstance(planner_override[field], bool)
                             or not isinstance(planner_override[field], int)
                             or planner_override[field] < 1)):
                    raise ValueError(
                        f"{experiment_id}: invalid CEM {field}"
                    )
            initial_std = planner_override.get("initial_std")
            minimum_std = planner_override.get("minimum_std")
            if ((initial_std is None) != (minimum_std is None)
                    or initial_std is not None and (
                        isinstance(initial_std, bool)
                        or isinstance(minimum_std, bool)
                        or not isinstance(initial_std, (int, float))
                        or not isinstance(minimum_std, (int, float))
                        or not 0 < minimum_std <= initial_std <= 1)):
                raise ValueError(
                    f"{experiment_id}: invalid continuous CEM std"
                )
            if planner_override.get(
                "trajectory_cost_mode",
                payload["planner"].get("trajectory_cost_mode", "mean"),
            ) not in (
                "mean", "terminal", "mean_plus_terminal", "minimum",
                "mean_plus_minimum",
            ):
                raise ValueError(f"{experiment_id}: invalid trajectory cost mode")
            terminal_weight = planner_override.get(
                "terminal_distance_weight",
                payload["planner"].get("terminal_distance_weight", 1.0),
            )
            if (isinstance(terminal_weight, bool)
                    or not isinstance(terminal_weight, (int, float))
                    or terminal_weight <= 0):
                raise ValueError(
                    f"{experiment_id}: invalid terminal distance weight"
                )
            minimum_weight = planner_override.get(
                "minimum_distance_weight",
                payload["planner"].get("minimum_distance_weight", 0.5),
            )
            if (isinstance(minimum_weight, bool)
                    or not isinstance(minimum_weight, (int, float))
                    or not 0 <= minimum_weight <= 1):
                raise ValueError(
                    f"{experiment_id}: invalid minimum distance weight"
                )
            discount = planner_override.get(
                "trajectory_discount",
                payload["planner"].get("trajectory_discount", 1.0),
            )
            if (isinstance(discount, bool)
                    or not isinstance(discount, (int, float))
                    or not 0 < discount <= 1):
                raise ValueError(
                    f"{experiment_id}: invalid trajectory discount"
                )
            if ("sample_final_action" in planner_override
                    and not isinstance(planner_override["sample_final_action"], bool)):
                raise ValueError(
                    f"{experiment_id}: sample_final_action must be boolean"
                )
            if ("episode_budget" in planner_override
                    and (isinstance(planner_override["episode_budget"], bool)
                         or not isinstance(
                             planner_override["episode_budget"], int,
                         )
                         or planner_override["episode_budget"] < 1)):
                raise ValueError(f"{experiment_id}: invalid episode budget")
        training_override = override.get("training_override", {})
        if training_override:
            benchmark = override.get("benchmark", "mechanism_grid")
            prediction_scaling = (
                benchmark == "mechanism_grid"
                and experiment_id.startswith(("SCALING_V2_", "SCALING_V3_"))
            )
            if prediction_scaling:
                expected_fields = {
                    "steps", "validation_interval_steps",
                    "context_count_sampling", "checkpoint_selection_metric",
                    "early_stopping",
                }
                early = training_override.get("early_stopping")
                if (
                    set(training_override) != expected_fields
                    or training_override["steps"] < 1
                    or training_override["validation_interval_steps"] < 1
                    or training_override["context_count_sampling"]
                    != "uniform_integer"
                    or training_override["checkpoint_selection_metric"]
                    != "total_objective"
                    or not isinstance(early, dict)
                    or set(early) != {
                        "minimum_steps", "patience_validations",
                        "relative_min_delta",
                    }
                    or any(
                        isinstance(early[name], bool)
                        or not isinstance(early[name], int)
                        or early[name] < 1
                        for name in ("minimum_steps", "patience_validations")
                    )
                    or isinstance(early["relative_min_delta"], bool)
                    or not isinstance(
                        early["relative_min_delta"], (int, float),
                    )
                    or not 0 <= early["relative_min_delta"] < 1
                ):
                    raise ValueError(
                        f"{experiment_id}: invalid prediction-scaling training override"
                    )
            elif benchmark == "dm_control":
                expected_fields = {
                    "steps", "context_count_sampling",
                    "checkpoint_selection_metric", "validation_query_pairing",
                }
                if set(training_override) != expected_fields:
                    raise ValueError(
                        f"{experiment_id}: unsupported dm_control training override"
                    )
            elif benchmark != "keydoor":
                raise ValueError(
                    f"{experiment_id}: WM training override is KeyDoor-only"
                )
            if benchmark == "keydoor" and set(training_override) != {
                "loss", "keydoor_auxiliary",
            }:
                raise ValueError(
                    f"{experiment_id}: unsupported WM training override"
                )
            if benchmark == "keydoor":
                auxiliary = training_override["keydoor_auxiliary"]
                if set(auxiliary) != {
                    "id", "weight", "position_weight", "inventory_weight",
                    "key_location_weight",
                }:
                    raise ValueError(
                        f"{experiment_id}: invalid KeyDoor auxiliary fields"
                    )
                if (training_override["loss"] !=
                        "next-latent MSE + 0.09 SIGReg + 0.1 public-successor-state CE"
                        or auxiliary["id"] != "public_successor_state_v1"
                        or float(auxiliary["weight"]) != 0.1):
                    raise ValueError(
                        f"{experiment_id}: invalid KeyDoor auxiliary registration"
                    )
                weights = [
                    auxiliary["position_weight"], auxiliary["inventory_weight"],
                    auxiliary["key_location_weight"],
                ]
                if (any(isinstance(value, bool)
                        or not isinstance(value, (int, float)) or value < 0
                        for value in weights) or not any(weights)):
                    raise ValueError(
                        f"{experiment_id}: invalid KeyDoor auxiliary weights"
                    )
        if override.get("benchmark", "mechanism_grid") == "keydoor":
            query_segments = override.get("query_random_start_segments", 0)
            if (isinstance(query_segments, bool) or not isinstance(query_segments, int)
                    or query_segments not in (0, 1)):
                raise ValueError(f"{experiment_id}: KD queries require independent pairs or one episode")
            if override.get("num_keys") not in (1, 2):
                raise ValueError(f"{experiment_id}: Keydoor requires one or two keys")
            if (not isinstance(override.get("keydoor_interior_obstacles"), int)
                    or not 0 <= override["keydoor_interior_obstacles"] <= 36):
                raise ValueError(f"{experiment_id}: invalid Keydoor obstacle count")
            oracle_range = override.get("keydoor_oracle_step_range")
            if (not isinstance(oracle_range, list) or len(oracle_range) != 2
                    or any(isinstance(value, bool) or not isinstance(value, int)
                           for value in oracle_range)
                    or oracle_range[0] < 1 or oracle_range[0] > oracle_range[1]):
                raise ValueError(f"{experiment_id}: invalid Keydoor oracle range")
            if override.get("model_override"):
                reference = override.get('frozen_model_reference', {})
                expected = {**payload['model'], **override['model_override']}
                if (set(reference) != {'experiment_id', 'model', 'model_sha256',
                                      'checkpoint_sha256', 'source_config_sha256'}
                        or reference.get('model') != expected
                        or reference.get('model_sha256') != hashlib.sha256(
                            json.dumps(expected, sort_keys=True).encode()).hexdigest()
                        or any(not isinstance(reference.get(k), str)
                               or len(reference[k]) != 64 for k in
                               ['checkpoint_sha256', 'source_config_sha256'])):
                    raise ValueError(f"{experiment_id}: KD model override requires an exact hash-bound frozen model reference")
            allowed = {
                "repeat_1", "rotate_90", "rotate_180", "rotate_270",
                "reflect_horizontal", "bounce",
            }
            for rule in [*override["source_rules"], *override["development_rules"]]:
                if not set(rule.split("+")) <= allowed:
                    raise ValueError(f"{experiment_id}: unsupported Keydoor rule {rule}")
        if override.get("benchmark") == "continuous_2d":
            expected_model = {"action_type": "continuous", "action_dim": 2}
            if override.get("model_override") != expected_model:
                raise ValueError(
                    f"{experiment_id}: continuous model requires a 2-D action encoder"
                )
            fields = {
                "continuous_obstacle_count": int,
                "continuous_agent_radius": (int, float),
                "continuous_step_size": (int, float),
                "continuous_goal_radius": (int, float),
            }
            for field, expected_type in fields.items():
                value = override.get(field)
                if (isinstance(value, bool) or not isinstance(value, expected_type)
                        or value <= 0):
                    raise ValueError(
                        f"{experiment_id}: invalid {field}"
                    )
            if not 1 <= override["continuous_obstacle_count"] <= 12:
                raise ValueError(
                    f"{experiment_id}: invalid continuous obstacle count"
                )
            query_segments = override.get("query_random_start_segments", 0)
            if (isinstance(query_segments, bool)
                    or not isinstance(query_segments, int)
                    or query_segments < 0
                    or (query_segments and
                        payload["data"]["query_records"] % query_segments)):
                raise ValueError(
                    f"{experiment_id}: invalid continuous query segments"
                )
            if override.get("training_override"):
                raise ValueError(
                    f"{experiment_id}: continuous WM must use the common loss"
                )
            for rule in [*override["source_rules"], *override["development_rules"]]:
                continuous_rule_from_name(rule)
        if override.get("benchmark") == "dm_control":
            public=payload.get("release_public_control_validation",public or {})
            rotation_pilot_ids = {
                public.get(
                    "rotation_only_screen", {}
                ).get("source"),
                public.get(
                    "rotation_only_screen", {}
                ).get("target"),
            }
            expected_model_override = {
                "action_type": "continuous",
                "action_dim": 1 if override.get("dm_control_domain") == "pendulum" else 2,
                "spatial_size": 16,
                "attention_layers": 2,
                "predictor_fusion": "attended_only",
                "context_summary": "learned_cross_attention",
                "context_summary_fusion": "query_residual",
                "visual_backbone": "resnet18_imagenet_v1_frozen",
                "latent_dim": 512,
                "attention_dim": 128,
            }
            if override.get("model_override") != expected_model_override:
                raise ValueError(
                    f"{experiment_id}: invalid dm_control action encoder"
                )
            domain = override.get("dm_control_domain")
            pendulum_pilot_ids = {
                public.get(
                    "pendulum_polarity_screen", {}
                ).get("source"),
                public.get(
                    "pendulum_polarity_screen", {}
                ).get("target"),
            }
            reacher_polarity_ids = {
                public.get(
                    "reacher_polarity_screen", {}
                ).get("source"),
                public.get(
                    "reacher_polarity_screen", {}
                ).get("target"),
                public.get(
                    "reacher_polarity_screen", {}
                ).get("source_diversity_control"),
            }
            reacher_interval = public.get("reacher_interval_screen", {})
            reacher_interval_ids = {
                reacher_interval.get("screen_source"),
                reacher_interval.get("screen_target"),
            }
            expected_task = {
                "point_mass": "easy", "reacher": "easy",
                "pendulum": "swingup",
            }.get(domain)
            expected_crop = {
                "point_mass": 1.0, "reacher": 2.0, "pendulum": 2.0,
            }.get(domain)
            expected_repeat = (
                12 if experiment_id in (
                    rotation_pilot_ids | pendulum_pilot_ids
                    | reacher_polarity_ids
                )
                else {"point_mass": 15, "reacher": 4}.get(domain)
            )
            interval_screen = public.get("pointmass_interval_screen", {})
            if experiment_id in {
                interval_screen.get("screen_source"),
                interval_screen.get("screen_target"),
            }:
                expected_repeat = interval_screen.get("screen_action_repeat")
            if experiment_id in reacher_interval_ids:
                expected_repeat = reacher_interval.get("screen_action_repeat")
            if (domain not in ("point_mass", "reacher", "pendulum")
                    or override.get("dm_control_task") != expected_task
                    or override.get("dm_control_camera_id") != 0
                    or override.get("dm_control_camera_crop_zoom") != expected_crop
                    or override.get("observation_history_frames") != 2
                    or override.get("dm_control_action_repeat") != expected_repeat):
                raise ValueError(f"{experiment_id}: invalid dm_control visual protocol")
            training_override = override.get("training_override", {})
            expected_training_fields = {
                    "steps", "context_count_sampling",
                    "checkpoint_selection_metric", "validation_query_pairing",
            }
            if (set(training_override) != expected_training_fields
                    or training_override["steps"] != 80000
                    or training_override["context_count_sampling"] != "registered"
                    or training_override["validation_query_pairing"]
                    != "identical_across_k"
                    or training_override["checkpoint_selection_metric"]
                    != public["checkpoint_selection_metric"]):
                raise ValueError(f"{experiment_id}: invalid dm_control training protocol")
            query_segments = override.get("query_random_start_segments", 0)
            if query_segments != 0:
                raise ValueError(f"{experiment_id}: dm_control queries use one trajectory")
            for rule in [*override["source_rules"], *override["development_rules"]]:
                dm_control_rule_from_name(rule)
    if "isoflop_scaling" in payload:
        validate_isoflop_config(payload["isoflop_scaling"])
    if "release_adaptation_protocol" in payload:
        protocol=payload["release_adaptation_protocol"]
        if payload.get("baseline_screening") or not isinstance(protocol,dict):
            raise ValueError("ambiguous released adaptation protocol")
        for key in ["seed","methods","sentinels","confirmation_conditions",
                    "source_validation_selection","confirmation_source_validation_selection",
                    "adaptation_selector_sha256s","retrospective_replays"]:
            if key not in protocol:raise ValueError("incomplete released adaptation protocol:"+key)
        if not {"B4","B5"}<=set(protocol["methods"]):
            raise ValueError("missing named adaptation methods")
        payload["baseline_screening"]=protocol
    return payload


def baseline_comparison_spec(
    config: dict, method_id: str, sentinel_id: str,
) -> dict:
    """Resolve one preregistered development-only baseline comparison."""
    screening = config.get("baseline_screening", {})
    if method_id not in ("MAIN", "B2", "B3"):
        raise ValueError("only registered frozen neural baselines use this runner")
    sentinel = screening.get("sentinels", {}).get(sentinel_id)
    if sentinel is None or (
        method_id != "MAIN"
        and method_id not in sentinel.get("baseline_sources", {})
    ):
        raise ValueError("unregistered baseline method/sentinel comparison")
    return {
        "classification": screening["classification"],
        "method_id": method_id,
        "sentinel_id": sentinel_id,
        "seed": screening["seed"],
        "context_counts": list(screening["context_counts"]),
        "source_experiment": (
            sentinel["main_source"] if method_id == "MAIN"
            else sentinel["baseline_sources"][method_id]
        ),
        "target_experiment": sentinel["target_experiment"],
    }


def baseline_confirmation_spec(
    config: dict, method_id: str, sentinel_id: str, seed: int,
) -> dict:
    """Expand a registered baseline screen to the full development grid."""
    if method_id not in ("MAIN", "B3"):
        raise ValueError("only registered frozen neural methods are confirmed")
    screening = config.get("baseline_screening", {})
    condition = screening.get("confirmation_conditions", {}).get(sentinel_id)
    if condition is None or (
        method_id == "B3" and method_id not in condition["baseline_sources"]
    ):
        raise ValueError("unregistered baseline confirmation condition")
    if seed not in config["training"]["seeds"]:
        raise ValueError("baseline confirmation seed is not registered")
    return {
        "classification": "development-only multi-seed baseline confirmation",
        "method_id": method_id,
        "sentinel_id": sentinel_id,
        "phase": "confirmation",
        "seed": seed,
        "context_counts": list(config["training"]["context_counts"]),
        "source_experiment": (
            condition["main_source"] if method_id == "MAIN"
            else condition["baseline_sources"][method_id]
        ),
        "target_experiment": condition["target_experiment"],
        "include_online": True,
    }


def adaptation_selection_spec(
    config: dict, payload: dict, method_id: str, sentinel_id: str,
    provenance_paths: dict[str, Path] | None = None,
    confirmation_seed: int | None = None,
) -> dict:
    """Validate and return one source-validation-selected B4/B5 setting."""
    if method_id not in ("B4", "B5"):
        raise ValueError("explicit adaptation selection requires B4 or B5")
    confirmation = confirmation_seed is not None
    schema = (
        "world-model-icl-source-validation-adaptation-confirmation-selection-v3"
        if confirmation else
        "world-model-icl-source-validation-adaptation-selection-v1"
    )
    classification = (
        "source-validation-only full-K baseline confirmation selection"
        if confirmation else "source-validation-only baseline selection"
    )
    protocol_key = (
        "confirmation_source_validation_selection"
        if confirmation else "source_validation_selection"
    )
    protocol = config["baseline_screening"][protocol_key]
    comparison = (
        baseline_confirmation_spec(
            config, "MAIN", sentinel_id, config["baseline_screening"]["seed"],
        ) if confirmation else
        baseline_comparison_spec(config, "MAIN", sentinel_id)
    )
    if (payload.get("schema") != schema
            or payload.get("classification") != classification
            or payload.get("method_id") != method_id
            or payload.get("sentinel_id") != sentinel_id
            or payload.get("source_experiment")
            != comparison["source_experiment"]
            or payload.get("target_experiment")
            != comparison["target_experiment"]
            or payload.get("seed") != comparison["seed"]
            or payload.get("selection_protocol") != protocol
            or payload.get("target_or_development_data_used") is not False):
        raise ValueError("adaptation selection violates the registered protocol")
    method = config["baseline_screening"]["methods"][method_id]
    selected_with_metric = dict(payload.get("selected", {}))
    selected = dict(selected_with_metric)
    selected.pop("mean_next_latent_mse", None)
    if not confirmation:
        if method_id == "B4":
            valid = (
                set(selected) == {"learning_rate", "gradient_steps"}
                and selected["learning_rate"]
                in method["learning_rate_candidates"]
                and selected["gradient_steps"]
                in method["gradient_step_candidates"]
            )
        else:
            valid = (
                set(selected) == {"regularization"}
                and selected["regularization"]
                in method["regularization_candidates"]
            )
        if not valid:
            raise ValueError(
                "selected adaptation hyperparameters are unregistered"
            )
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("adaptation selection is missing candidate results")
    if method_id == "B4":
        expected_candidates = {
            (float(rate), int(steps))
            for steps in method["gradient_step_candidates"]
            for rate in method["learning_rate_candidates"]
        }
        observed_candidates = {
            (row.get("learning_rate"), row.get("gradient_steps"))
            for row in candidates if isinstance(row, dict)
        }
        candidate_keys = {
            "learning_rate", "gradient_steps", "status",
            "mean_next_latent_mse", "by_k",
        }
        tie_break = lambda row: (
            row["mean_next_latent_mse"], row["gradient_steps"],
            row["learning_rate"],
        )
    else:
        expected_candidates = {
            (float(regularization),)
            for regularization in method["regularization_candidates"]
        }
        observed_candidates = {
            (row.get("regularization"),)
            for row in candidates if isinstance(row, dict)
        }
        candidate_keys = {
            "regularization", "status", "mean_next_latent_mse", "by_k",
        }
        tie_break = lambda row: (
            row["mean_next_latent_mse"], row["regularization"],
        )
    rows_valid = (
        len(candidates) == len(expected_candidates)
        and observed_candidates == expected_candidates
        and all(
            isinstance(row, dict)
            and set(row) == candidate_keys
            and row["status"] in ("ok", "nonfinite")
            and (
                isinstance(row["mean_next_latent_mse"], (int, float))
                and not isinstance(row["mean_next_latent_mse"], bool)
                and np.isfinite(row["mean_next_latent_mse"])
                and row["mean_next_latent_mse"] >= 0
                if row["status"] == "ok"
                else row["mean_next_latent_mse"] is None
            )
            and isinstance(row["by_k"], list)
            and all(isinstance(item, dict) for item in row["by_k"])
            and [item["input_context_records"] for item in row["by_k"]]
            == protocol["context_counts"]
            and all(
                set(item) == {
                    "input_context_records", "mean_next_latent_mse",
                    "latent_values",
                }
                and (
                    isinstance(item["mean_next_latent_mse"], (int, float))
                    and not isinstance(item["mean_next_latent_mse"], bool)
                    and np.isfinite(item["mean_next_latent_mse"])
                    and item["mean_next_latent_mse"] >= 0
                    if item["mean_next_latent_mse"] is not None else True
                )
                and isinstance(item["latent_values"], int)
                and item["latent_values"] > 0
                for item in row["by_k"]
            )
            and (
                row["status"] == "ok"
                or any(item["mean_next_latent_mse"] is None
                       for item in row["by_k"])
            )
            for row in candidates
        )
    )
    if not rows_valid:
        raise ValueError("adaptation candidate sweep is incomplete or invalid")
    hyperparameters_by_context_records = None
    if confirmation:
        observed_schedule = payload.get("selected_by_k")
        if (not isinstance(observed_schedule, list)
                or len(observed_schedule) != len(protocol["context_counts"])):
            raise ValueError("adaptation confirmation schedule is incomplete")
        expected_schedule = []
        hyperparameters_by_context_records = {}
        for index, count in enumerate(protocol["context_counts"]):
            available = []
            for row in candidates:
                metric = row["by_k"][index]["mean_next_latent_mse"]
                if metric is not None:
                    available.append({
                        **{
                            key: value for key, value in row.items()
                            if key not in (
                                "by_k", "status", "mean_next_latent_mse",
                            )
                        },
                        "mean_next_latent_mse": metric,
                    })
            if not available:
                raise ValueError(f"no finite adaptation candidate at K={count}")
            winner = min(available, key=tie_break)
            expected_schedule.append({
                "input_context_records": count, **winner,
            })
            hyperparameters_by_context_records[count] = {
                key: value for key, value in winner.items()
                if key != "mean_next_latent_mse"
            }
        if observed_schedule != expected_schedule:
            raise ValueError(
                "adaptation schedule is not the per-K source winner"
            )
    else:
        winner = min(
            (row for row in candidates if row["status"] == "ok"),
            key=tie_break,
        )
        if selected_with_metric != {
            key: value for key, value in winner.items()
            if key not in ("by_k", "status")
        }:
            raise ValueError(
                "selected adaptation setting is not the source winner"
            )
    if provenance_paths is not None:
        if set(provenance_paths) != {
            "config_sha256", "world_model_sha256",
            "source_validation_sha256", "selector_sha256",
            "adaptation_module_sha256",
        } or any(
            payload.get(field) != file_sha256(path)
            for field, path in provenance_paths.items()
            # Confirmation revalidates every adaptation-relevant field above.
            # Historical selector source is immutable in Git and registered
            # by hash, so later protocol extensions do not invalidate it.
            if not (confirmation_seed is not None and field in {
                "config_sha256", "selector_sha256",
            })
        ):
            raise ValueError("adaptation selection provenance does not match")
        if (confirmation_seed is not None
                and payload.get("selector_sha256") not in config[
                    "baseline_screening"
                ]["adaptation_selector_sha256s"]):
            raise ValueError("unregistered adaptation selector provenance")
    if confirmation_seed is not None:
        comparison = baseline_confirmation_spec(
            config, "MAIN", sentinel_id, confirmation_seed,
        )
        # Explicit fitting is evaluated on the complete offline K grid. Its
        # online protocol would require a separate registered refit schedule.
        comparison["include_online"] = False
    return {
        **comparison, "method_id": method_id,
        **(
            {"hyperparameters_by_context_records":
             hyperparameters_by_context_records}
            if confirmation else {"hyperparameters": selected}
        ),
    }



def retrospective_adaptation_spec(
    config: dict, replay_id: str, selection_path: Path, method_id: str,
    sentinel_id: str, model_manifest: dict, model_path: Path,
    target_experiment_id: str, evaluation_manifest: dict,
    evaluation_split: str, config_path: Path,
) -> dict:
    """Bind an original source-only adaptation selection to a named old target bank.

    This does not create a new final split or change any fitting hyperparameters.
    The complete source provenance and each replay WM/data identity are mandatory.
    """
    spec = config.get("baseline_screening", {}).get(
        "retrospective_replays", {},
    ).get(replay_id)
    if not isinstance(spec, dict) or spec.get("classification") != (
        "registered retrospective adaptation replay"
    ):
        raise ValueError("unregistered retrospective adaptation replay")
    seed = model_manifest.get("seed")
    required_hashes = [spec.get("evaluation_data_sha256"), spec.get("selection_sha256"),
                       spec.get("WM_sha256_by_seed", {}).get(str(seed))]
    if (evaluation_split not in ("development", "final") or any(
            not isinstance(value, str) or len(value) != 64
            or set(value) - set("0123456789abcdef") for value in required_hashes)):
        raise ValueError("retrospective adaptation requires complete SHA256 identities")
    if (method_id != spec.get("method_id")
            or sentinel_id != spec.get("sentinel_id")
            or evaluation_split != spec.get("evaluation_split")
            or target_experiment_id != spec.get("target_experiment")
            or evaluation_manifest.get("dataset_sha256") != spec.get("evaluation_data_sha256")
            or file_sha256(model_path) != spec.get("WM_sha256_by_seed", {}).get(str(seed))
            or file_sha256(selection_path) != spec.get("selection_sha256")):
        raise ValueError("retrospective adaptation identity mismatch")
    from world_model_icl.paths import resolve_recorded_artifact
    payload = json.loads(selection_path.read_text())
    adaptation = adaptation_selection_spec(
        config, payload, method_id, sentinel_id,
        provenance_paths={
            "config_sha256": config_path,
            "world_model_sha256": resolve_recorded_artifact(spec["source_selection_world_model"]),
            "source_validation_sha256": resolve_recorded_artifact(spec["source_validation"]),
            "selector_sha256": resolve_recorded_artifact(spec["selector"]),
            "adaptation_module_sha256": resolve_recorded_artifact(spec["adaptation_module"]),
        },
        confirmation_seed=seed,
    )
    if model_manifest.get("experiment_id") != adaptation["source_experiment"]:
        raise ValueError("retrospective adaptation source mismatch")
    return {
        **adaptation, "target_experiment": target_experiment_id,
        "classification": spec["classification"], "replay_id": replay_id,
        "original_target_experiment": adaptation["target_experiment"],
        "source_only_selection": True, "fresh_confirmation": False,
    }


def evaluation_context_counts(config: dict) -> list[int]:
    """Return the registered primary offline evaluation checkpoints."""
    return list(config.get("evaluation", {}).get(
        "context_counts", config["training"]["context_counts"],
    ))


def evaluation_online_initial_context_counts(
    config: dict,
) -> list[int] | None:
    """Return explicit online initializations, or None for legacy online@0."""
    counts = config.get("evaluation", {}).get("online_initial_context_counts")
    return None if counts is None else list(counts)


def validate_isoflop_config(protocol: dict) -> None:
    """Reject leakage, implicit head inputs, and malformed compute recipes."""
    if protocol["status"] not in ("pending_human_review", "approved"):
        raise ValueError("unknown IsoFLOP review status")
    benchmark = protocol["environment"].get("benchmark", "mechanism_grid")
    grouped_execution = protocol["navigation"].get("grouped_frozen_cross_attention", False)
    if not isinstance(grouped_execution, bool) or (grouped_execution and benchmark not in ("continuous_2d", "dm_control")):
        raise ValueError("grouped frozen cross-attention is a boolean continuous-only execution option")
    parse_rule = {"continuous_2d": continuous_rule_from_name,
                  "dm_control": dm_control_rule_from_name}.get(benchmark, rule_from_name)
    rollout=protocol["navigation"].get("rollout_execution","eager")
    entries=protocol["navigation"].get("rollout_cache_entries")
    if rollout not in ("eager","cuda_graph"):
        raise ValueError("unsupported IsoFLOP rollout execution")
    if entries is not None and (isinstance(entries,bool) or not isinstance(entries,int) or entries<1):
        raise ValueError("IsoFLOP rollout cache entries must be positive integers")
    navigation_policy=protocol.get('continuation',{}).get('navigation',{})
    if navigation_policy.get('dispatch_policy','legacy') not in ('legacy','navigation_feedback'):
        raise ValueError('unknown navigation dispatch policy')
    if navigation_policy.get('evaluation_scope','source_frontier') not in ('source_frontier','all_isoflop_cells'):
        raise ValueError('unknown navigation endpoint scope')
    pending=navigation_policy.get('include_pending_wm_cells',False)
    if not isinstance(pending,bool) or (pending and navigation_policy.get('evaluation_scope')!='all_isoflop_cells'):
        raise ValueError('pending WM cells require an explicit all-mixture DAG')
    if navigation_policy.get('evaluation_scope')=='all_isoflop_cells' and (
            navigation_policy['inference_context_counts']!=[0,64,256] or len(protocol['navigation']['cem_seeds'])!=1):
        raise ValueError('all-mixture navigation requires the three registered K values and one planner seed')
    levels=navigation_policy.get('compute_levels')
    if levels is not None and (not levels or len(set(levels))!=len(levels)
            or any(isinstance(c,bool) or c not in protocol['budgets'] for c in levels)):
        raise ValueError('navigation compute levels must be distinct registered budgets')
    targets = protocol.get('evaluation_targets', {})
    if not isinstance(targets, dict):
        raise ValueError('IsoFLOP evaluation targets must be a registry')
    for identifier, target in targets.items():
        if (not isinstance(identifier, str)
                or re.fullmatch(r'ISOFLOP_(A|B)_EVAL_[A-Z][A-Z0-9]*', identifier) is None
                or not isinstance(target, dict)
                or set(target) - {'base_experiment', 'development_rules', 'evaluation_only', 'dataset_reference','development_tiers','final_map_seed_range'}
                or not {'base_experiment', 'development_rules', 'evaluation_only'} <= set(target)
                or target['base_experiment'] != f"ISOFLOP_{identifier.split('_')[1]}_DATA"
                or target['evaluation_only'] is not True):
            raise ValueError('evaluation targets must preserve their source phase and change only development mechanisms')
        rules = target['development_rules']
        if (not isinstance(rules, list) or not rules
                or any(not isinstance(rule, str) for rule in rules)
                or len(set(rules)) != len(rules)):
            raise ValueError('evaluation rules must be nonempty and distinct')
        phase=identifier.split('_')[1]
        final_range = target.get('final_map_seed_range')
        if final_range is not None:
            if (not isinstance(final_range,list) or len(final_range)!=2
                    or any(type(v) is not int or v<0 for v in final_range)
                    or final_range[0]>final_range[1]
                    or rules!=protocol['phases'][phase]['development_rules']
                    or target.get('dataset_reference') is not None):
                raise ValueError('fresh final maps must preserve the complete declared target distribution')
            occupied=[]
            for entry in protocol['phases'].values():
                occupied.extend(entry['train_seed_blocks'])
                occupied.extend([entry['validation_logical_map_seed_range'],entry['development_map_seed_range']])
            occupied.extend(other['final_map_seed_range'] for name,other in targets.items()
                            if name!=identifier and 'final_map_seed_range' in other)
            if any(not(final_range[1]<lo or hi<final_range[0])for lo,hi in occupied):
                raise ValueError('fresh final map seeds overlap an existing registered split')
        if phase=='A' and any('+' not in rule or not set(rule.split('+')) <= set(protocol['phases']['A']['source_rules']) for rule in rules):
            raise ValueError('composition evaluation requires distinct combinations of source-seen atoms')
        if phase=='B':
            source=protocol['phases']['B'];held=set(source.get('held_out_atoms',[]))
            unchanged_final = final_range is not None and not held
            if (set(rules)&set(source['source_rules']) or (not unchanged_final and (
                    not held or any(held & set(rule.split('+')) for rule in source['source_rules'])
                    or any(not held & set(rule.split('+')) for rule in rules)))):
                raise ValueError('held-factor evaluation requires source-excluded factors in every target')
        tiers=target.get('development_tiers')
        if tiers is not None:
            indices=[]
            if not isinstance(tiers,dict) or not tiers:raise ValueError('evaluation tiers must partition the rules')
            for interval in tiers.values():
                if (not isinstance(interval,list) or len(interval)!=2
                        or any(isinstance(v,bool) or not isinstance(v,int) for v in interval)
                        or not 0<=interval[0]<=interval[1]<len(rules)):
                    raise ValueError('invalid evaluation tier interval')
                indices.extend(range(interval[0],interval[1]+1))
            if sorted(indices)!=list(range(len(rules))):raise ValueError('evaluation tiers must partition the rules')
        for rule in rules:
            parse_rule(rule)
        reference = target.get('dataset_reference')
        if reference is not None and (
                not isinstance(reference, dict)
                or set(reference) != {'experiment_id', 'dataset_sha256'}
                or not isinstance(reference['experiment_id'], str)
                or re.fullmatch(r'ISOFLOP_(A|B)_DATA', reference['experiment_id']) is None
                or not isinstance(reference['dataset_sha256'], str)
                or re.fullmatch(r'[0-9a-f]{64}', reference['dataset_sha256']) is None):
            raise ValueError('reused evaluation arrays require their original identity and exact dataset hash')
    target_by_split = navigation_policy.get('evaluation_target_by_split', {})
    if (not isinstance(target_by_split, dict)
            or set(target_by_split) - {'validation', 'development'}
            or target_by_split.get('validation', 'ISOFLOP_A_DATA') != 'ISOFLOP_A_DATA'
            or any(not isinstance(identifier, str) or identifier not in {'ISOFLOP_A_DATA', *targets}
                   for identifier in target_by_split.values())):
        raise ValueError('navigation evaluation targets must preserve source-validation selection')
    budgets = protocol["budgets"] + protocol["conditional_budgets"]
    if not budgets or any(a <= 0 or a >= b for a, b in zip(budgets, budgets[1:])):
        raise ValueError("IsoFLOP budgets must increase strictly")
    head = protocol["head"]
    continuous = benchmark in ("continuous_2d", "dm_control")
    distance_definition = protocol["navigation"]["distance_definition"]
    if continuous:
        if (distance_definition != "continuous_task_space_distance"
                or protocol["navigation"]["branches"] != ["scalar_cem"]
                or head["supervision"] != {"type": "geodesic"}):
            raise ValueError("continuous scaling supports only the explicitly labelled ICL task-space scalar baseline; exact graph oracles are unavailable")
    elif distance_definition != "mechanism_action_distance":
        raise ValueError("discrete IsoFLOP navigation requires mechanism action distance")
    low, high = protocol["navigation"]["oracle_step_range"]
    if not 1 <= low <= high <= protocol["navigation"]["episode_budget"]:
        raise ValueError("navigation task lengths must fit the real-action budget")
    query_policy=protocol['training']['query_sampling']
    reuse=protocol['training'].get('source_query_reuse')
    if query_policy not in ('topology_interleaved_without_replacement','topology_interleaved_repeated_prefix'):
        raise ValueError("IsoFLOP requires the registered topology-interleaved query prefix")
    if query_policy=='topology_interleaved_repeated_prefix':
        fixed_mg = (benchmark == 'mechanism_grid' and isinstance(reuse, dict)
                    and set(reuse) == {'map_limit', 'epochs', 'prefix_steps'}
                    and type(reuse['prefix_steps']) is int and reuse['prefix_steps'] > 0
                    and protocol['training'].get('learning_rate_schedule') is None
                    and not protocol['training'].get('mechanism_grid_position_auxiliary')
                    and not protocol['training'].get('keydoor_auxiliary')
                    and reuse['map_limit'] == sum(end-start+1 for start,end in
                        protocol['phases']['B']['train_seed_blocks']))
        kd_reuse = (benchmark == 'keydoor' and protocol['training'].get('keydoor_auxiliary')
                    and isinstance(reuse, dict) and set(reuse) == {'map_limit', 'epochs'})
        if (not (fixed_mg or kd_reuse)
                or not isinstance(reuse,dict)
                or any(isinstance(v,bool)or not isinstance(v,int)for v in reuse.values())
                or reuse['map_limit']<1 or not 2<=reuse['epochs']<=16
                or protocol['training'].get('query_batch_order','sequential')!='sequential'
                or protocol['training'].get('query_batch_context_order','step_sequence')!='step_sequence'):
            raise ValueError('repeated source prefix requires explicit KD auxiliary or full-bank MG fixed prefix,and2to16epochs')
    elif reuse is not None:
        raise ValueError('source query reuse must have its explicitly named sampling policy')
    if protocol['training'].get('query_batch_order','sequential')not in ('sequential','prefix_permutation'):
        raise ValueError('unknown source query batch order')
    context_order=protocol['training'].get('query_batch_context_order','step_sequence')
    if context_order not in ('step_sequence','paired_batch'):
        raise ValueError('unknown source batch/context pairing')
    if context_order=='paired_batch'and (
            protocol['training'].get('query_batch_order')!='prefix_permutation'
            or protocol['training'].get('checkpoint_policy')!='budget_endpoint'
            or protocol['training'].get('early_stopping') is not None):
        raise ValueError('paired batch/context order requires complete permuted budget-endpoint training')
    topology_tiles([1], protocol["training"]["topology_tile_size"])
    if protocol["execution"]["maximum_wall_hours"] <= 0:
        raise ValueError("IsoFLOP execution requires a positive time window")
    pilot = protocol["pilot"]
    if (not pilot["budget_indices"] or len(set(pilot["budget_indices"])) != len(pilot["budget_indices"])
            or any(not 0 <= index < len(protocol["budgets"]) for index in pilot["budget_indices"])
            or not 0 <= pilot["seed_index"] < len(protocol["seeds"])):
        raise ValueError("invalid registered single-seed WM pilot")
    if protocol.get("active_stage") == "diagnostic":
        diagnosis = protocol["diagnostic"]
        if (diagnosis["navigation"] or diagnosis["automatic_multi_seed_expansion"]
                or diagnosis["inference_context_counts"] != [0, 64, 256]
                or not 0 <= diagnosis["seed_index"] < len(protocol["seeds"])
                or not diagnosis["widths"] or len(set(diagnosis["widths"])) != len(diagnosis["widths"])
                or any(width not in protocol["widths"] for width in diagnosis["widths"])
                or not diagnosis["budget_indices"]
                or len(set(diagnosis["budget_indices"])) != len(diagnosis["budget_indices"])
                or any(not 0 <= index < len(protocol["budgets"]) for index in diagnosis["budget_indices"])):
            raise ValueError("invalid atomic single-seed capacity diagnostic")
        for cell in diagnosis.get("additional_cells", []):
            if (cell["width"] not in protocol["widths"] or cell["role"] != "matched_data"
                    or not 0 <= cell["budget_index"] < len(protocol["budgets"])
                    or cell["query_records"] < 1 or cell["query_records"] % protocol["training"]["batch_size"]):
                raise ValueError("invalid matched-data diagnostic cell")
        for cell in diagnosis.get("isoflop_cells", []):
            if (cell["width"] not in protocol["widths"]
                    or not 0 <= cell["budget_index"] < len(protocol["budgets"])):
                raise ValueError("invalid explicit IsoFLOP cell")
        if "query_extension" in diagnosis:
            base = protocol["environment"]["query_records"]
            larger = protocol["environment"]["train_query_records"]
            if (larger <= base or larger % base or protocol["training"]["query_tile_records"] != base
                    or diagnosis["query_extension"]["prefix_records"] != base):
                raise ValueError("query extension must preserve complete original query sweeps")
    if 'training_context_count_sampling' in head:
        raise ValueError('head config must use context_count_sampling;training_context_count_sampling is an output manifest field')
    if head.get('context_count_sampling','registered')not in {'registered','uniform_integer','endpoints'}:
        raise ValueError('invalid head context_count_sampling policy')
    grouped_source_scalar_ablation = (
        not continuous and protocol['environment'].get('benchmark')=='keydoor'
        and head.get('development_ablation')=='KD_source_all_action_scalar_v1'
        and head.get('supervision')=={'type':'mechanism_grouped_value'}
        and head.get('head_output','independent_scalar')=='independent_scalar'
        and not any(head.get(name,0)for name in [
            'grouped_action_order_weight','pairwise_order_weight','bellman_consistency_weight',
            'underestimation_weight','grouped_action_focal_gamma'])
    )
    scalar_objective_name = head.get('development_ablation')
    rank_weight = head.get('grouped_action_order_weight', 0.0)
    rank_temperature = head.get('grouped_action_temperature', 1.0)
    underestimate_weight = head.get('underestimation_weight', 1.0)
    def finite_number(value):
        return not isinstance(value, bool) and isinstance(value, (int, float)) and np.isfinite(value)
    objective_keydoor_scalar_ablation = (
        not continuous and protocol['environment'].get('benchmark') == 'keydoor'
        and head.get('supervision') == {'type': 'mechanism_grouped_value'}
        and head.get('head_output', 'independent_scalar') == 'independent_scalar'
        and not any(head.get(name, 0) for name in [
            'pairwise_order_weight', 'bellman_consistency_weight', 'grouped_action_focal_gamma'])
        and (
            scalar_objective_name == 'KD_source_action_order_scalar_v1'
            and finite_number(rank_weight) and 0 < rank_weight <= 10
            and finite_number(rank_temperature) and 0 < rank_temperature <= 1
            and underestimate_weight == 1.0
            or scalar_objective_name == 'KD_source_underestimation_scalar_v1'
            and rank_weight == 0 and rank_temperature == 1.0
            and finite_number(underestimate_weight) and 1 < underestimate_weight <= 16
        )
    )
    bellman_keydoor_scalar_ablation = (
        not continuous and protocol['environment'].get('benchmark')=='keydoor'
        and head.get('development_ablation')in {
            'KD_source_value_bellman_v1','KD_source_prefix_bellman_v1'}
        and head.get('supervision')=={'type':'mechanism_grouped_value'}
        and head.get('head_output','independent_scalar')=='independent_scalar'
        and finite_number(head.get('bellman_consistency_weight'))
        and 0<float(head['bellman_consistency_weight'])<=10
        and not any(head.get(name,0)for name in [
            'grouped_action_order_weight','pairwise_order_weight','grouped_action_focal_gamma'])
        and head.get('underestimation_weight',1.)==1.
        and (head.get('development_ablation')=='KD_source_value_bellman_v1'
             and not head.get('imagined_prefix_horizons')
             or head.get('development_ablation')=='KD_source_prefix_bellman_v1'
             and head.get('imagined_prefix_horizons')==[0,1,3])
    )
    static_keydoor_scalar_ablation = (
        not continuous and protocol['environment'].get('benchmark')=='keydoor'
        and head.get('development_ablation')=='KD_static_geometry_scalar_v1'
        and head.get('supervision')=={'type':'keydoor_static_geodesic'}
        and head.get('head_output','independent_scalar')=='independent_scalar'
        and not any(head.get(name,0)for name in [
            'grouped_action_order_weight','pairwise_order_weight','bellman_consistency_weight',
            'underestimation_weight','grouped_action_focal_gamma'])
    )
    parameter_free_goal_names = {
        'keydoor': 'KD_parameter_free_latent_goal_v1',
        'mechanism_grid': 'MG_parameter_free_latent_goal_v1',
    }
    parameter_free_goal_ablation = (
        not continuous and protocol['environment'].get('benchmark') in parameter_free_goal_names
        and head.get('development_ablation') == parameter_free_goal_names[protocol['environment']['benchmark']]
        and head.get('supervision') == {'type': 'latent_l2'}
        and head.get('head_output', 'independent_scalar') == 'independent_scalar'
        and not any(head.get(name, 0) for name in [
            'grouped_action_order_weight', 'pairwise_order_weight',
            'bellman_consistency_weight', 'grouped_action_focal_gamma'])
        and head.get('underestimation_weight', 1.0) == 1.0
    )
    if (head["context_conditioning"] != "none"
            or head["transition_conditioning"] != "none"
            or head["successor_representation"] != "observation_latent"
            or (head["supervision"] != {"type": "geodesic" if continuous else "mechanism_action_distance"}
                and not grouped_source_scalar_ablation and not static_keydoor_scalar_ablation
                and not objective_keydoor_scalar_ablation
                and not bellman_keydoor_scalar_ablation
                and not parameter_free_goal_ablation)):
        raise ValueError("strict IsoFLOP heads require two public latents and mechanism labels only as targets")
    for phase, entry in protocol["phases"].items():
        if entry.get("training_seed_block_policy", "budget_extensions") not in ("budget_extensions", "shared_bank"):
            raise ValueError("unknown IsoFLOP training seed block policy")
        rules = entry["source_rules"]
        targets = entry["development_rules"]
        policy=entry.get('evaluation_rule_policy','held_out_rules')
        if policy not in ['held_out_rules','same_parameters_new_topologies']:
            raise ValueError('unknown IsoFLOP rule evaluation policy')
        if policy=='same_parameters_new_topologies':
            mechanism=entry.get('single_mechanism')
            if (not mechanism or not rules or rules!=targets
                    or any('+' in rule or rule.split('_')[0]!=mechanism for rule in rules)):
                raise ValueError('same-parameter scaling requires exactly one mechanism and identical source/test rules')
        if (len(set(rules)) != len(rules) or len(set(targets)) != len(targets)
                or policy=='held_out_rules' and set(rules) & set(targets)):
            raise ValueError("IsoFLOP source and held-out rules must be disjoint")
        held_atoms = entry.get("held_out_atoms")
        if held_atoms is not None:
            if (policy != "held_out_rules" or not isinstance(held_atoms, list)
                    or not held_atoms or len(set(held_atoms)) != len(held_atoms)
                    or any(not isinstance(atom, str) or "+" in atom for atom in held_atoms)):
                raise ValueError("parameter holdout requires distinct atomic factors")
            for atom in held_atoms:
                parse_rule(atom)
            held = set(held_atoms)
            if (any(held & set(rule.split("+")) for rule in rules)
                    or any(not held & set(rule.split("+")) for rule in targets)):
                raise ValueError("held-out parameter leaks through a source rule or target lacks it")
        if phase == "A" and any("+" in rule for rule in rules + targets):
            raise ValueError("phase A must contain only atomic rules")
        seen = set()
        blocks = entry["train_seed_blocks"] + [
            entry["validation_logical_map_seed_range"], entry["development_map_seed_range"],
        ]
        for start, stop in blocks:
            values = set(range(start, stop + 1))
            if start > stop or values & seen:
                raise ValueError("IsoFLOP training extensions overlap validation/development seeds")
            seen.update(values)
        for rule in rules + targets:
            parse_rule(rule)
    for recipe in protocol["widths"].values():
        costs = recipe["training_flops_by_k"]
        if not 0 < costs["0"] < costs["128"] < costs["256"]:
            raise ValueError("invalid measured IsoFLOP training cost")


def isoflop_experiment_spec(config: dict, experiment_id: str) -> dict:
    """Expand the one canonical, reviewable IsoFLOP factor grid."""
    protocol = config["isoflop_scaling"]
    target = protocol.get('evaluation_targets', {}).get(experiment_id)
    if target is not None:
        base = isoflop_experiment_spec(config, target['base_experiment'])
        return {
            **base, 'development_rules': list(target['development_rules']),
            'development_tiers': target.get('development_tiers',{'held_out_rules': [0, len(target['development_rules']) - 1]}),
            **({'final_map_seed_range':list(target['final_map_seed_range']),
                'setting_role':'prospective frozen-WM fresh-map confirmation'}
               if 'final_map_seed_range' in target else {}),
        }
    match = re.fullmatch(
        r"ISOFLOP_(A|B|SMOKE)_([A-Z][A-Z0-9]*)(?:_C([0-9]+))?(?:_(SCALAR|FIELD))?",
        experiment_id,
    )
    if match is None:
        raise ValueError(f"unregistered IsoFLOP identifier {experiment_id!r}")
    phase, width, budget_index, head_kind = match.groups()
    if width != "DATA" and width not in protocol["widths"]:
        raise ValueError(f"unregistered IsoFLOP model width {width!r}")
    smoke = phase == "SMOKE"
    smoke_spec = protocol["smoke"]
    phase_spec = dict(protocol["phases"][smoke_spec["source_phase"] if smoke else phase])
    if smoke:
        phase_spec.update({key: smoke_spec[key] for key in (
            "train_seed_blocks", "validation_logical_map_seed_range",
            "development_map_seed_range",
        )})
    if width == "DATA":
        width = smoke_spec["width"]
    elif not smoke and budget_index is None:
        raise ValueError("IsoFLOP model cell requires a budget index")
    recipe = protocol["widths"][width]
    budgets = protocol["budgets"] + protocol["conditional_budgets"]
    index = int(budget_index or 0)
    if index >= len(budgets):
        raise ValueError("unregistered IsoFLOP budget")
    initial_count = len(protocol["budgets"])
    registered_blocks = phase_spec.pop("train_seed_blocks")
    blocks = (registered_blocks if phase_spec.get("training_seed_block_policy") == "shared_bank"
              else registered_blocks[:1 + max(0, index - initial_count + 1)])
    environment = dict(protocol["environment"])
    if smoke:
        environment.update({key: smoke_spec[key] for key in (
            "context_capacity", "context_random_start_segments", "query_records",
        )})
        environment.pop("train_query_records", None)
    training = {
        **protocol["training"], "seeds": protocol["seeds"],
        "execution_policy": dict(protocol["execution"]),
        "learning_rate": recipe["learning_rate"],
        "context_counts": list(protocol.get("training_context_counts", [0, 64, environment["context_capacity"]])),
        "steps": max(1, int(budgets[index] / recipe["training_flops_by_k"]["128"])),
        "compute_budget": {
            "target_flops": None if smoke else budgets[index],
            "by_k": recipe["training_flops_by_k"],
            "tolerance": protocol["training"]["flop_match_tolerance"],
        },
    }
    if smoke:
        training.update(
            steps=smoke_spec["steps"], context_counts=sorted({
                0, min(64, environment["context_capacity"]), environment["context_capacity"],
            }),
            validation_interval_steps=smoke_spec.get("validation_interval_steps", smoke_spec["steps"]),
            validation_batches_per_k=1,
        )
    head = dict(protocol["head"])
    rules = len(phase_spec["source_rules"])
    train_environment_limit = min(head.pop("train_topologies"), sum(
        end - start + 1 for start, end in blocks
    )) * rules
    validation_environment_limit = min(head.pop("validation_topologies"),
        len(logical_seeds_for_split(phase_spec, 'validation'))) * rules
    head["train_environments"] = min(head.get("train_environments", train_environment_limit), train_environment_limit)
    head["validation_environments"] = min(head.get("validation_environments", validation_environment_limit), validation_environment_limit)
    head.setdefault("training_context_counts", [environment["context_capacity"]])
    head.setdefault("validation_context_counts", [environment["context_capacity"]])
    if head_kind == "FIELD":
        head["head_output"] = "global_distance_field"
    if smoke:
        head.update(
            steps=smoke_spec["head_steps"],
            hidden_dim=smoke_spec["head_hidden_dim"],
            validation_interval_steps=smoke_spec["head_steps"],
            validation_batches_per_k=smoke_spec["head_validation_batches_per_k"],
            training_context_counts=[environment["context_capacity"]],
            validation_context_counts=[environment["context_capacity"]],
        )
    navigation = protocol["navigation"]
    return {
        **environment, **phase_spec,
        "setting_role": phase_spec.get("setting_role") or ("single-mechanism scaling;identical parameters on disjoint new topologies"
                         if phase_spec.get('evaluation_rule_policy')=='same_parameters_new_topologies'
                         else "development-only registered IsoFLOP single/composition extrapolation"),
        "train_logical_map_seed_range": blocks[0],
        "train_logical_map_seed_blocks": blocks,
        "development_tiers": {('same_parameters_new_topologies' if phase_spec.get('evaluation_rule_policy')=='same_parameters_new_topologies'
                               else 'held_out_rules'): [0, len(phase_spec["development_rules"]) - 1]},
        "model_override": {**protocol.get("model_defaults", {}), **recipe["model"]}, "training_override": training,
        "distance_head_override": head,
        "planner_override": {
            key: (smoke_spec["navigation_episode_budget"] if smoke and key == "episode_budget" else navigation[key])
            for key in ("horizon", "population", "iterations", "elites", "distribution_smoothing",
                        "categorical_pseudocount", "sample_final_action", "trajectory_cost_mode", "trajectory_discount", "episode_budget")
        } | {key:navigation[key] for key in ("rollout_execution","rollout_cache_entries", "type", "initial_std", "minimum_std", "continuous_final_action_selection", "minimum_distance_weight", "grouped_frozen_cross_attention") if key in navigation},
        "navigation_task_override": {"oracle_step_range": navigation["oracle_step_range"]} | {key:navigation[key] for key in ("episode_horizon", "enforce_oracle_step_range") if key in navigation},
    }


def navigation_evaluation_experiment(config: dict, split: str, phase: str | None = None) -> str:
    """Resolve evaluation distribution without changing the WM or source head."""
    if split not in ('validation', 'development'):
        raise ValueError('navigation requires a validation or development split')
    policy = config['isoflop_scaling'].get('continuation', {}).get('navigation', {})
    phase = policy.get('phase', 'A') if phase is None else phase
    return (policy.get('evaluation_target_by_split', {}).get(split, f'ISOFLOP_{phase}_DATA')
            if phase == 'A' else f'ISOFLOP_{phase}_DATA')


def registered_experiment_spec(config: dict, experiment_id: str) -> dict:
    """Resolve a condition or a study that changes one registered factor."""
    if experiment_id.startswith("ISOFLOP_"):
        return isoflop_experiment_spec(config, experiment_id)
    if experiment_id in config["experiments"]:
        return config["experiments"][experiment_id]
    if experiment_id in config.get("model_studies", {}):
        study = config["model_studies"][experiment_id]
        base = registered_experiment_spec(config, study["base_experiment"])
        return {**base, "model_override": {
            **base.get("model_override", {}),
            **{key: value for key, value in study.items() if key != "base_experiment"},
        }}
    if experiment_id in config.get("training_studies", {}):
        study = config["training_studies"][experiment_id]
        base = registered_experiment_spec(config, study["base_experiment"])
        return {**base, "training_override": {
            **base.get("training_override", {}),
            **{key: value for key, value in study.items() if key != "base_experiment"},
        }}
    if experiment_id in config.get("planner_studies", {}):
        study = config["planner_studies"][experiment_id]
        base = registered_experiment_spec(config, study["base_experiment"])
        return {**base, "planner_override": {
            **base.get("planner_override", {}),
            **{key: value for key, value in study.items() if key != "base_experiment"},
        }}
    if experiment_id in config.get("head_studies", {}):
        study = config["head_studies"][experiment_id]
        base = registered_experiment_spec(config, study["base_experiment"])
        return {**base, "distance_head_override": {
            **base.get("distance_head_override", {}),
            **{key: value for key, value in study.items() if key != "base_experiment"},
        }}
    if experiment_id in config.get("navigation_studies", {}):
        study = config["navigation_studies"][experiment_id]
        base = registered_experiment_spec(config, study["base_experiment"])
        return {**base, "navigation_task_override": {
            **base.get("navigation_task_override", {}),
            "oracle_step_range": study["oracle_step_range"],
        }}
    if experiment_id in config.get("context_sampling_studies", {}):
        study = config["context_sampling_studies"][experiment_id]
        base = registered_experiment_spec(config, study["base_experiment"])
        return {**base, "context_random_start_segments": study["context_random_start_segments"]}
    if experiment_id in config.get("final_evaluation_studies", {}):
        study = config["final_evaluation_studies"][experiment_id]
        base = registered_experiment_spec(config, study["base_experiment"])
        if study.get("evaluation_rule_source") == "source_rules":
            source_rules = list(base["source_rules"])
            return {
                **base,
                "evaluation_rule_source": "source_rules",
                "development_rules": source_rules,
                "development_tiers": {
                    "seen_source_rule": [0, len(source_rules) - 1],
                },
                "final_map_seed_range": study["final_map_seed_range"],
            }
        return {**base, "final_map_seed_range": study["final_map_seed_range"]}
    raise ValueError(f"unregistered experiment {experiment_id!r}")


def head_data_source_experiment(config: dict, experiment_id: str) -> str:
    """Resolve immutable source arrays for a head-only study chain."""
    if experiment_id.startswith("ISOFLOP_"):
        return re.sub(r"_(SCALAR|FIELD)$", "", experiment_id)
    visited = set()
    while experiment_id in config.get("head_studies", {}):
        if experiment_id in visited:
            raise ValueError("cyclic distance-head study")
        visited.add(experiment_id)
        experiment_id = config["head_studies"][experiment_id]["base_experiment"]
    return experiment_id


def head_training_data_experiment(config: dict, experiment_id: str) -> str:
    """Resolve independently registered source arrays used to fit a head.

    A head-only study may broaden source mechanism coverage while retaining the
    exact frozen world-model checkpoint.  The nearest override in a chained
    study wins; absent an override, legacy behavior is unchanged.
    """
    if experiment_id.startswith("ISOFLOP_"):
        return head_data_source_experiment(config, experiment_id)
    visited = set()
    while experiment_id in config.get("head_studies", {}):
        if experiment_id in visited:
            raise ValueError("cyclic distance-head study")
        visited.add(experiment_id)
        study = config["head_studies"][experiment_id]
        if "training_data_experiment" in study:
            return study["training_data_experiment"]
        experiment_id = study["base_experiment"]
    return experiment_id


def head_validation_data_experiment(config: dict, experiment_id: str) -> str:
    """Resolve an explicitly registered head-validation source independently.

    The nearest validation override wins. Without one, use the head-training
    source exactly as before, including its nearest training-source override.
    """
    original = experiment_id
    visited = set()
    while experiment_id in config.get("head_studies", {}):
        if experiment_id in visited:
            raise ValueError("cyclic distance-head study")
        visited.add(experiment_id)
        study = config["head_studies"][experiment_id]
        if "validation_data_experiment" in study:
            return study["validation_data_experiment"]
        experiment_id = study["base_experiment"]
    return head_training_data_experiment(config, original)


def world_model_data_source_experiment(config: dict, experiment_id: str) -> str:
    """Resolve base arrays for a model or training study without copying data."""
    if experiment_id.startswith("ISOFLOP_"):
        phase = experiment_id.split("_")[1]
        match = re.search(r"_C(\d+)", experiment_id)
        extension = (f"_C{match.group(1)}" if match is not None
                     and int(match.group(1)) >= len(config["isoflop_scaling"]["budgets"]) else "")
        return f"ISOFLOP_{phase}_DATA{extension}"
    visited = set()
    while True:
        if experiment_id in visited:
            raise ValueError("cyclic model/training data study")
        visited.add(experiment_id)
        for namespace in ("model_studies", "training_studies"):
            study = config.get(namespace, {}).get(experiment_id)
            if study is not None:
                experiment_id = study["base_experiment"]
                break
        else:
            return experiment_id


def evaluation_data_source_experiment(config: dict, experiment_id: str) -> str:
    """Resolve the dataset behind head, planner, or navigation-only studies."""
    target = config.get('isoflop_scaling', {}).get('evaluation_targets', {}).get(experiment_id)
    if target is not None:
        return target.get('dataset_reference', {}).get('experiment_id', experiment_id)
    if experiment_id.startswith("ISOFLOP_"):
        return f"ISOFLOP_{experiment_id.split('_')[1]}_DATA"
    visited = set()
    while True:
        if experiment_id in visited:
            raise ValueError("cyclic evaluation-only study")
        visited.add(experiment_id)
        for namespace in ("head_studies", "planner_studies", "navigation_studies",
                          "model_studies", "training_studies"):
            study = config.get(namespace, {}).get(experiment_id)
            if study is not None:
                experiment_id = study["base_experiment"]
                break
        else:
            return experiment_id


def evaluation_dataset_owner_matches(config: dict, experiment_id: str, manifest: dict) -> bool:
    """Accept source-study-owned arrays only with explicit identical data scopes.

    Final evaluation IDs keep their separate ownership. This does not alias
    model weights, head weights, or datasets with different data settings.
    """
    expected = evaluation_data_source_experiment(config, experiment_id)
    owner = manifest.get("experiment_id", "M0")
    if owner == expected:
        return True
    if not isinstance(owner, str):
        return False
    try:
        scope = data_setting_sha256(config, experiment_id)
        return (
            manifest.get("data_setting_sha256") == scope
            and evaluation_data_source_experiment(config, owner) == expected
            and data_setting_sha256(config, owner) == scope
        )
    except (KeyError, ValueError):
        return False


def experiment_data_spec(config: dict, experiment_id: str) -> dict:
    """Resolve one registered data split without script-local rule lists."""
    if experiment_id == "M0":
        return config["data"]
    overrides = dict(registered_experiment_spec(config, experiment_id))
    suite_name = overrides.pop("target_suite", None)
    overrides.pop("model_override", None)
    overrides.pop("training_override", None)
    overrides.pop("distance_head_override", None)
    overrides.pop("planner_override", None)
    overrides.pop("navigation_task_override", None)
    suite = {}
    if suite_name is not None:
        suite = {
            key: value for key, value in config["target_suites"][suite_name].items()
            if key not in (
                "model_override", "training_override",
                "distance_head_override", "planner_override",
                "navigation_task_override",
            )
        }
    return {**config["data"], **suite, **overrides}


def experiment_model_spec(config: dict, experiment_id: str) -> dict:
    if experiment_id == "M0":
        return config["model"]
    registered = registered_experiment_spec(config, experiment_id)
    return {
        **config["model"],
        **registered.get("model_override", {}),
    }


def experiment_training_spec(config: dict, experiment_id: str) -> dict:
    if experiment_id == "M0":
        return config["training"]
    registered = registered_experiment_spec(config, experiment_id)
    resolved = {
        **config["training"],
        **registered.get("training_override", {}),
    }
    override = registered.get("training_override", {})
    if "sigreg_weight" in override:
        weight = float(resolved["sigreg_weight"])
        components = ["next-latent MSE"]
        if weight:
            components.append(f"{weight:g} SIGReg")
        auxiliary = resolved.get("keydoor_auxiliary")
        if auxiliary is not None:
            components.append(
                f"{float(auxiliary['weight']):g} public-successor-state CE"
            )
        resolved["loss"] = " + ".join(components)
    rollout_horizon = int(resolved.get("rollout_horizon", 1))
    if rollout_horizon > 1:
        rollout_discount = float(resolved.get("rollout_discount", 1.0))
        if rollout_discount == 1.0:
            resolved["loss"] = (
                f"{rollout_horizon}-step recursive next-latent MSE + "
                f"{float(resolved['sigreg_weight']):g} SIGReg"
            )
        else:
            resolved["loss"] = (
                f"{rollout_horizon}-step recursive next-latent MSE "
                f"[discounted({rollout_discount:g})] + "
                f"{float(resolved['sigreg_weight']):g} SIGReg"
            )
        if resolved.get('keydoor_auxiliary') is not None:
            resolved['loss'] += (f" + {float(resolved['keydoor_auxiliary']['weight']):g} "
                                 'public-successor-state CE [mean over rollout depths]')
    if resolved.get("prediction_target_gradient", "joint") == "stop":
        resolved["loss"] = resolved["loss"].replace(
            "next-latent MSE", "next-latent MSE [stop-gradient targets]",
        )
    prediction_sigreg_weight = float(
        resolved.get("prediction_sigreg_weight", 0.0)
    )
    if prediction_sigreg_weight:
        resolved["loss"] += (
            f" + {prediction_sigreg_weight:g} prediction SIGReg"
        )
    position_auxiliary = resolved.get("mechanism_grid_position_auxiliary")
    if position_auxiliary is not None:
        resolved["loss"] += (
            f" + {float(position_auxiliary['weight']):g} "
            "public-successor-position CE"
        )
    return resolved


def allowed_training_seeds(config: dict, training: dict) -> list[int]:
    """Return every registered development or final-confirmation model seed."""
    return sorted({
        *map(int, training["seeds"]),
        *map(int, config.get("final_v2_protocol", {}).get("seeds", [])),
        *map(int, config.get("release_training_seeds", [])),
    })


def sample_training_context_count(
    training: dict, rng: np.random.Generator, size: int | None = None,
) -> int | np.ndarray:
    """Sample a whole-record count; validation and evaluation use registered K."""
    counts = np.asarray(training["context_counts"], dtype=np.int64)
    policy = training.get("context_count_sampling", "registered")
    if policy == "registered":
        sampled = rng.choice(counts, size=size)
    elif policy == "uniform_integer":
        sampled = rng.integers(int(counts.min()), int(counts.max()) + 1, size=size)
    elif policy == "endpoints":
        sampled = rng.choice(counts[[0, -1]], size=size)
    else:
        raise ValueError("unsupported training context-count sampling")
    return int(sampled) if size is None else sampled


def permute_action_vocabulary_per_task_group(
    batch: tuple[torch.Tensor, ...], rng: np.random.Generator,
    num_actions: int,
) -> tuple[torch.Tensor, ...]:
    """Randomly rename public action IDs consistently within each task group.

    This is a training-only categorical-label augmentation.  It changes no
    observation or successor and exposes no environment metadata.  Query and
    context actions from one sampled task receive the same bijection.
    """
    if len(batch) != 6:
        raise ValueError("transition batch must contain six public tensors")
    current, action, successor, context_current, context_action, context_successor = batch
    groups = context_action.shape[0]
    if (num_actions < 2 or action.ndim != 1 or context_action.ndim != 2
            or groups < 1 or action.shape[0] % groups):
        raise ValueError("invalid grouped action batch for vocabulary permutation")
    if bool(((action < 0) | (action >= num_actions)).any()) or bool(
        ((context_action < 0) | (context_action >= num_actions)).any()
    ):
        raise ValueError("action is outside the public vocabulary")
    permutations = torch.as_tensor(
        np.stack([rng.permutation(num_actions) for _ in range(groups)]),
        dtype=action.dtype, device=action.device,
    )
    per_group = action.shape[0] // groups
    query_permutations = permutations.repeat_interleave(per_group, dim=0)
    permuted_action = query_permutations.gather(1, action[:, None]).squeeze(1)
    permuted_context_action = permutations.gather(1, context_action)
    return (
        current, permuted_action, successor,
        context_current, permuted_context_action, context_successor,
    )




def experiment_distance_head_spec(
    config: dict, experiment_id: str,
) -> dict:
    """Resolve the one scalar-head specification for an experiment."""
    experiment = registered_experiment_spec(config, experiment_id) if experiment_id != "M0" else {}
    resolved = {
        **config["distance_head"],
        **experiment.get("distance_head_override", {}),
    }
    if resolved.get("pairwise_order_weight", 0.0):
        resolved["loss"] = (
            "scalar SmoothL1 + "
            f"{float(resolved['pairwise_order_weight']):g} "
            "pairwise distance-order margin"
        )
    supervision_type = resolved.get("supervision", {}).get("type", "geodesic")
    if resolved.get("head_output") == "global_distance_field":
        if (resolved.get("context_conditioning", "none") != "none"
                or supervision_type != "mechanism_action_distance"):
            raise ValueError("global field uses two public latents and source mechanism labels")
        resolved["head_id"] = "global_successor_goal_distance_field_v1"
        resolved["input"] = "frozen WM predicted successor latent and frozen-encoded public goal observation latent"
        resolved["output"] = "learned global mechanism-action distance field with learned successor-location readout"
        resolved["loss"] = "source dense field SmoothL1 plus registered source-only public-position cross entropy"
    if supervision_type == "temporal_distance":
        resolved["loss"] = "source trajectory temporal-distance SmoothL1"
    elif supervision_type == "binary_temporal_contrast":
        resolved["loss"] = "source future/random-frame temporal contrast binary cross entropy"
    elif (supervision_type == "mechanism_action_distance"
          and resolved.get("head_output") != "global_distance_field"):
        resolved["loss"] = "source mechanism minimum-action-distance SmoothL1"
        resolved["output"] = (
            "one nonnegative normalized source successor-to-goal "
            "minimum real-action distance scalar"
        )
    elif supervision_type == "geodesic_mechanism_reachable":
        resolved["loss"] = "source static-map geodesic SmoothL1 on identical mechanism-reachable goal samples"
        resolved["output"] = "one nonnegative normalized static-map shortest distance;mechanism-reachable goal sampling only"
    elif supervision_type == "keydoor_static_geodesic":
        resolved["loss"] = "source static-map geodesic SmoothL1;all doors passable and inventory ignored"
        resolved["output"] = (
            "one nonnegative normalized source successor-position-to-goal-position "
            "static-map shortest distance;door cells passable regardless of keys"
        )
    elif supervision_type == "mechanism_action_ranking":
        resolved["loss"] = (
            "tie-aware source mechanism optimal-action energy cross entropy"
        )
        resolved["output"] = (
            "one nonnegative successor-goal action energy; calibrated only "
            "within each source current-goal candidate-action group"
        )
        if resolved.get("output_activation") == "identity":
            resolved["output"] = (
                "one unconstrained successor-goal action energy; calibrated "
                "only within each source current-goal candidate-action group"
            )
        if resolved.get("grouped_action_focal_gamma", 0.0):
            resolved["loss"] += (
                " with source hard-group focal weighting gamma="
                f"{float(resolved['grouped_action_focal_gamma']):g}"
            )
        if resolved.get("head_output") == "joint_action_energies":
            resolved["output"] = (
                "one jointly compared energy for each public discrete-action "
                "WM-predicted successor"
            )
        elif resolved.get("head_output") == "rollout_tree_action_policy":
            resolved["output"] = (
                "one unconstrained categorical decision logit for each public "
                "first action, jointly conditioned on a complete depth-two "
                "frozen-WM rollout tree"
                if resolved.get("output_activation") == "identity" else
                "one nonnegative categorical decision logit for each public "
                "first action, jointly conditioned on a complete depth-two "
                "frozen-WM rollout tree"
            )
        elif resolved.get("head_output") == "projected_goal_metric":
            resolved["output"] = (
                "Euclidean separation after learned successor and public-goal "
                "projections; no absolute distance regression"
            )
    elif supervision_type == "mechanism_action_distribution":
        resolved["loss"] = (
            "source mechanism full action-value distribution cross entropy"
        )
        resolved["output"] = (
            "five jointly compared unconstrained categorical public-action "
            "decision energies"
            if resolved.get("output_activation") == "identity" else
            "five jointly compared nonnegative categorical public-action "
            "decision energies"
        )
    elif supervision_type == "mechanism_grouped_value":
        resolved["loss"] = (
            "grouped source mechanism normalized minimum-action-distance "
            "SmoothL1"
        )
        if resolved.get("underestimation_weight", 1.0) != 1.0:
            resolved["loss"] += (
                " with distance-underestimation weight "
                f"{float(resolved['underestimation_weight']):g}"
            )
        if resolved.get("head_output") == "joint_ordinal_action_values":
            resolved["loss"] = (
                f"{int(resolved.get('ordinal_thresholds', 32))}-threshold "
                "source mechanism ordinal action-distance binary cross entropy"
            )
        if resolved.get("grouped_action_order_weight", 0.0):
            resolved["loss"] += (
                " + "
                f"{float(resolved['grouped_action_order_weight']):g} "
                "tie-aware within-state optimal-action energy cross entropy"
            )
            if resolved.get("grouped_action_temperature", 1.0) != 1.0:
                resolved["loss"] += (
                    " at temperature "
                    f"{float(resolved['grouped_action_temperature']):g}"
                )
            if resolved.get("grouped_action_focal_gamma", 0.0):
                resolved["loss"] += (
                    " with hard-group focal weighting gamma="
                    f"{float(resolved['grouped_action_focal_gamma']):g}"
                )
        if resolved.get("bellman_consistency_weight", 0.0):
            if (resolved.get("transition_conditioning")
                    == "current_latent_and_action"):
                resolved["loss"] += (
                    " + "
                    f"{float(resolved['bellman_consistency_weight']):g} "
                    "source Q Bellman consistency with terminal boundary SmoothL1"
                )
            else:
                resolved["loss"] += (
                    " + "
                    f"{float(resolved['bellman_consistency_weight']):g} "
                    "source Bellman consistency and public-goal boundary SmoothL1"
                )
        resolved["output"] = (
            "one nonnegative normalized source successor-to-goal minimum "
            "real-action distance scalar, jointly sampled across all actions"
        )
        if resolved.get("head_output") in (
            "joint_action_energies", "joint_endpoint_action_values",
        ):
            resolved["output"] = (
                "five jointly compared nonnegative normalized source "
                "successor-to-goal action values"
            )
        elif resolved.get("head_output") == "joint_ordinal_action_values":
            resolved["output"] = (
                "five jointly compared ordinal source successor-to-goal "
                "action-value distributions with scalar expected costs"
            )
    elif supervision_type == "mechanism_grouped_advantage":
        resolved["loss"] = (
            "grouped source mechanism one-step geodesic advantage SmoothL1"
        )
        if resolved.get("grouped_action_order_weight", 0.0):
            resolved["loss"] += (
                " + "
                f"{float(resolved['grouped_action_order_weight']):g} "
                "tie-aware within-state optimal-action energy cross entropy"
            )
        resolved["output"] = (
            "one unconstrained source geodesic change scalar: successor "
            "distance minus current distance"
        )
    elif supervision_type == "latent_l2":
        resolved["loss"] = "none; parameter-free latent L2"
    if resolved.get("context_conditioning", "none") != "none":
        resolved["input"] = (
            "frozen WM predicted successor latent, frozen-encoded public goal "
            "observation latent, and a permutation-invariant summary of all "
            "frozen WM public context transition tokens"
        )
    if resolved.get(
        "successor_representation", "observation_latent",
    ) in (
        "observation_latent_and_context_delta",
        "observation_latent_and_context_summary",
    ):
        if resolved.get("context_conditioning", "none") != "none":
            raise ValueError(
                "belief-state successor cannot also feed context to the head"
            )
        belief = (
            "context-only persistent summary"
            if resolved["successor_representation"]
            == "observation_latent_and_context_summary"
            else "public-context cross-attention delta"
        )
        resolved["input"] = (
            f"frozen WM predicted observation latent plus its {belief}, and "
            "frozen-encoded public goal observation latent"
        )
    if resolved.get("transition_conditioning", "none") in (
        "current_latent", "current_latent_and_action",
    ):
        if supervision_type not in {
            "mechanism_action_ranking", "mechanism_grouped_value",
            "mechanism_grouped_advantage", "mechanism_action_distribution",
        }:
            raise ValueError(
                "transition-conditioned head requires grouped mechanism supervision"
            )
        resolved["input"] = (
            "frozen-encoded public current observation latent, frozen WM "
            "predicted successor latent, frozen-encoded public goal "
            "observation latent, and a permutation-invariant summary of all "
            "frozen WM public context transition tokens"
        )
        if resolved["transition_conditioning"] == "current_latent_and_action":
            resolved["input"] += ", plus the candidate public action one-hot"
    if resolved.get("residual_base") == "frozen_geometric_metric":
        resolved["input"] += (
            "; final energy is the frozen geometric metric-head scalar plus "
            "a zero-initialized learned context residual"
        )
        resolved["loss"] += " on frozen geometric base plus context residual"
    elif resolved.get("residual_base") == "frozen_endpoint_value":
        resolved["input"] += (
            "; final energy is the frozen endpoint value-head scalar plus a "
            "zero-initialized jointly compared public-action residual"
        )
        resolved["loss"] += (
            " on frozen endpoint value base plus joint decision residual"
        )
        if resolved.get("advantage_bound", 0.0):
            resolved["input"] += (
                "; the decision residual is zero-mean across the complete "
                "public action set and bounded in magnitude"
            )
            resolved["loss"] += (
                " with bounded zero-mean action advantage"
            )
        if resolved.get("candidate_action_embedding", True) is False:
            resolved["input"] += (
                "; joint candidate comparison is permutation-equivariant and "
                "does not embed action identity"
            )
        if resolved.get("reuse_base_features", False):
            resolved["input"] += (
                "; the decision residual reuses frozen endpoint value-head "
                "features before joint candidate comparison"
            )
        if resolved.get("residual_rollout_depth", 0):
            resolved["input"] += (
                "; the decision residual reads frozen endpoint values on the "
                "complete depth-two frozen-WM rollout tree"
            )
    elif resolved.get("residual_base") == "frozen_endpoint_preferences":
        resolved["input"] += (
            "; candidate comparisons use frozen endpoint value-head features"
        )
        resolved["loss"] += (
            " on frozen endpoint features plus antisymmetric pairwise preference"
        )
    return resolved


def experiment_planner_spec(config: dict, experiment_id: str) -> dict:
    """Resolve a planner without allowing scripts to hide condition constants."""
    experiment = registered_experiment_spec(config, experiment_id) if experiment_id != "M0" else {}
    return {**config["planner"], **experiment.get("planner_override", {})}


def experiment_navigation_task_spec(config: dict, experiment_id: str) -> dict:
    """Resolve evaluator-only task difficulty outside learner/data settings."""
    experiment = registered_experiment_spec(config, experiment_id) if experiment_id != "M0" else {}
    fallback = {}
    if experiment.get("benchmark") == "keydoor":
        fallback["oracle_step_range"] = experiment["keydoor_oracle_step_range"]
    elif "navigation_oracle_step_range" in config.get("data", {}):
        fallback["oracle_step_range"] = config["data"]["navigation_oracle_step_range"]
    elif "navigation_minimum_oracle_steps" in config.get("data", {}):
        fallback["minimum_oracle_steps"] = config["data"]["navigation_minimum_oracle_steps"]
    return {
        **config.get("navigation_task", {}),
        **fallback,
        **experiment.get("navigation_task_override", {}),
    }


def setting_sha256(config: dict, experiment_id: str) -> str:
    """Hash the resolved setting, independent of unrelated matrix entries."""
    return _resolved_setting_sha256(config, experiment_id, (
        "data", "model", "training", "distance_head", "planner",
        "navigation_task",
    ))


def _resolved_setting_sha256(
    config: dict, experiment_id: str, components: tuple[str, ...],
) -> str:
    """Hash only configuration components that can affect one artifact."""
    setting = {key: config[key] for key in ("schema", "strict_contract")}
    resolvers = {
        "data": experiment_data_spec,
        "model": experiment_model_spec,
        "training": experiment_training_spec,
        "distance_head": experiment_distance_head_spec,
        "planner": experiment_planner_spec,
        "navigation_task": experiment_navigation_task_spec,
    }
    for component in components:
        setting[component] = resolvers[component](config, experiment_id)
    encoded = json.dumps(setting, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def data_setting_sha256(config: dict, experiment_id: str) -> str:
    return _resolved_setting_sha256(config, experiment_id, ("data",))


def world_model_setting_sha256(config: dict, experiment_id: str) -> str:
    return _resolved_setting_sha256(
        config, experiment_id, ("data", "model", "training"),
    )


def distance_head_setting_sha256(config: dict, experiment_id: str) -> str:
    return _resolved_setting_sha256(config, experiment_id, (
        "data", "model", "training", "distance_head",
    ))


def manifest_matches_setting(
    manifest: dict, config: dict, experiment_id: str, config_path: Path,
) -> bool:
    """Match an artifact against only the configuration that could affect it."""
    schema = manifest.get("schema")
    target = config.get('isoflop_scaling', {}).get('evaluation_targets', {}).get(experiment_id)
    reference = (target or {}).get('dataset_reference')
    if schema == 'world-model-icl-rgb-transition-dataset-v2' and reference is not None:
        if (manifest.get('experiment_id') != reference['experiment_id']
                or manifest.get('dataset_sha256') != reference['dataset_sha256']):
            return False
    scoped = {
        "strict-global-predicted-successor-goal-distance-field-v1": (
            "distance_head_setting_sha256", distance_head_setting_sha256,
        ),
        "world-model-icl-rgb-transition-dataset-v2": (
            "data_setting_sha256", data_setting_sha256,
        ),
        "world-model-icl-checkpoint-v1": (
            "world_model_setting_sha256", world_model_setting_sha256,
        ),
        "strict-scalar-predicted-successor-goal-distance-v1": (
            "distance_head_setting_sha256", distance_head_setting_sha256,
        ),
        "strict-predicted-rollout-action-head-v1": (
            "distance_head_setting_sha256", distance_head_setting_sha256,
        ),
    }.get(schema)
    if scoped is not None and scoped[0] in manifest:
        return manifest[scoped[0]] == scoped[1](config, experiment_id)
    if "setting_sha256" in manifest:
        return manifest["setting_sha256"] == setting_sha256(config, experiment_id)
    return manifest.get("config_sha256") == file_sha256(config_path)


def validate_dataset_partitions(manifests: list[dict]) -> None:
    """Keep logical seeds and exact topology hashes disjoint across splits."""
    for index, left in enumerate(manifests):
        for right in manifests[index + 1:]:
            if left["split"] == right["split"]:
                continue
            if set(left.get("logical_map_seeds", [])) & set(right.get("logical_map_seeds", [])):
                raise ValueError("dataset split layout seeds overlap")
            if (set((left.get("topology_sha256_by_seed") or {}).values())
                    & set((right.get("topology_sha256_by_seed") or {}).values())):
                raise ValueError("dataset split topology hashes overlap")


def load_dataset(path: Path, expected_split: str) -> tuple[dict[str, np.ndarray], dict]:
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "world-model-icl-rgb-transition-dataset-v2":
        raise ValueError("dataset is not from the canonical RGB protocol")
    if manifest.get("split") != expected_split:
        raise ValueError(f"expected {expected_split}, received {manifest.get('split')}")
    if manifest.get("dataset_sha256") != file_sha256(path):
        raise ValueError("dataset hash mismatch")
    if manifest.get("stored_fields") != sorted(FIELDS):
        raise ValueError("dataset fields violate the strict contract")
    if manifest.get("contains_forbidden_model_inputs") is not False:
        raise ValueError("dataset manifest does not exclude privileged inputs")
    if path.is_dir():
        if {item.name for item in path.iterdir()} != {f"{name}.npy" for name in FIELDS}:
            raise ValueError("mapped dataset contains unexpected fields")
        arrays = {
            name: np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in FIELDS
        }
    else:
        with np.load(path, allow_pickle=False) as raw:
            arrays = {name: raw[name] for name in raw.files}
    if set(arrays) != FIELDS:
        raise ValueError("dataset arrays violate the strict contract")
    count = len(arrays["query_action"])
    for prefix in ("context", "query"):
        current = arrays[f"{prefix}_current"]
        successor = arrays[f"{prefix}_successor"]
        action = arrays[f"{prefix}_action"]
        if (current.ndim != 5 or current.shape != successor.shape
                or current.shape[:2] != action.shape[:2] or len(current) != count):
            raise ValueError("dataset observation/action record axes do not align")
    for name in ("context_current", "context_successor",
                 "query_current", "query_successor"):
        if arrays[name].dtype != np.uint8 or arrays[name].shape[-3:] != (3, 64, 64):
            raise ValueError("dataset observation is not uint8 RGB [3,64,64]")
    action_type = manifest.get("action_type", "discrete")
    for name in ("context_action", "query_action"):
        action = arrays[name]
        if action_type == "discrete":
            if action.dtype != np.int64 or action.ndim != 2:
                raise ValueError("discrete dataset actions must be int64 [N,T]")
        elif action_type == "continuous":
            action_shape = manifest.get("action_shape")
            action_dim = (
                int(action_shape[0])
                if isinstance(action_shape, list) and len(action_shape) == 1
                else 0
            )
            if (action.dtype != np.float32 or action.ndim != 3
                    or action_dim < 1 or action.shape[-1] != action_dim
                    or not np.isfinite(action).all()
                    or np.any(np.abs(action) > 1.000001)):
                raise ValueError(
                    "continuous dataset actions must be bounded float32 [N,T,A]"
                )
        else:
            raise ValueError("dataset manifest has unknown action type")
    return arrays, manifest


def load_intervention_context_dataset(
    config: dict, intervention: dict, expected_split: str, data_root: Path,
    config_path: Path,
) -> tuple[dict[str, np.ndarray] | None, dict | None]:
    """Load a registered external context source for a causal control.

    This is used only when a target condition contains one held-out rule and
    therefore cannot supply a wrong-rule record from its own evaluation array.
    The returned arrays still contain only public transition triples.
    """
    context_experiment = intervention.get("context_experiment")
    if context_experiment is None:
        return None, None
    path = data_root / context_experiment / f"{expected_split}.npz"
    arrays, manifest = load_dataset(path, expected_split)
    if (manifest.get("experiment_id", "M0") != context_experiment
            or not manifest_matches_setting(
                manifest, config, context_experiment, config_path,
            )):
        raise ValueError("external context dataset and config do not match")
    return arrays, manifest


def topology_tiles(topology_blocks, tile_size):
    """Partition each registered block without changing its shuffled map order."""
    if not isinstance(tile_size, int) or tile_size < 1:
        raise ValueError("topology tile size must be a positive integer")
    return [min(tile_size, maps - offset) for maps in topology_blocks
            for offset in range(0, maps, tile_size)]


_QUERY_EXTENSION_SOURCE = None
_QUERY_EXTENSION_OUTPUT = None


def _initialize_query_extension(source, destination):
    global _QUERY_EXTENSION_SOURCE, _QUERY_EXTENSION_OUTPUT
    _QUERY_EXTENSION_SOURCE = {name: np.load(Path(source) / f"{name}.npy", mmap_mode="r")
                               for name in FIELDS if name.startswith("query")}
    _QUERY_EXTENSION_OUTPUT = {name: np.load(Path(destination) / f"{name}.npy", mmap_mode="r+")
                               for name in _QUERY_EXTENSION_SOURCE}


def _extend_query_topology(task):
    topology, seed, rules, spec, extension_seed = task
    grid = public_environment_from_spec(seed, spec)
    states = public_states(grid, rule_from_name(rules[0]))
    images = np.stack([public_render(grid, state) for state in states])
    image_index = {hashlib.sha256(image.tobytes()).digest(): i for i, image in enumerate(images)}
    source, output = _QUERY_EXTENSION_SOURCE, _QUERY_EXTENSION_OUTPUT
    old, new = source["query_action"].shape[1], output["query_action"].shape[1]
    for slot, name in enumerate(rules):
        environment = topology * len(rules) + slot
        occupied = np.asarray([image_index[hashlib.sha256(image.tobytes()).digest()] * 5 + int(action)
                               for image, action in zip(source["query_current"][environment],
                                                        source["query_action"][environment], strict=True)])
        if len(set(occupied.tolist())) != old:
            raise ValueError("cannot extend repeated source state-action queries")
        available = np.setdiff1d(np.arange(len(states) * 5), occupied)
        if new - old > len(available):
            raise ValueError("requested query pool exceeds unique public state-action pairs")
        rng = np.random.default_rng(np.random.SeedSequence([extension_seed, seed, slot]))
        selected = rng.permutation(available)[:new - old]
        positions, actions = selected // 5, selected % 5
        rule = rule_from_name(name)
        following = [public_transition(grid, states[int(position)], int(action), rule)
                     for position, action in zip(positions, actions, strict=True)]
        for field in source:
            output[field][environment, :old] = source[field][environment]
            if not np.array_equal(output[field][environment, :old], source[field][environment]):
                raise ValueError("query extension did not preserve the original RGB/action prefix")
        output["query_current"][environment, old:] = images[positions]
        output["query_action"][environment, old:] = actions
        output["query_successor"][environment, old:] = np.stack([public_render(grid, state) for state in following])
    return {"topology": topology, "environments": len(rules), "prefix_bitwise_verified": True}


def extend_transition_queries(source, destination, manifest, spec, query_records, workers, extension_seed):
    """Append uniform unused state-action queries while preserving all old bytes.

    Context and unchanged evaluation files are read-only symbolic references;
    no source file or manifest is modified. Physics stays inside data generation.
    """
    source, destination = Path(source), Path(destination)
    if manifest["benchmark"] != "mechanism_grid":
        raise ValueError("query extension is registered only for MechanismGrid")
    old_queries = int(manifest["query_records"])
    if query_records < old_queries:
        raise ValueError("query extension cannot shrink the source pool")
    signatures = {name: storage_signature(source / f"{name}.npy") for name in FIELDS}
    arrays = {}
    for name in FIELDS:
        path = destination / f"{name}.npy"
        if path.exists() or path.is_symlink():
            raise FileExistsError("query extension destination already contains arrays")
        value = np.load(source / f"{name}.npy", mmap_mode="r")
        if name.startswith("context") or query_records == old_queries:
            path.symlink_to((source / f"{name}.npy").resolve())
            arrays[name] = np.load(path, mmap_mode="r")
        else:
            arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=value.dtype,
                shape=(len(value), query_records, *value.shape[2:]))
    if query_records > old_queries:
        tasks = [(i, seed, manifest["rules"], spec, extension_seed)
                 for i, seed in enumerate(manifest["logical_map_seeds"])]
        with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_query_extension,
                                 initargs=(str(source), str(destination))) as pool:
            reports = list(pool.map(_extend_query_topology, tasks))
        if not all(report["prefix_bitwise_verified"] for report in reports):
            raise ValueError("query extension prefix verification failed")
    for value in arrays.values():
        value.flush()
    if signatures != {name: storage_signature(source / f"{name}.npy") for name in FIELDS}:
        raise ValueError("immutable source arrays changed during query extension")
    return arrays, {"kind": "query_pool_extension" if query_records > old_queries else "immutable_dataset",
                    "directory": str(source.resolve()), "source_dataset_sha256": manifest["dataset_sha256"],
                    "source_query_records": old_queries, "target_query_records": query_records,
                    "source_environment_count": manifest["environment_count"],
                    "prefix_bitwise_verified": True, "context_bitwise_verified": True,
                    "extension_seed": extension_seed, "source_array_signatures": signatures,
                    "original_arrays_modified": False}


def copy_transition_prefix(source, destination, environments, context_records, query_records,
                           *, reuse_full_arrays=False):
    """Copy only a frozen, complete prefix; never alter the original arrays.

    Registered physics and random-stream compatibility are checked by the
    generator. Exhaustive canonical-RGB/transition auditing remains mandatory.
    """
    source, destination = Path(source), Path(destination)
    arrays = {name: np.load(source / f"{name}.npy", mmap_mode="r") for name in FIELDS}
    signatures = {name: storage_signature(source / f"{name}.npy") for name in FIELDS}
    for name, value in arrays.items():
        records = context_records if name.startswith("context") else query_records
        expected = (records,) if name.endswith("action") else (records, 3, 64, 64)
        dtype = np.int64 if name.endswith("action") else np.uint8
        if (environments < 1 or len(value) < environments or value.shape[1:] != expected
                or value.dtype != dtype):
            raise ValueError("prefix source violates the registered discrete RGB array contract")
        if (destination / f"{name}.npy").exists():
            raise FileExistsError("prefix destination already contains arrays")
        if reuse_full_arrays and environments != len(value):
            raise ValueError('full-array reuse cannot select a partial environment prefix')
    copied = {}
    for name, value in arrays.items():
        if reuse_full_arrays:
            target = destination / f'{name}.npy'
            target.symlink_to((source / f'{name}.npy').resolve())
            copied[name] = np.load(target, mmap_mode='r')
            continue
        result = np.lib.format.open_memmap(destination / f"{name}.npy", mode="w+",
                                           dtype=value.dtype, shape=(environments, *value.shape[1:]))
        chunk = max(1, 64 * 1024**2 // value[0].nbytes)
        for start in range(0, environments, chunk):
            result[start:min(start + chunk, environments)] = value[start:min(start + chunk, environments)]
        result.flush()
        copied[name] = result
    if signatures != {name: storage_signature(source / f"{name}.npy") for name in FIELDS}:
        raise ValueError("prefix source changed while copying")
    return copied, {"directory": str(source.resolve()), "array_signatures": signatures,
                    "source_shapes": {name: list(value.shape) for name, value in arrays.items()},
                    "copied_environments": environments, "original_arrays_modified": False,
                    **({'same_array_objects': True, 'read_only_full_array_reuse': True}
                       if reuse_full_arrays else {})}


def count_visited_topologies(group_count, topology_blocks, rules_per_map, query_rounds,
                             topology_tile_size=32, query_tile_rounds=None):
    """Count distinct maps in the canonical interleaved source-query prefix."""
    rounds = query_rounds if query_tile_rounds is None else min(query_rounds, query_tile_rounds)
    if (group_count > sum(topology_blocks) * rules_per_map * query_rounds
            or rounds < 1 or query_rounds % rounds):
        raise ValueError("no-replacement source pool exhausted or invalid query tiles")
    if group_count >= sum(topology_blocks) * rules_per_map * rounds:
        return sum(topology_blocks)
    covered = 0
    for maps in topology_tiles(topology_blocks, topology_tile_size):
        covered += min(maps, max(0, group_count))
        group_count -= maps * rules_per_map * rounds
    if group_count > 0:
        raise ValueError("no-replacement source pool exhausted")
    return covered


def source_query_batch_permutation(seed,steps):
    """One deterministic permutation shared by query batches and optional K pairing."""
    if isinstance(steps,bool)or not isinstance(steps,int)or steps<1:
        raise ValueError('source batch permutation needs a positive whole-step prefix')
    return np.random.default_rng(np.random.SeedSequence([int(seed),0x424F5244])).permutation(steps)


class WithoutReplacementTransitionSampler:
    """Nested topology blocks with complete, unfiltered same-task contexts.

    Interleave maps inside a registered tile, then exhaust its rules and queries
    before visiting the next tile. Thus distinct maps grow with D instead of
    every low-compute cell traversing the entire pool. Appended blocks preserve
    old prefixes, including across recovery.
    """

    def __init__(self, arrays, batch_size, task_groups, rules_per_map, seed,
                 topology_blocks=None, topology_tile_size=32, query_tile_records=None,
                 batch_order_steps=None, source_map_limit=None,
                 epoch_prefix_steps=None, replay_epochs=None):
        self.arrays = arrays
        self.batch_size = int(batch_size)
        self.task_groups = int(task_groups)
        self.rules = int(rules_per_map)
        self.seed = int(seed)
        environments, self.queries = arrays["query_action"].shape[:2]
        if (self.task_groups < 1 or self.rules < 1 or self.batch_size % self.task_groups
                or environments % self.rules):
            raise ValueError("invalid no-replacement task grouping")
        self.per_group = self.batch_size // self.task_groups
        if self.queries % self.per_group:
            raise ValueError("query records must divide into complete task groups")
        self.rounds = self.queries // self.per_group
        self.query_tile_records = min(self.queries, int(query_tile_records or self.queries))
        if (self.query_tile_records < 1 or self.query_tile_records % self.per_group
                or self.queries % self.query_tile_records):
            raise ValueError("query tile records must divide the pool and contain complete groups")
        self.tile_rounds = self.query_tile_records // self.per_group
        maps = environments // self.rules
        blocks = topology_blocks or [maps]
        if sum(blocks) != maps or any(value < 1 for value in blocks):
            raise ValueError("topology blocks do not match source arrays")
        repeating=epoch_prefix_steps is not None
        if repeating:
            if (batch_order_steps is not None
                    or any(isinstance(v,bool)or not isinstance(v,int)for v in
                           (source_map_limit,epoch_prefix_steps,replay_epochs))
                    or not 1<=source_map_limit<=maps or epoch_prefix_steps<1 or not 2<=replay_epochs<=16
                    or epoch_prefix_steps*self.task_groups>source_map_limit*self.rules*self.rounds):
                raise ValueError('invalid repeated source prefix or map subset')
        elif source_map_limit is not None or replay_epochs is not None:
            raise ValueError('map restriction requires an explicitly repeated prefix')
        self.source_map_limit=source_map_limit
        self.epoch_prefix_steps=epoch_prefix_steps
        self.replay_epochs=replay_epochs
        order = []
        offset = 0
        for index, size in enumerate(blocks):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x4D, index]))
            order.extend((offset + rng.permutation(size)).tolist())
            offset += size
        self.topology_order = np.asarray(order, dtype=np.int64)
        if repeating:
            # Select the baseline sampler's deterministic map prefix without
            # copying RGB arrays or changing context records/query IDs.
            self.topology_order=self.topology_order[:source_map_limit]
            remaining=source_map_limit;selected_blocks=[]
            for size in blocks:
                if remaining<=0:break
                selected_blocks.append(min(size,remaining));remaining-=min(size,remaining)
            blocks=selected_blocks
        self.topology_tile_size = topology_tile_size
        self.topology_blocks = topology_tiles(blocks, topology_tile_size)
        self.block_group_ends = np.cumsum(np.asarray(self.topology_blocks) * self.rules * self.tile_rounds)
        self.groups_per_sweep = int(self.block_group_ends[-1])
        self.rule_orders = [np.random.default_rng(
            np.random.SeedSequence([self.seed, 0x52, index])
        ).permutation(self.rules) for index in range(len(self.topology_blocks))]
        self.group_cursor = 0
        self.batch_order_steps = batch_order_steps
        self.batch_permutation = None
        self.seen_topology_indices = set()
        if batch_order_steps is not None:
            if (isinstance(batch_order_steps,bool)or not isinstance(batch_order_steps,int)
                    or not 1<=batch_order_steps<=environments*self.rounds//self.task_groups):
                raise ValueError('permuted batch prefix must fit complete unique source batches')
            self.batch_permutation=source_query_batch_permutation(self.seed,batch_order_steps)

    def state_dict(self):
        return {"seed": self.seed, "group_cursor": self.group_cursor,
                **({'source_query_reuse':dict(map_limit=self.source_map_limit,
                    epoch_prefix_steps=self.epoch_prefix_steps,epochs=self.replay_epochs)}
                   if self.epoch_prefix_steps is not None else {}),
                **({'batch_order_steps':self.batch_order_steps,
                    'batch_permutation_sha256':hashlib.sha256(self.batch_permutation.tobytes()).hexdigest(),
                    'seen_topology_indices':sorted(self.seen_topology_indices)}if self.batch_permutation is not None else {}),
                "topology_tile_size": self.topology_tile_size,
                **({"query_tile_records": self.query_tile_records, "query_capacity": self.queries}
                   if self.query_tile_records != self.queries else {}),
                "query_sampling": ("topology_interleaved_repeated_prefix"if self.epoch_prefix_steps is not None
                                   else"topology_interleaved_without_replacement")}

    def load_state_dict(self, state):
        expected=self.state_dict()
        maximum_groups=(self.epoch_prefix_steps*self.replay_epochs*self.task_groups
                        if self.epoch_prefix_steps is not None
                        else len(self.topology_order)*self.rules*self.rounds)
        if (state.get("query_sampling") != expected['query_sampling']
                or state.get('source_query_reuse')!=expected.get('source_query_reuse')
                or state.get("topology_tile_size") != self.topology_tile_size
                or state.get("query_tile_records", self.queries) != self.query_tile_records
                or state.get("query_capacity", self.queries) != self.queries
                or state.get('batch_order_steps')!=self.batch_order_steps
                or state["seed"] != self.seed or not 0 <= state["group_cursor"] <= maximum_groups
                or state['group_cursor']%self.task_groups):
            raise ValueError("invalid no-replacement recovery state")
        self.group_cursor = int(state["group_cursor"])
        if self.batch_permutation is not None:
            if (self.group_cursor%self.task_groups or self.group_cursor>self.batch_order_steps*self.task_groups
                    or state.get('batch_permutation_sha256')!=hashlib.sha256(self.batch_permutation.tobytes()).hexdigest()):
                raise ValueError('permuted source recovery prefix differs')
            self.seen_topology_indices=set(state['seen_topology_indices'])
            if not self.seen_topology_indices<=set(range(len(self.topology_order))):
                raise ValueError('invalid recovered source topology index')

    def topologies_seen(self):
        if self.batch_permutation is not None:return len(self.seen_topology_indices)
        return count_visited_topologies(
            min(self.group_cursor,self.epoch_prefix_steps*self.task_groups)
            if self.epoch_prefix_steps is not None else self.group_cursor,
            self.topology_blocks, self.rules, self.rounds,
            self.topology_tile_size,
            self.tile_rounds,
        )

    def unique_query_records_seen(self):
        groups=(min(self.group_cursor,self.epoch_prefix_steps*self.task_groups)
                if self.epoch_prefix_steps is not None else self.group_cursor)
        return groups*self.per_group

    def sample(self, context_count, device, *, return_sample_indices=False):
        maximum = self.arrays["context_action"].shape[1]
        if not 0 <= context_count <= maximum:
            raise ValueError("context count exceeds stored complete records")
        query_environment, query_index, selected = self.sample_indices()
        batch = tuple(torch.from_numpy(value).to(device) for value in (
            self.arrays["query_current"][query_environment, query_index],
            self.arrays["query_action"][query_environment, query_index],
            self.arrays["query_successor"][query_environment, query_index],
            self.arrays["context_current"][selected, :context_count].copy(),
            self.arrays["context_action"][selected, :context_count].copy(),
            self.arrays["context_successor"][selected, :context_count].copy(),
        ))
        return (*batch, query_environment, query_index) if return_sample_indices else batch

    def sample_indices(self):
        """Advance the canonical sampler without loading RGB, for prefix audits."""
        selected, indices = [], []
        first_group_cursor=self.group_cursor
        if self.epoch_prefix_steps is not None:
            if self.group_cursor>=self.epoch_prefix_steps*self.replay_epochs*self.task_groups:
                raise ValueError('registered repeated source epochs exhausted')
            first_group_cursor%=self.epoch_prefix_steps*self.task_groups
        if self.batch_permutation is not None:
            batch_index=self.group_cursor//self.task_groups
            if batch_index>=self.batch_order_steps:raise ValueError('no-replacement source pool exhausted')
            first_group_cursor=int(self.batch_permutation[batch_index])*self.task_groups
        for group in range(first_group_cursor, first_group_cursor + self.task_groups):
            query_block, within_sweep = divmod(group, self.groups_per_sweep)
            block = int(np.searchsorted(self.block_group_ends, within_sweep, side="right"))
            if query_block >= self.queries // self.query_tile_records:
                raise ValueError("no-replacement source pool exhausted")
            first_group = int(self.block_group_ends[block - 1]) if block else 0
            block_maps = self.topology_blocks[block]
            round_index, within = divmod(within_sweep - first_group, block_maps * self.rules)
            rule_pass, local_slot = divmod(within, block_maps)
            topology_slot = sum(self.topology_blocks[:block]) + local_slot
            topology = int(self.topology_order[topology_slot])
            if self.batch_permutation is not None:self.seen_topology_indices.add(topology)
            rule_slot = (local_slot + rule_pass) % self.rules
            environment = topology * self.rules + int(self.rule_orders[block][rule_slot])
            query_seed = [self.seed, 0x51, environment] + ([query_block] if query_block else [])
            query_rng = np.random.default_rng(np.random.SeedSequence(query_seed))
            query_order = query_rng.permutation(self.query_tile_records) + query_block * self.query_tile_records
            selected.append(environment)
            indices.extend(query_order[
                round_index * self.per_group:(round_index + 1) * self.per_group
            ].tolist())
        self.group_cursor += self.task_groups
        selected = np.asarray(selected)
        query_environment = np.repeat(selected, self.per_group)
        query_index = np.asarray(indices)
        return query_environment, query_index, selected


def source_training_query_subset(arrays, training, source_spec, seed, steps, audit):
    """Select public queries actually consumed by the checkpoint's sampler."""
    if training["query_sampling"] != "topology_interleaved_without_replacement":
        raise ValueError("source fit audit requires the canonical no-repeat sampler")
    if audit["max_topologies"] < 1 or audit["queries_per_environment"] < 1 or steps < 1:
        raise ValueError("source fit audit sizes must be positive")
    rules = len(source_spec["source_rules"])
    blocks = [end-start+1 for start,end in source_spec["train_logical_map_seed_blocks"]]
    order_steps=None
    if training.get('query_batch_order','sequential')=='prefix_permutation':
        from world_model_icl.compute import compute_schedule
        order_steps=(len(compute_schedule(training,seed)['context_counts'])
                     if 'compute_budget'in training else int(training['steps']))
    sampler = WithoutReplacementTransitionSampler(
        arrays, training["batch_size"], training["task_groups_per_batch"], rules, seed,
        blocks, training["topology_tile_size"], training.get("query_tile_records"),
        batch_order_steps=order_steps,
    )
    seen = {}
    for _ in range(steps):
        environment, query, _ = sampler.sample_indices()
        for env, index in zip(environment.tolist(), query.tolist(), strict=True):
            seen.setdefault(env, []).append(index)
    if any(len(indices) != len(set(indices)) for indices in seen.values()):
        raise ValueError("source fit audit detected repeated training query IDs")
    count = audit["queries_per_environment"]
    eligible = [topology for topology in range(sum(blocks))
                if all(len(seen.get(topology*rules+rule, [])) >= count for rule in range(rules))]
    if not eligible:
        raise ValueError("training prefix has no topology with the registered per-rule query coverage")
    rng = np.random.default_rng(audit["seed"])
    chosen = sorted(rng.choice(eligible, min(len(eligible), audit["max_topologies"]), replace=False).tolist())
    subset = {topology*rules+rule: rng.choice(seen[topology*rules+rule], count, replace=False)
              for topology in chosen for rule in range(rules)}
    encoded = np.concatenate([np.concatenate(([environment], indices)) for environment, indices in subset.items()]).astype(np.int64)
    return subset, {"training_query_ids_seen": steps*training["batch_size"],
                    "eligible_topologies": len(eligible), "selected_topology_indices": chosen,
                    "queries_per_environment": count, "subset_sha256": hashlib.sha256(encoded.tobytes()).hexdigest(),
                    "selection": "uniform source topologies with enough seen queries for every rule; uniform consumed queries only"}


def sample_transition_batch(
    arrays: dict[str, np.ndarray],
    batch_size: int,
    context_count: int,
    rng: np.random.Generator,
    device: torch.device,
    *,
    task_groups: int = 4,
    return_environment_indices: bool = False,
    return_sample_indices: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Uniformly sample environments and queries with same-environment context."""
    environments, maximum = arrays["context_action"].shape[:2]
    if (environments < task_groups or batch_size % task_groups
            or not 0 <= context_count <= maximum):
        raise ValueError("invalid batch size or context count")
    selected = rng.choice(environments, size=task_groups, replace=False)
    per_group = batch_size // task_groups
    query_environment = np.repeat(selected, per_group)
    query_index = rng.integers(
        arrays["query_action"].shape[1], size=batch_size,
    )
    values = [
        arrays["query_current"][query_environment, query_index],
        arrays["query_action"][query_environment, query_index],
        arrays["query_successor"][query_environment, query_index],
        arrays["context_current"][selected, :context_count].copy(),
        arrays["context_action"][selected, :context_count].copy(),
        arrays["context_successor"][selected, :context_count].copy(),
    ]
    batch = tuple(torch.from_numpy(value).to(device) for value in values)
    if return_sample_indices and not return_environment_indices:
        raise ValueError("sample indices require environment indices")
    if return_sample_indices:
        return *batch, query_environment, query_index
    return (*batch, query_environment) if return_environment_indices else batch


def sample_transition_sequence_batch(
    arrays: dict[str, np.ndarray],
    batch_size: int,
    context_count: int,
    rollout_horizon: int,
    rng: np.random.Generator,
    device: torch.device,
    *,
    task_groups: int = 4,
    query_segments: int = 1,
) -> tuple[torch.Tensor, ...]:
    """Sample consecutive public query transitions for recursive WM training.

    Multi-segment public trajectories are stored in round-robin order so an
    unfiltered prefix covers every segment.  Sequence indices therefore move
    by ``query_segments`` rather than assuming adjacent storage rows.
    """
    environments, maximum = arrays["context_action"].shape[:2]
    query_records = arrays["query_action"].shape[1]
    if (environments < task_groups or batch_size % task_groups
            or not 0 <= context_count <= maximum
            or isinstance(rollout_horizon, bool)
            or not 1 < rollout_horizon <= query_records
            or isinstance(query_segments, bool)
            or not isinstance(query_segments, int)
            or query_segments < 1 or query_records % query_segments
            or rollout_horizon > query_records // query_segments):
        raise ValueError("invalid transition-sequence batch setting")
    selected = rng.choice(environments, size=task_groups, replace=False)
    per_group = batch_size // task_groups
    query_environment = np.repeat(selected, per_group)
    segment_length = query_records // query_segments
    segment = rng.integers(query_segments, size=batch_size)
    first_step = rng.integers(
        segment_length - rollout_horizon + 1, size=batch_size,
    )
    indices = (
        segment[:, None]
        + (first_step[:, None] + np.arange(rollout_horizon)[None])
        * query_segments
    )
    current = arrays["query_current"][query_environment, indices[:, 0]]
    actions = arrays["query_action"][query_environment[:, None], indices]
    successors = arrays["query_successor"][query_environment[:, None], indices]
    if rollout_horizon > 1 and not np.array_equal(
        successors[:, :-1],
        arrays["query_current"][query_environment[:, None], indices[:, 1:]],
    ):
        raise ValueError("recursive WM training requires consecutive query records")
    values = (
        current, actions, successors,
        arrays["context_current"][selected, :context_count].copy(),
        arrays["context_action"][selected, :context_count].copy(),
        arrays["context_successor"][selected, :context_count].copy(),
    )
    return tuple(torch.from_numpy(value).to(device) for value in values)


def dm_control_source_label_pool(environment,rule,count,rng,cache_directory=None):
    """Memoize evaluator-only source labels without changing public samples or RNG.

    No cache state is supplied to a learner. The private successor state stays
    in the label constructor exactly as in the uncached path.
    """
    import dataclasses,fcntl,os,pickle,socket
    from importlib.metadata import version
    def generate():
        pool=[]
        for _ in range(count):
            state=dm_control_random_state(environment,rule,rng)
            action=rng.uniform(-1.0,1.0,size=environment.action_dim).astype(np.float32)
            following=public_transition(environment,state,action,rule)
            pool.append((public_render(environment,state),action,public_render(environment,following),following))
        return pool
    if cache_directory is None:return generate(),'disabled'
    binding={'environment':dataclasses.asdict(environment),'rule':dataclasses.asdict(rule),'count':count,
        'rng':rng.bit_generator.state,'host':socket.gethostname(),
        'versions':{k:version(k) for k in ['numpy','dm-control','mujoco']},
        'render_environment':{k:os.environ.get(k) for k in ['MUJOCO_GL','MUJOCO_EGL_DEVICE_ID','DISPLAY','LIBGL_DRIVERS_PATH','MESA_LOADER_DRIVER_OVERRIDE']},
        'implementation':{p.name:file_sha256(p) for p in [Path(__file__),Path(__file__).with_name('environment.py')]}}
    identity=hashlib.sha256(pickle.dumps(binding,protocol=5)).hexdigest()
    directory=Path(cache_directory);directory.mkdir(parents=True,exist_ok=True);path=directory/(identity+'.pickle')
    with (directory/(identity+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            with path.open('rb') as handle:payload=pickle.load(handle)
            if payload['identity']!=identity or len(payload['pool'])!=count:raise ValueError('source label cache identity mismatch')
            rng.bit_generator.state=payload['rng_after']
            return payload['pool'],'hit'
        pool=generate();temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
        with temporary.open('wb') as handle:pickle.dump({'identity':identity,'pool':pool,'rng_after':rng.bit_generator.state},handle,protocol=5)
        temporary.replace(path)
        return pool,'miss'


def keydoor_source_distance_goal(layout: KeyDoorLayout, rng: np.random.Generator) -> KeyDoorState:
    """Sample the existing source scalar-goal distribution without changing its RNG."""
    candidates = [
        tuple(map(int, cell)) for cell in np.argwhere(layout.grid == 0)
        if layout.goal_columns[0] <= cell[1] <= layout.goal_columns[1]
    ]
    return KeyDoorState(candidates[int(rng.integers(len(candidates)))], layout.all_keys)


def sample_distance_batch(
    arrays: dict[str, np.ndarray], batch_size: int, context_count: int,
    rng: np.random.Generator, device: torch.device, normalization: float,
    distance_cache: dict,
    *, task_groups: int = 4,
    environments: list | None = None,
    rollout_horizon: int = 1,
    source_rule_names: list[str] | None = None,
    supervision: dict | None = None,
    dm_control_angular_velocity_scale: float = 0.0,
    global_field: bool = False,
    unreachable_distance: int = 289,
    mechanism_label_backend: str = "pointwise",
) -> tuple[torch.Tensor, ...]:
    """Pair source transitions with uniform public goals and scalar labels.

    Geometry and true successors are used here only to construct supervised
    source labels; the returned WM inputs never include either as metadata.
    """
    supervision = {"type": "geodesic"} if supervision is None else supervision
    supervision_type = supervision.get("type")
    if mechanism_label_backend not in ("pointwise", "all_pairs"):
        raise ValueError("unsupported source mechanism-label cache")
    future_supervision_types = {
        "temporal_distance", "binary_temporal_contrast",
    }
    if supervision_type not in (
        "geodesic", "mechanism_action_distance", "geodesic_mechanism_reachable",
        "keydoor_static_geodesic", *future_supervision_types,
    ):
        raise ValueError("unsupported distance-head supervision")
    if set(supervision) - {
        "type", "maximum_future_steps", "positive_fraction",
    }:
        raise ValueError("distance-head supervision contains unsupported fields")
    maximum_future_steps = int(supervision.get("maximum_future_steps", 0))
    if supervision_type in future_supervision_types and maximum_future_steps < 1:
        raise ValueError("future-pair supervision requires positive maximum steps")
    positive_fraction = float(supervision.get("positive_fraction", 0.5))
    if supervision_type == "binary_temporal_contrast" and not (
        0 < positive_fraction < 1
    ):
        raise ValueError("binary temporal contrast requires a fraction in (0,1)")
    if (isinstance(rollout_horizon, bool) or not isinstance(rollout_horizon, int)
            or rollout_horizon < 1):
        raise ValueError("source distance rollout horizon must be positive")
    if ((rollout_horizon > 1 or supervision_type != "geodesic")
            and (environments is None or source_rule_names is None
                 or len(source_rule_names) != len(environments))):
        raise ValueError("source labels require aligned source rule metadata")
    if supervision_type == 'keydoor_static_geodesic' and (
            global_field or not environments or any(not isinstance(env, KeyDoorLayout) for env in environments)):
        raise ValueError('static keydoor geometry is a scalar-only KeyDoor source-label ablation')
    matched_geometry = supervision_type == "geodesic_mechanism_reachable"
    if matched_geometry and (
        global_field or not environments
        or any(not isinstance(env, np.ndarray) for env in environments)
    ):
        raise ValueError("matched geodesic labels require scalar MechanismGrid source supervision")
    def source_label(grid, position, goal, mechanism_steps):
        if not matched_geometry:
            return float(mechanism_steps) / normalization
        key = ("matched_geodesic_label", grid.tobytes(), goal)
        if key not in distance_cache:
            distance_cache[key] = distance_field(grid, goal)
        value = int(distance_cache[key][position])
        if value < 0:
            raise ValueError("mechanism-reachable goal is geometrically unreachable")
        return value / normalization
    sampled = sample_transition_batch(
        arrays, batch_size, context_count, rng, device,
        task_groups=task_groups, return_environment_indices=True,
        return_sample_indices=True,
    )
    (current, action, successor, context_current, context_action,
     context_successor, environment_indices, query_indices) = sampled
    continuous = bool(
        environments is not None
        and len(environments)
        and isinstance(environments[0], (ContinuousLayout, DMControlEnvironment))
    )
    if environments is not None and any(
        isinstance(environment, (ContinuousLayout, DMControlEnvironment)) != continuous
        for environment in environments
    ):
        raise ValueError("source distance batch cannot mix environment types")
    dm_control_states: list | None = None
    if environments is not None and len(environments) and isinstance(
        environments[0], DMControlEnvironment,
    ):
        if source_rule_names is None or len(source_rule_names) != len(environments):
            raise ValueError("dm_control source labels require aligned rule metadata")
        current_rows, action_rows, successor_rows, dm_control_states = [], [], [], []
        for environment_index, query_index in zip(
            environment_indices, query_indices, strict=True,
        ):
            source_environment = environments[int(environment_index)]
            rule = dm_control_rule_from_name(source_rule_names[int(environment_index)])
            key = ("dm_control_source_label_pool", int(environment_index))
            if key not in distance_cache:
                pool,cache_status=dm_control_source_label_pool(source_environment,rule,
                    arrays["query_action"].shape[1],rng,distance_cache.get(('public_label_pool_cache_directory',)))
                statistics=distance_cache.setdefault(('public_label_pool_cache_statistics',),{})
                statistics[cache_status]=statistics.get(cache_status,0)+1
                distance_cache[key] = pool
            row = distance_cache[key][int(query_index)]
            current_rows.append(row[0])
            action_rows.append(row[1])
            successor_rows.append(row[2])
            dm_control_states.append(row[3])
        current = torch.from_numpy(np.stack(current_rows)).to(device)
        action = torch.from_numpy(np.stack(action_rows)).to(device)
        successor = torch.from_numpy(np.stack(successor_rows)).to(device)
    if rollout_horizon > 1:
        # True source physics generates labels only; imagined WM inputs contain
        # the current image, candidate actions and unchanged raw context.
        action_dim = (
            environments[0].action_dim
            if isinstance(environments[0], DMControlEnvironment) else 2
        ) if continuous else None
        later_actions = (
            rng.uniform(
                -1.0, 1.0,
                size=(batch_size, rollout_horizon - 1, action_dim),
            ).astype(np.float32)
            if continuous else
            rng.integers(5, size=(batch_size, rollout_horizon - 1))
        )
        action = torch.cat((
            action[:, None, :] if continuous else action[:, None],
            torch.from_numpy(later_actions).to(device),
        ), dim=1)
    goals = []
    labels = []
    fields, positions = [], []
    for batch_index, (environment, observation) in enumerate(zip(
        environment_indices, successor.cpu().numpy(), strict=True,
    )):
        if environments is None:
            raise ValueError("source environments are required for RGB distance labels")
        source_environment = environments[int(environment)]
        state = (
            dm_control_states[batch_index]
            if dm_control_states is not None else
            public_observation_state(observation, source_environment)
        )
        if rollout_horizon > 1:
            rule_name = source_rule_names[int(environment)]
            rule = (
                dm_control_rule_from_name(rule_name)
                if isinstance(source_environment, DMControlEnvironment) else
                continuous_rule_from_name(rule_name)
                if continuous else rule_from_name(rule_name)
            )
            for candidate in later_actions[batch_index]:
                public_action = candidate if continuous else int(candidate)
                state = public_transition(
                    source_environment, state, public_action, rule,
                )
        if supervision_type in future_supervision_types:
            rule_name = source_rule_names[int(environment)]
            rule = (
                dm_control_rule_from_name(rule_name)
                if isinstance(source_environment, DMControlEnvironment) else
                continuous_rule_from_name(rule_name)
                if continuous else rule_from_name(rule_name)
            )
            future_steps = int(rng.integers(maximum_future_steps + 1))
            future_state = state
            for _ in range(future_steps):
                future_action = (
                    rng.uniform(
                        -1.0, 1.0,
                        size=(source_environment.action_dim
                              if isinstance(source_environment, DMControlEnvironment)
                              else 2),
                    ).astype(np.float32)
                    if continuous else int(rng.integers(5))
                )
                future_state = public_transition(
                    source_environment, future_state, future_action, rule,
                )
            if supervision_type == "temporal_distance":
                goals.append(public_render(source_environment, future_state))
                labels.append(future_steps / maximum_future_steps)
                continue
            positive = bool(rng.random() < positive_fraction)
            if positive:
                goal_observation = public_render(source_environment, future_state)
                label = 0.0
            else:
                candidates = arrays["query_successor"][int(environment)]
                goal_observation = candidates[int(rng.integers(len(candidates)))]
                current_observation = public_render(source_environment, state)
                for _ in range(32):
                    if not np.array_equal(goal_observation, current_observation):
                        break
                    goal_observation = candidates[int(rng.integers(len(candidates)))]
                if np.array_equal(goal_observation, current_observation):
                    raise ValueError("could not sample a distinct random contrast frame")
                label = 1.0
            goals.append(goal_observation)
            labels.append(label)
            continue
        if isinstance(source_environment, DMControlEnvironment):
            pool = distance_cache[
                ("dm_control_source_label_pool", int(environment))
            ]
            goal_row = pool[int(rng.integers(len(pool)))]
            goal = goal_row[3]
            distance = dm_control_goal_distance(
                source_environment, state, goal,
                dm_control_angular_velocity_scale,
            )
            goals.append(goal_row[2])
            # Express task-space distance in nominal 2 cm control increments.
            labels.append(distance / 0.02 / normalization)
            continue
        if isinstance(source_environment, ContinuousLayout):
            goal = None
            distance = None
            for _ in range(256):
                candidate = continuous_free_position(source_environment, rng)
                try:
                    candidate_distance = continuous_shortest_path_distance(
                        source_environment, state, candidate,
                    )
                except ValueError:
                    continue
                goal, distance = candidate, candidate_distance
                break
            if goal is None or distance is None:
                raise ValueError(
                    "continuous source successor has no sampled reachable goal"
                )
            goals.append(render_continuous_observation(source_environment, goal))
            # Use nominal environment steps so the canonical /32 scale remains
            # comparable across discrete and continuous benchmarks.
            labels.append(
                distance / source_environment.step_size / normalization
            )
            continue
        if isinstance(source_environment, KeyDoorLayout):
            layout = source_environment
            goal = keydoor_source_distance_goal(layout, rng)
            if supervision_type == 'keydoor_static_geodesic':
                # This named ablation removes key/lock conditions from labels
                # only. Query/context RGB and public goal sampling are identical.
                key = ('keydoor_static_geometry', layout.grid.tobytes(), goal.position)
                if key not in distance_cache:
                    distance_cache[key] = distance_field(layout.grid, goal.position)
                value = int(distance_cache[key][state.position])
                if value < 0:
                    raise ValueError('source KeyDoor successor cannot reach static-map goal')
                goals.append(render_keydoor_observation(layout, goal))
                labels.append(value / normalization)
                continue
            label_rule = (rule_from_name(source_rule_names[int(environment)])
                          if supervision_type == "mechanism_action_distance" else None)
            key = ("keydoor_goal", layout.grid.tobytes(), layout.keys, layout.doors, goal, label_rule)
            if key not in distance_cache:
                distance_cache[key] = keydoor_goal_distances(layout, goal, label_rule)
            if state not in distance_cache[key]:
                raise ValueError("source Keydoor successor cannot reach sampled goal")
            goals.append(render_keydoor_observation(layout, goal))
            labels.append(distance_cache[key][state] / normalization)
            if global_field:
                rows, columns = layout.grid.shape
                field_key = ("keydoor_global_field", key, normalization, unreachable_distance)
                if field_key not in distance_cache:
                    field = np.full(((layout.all_keys + 1) * rows, columns),
                                    float(unreachable_distance), dtype=np.float32)
                    for value, steps in distance_cache[key].items():
                        field[value.keys * rows + value.position[0], value.position[1]] = steps
                    distance_cache[field_key] = field / normalization
                fields.append(distance_cache[field_key])
                positions.append(state.keys * rows * columns + state.position[0] * columns + state.position[1])
            continue
        if supervision_type in {"mechanism_action_distance", "geodesic_mechanism_reachable"}:
            if not isinstance(source_environment, np.ndarray):
                raise ValueError(
                    "mechanism action distance is defined only for MechanismGrid"
                )
            rule_name = source_rule_names[int(environment)]
            rule = rule_from_name(rule_name)
            if global_field or mechanism_label_backend == "all_pairs":
                states, lookup, matrix, _ = mechanism_action_group_table(
                    source_environment, int(environment), rule_name, distance_cache,
                )
                source_row = matrix[lookup[state]]
                reachable = np.flatnonzero(source_row >= 0)
                goal_index = int(reachable[int(rng.integers(len(reachable)))])
                goal = states[goal_index]
                goals.append(render_observation(source_environment, goal))
                labels.append(source_label(source_environment, state, goal, source_row[goal_index]))
                if global_field:
                    field_key = ("global_mechanism_field", int(environment), goal, rule_name)
                    if field_key not in distance_cache:
                        field = np.full(source_environment.shape, float(unreachable_distance), dtype=np.float32)
                        for index, position in enumerate(states):
                            value = int(matrix[index, goal_index])
                            if value >= 0:
                                field[position] = value
                        distance_cache[field_key] = field / normalization
                    fields.append(distance_cache[field_key])
                    positions.append(int(state[0] * source_environment.shape[1] + state[1]))
                continue
            key = (
                "mechanism_action_distance", int(environment), state,
                rule_name,
            )
            if key not in distance_cache:
                distance_cache[key] = reachable_distances(
                    source_environment, rule, state,
                )
            distances = distance_cache[key]
            candidates = tuple(distances)
            goal = candidates[int(rng.integers(len(candidates)))]
            goals.append(render_observation(source_environment, goal))
            labels.append(source_label(source_environment, state, goal, distances[goal]))
            continue
        grid = source_environment
        free = np.argwhere(grid == 0)
        goal = tuple(map(int, free[int(rng.integers(len(free)))]))
        position = state
        key = (grid.tobytes(), goal)
        if key not in distance_cache:
            distance_cache[key] = distance_field(grid, goal)
        value = float(distance_cache[key][position])
        if value < 0:
            raise ValueError("source successor is unreachable from sampled goal")
        goals.append(render_observation(grid, goal))
        labels.append(value / normalization)
    return (
        current, action, context_current, context_action, context_successor,
        torch.from_numpy(np.stack(goals)).to(device),
        ({"scalar": torch.tensor(labels, dtype=torch.float32, device=device),
          "field": torch.from_numpy(np.stack(fields)).to(device),
          "position": torch.tensor(positions, dtype=torch.long, device=device)}
         if global_field else torch.tensor(labels, dtype=torch.float32, device=device)),
    )


def mechanism_goal_candidate_sets(
    distances: np.ndarray, successor_indices: np.ndarray, current_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return reachable, unique-decision, and irreversible-risk source goals."""
    reachable = np.flatnonzero(distances[current_index] > 0)
    if not len(reachable):
        reachable = np.asarray([current_index], dtype=np.int64)
    action_costs = distances[successor_indices[current_index]][:, reachable]
    finite_costs = np.where(
        action_costs >= 0, action_costs, np.iinfo(np.int16).max,
    )
    best = finite_costs.min(axis=0, keepdims=True)
    unique_mask = (finite_costs == best).sum(axis=0) == 1
    unique = reachable[unique_mask]
    trap_unique = reachable[
        unique_mask & np.any(action_costs < 0, axis=0)
    ]
    return reachable, unique, trap_unique


def mechanism_oracle_path_candidate_indices(
    distances: np.ndarray, start_index: int, goal_index: int,
) -> np.ndarray:
    """Return nonterminal states lying on a minimum-action source path.

    ``distances[i,j]`` is the source-only minimum real-action count from
    state ``i`` to state ``j``.  This helper constructs labels and sampling
    support only; its output is never exposed to a learner or planner.
    """
    oracle = int(distances[start_index, goal_index])
    if oracle < 1:
        raise ValueError("source navigation task must have positive distance")
    from_start = distances[start_index]
    to_goal = distances[:, goal_index]
    return np.flatnonzero(
        (from_start >= 0)
        & (to_goal >= 1)
        & (from_start + to_goal == oracle)
    )


def mechanism_action_group_table(
    grid: np.ndarray, environment_index: int, rule_name: str,
    distance_cache: dict,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int], np.ndarray, np.ndarray]:
    """Cache source-only all-pairs action distances for one visible task."""
    key = ("mechanism_action_group_table", environment_index, rule_name)
    if key not in distance_cache:
        rule = rule_from_name(rule_name)
        states = [tuple(map(int, cell)) for cell in np.argwhere(grid == 0)]
        state_index = {state: offset for offset, state in enumerate(states)}
        predecessor_indices = [[] for _ in states]
        successor_indices = np.empty((len(states), 5), dtype=np.int32)
        for start_index, start in enumerate(states):
            for action in range(5):
                following_index = state_index[
                    public_transition(grid, start, action, rule)
                ]
                successor_indices[start_index, action] = following_index
                predecessor_indices[following_index].append(start_index)
        distances = np.full((len(states), len(states)), -1, dtype=np.int16)
        for goal_index in range(len(states)):
            distances[goal_index, goal_index] = 0
            pending = deque([goal_index])
            while pending:
                following_index = pending.popleft()
                value = distances[following_index, goal_index] + 1
                for predecessor_index in predecessor_indices[following_index]:
                    if distances[predecessor_index, goal_index] < 0:
                        distances[predecessor_index, goal_index] = value
                        pending.append(predecessor_index)
        distance_cache[key] = (
            states, state_index, distances, successor_indices,
        )
    return distance_cache[key]


def collect_source_policy_occupancy(
    environments: list[np.ndarray], source_rule_names: list[str],
    source_map_seeds: list[int], oracle_step_range: list[int],
    episode_budget: int, action_selector,
) -> dict[int, list[tuple[tuple[int, int], tuple[int, int]]]]:
    """Collect source-only state/goal support visited by a frozen policy.

    The callback receives public rendered current/goal observations and source
    row indices, and returns one public action per active task.  True source
    transitions are used only to construct a training sampling distribution;
    no state tuple or label is returned to the learner or persisted to arrays.
    """
    if (len(environments) != len(source_rule_names)
            or len(environments) != len(source_map_seeds)):
        raise ValueError("source policy occupancy metadata must be aligned")
    if (len(oracle_step_range) != 2
            or oracle_step_range[0] < 1
            or oracle_step_range[0] > oracle_step_range[1]
            or episode_budget < 1):
        raise ValueError("invalid source policy occupancy task")
    states, goals, rules = [], [], []
    for grid, rule_name, seed in zip(
        environments, source_rule_names, source_map_seeds, strict=True,
    ):
        if not isinstance(grid, np.ndarray):
            raise ValueError("source policy occupancy requires MechanismGrid")
        start, goal, _ = fixed_navigation_task(
            int(seed), rule_name,
            minimum_oracle_steps=int(oracle_step_range[0]),
            maximum_oracle_steps=int(oracle_step_range[1]),
            grid=grid,
        )
        states.append(start)
        goals.append(goal)
        rules.append(rule_from_name(rule_name))
    occupancy: dict[int, list[tuple[tuple[int, int], tuple[int, int]]]] = {
        index: [] for index in range(len(environments))
    }
    active = list(range(len(environments)))
    for _ in range(int(episode_budget)):
        if not active:
            break
        current_images = np.stack([
            render_observation(environments[index], states[index])
            for index in active
        ])
        goal_images = np.stack([
            render_observation(environments[index], goals[index])
            for index in active
        ])
        actions = np.asarray(action_selector(
            np.asarray(active, dtype=np.int64), current_images, goal_images,
        ))
        if (actions.shape != (len(active),)
                or not np.issubdtype(actions.dtype, np.integer)
                or np.any((actions < 0) | (actions >= 5))):
            raise ValueError("source occupancy selector returned invalid actions")
        next_active = []
        for index, action in zip(active, actions, strict=True):
            occupancy[index].append((states[index], goals[index]))
            states[index] = public_transition(
                environments[index], states[index], int(action), rules[index],
            )
            if states[index] != goals[index]:
                next_active.append(index)
        active = next_active
    return occupancy


def sample_mechanism_action_group_batch(
    arrays: dict[str, np.ndarray], batch_size: int, context_count: int,
    rng: np.random.Generator, device: torch.device, distance_cache: dict,
    *, task_groups: int = 4, environments: list | None = None,
    source_rule_names: list[str] | None = None,
    source_map_seeds: list[int] | None = None,
    supervision_type: str = "mechanism_action_ranking",
    normalization: float = 1.0,
    grouped_goal_sampling: dict | None = None,
    return_environment_indices: bool = False,
    imagined_prefix_horizon: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Sample all-action source labels for ranking or calibrated value heads.

    The returned learner inputs remain public current/context/goal images and
    actions are supplied later as the complete public vocabulary.  Exact
    source dynamics construct only the source label.  Grouped-value labels use
    a finite one-step-worse-than-the-environment-maximum penalty for an
    unreachable successor, so every candidate remains on one absolute scale.
    """
    if supervision_type not in {
        "mechanism_action_ranking", "mechanism_grouped_value",
        "mechanism_grouped_advantage", "mechanism_action_distribution",
    }:
        raise ValueError("unsupported grouped mechanism supervision")
    if normalization <= 0:
        raise ValueError("grouped mechanism normalization must be positive")
    policy = grouped_goal_sampling or {"type": "uniform"}
    if (imagined_prefix_horizon is not None
            and (isinstance(imagined_prefix_horizon, bool)
                 or not isinstance(imagined_prefix_horizon, int)
                 or imagined_prefix_horizon < 0)):
        raise ValueError("imagined prefix horizon must be a nonnegative integer")
    if (imagined_prefix_horizon is not None
            and policy.get("type") not in (
                "uniform", "oracle_trajectory_mixture",
            )):
        raise ValueError(
            "imagined prefixes require uniform or oracle-trajectory sampling"
        )
    if policy.get("type") not in {
        "uniform", "critical_mixture", "navigation_distance_balanced",
        "navigation_distance_mixture", "goal_first_navigation_occupancy",
        "oracle_trajectory_mixture",
        "source_policy_occupancy_mixture", "mechanism_contrast",
        "mechanism_contrast_mixture",
        "source_policy_occupancy_contrast_mixture",
    }:
        raise ValueError("unsupported grouped mechanism goal sampling")
    if policy["type"] == "critical_mixture" and set(policy) != {
        "type", "critical_fraction", "trap_fraction",
    }:
        raise ValueError("invalid critical grouped mechanism goal sampling")
    if policy["type"] == "critical_mixture" and (
        isinstance(policy["critical_fraction"], bool)
        or not isinstance(policy["critical_fraction"], (int, float))
        or not 0 <= policy["critical_fraction"] <= 1
        or isinstance(policy["trap_fraction"], bool)
        or not isinstance(policy["trap_fraction"], (int, float))
        or not 0 <= policy["trap_fraction"] <= 1
    ):
        raise ValueError("invalid critical grouped mechanism goal fractions")
    if policy["type"] == "navigation_distance_balanced" and (
        set(policy) != {"type", "maximum_distance"}
        or isinstance(policy["maximum_distance"], bool)
        or not isinstance(policy["maximum_distance"], int)
        or policy["maximum_distance"] < 1
    ):
        raise ValueError("invalid navigation-distance goal sampling")
    if policy["type"] == "navigation_distance_mixture" and (
        set(policy) != {"type", "maximum_distance", "curriculum_fraction"}
        or isinstance(policy["maximum_distance"], bool)
        or not isinstance(policy["maximum_distance"], int)
        or policy["maximum_distance"] < 1
        or isinstance(policy["curriculum_fraction"], bool)
        or not isinstance(policy["curriculum_fraction"], (int, float))
        or not 0 <= policy["curriculum_fraction"] <= 1
    ):
        raise ValueError("invalid navigation-distance mixture sampling")
    if policy["type"] == "goal_first_navigation_occupancy" and (
        set(policy) != {"type", "maximum_distance"}
        or isinstance(policy["maximum_distance"], bool)
        or not isinstance(policy["maximum_distance"], int)
        or policy["maximum_distance"] < 1
    ):
        raise ValueError("invalid goal-first navigation occupancy sampling")
    if policy["type"] == "oracle_trajectory_mixture" and (
        set(policy) != {"type", "oracle_step_range", "curriculum_fraction"}
        or not isinstance(policy["oracle_step_range"], list)
        or len(policy["oracle_step_range"]) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in policy["oracle_step_range"]
        )
        or policy["oracle_step_range"][0] < 1
        or policy["oracle_step_range"][0] > policy["oracle_step_range"][1]
        or isinstance(policy["curriculum_fraction"], bool)
        or not isinstance(policy["curriculum_fraction"], (int, float))
        or not 0 <= policy["curriculum_fraction"] <= 1
    ):
        raise ValueError("invalid oracle-trajectory mixture sampling")
    if policy["type"] == "source_policy_occupancy_mixture" and (
        set(policy) != {
            "type", "oracle_step_range", "curriculum_fraction",
            "episode_budget", "context_count",
        }
        or not isinstance(policy["oracle_step_range"], list)
        or len(policy["oracle_step_range"]) != 2
        or policy["oracle_step_range"][0] < 1
        or policy["oracle_step_range"][0] > policy["oracle_step_range"][1]
        or not 0 <= float(policy["curriculum_fraction"]) <= 1
        or int(policy["episode_budget"]) < 1
        or int(policy["context_count"]) < 1
    ):
        raise ValueError("invalid source-policy occupancy sampling")
    if policy["type"] == "source_policy_occupancy_contrast_mixture" and (
        set(policy) != {
            "type", "oracle_step_range", "curriculum_fraction",
            "episode_budget", "context_count", "contrast_fraction",
            "complete_maps",
        }
        or not isinstance(policy["oracle_step_range"], list)
        or len(policy["oracle_step_range"]) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in policy["oracle_step_range"]
        )
        or policy["oracle_step_range"][0] < 1
        or policy["oracle_step_range"][0] > policy["oracle_step_range"][1]
        or isinstance(policy["curriculum_fraction"], bool)
        or not isinstance(policy["curriculum_fraction"], (int, float))
        or not 0 <= policy["curriculum_fraction"] <= 1
        or isinstance(policy["episode_budget"], bool)
        or not isinstance(policy["episode_budget"], int)
        or policy["episode_budget"] < 1
        or isinstance(policy["context_count"], bool)
        or not isinstance(policy["context_count"], int)
        or policy["context_count"] < 1
        or isinstance(policy["contrast_fraction"], bool)
        or not isinstance(policy["contrast_fraction"], (int, float))
        or not 0 < policy["contrast_fraction"] < 1
        or isinstance(policy["complete_maps"], bool)
        or not isinstance(policy["complete_maps"], int)
        or policy["complete_maps"] < 1
    ):
        raise ValueError(
            "invalid source-policy occupancy/contrast mixture sampling"
        )
    if (policy["type"] == "mechanism_contrast"
            and policy != {"type": "mechanism_contrast"}):
        raise ValueError("invalid mechanism-contrast sampling")
    if policy["type"] == "mechanism_contrast_mixture" and (
        set(policy) != {"type", "contrast_fraction", "complete_maps"}
        or isinstance(policy["contrast_fraction"], bool)
        or not isinstance(policy["contrast_fraction"], (int, float))
        or not 0 < policy["contrast_fraction"] < 1
        or isinstance(policy["complete_maps"], bool)
        or not isinstance(policy["complete_maps"], int)
        or policy["complete_maps"] < 1
    ):
        raise ValueError("invalid mechanism-contrast mixture sampling")
    if (environments is None or source_rule_names is None
            or len(environments) != len(source_rule_names)):
        raise ValueError("action-ranking labels require aligned source metadata")
    if (policy["type"] == "oracle_trajectory_mixture"
            and (source_map_seeds is None
                 or len(source_map_seeds) != len(environments))):
        raise ValueError(
            "oracle-trajectory sampling requires aligned source map seeds"
        )
    contrast_goal_indices = None
    contrast_batch = (
        policy["type"] == "mechanism_contrast"
        or (
            policy["type"] in {
                "mechanism_contrast_mixture",
                "source_policy_occupancy_contrast_mixture",
            }
            and rng.random() < float(policy["contrast_fraction"])
        )
    )
    if contrast_batch:
        if source_map_seeds is None or len(source_map_seeds) != len(environments):
            raise ValueError(
                "mechanism contrast requires aligned source map seeds"
            )
        by_map: dict[int, list[int]] = {}
        for index, seed in enumerate(source_map_seeds):
            by_map.setdefault(int(seed), []).append(index)
        eligible = [rows for rows in by_map.values() if len(rows) >= task_groups]
        if not eligible:
            raise ValueError(
                "mechanism contrast requires complete same-map rule sets"
            )
        selected = np.asarray(
            rng.choice(eligible[int(rng.integers(len(eligible)))],
                       size=task_groups, replace=False),
            dtype=np.int64,
        )
        grids = [environments[int(index)] for index in selected]
        if any(not isinstance(grid, np.ndarray) for grid in grids):
            raise ValueError("mechanism contrast is MechanismGrid-only")
        reference = grids[0]
        if any(not np.array_equal(reference, grid) for grid in grids[1:]):
            raise ValueError("mechanism contrast selected mismatched maps")
        tables = [mechanism_action_group_table(
            reference, int(index), source_rule_names[int(index)],
            distance_cache,
        ) for index in selected]
        states = tables[0][0]
        if any(table[0] != states for table in tables[1:]):
            raise ValueError("same-map mechanism states do not align")
        per_group = batch_size // task_groups
        shared_current, shared_goal = [], []
        for _ in range(per_group):
            for _attempt in range(256):
                current_index = int(rng.integers(len(states)))
                reachable = np.ones(len(states), dtype=bool)
                reachable[current_index] = False
                for _, _, distances, _ in tables:
                    reachable &= distances[current_index] >= 1
                candidates = np.flatnonzero(reachable)
                if len(candidates):
                    shared_current.append(current_index)
                    shared_goal.append(int(rng.choice(candidates)))
                    break
            else:
                raise ValueError(
                    "mechanism contrast found no jointly reachable source pair"
                )
        shared_current = np.asarray(shared_current, dtype=np.int64)
        environment_indices = np.repeat(selected, per_group)
        current_indices = np.tile(shared_current, task_groups)
        contrast_goal_indices = np.tile(
            np.asarray(shared_goal, dtype=np.int64), task_groups,
        )
        current_images = np.stack([
            render_observation(reference, states[int(index)])
            for index in current_indices
        ])
        sampled = (
            torch.from_numpy(current_images).to(device),
            torch.zeros(batch_size, dtype=torch.long, device=device),
            torch.from_numpy(current_images.copy()).to(device),
            torch.from_numpy(
                arrays["context_current"][selected, :context_count].copy()
            ).to(device),
            torch.from_numpy(
                arrays["context_action"][selected, :context_count].copy()
            ).to(device),
            torch.from_numpy(
                arrays["context_successor"][selected, :context_count].copy()
            ).to(device),
            environment_indices,
        )
    else:
        sampled = sample_transition_batch(
            arrays, batch_size, context_count, rng, device,
            task_groups=task_groups, return_environment_indices=True,
        )
    (current, _action, _successor, context_current, context_action,
     context_successor, environment_indices) = sampled
    goals, labels, sampled_currents = [], [], []
    prefix_starts, prefix_actions = [], []
    for sample_offset, (environment_index, observation) in enumerate(zip(
        environment_indices, current.cpu().numpy(), strict=True,
    )):
        index = int(environment_index)
        grid = environments[index]
        if isinstance(grid, KeyDoorLayout):
            if (supervision_type != "mechanism_grouped_value"
                    or policy != {"type": "uniform"}
                    ):
                raise ValueError("KeyDoor grouped values require uniform source sampling and absolute action-distance labels")
            rule_name = source_rule_names[index]
            rule = rule_from_name(rule_name)
            state = public_observation_state(observation, grid)
            goal = keydoor_source_distance_goal(grid, rng)
            prefix_start=observation
            sampled_prefix=np.empty(0,dtype=np.int64)
            if imagined_prefix_horizon:
                sampled_prefix=rng.integers(0,5,size=imagined_prefix_horizon,dtype=np.int64)
                for public_action in sampled_prefix:
                    state=public_transition(grid,state,int(public_action),rule)
                observation=public_render(grid,state)
            key = ("keydoor_goal", grid.grid.tobytes(), grid.keys, grid.doors, goal, rule)
            if key not in distance_cache:
                distance_cache[key] = keydoor_goal_distances(grid, goal, rule)
            distances = distance_cache[key]
            if state not in distances:
                raise ValueError("source KeyDoor current cannot reach its sampled goal")
            penalty = max(distances.values()) + 1
            costs = np.asarray([
                distances.get(public_transition(grid, state, action, rule), penalty)
                for action in range(5)
            ], dtype=np.float32)
            sampled_currents.append(observation)
            if imagined_prefix_horizon is not None:
                prefix_starts.append(prefix_start)
                prefix_actions.append(sampled_prefix)
            goals.append(public_render(grid, goal))
            labels.append(costs / float(normalization))
            statistics = distance_cache.setdefault(("grouped_goal_sampling_statistics",), {
                "benchmark": "keydoor", "samples": 0, "unique_decision_samples": 0,
                "goal_inventory": "all_keys", "goal_region": "registered last chamber",
                "current_to_goal_distance_histogram": {},
            })
            statistics["samples"] += 1
            statistics["unique_decision_samples"] += int(np.count_nonzero(costs == costs.min()) == 1)
            histogram = statistics["current_to_goal_distance_histogram"]
            remaining = str(distances[state]);histogram[remaining] = histogram.get(remaining, 0) + 1
            continue
        if not isinstance(grid, np.ndarray):
            raise ValueError(
                "mechanism action ranking is defined only for MechanismGrid"
            )
        rule_name = source_rule_names[index]
        rule = rule_from_name(rule_name)
        states, state_index, distances, successor_indices = (
            mechanism_action_group_table(
                grid, index, rule_name, distance_cache,
            )
        )
        oracle_trajectory_branch = (
            policy["type"] == "oracle_trajectory_mixture"
            and rng.random() < float(policy["curriculum_fraction"])
        )
        occupancy = distance_cache.get(
            ("source_policy_occupancy", index, rule_name), []
        )
        reachable_occupancy = [
            (candidate_state, candidate_goal)
            for candidate_state, candidate_goal in occupancy
            if distances[
                state_index[candidate_state], state_index[candidate_goal]
            ] >= 1
        ]
        policy_occupancy_branch = (
            policy["type"] in {
                "source_policy_occupancy_mixture",
                "source_policy_occupancy_contrast_mixture",
            }
            and not contrast_batch
            and rng.random() < float(policy["curriculum_fraction"])
            and bool(reachable_occupancy)
        )
        if contrast_goal_indices is not None:
            state = public_observation_state(observation, grid)
            current_index = state_index[state]
            goal_index = int(contrast_goal_indices[sample_offset])
            sampled_currents.append(observation)
        elif policy_occupancy_branch:
            state, selected_goal = reachable_occupancy[
                int(rng.integers(len(reachable_occupancy)))
            ]
            current_index = state_index[state]
            goal_index = state_index[selected_goal]
            sampled_currents.append(render_observation(grid, state))
        elif oracle_trajectory_branch:
            minimum, maximum = map(int, policy["oracle_step_range"])
            task_key = (
                "oracle_navigation_task", index, rule_name,
                minimum, maximum,
            )
            if task_key not in distance_cache:
                distance_cache[task_key] = fixed_navigation_task(
                    int(source_map_seeds[index]), rule_name,
                    minimum_oracle_steps=minimum, grid=grid,
                    maximum_oracle_steps=maximum,
                )
            start, goal, _ = distance_cache[task_key]
            start_index = state_index[start]
            goal_index = state_index[goal]
            path_candidates = mechanism_oracle_path_candidate_indices(
                distances, start_index, goal_index,
            )
            remaining = distances[path_candidates, goal_index]
            if imagined_prefix_horizon is not None:
                eligible = remaining >= imagined_prefix_horizon + 1
                path_candidates = path_candidates[eligible]
                remaining = remaining[eligible]
                if not len(path_candidates):
                    raise ValueError(
                        "oracle task is shorter than imagined prefix"
                    )
            selected_distance = int(rng.choice(np.unique(remaining)))
            current_index = int(rng.choice(
                path_candidates[remaining == selected_distance]
            ))
            state = states[current_index]
            sampled_currents.append(render_observation(grid, state))
        elif policy["type"] == "goal_first_navigation_occupancy":
            maximum = int(policy["maximum_distance"])
            candidate_goals = np.flatnonzero(np.any(
                (distances >= 1) & (distances <= maximum), axis=0,
            ))
            goal_index = int(rng.choice(candidate_goals))
            remaining = distances[:, goal_index]
            available_distances = np.unique(
                remaining[(remaining >= 1) & (remaining <= maximum)]
            )
            selected_distance = int(rng.choice(available_distances))
            current_candidates = np.flatnonzero(
                remaining == selected_distance
            )
            current_index = int(rng.choice(current_candidates))
            state = states[current_index]
            sampled_currents.append(render_observation(grid, state))
        else:
            state = public_observation_state(observation, grid)
            current_index = state_index[state]
            sampled_currents.append(observation)
        if imagined_prefix_horizon is not None:
            prefix_starts.append(render_observation(grid, state))
            if oracle_trajectory_branch:
                actions = []
                for _ in range(imagined_prefix_horizon):
                    eligible = []
                    for candidate in range(5):
                        following = public_transition(
                            grid, state, candidate, rule,
                        )
                        if distances[
                            state_index[following], goal_index
                        ] >= 0:
                            eligible.append(candidate)
                    if not eligible:
                        raise ValueError(
                            "oracle-prefix sampling lost source goal reachability"
                        )
                    action = int(rng.choice(eligible))
                    actions.append(action)
                    state = public_transition(grid, state, action, rule)
                actions = np.asarray(actions, dtype=np.int64)
            else:
                actions = rng.integers(
                    0, 5, size=imagined_prefix_horizon, dtype=np.int64,
                )
                for action in actions:
                    state = public_transition(grid, state, int(action), rule)
            current_index = state_index[state]
            sampled_currents[-1] = render_observation(grid, state)
            prefix_actions.append(actions)
        reachable_goals, unique_goals, trap_unique_goals = (
            mechanism_goal_candidate_sets(
                distances, successor_indices, current_index,
            )
        )
        selected_pool = reachable_goals
        critical_branch = False
        if (policy["type"] == "critical_mixture"
                and rng.random() < float(policy["critical_fraction"])):
            critical_branch = True
            if (len(trap_unique_goals)
                    and rng.random() < float(policy["trap_fraction"])):
                selected_pool = trap_unique_goals
            elif len(unique_goals):
                selected_pool = unique_goals
        curriculum_branch = (
            policy["type"] == "navigation_distance_balanced"
            or (
                policy["type"] == "navigation_distance_mixture"
                and rng.random() < float(policy["curriculum_fraction"])
            )
        )
        if contrast_goal_indices is not None:
            selected_pool = np.asarray([goal_index], dtype=np.int64)
            curriculum_branch = True
        elif policy_occupancy_branch:
            selected_pool = np.asarray([goal_index], dtype=np.int64)
            curriculum_branch = True
        elif oracle_trajectory_branch:
            selected_pool = np.asarray([goal_index], dtype=np.int64)
            curriculum_branch = True
        elif policy["type"] == "goal_first_navigation_occupancy":
            selected_pool = np.asarray([goal_index], dtype=np.int64)
            curriculum_branch = True
        elif curriculum_branch:
            remaining = distances[current_index, selected_pool]
            eligible = (
                (remaining >= 1)
                & (remaining <= int(policy["maximum_distance"]))
            )
            selected_pool = selected_pool[eligible]
            if not len(selected_pool):
                selected_pool = np.asarray([current_index], dtype=np.int64)
            remaining = distances[current_index, selected_pool]
            selected_distance = int(rng.choice(np.unique(remaining)))
            selected_pool = selected_pool[remaining == selected_distance]
        goal_index = int(rng.choice(selected_pool))
        statistics = distance_cache.setdefault(
            ("grouped_goal_sampling_statistics",), {
                "samples": 0, "critical_branch_samples": 0,
                "unique_decision_samples": 0,
                "trap_risk_samples": 0,
                "navigation_curriculum_samples": 0,
                "oracle_trajectory_samples": 0,
                "source_policy_occupancy_samples": 0,
                "current_to_goal_distance_histogram": {},
            },
        )
        statistics["samples"] += 1
        statistics["critical_branch_samples"] += int(critical_branch)
        statistics["navigation_curriculum_samples"] += int(
            curriculum_branch
        )
        statistics["oracle_trajectory_samples"] += int(
            oracle_trajectory_branch
        )
        statistics["source_policy_occupancy_samples"] += int(
            policy_occupancy_branch
        )
        statistics["unique_decision_samples"] += int(
            bool(np.any(unique_goals == goal_index))
        )
        statistics["trap_risk_samples"] += int(
            bool(np.any(trap_unique_goals == goal_index))
        )
        selected_distance = int(distances[current_index, goal_index])
        histogram = statistics["current_to_goal_distance_histogram"]
        histogram[str(selected_distance)] = (
            int(histogram.get(str(selected_distance), 0)) + 1
        )
        action_costs = distances[successor_indices[current_index], goal_index]
        reachable_costs = action_costs[action_costs >= 0]
        if not len(reachable_costs):
            raise ValueError("source goal has no reachable first action")
        best = int(reachable_costs.min())
        if supervision_type == "mechanism_action_ranking":
            labels.append(action_costs == best)
        elif supervision_type == "mechanism_grouped_advantage":
            labels.append(
                action_costs.astype(np.float32) - float(selected_distance)
            )
        else:
            maximum_reachable = int(distances.max())
            calibrated = np.where(
                action_costs >= 0, action_costs, maximum_reachable + 1,
            ).astype(np.float32)
            labels.append(calibrated / float(normalization))
        goals.append(render_observation(grid, states[goal_index]))
    batch = (
        torch.from_numpy(np.stack(sampled_currents)).to(device),
        context_current, context_action, context_successor,
        torch.from_numpy(np.stack(goals)).to(device),
        torch.from_numpy(np.stack(labels)).to(device),
    )
    if imagined_prefix_horizon is not None:
        batch += (
            torch.from_numpy(np.stack(prefix_starts)).to(device),
            torch.from_numpy(np.stack(prefix_actions)).to(device),
        )
    return (*batch, np.asarray(environment_indices, dtype=np.int64)) if (
        return_environment_indices
    ) else batch
