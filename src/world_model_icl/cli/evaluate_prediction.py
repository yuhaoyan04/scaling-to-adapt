#!/usr/bin/env python3
"""Evaluate next-observation latent prediction before invoking any planner."""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from world_model_icl.paths import project_root, ensure_writable_output

ROOT = project_root()

from world_model_icl.metrics import (  # noqa: E402
    latent_dispersion_diagnostics, verified_dm_control_query_states,
    distance_error_summary, prediction_summaries, mechanism_effect_counts,
)
from world_model_icl.adaptation import (  # noqa: E402
    adaptation_hyperparameters_for_context, adaptation_update_budget,
    explicitly_adapted_world_model,
)
from world_model_icl.checkpoint import load_distance_head, load_world_model, validate_head_source_identity  # noqa: E402
from world_model_icl.distance import score_distance_head  # noqa: E402
from world_model_icl.compute import execution_metadata, configure_execution, configure_module_execution, configure_evaluation_numerics  # noqa: E402
from world_model_icl.data import (  # noqa: E402
    adaptation_selection_spec, retrospective_adaptation_spec, context_intervention_spec, intervened_context_records,
    experiment_data_spec, experiment_distance_head_spec, experiment_model_spec,
    experiment_navigation_task_spec, experiment_planner_spec,
    evaluation_data_source_experiment, evaluation_dataset_owner_matches,
    evaluation_context_counts, file_sha256, load_config, load_dataset,
    load_intervention_context_dataset, manifest_matches_setting, setting_sha256,
    world_model_setting_sha256,
    experiment_training_spec, source_training_query_subset,
)
from world_model_icl.environment import (  # noqa: E402
    ContinuousLayout, DMControlEnvironment, continuous_shortest_path_distance,
    dm_control_goal_distance, KeyDoorState, keydoor_goal_distances, NUM_ACTIONS,
    public_environment_from_spec, public_goal_distances, public_navigation_task,
    public_observation_state, public_render, public_rule_from_name,
    public_state_id, public_states, public_transition,
)


def unseen_pair_mask(
    query_position: np.ndarray,
    query_action: np.ndarray,
    context_position: np.ndarray,
    context_action: np.ndarray,
) -> np.ndarray:
    """Offline audit of exact public state-action repeats in a context prefix."""
    def action_key(action) -> bytes:
        return np.ascontiguousarray(action).tobytes()

    seen = {
        (int(position), action_key(action))
        for position, action in zip(
            context_position, context_action, strict=True,
        )
    }
    return np.asarray([
        (int(position), action_key(action)) not in seen
        for position, action in zip(query_position, query_action, strict=True)
    ], dtype=np.bool_)


def paired_unseen_reference_counts(baseline_correct, correct, unseen):
    """Evaluator-only K0 reference on exactly the same nonrepeated queries."""
    values = [np.asarray(x) for x in (baseline_correct, correct, unseen)]
    if any(x.ndim != 1 or x.dtype != np.bool_ for x in values) or any(x.shape != values[0].shape for x in values):
        raise ValueError("paired query masks must be aligned boolean vectors")
    baseline, current, mask = values
    return {
        "paired_K0_correct_on_unseen": int(baseline[mask].sum()),
        "paired_K0_correct_on_seen": int(baseline[~mask].sum()),
        "paired_unseen_gain_correct": int(current[mask].sum()) - int(baseline[mask].sum()),
    }


def nearest_state_indices(prediction, candidates, compute_mode):
    """Decode evaluator states using the registered numerical distance policy."""
    return torch.cdist(prediction, candidates, compute_mode=compute_mode).argmin(1)


def source_query_cohort(args, config_hash, manifest, model_manifest, arrays):
    """Verify a separately registered KD diagnostic; labels never enter the WM."""
    path = args.source_query_cohort_registration
    ledger = json.loads((ROOT / "scaling/protocols/research_revision.json").read_text())
    if not any(Path(row["path"]) == path.absolute()
               and row["new_sha256"] == file_sha256(path)
               for row in ledger["scoped_study_registrations"]):
        raise ValueError("unregistered source-query cohort protocol")
    registration = json.loads(path.read_text())
    if registration.get("schema") != "KD-shared-training-query-fit-v1":
        raise ValueError("unknown source-query cohort protocol")
    cohort_ref = registration["query_cohort"]
    if file_sha256(Path(cohort_ref["path"])) != cohort_ref["sha256"]:
        raise ValueError("source-query cohort changed")
    candidates = [row for row in registration["bindings"]
                  if row["WM"]["sha256"] == file_sha256(args.world_model)]
    if len(candidates) != 1:
        raise ValueError("source-query cohort requires an exact registered checkpoint")
    binding = candidates[0]
    if (config_hash != binding["config"]["sha256"]
            or model_manifest["seed"] != binding["seed"]
            or model_manifest["experiment_id"] != binding["experiment_id"]
            or file_sha256(args.world_model.with_name("manifest.json")) != binding["WM_manifest"]["sha256"]
            or manifest["dataset_sha256"] != model_manifest["train_sha256"]
            or manifest["dataset_sha256"] != registration["training_dataset_sha256"]
            or args.context_counts != registration["evaluation_K"]):
        raise ValueError("source-query cohort checkpoint/data/config/K mismatch")
    cohort = json.loads(Path(cohort_ref["path"]).read_text())["rows"]
    subset, seen = {}, set()
    for row in cohort:
        environment, query = row["environment_index"], row["query_index"]
        if (environment, query) in seen:
            raise ValueError("duplicate source-query cohort ID")
        seen.add((environment, query))
        if (row["map_seed"] != manifest["logical_map_seeds"][environment // len(manifest["rules"])]
                or row["rule_name"] != manifest["rules"][environment % len(manifest["rules"])]
                or int(arrays["query_action"][environment, query]) != row["public_action"]):
            raise ValueError("source-query cohort public record identity mismatch")
        for field, image_field in (("current_rgb_sha256", "query_current"),
                                   ("successor_rgb_sha256", "query_successor")):
            if hashlib.sha256(arrays[image_field][environment, query].tobytes()).hexdigest() != row[field]:
                raise ValueError("source-query cohort RGB bytes changed")
        subset.setdefault(environment, []).append(query)
    if len(cohort) != registration["query_cohort_count"]:
        raise ValueError("incomplete source-query cohort")
    return subset, {(row["environment_index"], row["query_index"]): row for row in cohort}, {
        "registration_sha256": file_sha256(path), "cohort_sha256": cohort_ref["sha256"],
        "registered_queries": len(cohort), "all_public_record_hashes_verified": True,
        "classification": "oversampled original training-pool diagnostic; not whole-pool accuracy or new final",
        "training_exposure": "deterministic reconstruction, not a saved per-step SGD ID log",
    }


def validate_source_head_calibration_scope(args):
    """This explicit diagnostic does not authorize general train/head evaluation."""
    if (getattr(args, "source_complete_action_registration", None) is not None
            or args.evaluation_split != "train" or args.training_prefix_diagnostic
            or args.source_query_cohort_registration is not None
            or args.distance_head is None or args.rollout_starts or args.context_rule_offset
            or args.context_intervention_id is not None or args.adaptation_method is not None
            or args.adaptation_sentinel is not None or args.adaptation_selection is not None
            or args.baseline_confirmation or args.native_replay_cache is not None
            or args.prepare_native_replay_cache or args.environment_offset
            or args.environment_workers not in (None, 1) or args.environment_limit not in (0, 1)):
        raise ValueError("source-head calibration requires serial registered KD train pairs only")


def source_head_calibration(args, config_hash, manifest, model_manifest, head_manifest, arrays,
                            *, registration_path=None,
                            registration_schema="KD-native-head-source-calibration-v1"):
    """Bind available source queries and public goals to each exact native pair."""
    path = (registration_path or args.source_head_calibration_registration).absolute()
    ledger = json.loads((ROOT / "scaling/protocols/research_revision.json").read_text())
    if not any(Path(row["path"]) == path and row["new_sha256"] == file_sha256(path)
               for row in ledger["scoped_study_registrations"]):
        raise ValueError("unregistered source-head calibration protocol")
    registration = json.loads(path.read_text())
    if registration.get("schema") != registration_schema:
        raise ValueError("unknown source-head calibration protocol")
    bindings = [b for b in registration["native_bindings"]
                if b["WM"]["sha256"] == file_sha256(args.world_model)
                and b["head"]["sha256"] == file_sha256(args.distance_head)]
    if len(bindings) != 1:
        raise ValueError("source-head calibration requires the exact own WM/head pair")
    binding = bindings[0]
    if (config_hash != binding["config"]["sha256"]
            or model_manifest["seed"] != binding["WM_seed"]
            or model_manifest["experiment_id"] != binding["WM_experiment_id"]
            or head_manifest["seed"] != binding["head_seed"]
            or head_manifest["experiment_id"] != binding["head_experiment_id"]
            or file_sha256(args.world_model.with_name("manifest.json")) != binding["WM_manifest"]["sha256"]
            or file_sha256(Path(str(args.distance_head) + ".manifest.json")) != binding["head_manifest"]["sha256"]
            or manifest["dataset_sha256"] != registration["source_training_dataset_sha256"]
            or manifest["dataset_sha256"] != model_manifest["train_sha256"]
            or manifest["dataset_sha256"] != head_manifest["source_train_sha256"]
            or args.context_counts != registration["evaluation_K"]):
        raise ValueError("source-head calibration checkpoint/data/config/K mismatch")
    if (head_manifest["normalization"] != 32.0
            or head_manifest["supervision"] != {"type": "mechanism_action_distance"}
            or head_manifest["context_conditioning"] != "none"
            or head_manifest["transition_conditioning"] != "none"
            or head_manifest["successor_representation"] != "observation_latent"
            or head_manifest["head_output"] != "independent_scalar"):
        raise ValueError("source-head calibration requires the native scalar mechanism head")
    payloads = {}
    for key in ("query_cohort", "goal_cohort", "goal_images"):
        ref = registration[key]
        if file_sha256(Path(ref["path"])) != ref["sha256"]:
            raise ValueError("source-head calibration frozen asset changed: " + key)
        if key != "goal_images":
            payloads[key] = json.loads(Path(ref["path"]).read_text())
    cohort = payloads["query_cohort"]["rows"]
    subset, annotations = {}, {}
    for row in cohort:
        e, q = row["environment_index"], row["query_index"]
        if ((e, q) in annotations or q < 0 or q >= binding["query_prefix"]
                or row["map_seed"] != manifest["logical_map_seeds"][e // len(manifest["rules"])]
                or row["rule_name"] != manifest["rules"][e % len(manifest["rules"])]
                or row["public_action"] != int(arrays["query_action"][e, q])):
            raise ValueError("source-head calibration public query identity mismatch")
        for field, array in (("current_rgb_sha256", "query_current"),
                             ("successor_rgb_sha256", "query_successor")):
            if hashlib.sha256(arrays[array][e, q].tobytes()).hexdigest() != row[field]:
                raise ValueError("source-head calibration query RGB changed")
        annotations[e, q] = row
        subset.setdefault(e, []).append(q)
    if len(cohort) != registration["unique_source_queries"]:
        raise ValueError("source-head calibration query count mismatch")
    with np.load(registration["goal_images"]["path"], allow_pickle=False) as bundle:
        envs = bundle["environment_indices"]
        images = bundle["goal_observations"]
    if (len(set(map(int, envs))) != len(envs) or set(map(int, envs)) != set(subset)
            or images.shape != (len(envs), 2, 3, 64, 64) or images.dtype != np.uint8):
        raise ValueError("source-head calibration goal image scope mismatch")
    image_by_env = {int(e): images[i] for i, e in enumerate(envs)}
    goals = {}
    for row in payloads["goal_cohort"]["rows"]:
        e, g = row["environment_index"], row["goal_index"]
        if (g not in (0, 1) or (e, g) in goals or e not in image_by_env
                or row["map_seed"] != manifest["logical_map_seeds"][e // len(manifest["rules"])]
                or row["rule_name"] != manifest["rules"][e % len(manifest["rules"])]) :
            raise ValueError("source-head calibration public goal identity mismatch")
        if hashlib.sha256(image_by_env[e][g].tobytes()).hexdigest() != row["public_goal_RGB_sha256"]:
            raise ValueError("source-head calibration goal RGB changed")
        goals[e, g] = row
    if len(goals) != registration["public_goal_images"] or len(goals) != 2 * len(envs):
        raise ValueError("source-head calibration goal count mismatch")
    proof = {"registration_sha256": file_sha256(path),
             "registered_queries": len(cohort), "registered_goal_images": len(goals),
             "all_public_record_hashes_verified": True,
             "classification": "available source-pool composed WM/head calibration; not actual SGD residual or new validation/final",
             "normalization": 32.0, "supervision": "mechanism_action_distance"}
    return subset, annotations, image_by_env, goals, proof


def validate_source_complete_action_scope(args):
    """A separate explicit registration is required for counterfactual source queries."""
    if (args.evaluation_split != "train" or args.training_prefix_diagnostic
            or args.source_query_cohort_registration is not None
            or args.source_head_calibration_registration is not None
            or args.distance_head is None or args.rollout_starts or args.context_rule_offset
            or args.context_intervention_id is not None or args.adaptation_method is not None
            or args.adaptation_sentinel is not None or args.adaptation_selection is not None
            or args.baseline_confirmation or args.native_replay_cache is not None
            or args.prepare_native_replay_cache or args.environment_offset
            or args.environment_workers not in (None, 1) or args.environment_limit not in (0, 1)):
        raise ValueError("complete-action evaluation requires serial registered KD train pairs only")


def source_complete_action_cohort(args, config_hash, manifest, model_manifest, head_manifest, arrays):
    """Verify public triplets and evaluator labels without changing original source arrays."""
    path = args.source_complete_action_registration.absolute()
    source_subset, source_rows, images, goals, proof = source_head_calibration(
        args, config_hash, manifest, model_manifest, head_manifest, arrays,
        registration_path=path, registration_schema="KD-native-complete-action-evaluation-v1",
    )
    registration = json.loads(path.read_text())
    if registration["public_actions"] != list(range(NUM_ACTIONS)) or NUM_ACTIONS != 5:
        raise ValueError("complete-action registration must retain all five native actions")
    assets = registration["complete_action_assets"]
    for item in assets.values():
        if file_sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("complete-action frozen asset changed")
    data_manifest = json.loads(Path(assets["PUBLIC_TRIPLETS.manifest.json"]["path"]).read_text())
    with np.load(assets["PUBLIC_TRIPLETS.npz"]["path"], allow_pickle=False) as bundle:
        if set(bundle.files) != {"query_current", "query_action", "query_successor"}:
            raise ValueError("complete-action learner arrays must contain public triplets only")
        public = {name: bundle[name] for name in bundle.files}
    n = registration["unique_current_states"]
    if (public["query_current"].shape != (n, NUM_ACTIONS, 3, 64, 64)
            or public["query_successor"].shape != public["query_current"].shape
            or public["query_current"].dtype != np.uint8
            or public["query_successor"].dtype != np.uint8
            or not np.issubdtype(public["query_action"].dtype, np.integer)
            or not np.array_equal(public["query_action"], np.tile(np.arange(NUM_ACTIONS), (n, 1)))
            or data_manifest["contains_forbidden_model_inputs"]
            or data_manifest["source_dataset_sha256"] != manifest["dataset_sha256"]):
        raise ValueError("complete-action public triplet shape, vocabulary or source mismatch")
    for name, value in public.items():
        if hashlib.sha256(value.tobytes()).hexdigest() != data_manifest["array_sha256"][name]:
            raise ValueError("complete-action public array bytes changed")
    with np.load(assets["EVALUATOR_LABELS.npz"]["path"], allow_pickle=False) as bundle:
        labels = bundle["native_distance_actions"]
        optimal = bundle["optimal_actions"]
        equal = bundle["true_equal_action_pairs"]
        unequal = bundle["true_unequal_action_pairs"]
        pairs = bundle["pair_action_ids"]
    expected_pairs = np.asarray([(a, b) for a in range(NUM_ACTIONS) for b in range(a + 1, NUM_ACTIONS)])
    if (labels.shape != (n, 2, NUM_ACTIONS) or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < 0) or not np.array_equal(pairs, expected_pairs)
            or not np.array_equal(optimal, labels == labels.min(axis=2, keepdims=True))
            or not np.array_equal(equal, labels[:, :, pairs[:, 0]] == labels[:, :, pairs[:, 1]])
            or not np.array_equal(unequal, ~equal)):
        raise ValueError("complete-action evaluator labels or true-tie masks changed")
    prefixes = json.loads(Path(assets["CONTEXT_PREFIX_FINGERPRINTS.json"]["path"]).read_text())
    expected_prefixes = {(e, k) for e in source_subset for k in registration["evaluation_K"]}
    seen_prefixes = set()
    for row in prefixes["prefixes"]:
        e, k = row["environment_index"], row["K"]
        if ((e, k) in seen_prefixes or (e, k) not in expected_prefixes
                or row["complete_records"] != k
                or set(row["fields"]) != {"context_current", "context_action", "context_successor"}):
            raise ValueError("complete-action context prefix scope mismatch")
        seen_prefixes.add((e, k))
        for name, item in row["fields"].items():
            value = arrays[name][e, :k]
            if (list(value.shape) != item["shape"] or str(value.dtype) != item["dtype"]
                    or hashlib.sha256(value.tobytes()).hexdigest() != item["sha256"]):
                raise ValueError("complete-action full ordinary context bytes changed")
    if seen_prefixes != expected_prefixes:
        raise ValueError("incomplete complete-action context coverage")
    membership = json.loads(Path(assets["CURRENT_MEMBERSHIPS.json"]["path"]).read_text())
    subset, annotations, expected_labels, seen_members, member_current = {}, {}, {}, set(), {}
    if len(membership["groups"]) != n:
        raise ValueError("incomplete complete-action current-state coverage")
    for index, row in enumerate(membership["groups"]):
        e = row["environment_index"]
        if row["current_index"] != index or e not in source_subset:
            raise ValueError("complete-action state ordering changed")
        for member in row["original_memberships"]:
            key = e, member["query_index"]
            if key in seen_members or member != source_rows.get(key):
                raise ValueError("complete-action original membership changed")
            seen_members.add(key)
            member_current[key] = index
        for action in range(NUM_ACTIONS):
            if (hashlib.sha256(public["query_current"][index, action].tobytes()).hexdigest()
                    != row["current_rgb_sha256"]
                    or hashlib.sha256(public["query_successor"][index, action].tobytes()).hexdigest()
                    != row["successor_rgb_sha256_by_action"][action]):
                raise ValueError("complete-action current or successor RGB changed")
            flat = index * NUM_ACTIONS + action
            subset.setdefault(e, []).append(flat)
            annotations[e, flat] = {
                "environment_index": e, "map_seed": row["map_seed"], "rule_name": row["rule_name"],
                "current_index": index, "query_index": flat, "public_action": action,
                "current_rgb_sha256": row["current_rgb_sha256"],
                "successor_rgb_sha256": row["successor_rgb_sha256_by_action"][action],
                "source_state_anchor_strata": row["source_state_anchor_strata"],
                "original_query_indices": [m["query_index"] for m in row["original_memberships"]],
            }
            expected_labels[e, flat] = labels[index, :, action]
    if seen_members != set(source_rows) or sum(map(len, subset.values())) != registration["counterfactual_triplet_rows"]:
        raise ValueError("complete-action query or original-membership coverage mismatch")
    native_batches = {}
    for e, original_queries in source_subset.items():
        local = {flat: index for index, flat in enumerate(subset[e])}
        native_batches[e] = [
            [local[member_current[e, query] * NUM_ACTIONS
                   + (source_rows[e, query]["public_action"] + phase) % NUM_ACTIONS]
             for query in original_queries]
            for phase in range(NUM_ACTIONS)
        ]
    proof.update(classification="posthoc source-map complete-five-action diagnostic; not actual SGD or original available-query-pool calibration",
                 registered_current_states=n, registered_counterfactual_queries=n * NUM_ACTIONS,
                 public_actions=list(range(NUM_ACTIONS)), true_tie_masks_frozen_before_scores=True,
                 complete_ordinary_context_fingerprints_verified=True,
                 query_execution="Five cyclic public-action phases in original cohort row order and native query batch shape; phase0 exactly replays original public queries. No context selection or action matching.")
    return (subset, annotations, images, goals, proof,
            {name: value.reshape((-1, *value.shape[2:])) for name, value in public.items()},
            expected_labels, native_batches)


def restore_complete_action_rows(outputs, batches, unique_rows):
    """Keep the first native-batch execution of each public counterfactual query."""
    selected = {}
    for output, indices in zip(outputs, batches, strict=True):
        if len(output) != len(indices):
            raise ValueError("native complete-action output batch length changed")
        for offset, index in enumerate(indices):
            selected.setdefault(index, output[offset])
    if set(selected) != set(range(unique_rows)):
        raise ValueError("native complete-action batches do not cover every public query")
    return torch.stack([selected[index] for index in range(unique_rows)])


def native_calibration_labels(grid, rule, target_states, goal_images, goal_rows):
    """Privileged labels stay outside the learner; goal RGB is its only goal input."""
    labels = []
    for g, row in enumerate(goal_rows):
        goal = KeyDoorState(tuple(row["evaluator_goal_position"]), row["evaluator_goal_keys"])
        if (public_state_id(goal, grid) != row["evaluator_goal_state_id"]
                or goal.keys != grid.all_keys
                or not np.array_equal(public_render(grid, goal), goal_images[g])):
            raise ValueError("native calibration goal label/RGB mismatch")
        distances = keydoor_goal_distances(grid, goal, rule)
        labels.append([distances[state] for state in target_states])
    return np.asarray(labels, dtype=np.int64)


def _prepare_native_replay_task(record):
    index,seed,rule_name,spec,current,actions,successor,directory=record
    environment=public_environment_from_spec(seed,spec)
    _,_,proof=verified_dm_control_query_states(environment,public_rule_from_name(rule_name,environment),
        seed,rule_name,current,actions,successor,directory)
    return {'environment_index':index,**proof}


def prepare_native_replay_cache(args,config,arrays,manifest):
    """CPU-only preparation;all hidden states stay in evaluator cache entries."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    if (args.native_replay_cache is None or args.world_model is not None or args.distance_head is not None
            or args.rollout_starts or args.environment_workers<1 or args.training_prefix_diagnostic):
        raise ValueError('cache preparation requires cache directory,positive workers,and no learner checkpoint')
    spec=experiment_data_spec(config,args.target_experiment_id)
    rules=manifest['rules'];seeds=manifest['logical_map_seeds']
    if (spec.get('benchmark')!='dm_control' or not manifest_matches_setting(
            manifest,config,args.target_experiment_id,args.config)
            or not evaluation_dataset_owner_matches(config, args.target_experiment_id, manifest)
            or rules!=spec['source_rules' if args.evaluation_split in ('train','validation') else 'development_rules']):
        raise ValueError('cache preparation requires the matching native dataset and rule coverage')
    count=len(arrays['query_action']);count=min(count,args.environment_limit) if args.environment_limit else count
    def records():
        for index in range(count):
            yield (index,int(seeds[index//len(rules)]),str(rules[index%len(rules)]),spec,
                arrays['query_current'][index],arrays['query_action'][index],arrays['query_successor'][index],args.native_replay_cache)
    proofs=[]
    if args.environment_workers==1:
        iterator=map(_prepare_native_replay_task,records());pool=None
    else:
        pool=ProcessPoolExecutor(max_workers=args.environment_workers,mp_context=multiprocessing.get_context('spawn'))
        iterator=pool.map(_prepare_native_replay_task,records())
    try:
        for proof in iterator:
            proofs.append(proof)
            print(json.dumps({'prepared_native_replay_environments':len(proofs),'required':count}),flush=True)
    finally:
        if pool is not None:pool.shutdown()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'schema':'native-query-replay-preparation-v1',
        'classification':'evaluator-only byte-exact simulator replay;no learner or navigation result',
        'evaluation_split':args.evaluation_split,'environments':count,'complete_dataset':count==len(arrays['query_action']),
        'evaluation_data_sha256':file_sha256(args.evaluation_data),'config_sha256':file_sha256(args.config),
        'evaluator_sha256':file_sha256(Path(__file__)),'command':shlex.join(sys.argv),'entries':proofs},indent=2)+'\n')


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-model", type=Path)
    parser.add_argument("--distance-head", type=Path)
    parser.add_argument("--target-experiment-id", default=None)
    parser.add_argument("--config", type=Path, default=ROOT / "src/world_model_icl/configs/strict_mechanism_grid.json")
    parser.add_argument(
        "--evaluation-data", "--development", dest="evaluation_data", type=Path,
        required=True,
    )
    parser.add_argument(
        "--evaluation-split", choices=("train", "validation", "development", "final"),
        default="development",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context-counts", type=int, nargs="+", default=None)
    parser.add_argument("--paired-unmatched-query-audit", action="store_true", help="MG evaluator-only paired K0 counts on queries absent from each complete context prefix")
    parser.add_argument("--mg-mechanism-effect-audit", action="store_true",
                        help="Evaluator-only accuracy on queries whose mechanism changes the plain successor and queries outside all source-rule outcomes")
    parser.add_argument("--context-rule-offset", type=int, default=0)
    parser.add_argument("--evaluation-numerics-id", default=None)
    parser.add_argument("--context-intervention-id", default=None)
    parser.add_argument("--adaptation-method", choices=("B4", "B5"))
    parser.add_argument("--adaptation-sentinel")
    parser.add_argument("--adaptation-selection", type=Path)
    parser.add_argument("--adaptation-replay-id", default=None,
                        help="Named hash-bound retrospective baseline replay;not a fresh final")
    parser.add_argument("--baseline-confirmation", action="store_true")
    parser.add_argument("--environment-limit", type=int, default=0)
    parser.add_argument("--native-replay-cache", type=Path, default=None,
                        help="Explicit evaluator-only cache of byte-verified native query replay")
    parser.add_argument("--prepare-native-replay-cache", action="store_true")
    parser.add_argument("--environment-workers", type=int, default=None,
                        help="Independent environment shards,or CPU workers for native cache preparation")
    parser.add_argument("--environment-offset", type=int, default=0)
    parser.add_argument("--training-prefix-diagnostic", action="store_true")
    parser.add_argument("--source-query-cohort-registration", type=Path, default=None)
    parser.add_argument("--source-head-calibration-registration", type=Path, default=None)
    parser.add_argument("--source-complete-action-registration", type=Path, default=None)
    parser.add_argument("--rollout-starts", type=int, default=0)
    parser.add_argument("--rollout-seed", type=int, default=2026093100)
    args = parser.parse_args()
    ensure_writable_output(args.output)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    config_hash = file_sha256(args.config)
    config = load_config(args.config)
    cohort_mode = args.source_query_cohort_registration is not None
    complete_action_mode = args.source_complete_action_registration is not None
    calibration_mode = args.source_head_calibration_registration is not None or complete_action_mode
    if calibration_mode:
        if complete_action_mode:
            validate_source_complete_action_scope(args)
        else:
            validate_source_head_calibration_scope(args)
        args.evaluation_parallelism = {"workers": 1, "mode": "registered source-head calibration"}
    if cohort_mode and (args.evaluation_split != "train" or args.training_prefix_diagnostic
            or args.distance_head is not None or args.rollout_starts or args.context_rule_offset
            or args.context_intervention_id is not None or args.adaptation_method is not None
            or args.adaptation_sentinel is not None or args.adaptation_selection is not None
            or args.baseline_confirmation or args.native_replay_cache is not None
            or args.prepare_native_replay_cache or args.environment_offset
            or args.environment_workers not in (None, 1) or args.environment_limit not in (0, 1)):
        raise ValueError("source-query cohort requires serial ordinary-context KD train prediction only")
    if cohort_mode:
        args.evaluation_parallelism = {"workers": 1, "mode": "registered source-query cohort"}
    if not args.prepare_native_replay_cache and not cohort_mode and not calibration_mode:
        from world_model_icl.execution import dispatch_evaluation_shards
        if dispatch_evaluation_shards(args,sys.argv,config,mode='prediction'):return
    if not cohort_mode and not calibration_mode and (args.evaluation_split == "train") != args.training_prefix_diagnostic:
        raise ValueError("source-training evaluation requires explicit --training-prefix-diagnostic")
    if args.training_prefix_diagnostic and (
        args.distance_head is not None or args.rollout_starts or args.environment_limit
        or args.context_rule_offset or args.context_intervention_id is not None
        or args.adaptation_method is not None
    ):
        raise ValueError("source-training audit permits only registered ordinary-context one-step queries")
    distance_compute_mode = config.get("evaluation", {}).get(
        "nearest_state_distance_compute_mode", "use_mm_for_euclid_dist_if_necessary",
    )
    if args.target_experiment_id is not None and args.target_experiment_id.startswith("ISOFLOP_"):
        configure_execution(config)
    arrays, manifest = load_dataset(args.evaluation_data, args.evaluation_split)
    if args.prepare_native_replay_cache:
        if args.environment_offset:raise ValueError('cache preparation does not use prediction shard offsets')
        if args.environment_workers is None:args.environment_workers=1
        prepare_native_replay_cache(args,config,arrays,manifest)
        return
    if args.world_model is None:raise ValueError('prediction requires a world model')
    device = torch.device(args.device)
    model, model_manifest = load_world_model(args.world_model, device)
    if args.target_experiment_id is not None and args.target_experiment_id.startswith("ISOFLOP_"):
        configure_module_execution(model, config)
    head = None
    if args.distance_head is not None:
        head, head_manifest = load_distance_head(
            args.distance_head, model, args.world_model, device,
        )
    experiment_id = model_manifest.get("experiment_id", "M0")
    target_experiment_id = args.target_experiment_id or experiment_id
    numerical_control = configure_evaluation_numerics(config, args.evaluation_numerics_id, target_experiment_id)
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
    if args.mg_mechanism_effect_audit and (
            experiment.get('benchmark', 'mechanism_grid') != 'mechanism_grid'
            or intervention['mode'] != 'identity' or args.adaptation_method is not None
            or args.distance_head is not None):
        raise ValueError('mechanism-effect audit requires ordinary frozen MG prediction')
    if args.native_replay_cache is not None and experiment.get('benchmark')!='dm_control':
        raise ValueError('native replay cache is restricted to public dm_control evaluation')
    navigation_task = experiment_navigation_task_spec(config, target_experiment_id)
    head_experiment_id = (
        head_manifest.get("experiment_id", experiment_id)
        if head is not None else experiment_id
    )
    distance_spec = experiment_distance_head_spec(config, head_experiment_id)
    distance_supervision = (
        head_manifest.get("supervision", distance_spec.get("supervision", {})).get("type", "geodesic")
        if head is not None else None
    )
    velocity_scale = float(distance_spec.get(
        "dm_control_angular_velocity_scale", 0.0,
    ))
    navigation_task = {
        **navigation_task,
        "dm_control_angular_velocity_scale": velocity_scale,
    }
    rollout_horizon = int(experiment_planner_spec(config, experiment_id)["horizon"])
    for item, label, setting in (
        (manifest, f"{args.evaluation_split} dataset", target_experiment_id),
        (model_manifest, "world model", experiment_id),
    ):
        if not manifest_matches_setting(item, config, setting, args.config):
            raise ValueError(f"{label} and config do not match")
    if head is not None:
        if not manifest_matches_setting(
            head_manifest, config, head_experiment_id, args.config,
        ):
            raise ValueError("distance head and config do not match")
        validate_head_source_identity(config,head_manifest,model_manifest)
        if world_model_setting_sha256(
            config, head_experiment_id,
        ) != world_model_setting_sha256(config, experiment_id):
            raise ValueError("distance head was registered for another world model")
    if not evaluation_dataset_owner_matches(config, target_experiment_id, manifest):
        raise ValueError("evaluation data belongs to another experiment")
    if model.config.observation_channels != experiment_model_spec(
        config, target_experiment_id,
    )["observation_channels"]:
        raise ValueError("source WM cannot encode target public observation")
    if manifest.get("rules") != experiment[
        "source_rules" if args.evaluation_split in ("train", "validation") else "development_rules"
    ]:
        raise ValueError("target rule list does not match experiment")

    adaptation = None
    adaptation_arguments = (
        args.adaptation_method, args.adaptation_sentinel,
        args.adaptation_selection,
    )
    if args.adaptation_replay_id is not None and not all(
        value is not None for value in adaptation_arguments
    ):
        raise ValueError("retrospective replay requires complete adaptation arguments")
    if any(value is not None for value in adaptation_arguments):
        if any(value is None for value in adaptation_arguments):
            raise ValueError("adaptation method, sentinel, and selection are required")
        if args.adaptation_replay_id is not None:
            if (not args.baseline_confirmation or args.context_rule_offset
                    or args.context_intervention_id is not None
                    or args.training_prefix_diagnostic
                    or args.native_replay_cache is not None):
                raise ValueError("retrospective adaptation requires ordinary full-K offline context")
            adaptation = retrospective_adaptation_spec(
                config, args.adaptation_replay_id, args.adaptation_selection,
                args.adaptation_method, args.adaptation_sentinel, model_manifest,
                args.world_model, target_experiment_id, manifest,
                args.evaluation_split, args.config,
            )
        else:
            if (args.evaluation_split != "development"
                    or args.context_rule_offset
                    or args.context_intervention_id is not None):
                raise ValueError("adaptation screening requires ordinary development context")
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
    if args.context_intervention_id is not None:
        if args.context_counts != intervention["context_counts"]:
            raise ValueError("context counts must match the registered intervention")
        protocol = config["context_intervention_evaluation"]
        if (args.rollout_starts
                != protocol["prediction_rollout_starts_per_environment"]
                or args.rollout_seed != protocol["prediction_rollout_seed"]):
            raise ValueError(
                "prediction rollout settings do not match the registered "
                "context intervention protocol"
            )
    if args.paired_unmatched_query_audit and (
            manifest["benchmark"] != "mechanism_grid" or args.context_counts[0] != 0
            or intervention["mode"] != "identity" or adaptation is not None
            or args.distance_head is not None or cohort_mode or calibration_mode):
        raise ValueError("paired unmatched audit requires ordinary frozen MG prediction and K0 first")
    capacity = arrays["context_action"].shape[1]
    if any(count < 0 or count > capacity for count in args.context_counts):
        raise ValueError(f"context count must be between 0 and {capacity}")
    rules = manifest["rules"]
    context_rules = (
        rules if external_context_manifest is None
        else external_context_manifest["rules"]
    )
    if not 0 <= args.context_rule_offset < len(rules):
        raise ValueError("context-rule offset is outside target rule list")
    seeds = manifest["logical_map_seeds"]
    context_seeds = (
        seeds if external_context_manifest is None
        else external_context_manifest["logical_map_seeds"]
    )
    environments = len(arrays["query_action"])
    if args.environment_offset<0 or args.environment_offset>=environments or args.environment_limit<0:
        raise ValueError('invalid prediction environment slice')
    if args.environment_limit:
        environments = min(environments, args.environment_offset+args.environment_limit)
    query_subset, training_audit = None, None
    cohort_rows, cohort_proof, per_query_rows = None, None, []
    calibration_rows, calibration_proof, head_score_rows = None, None, []
    complete_action_arrays, complete_action_labels, complete_action_batches = None, None, None
    complete_action_executed_rows = 0
    environment_indices = range(args.environment_offset,environments)
    if calibration_mode:
        if experiment.get("benchmark") != "keydoor":
            raise ValueError("source-head calibration is restricted to registered KD")
        if complete_action_mode:
            (query_subset, calibration_rows, calibration_images,
             calibration_goals, calibration_proof, complete_action_arrays,
             complete_action_labels, complete_action_batches) = source_complete_action_cohort(
                args, config_hash, manifest, model_manifest, head_manifest, arrays,
            )
        else:
            (query_subset, calibration_rows, calibration_images,
             calibration_goals, calibration_proof) = source_head_calibration(
                args, config_hash, manifest, model_manifest, head_manifest, arrays,
            )
        environment_indices = sorted(query_subset)
        if args.environment_limit:
            environment_indices = environment_indices[:args.environment_limit]
    if cohort_mode:
        if experiment.get("benchmark") != "keydoor":
            raise ValueError("source-query cohort is restricted to registered KD")
        query_subset, cohort_rows, cohort_proof = source_query_cohort(
            args, config_hash, manifest, model_manifest, arrays,
        )
        environment_indices = sorted(query_subset)
        if args.environment_limit:
            environment_indices = environment_indices[:args.environment_limit]
    if args.training_prefix_diagnostic:
        if args.environment_offset:raise ValueError('source-training audit cannot use shard offsets')
        audit = config["isoflop_scaling"]["diagnostic"]["source_fit_audit"]
        if (args.context_counts != [audit["context_records"]]
                or manifest["dataset_sha256"] != model_manifest["train_sha256"]
                or experiment.get("benchmark", "mechanism_grid") != "mechanism_grid"):
            raise ValueError("source fit audit requires the registered K and the checkpoint's exact source arrays")
        query_subset, training_audit = source_training_query_subset(
            arrays, experiment_training_spec(config, experiment_id), experiment,
            model_manifest["seed"], model_manifest["completed_training_steps"], audit,
        )
        if training_audit["training_query_ids_seen"] != model_manifest["unique_query_record_ids_seen"]:
            raise ValueError("reconstructed training prefix differs from checkpoint manifest")
        environment_indices = sorted(query_subset)
    rows = []
    replay_cache_proofs = []
    rollout_rows = []
    for environment in environment_indices:
        seed = int(seeds[environment // len(rules)])
        rule_name = str(rules[environment % len(rules)])
        grid = public_environment_from_spec(seed, experiment)
        continuous = isinstance(grid, (ContinuousLayout, DMControlEnvironment))
        if continuous != (model.config.action_type == "continuous"):
            raise ValueError("model action type does not match target environment")
        rule = public_rule_from_name(rule_name, grid)
        goal_position, goal_distance = None, None
        if head is not None and not calibration_mode:
            _, goal_position, _ = public_navigation_task(
                grid, seed, rule_name, navigation_task,
            )
            if not continuous:
                goal_distance = public_goal_distances(grid, goal_position)
        goal_latent = model.encode(torch.from_numpy(
            public_render(grid, goal_position)[None]
        ).to(device)) if head is not None and not calibration_mode else None
        indices = slice(None) if query_subset is None else query_subset[environment]
        current_images = (complete_action_arrays["query_current"][indices] if complete_action_mode
                          else arrays["query_current"][environment, indices])
        query_current = torch.from_numpy(current_images).to(device)
        query_action_values = (complete_action_arrays["query_action"][indices] if complete_action_mode
                               else arrays["query_action"][environment, indices])
        query_action = torch.from_numpy(query_action_values).to(device)
        if complete_action_mode:
            native_batches = complete_action_batches[environment]
            query_latent_batches = [model.encode(query_current[batch]) for batch in native_batches]
            query_latent = restore_complete_action_rows(query_latent_batches, native_batches, len(query_current))
        else:
            query_latent = model.encode(query_current)
        query_successor = (complete_action_arrays["query_successor"][indices] if complete_action_mode
                           else arrays["query_successor"][environment, indices])
        if isinstance(grid, DMControlEnvironment):
            current_states, target_states, replay_proof = verified_dm_control_query_states(
                grid, rule, seed, rule_name, current_images,
                arrays["query_action"][environment, indices], query_successor,
                args.native_replay_cache,
            )
            if replay_proof is not None:
                replay_cache_proofs.append({'environment_index':environment,**replay_proof})
        else:
            current_states = [
                public_observation_state(row, grid)
                for row in current_images
            ]
            target_states = [public_observation_state(row, grid) for row in query_successor]
        states = target_states if continuous else public_states(grid, rule)
        codebook = (
            torch.from_numpy(query_successor).to(device)
            if continuous else
            torch.from_numpy(np.stack([
                public_render(grid, state) for state in states
            ])).to(device)
        )
        code_latent = model.encode(codebook)
        target_images = torch.from_numpy(query_successor).to(device)
        if complete_action_mode:
            target_latent_batches = [model.encode(target_images[batch]) for batch in native_batches]
            target_latent = restore_complete_action_rows(target_latent_batches, native_batches, len(query_current))
        else:
            target_latent = model.encode(target_images)
        target_distance = None
        if calibration_mode:
            native_labels = native_calibration_labels(
                grid, rule, target_states, calibration_images[environment],
                [calibration_goals[environment, g] for g in range(2)],
            )
            if complete_action_mode:
                expected = np.stack([complete_action_labels[environment, index] for index in indices], axis=1)
                if not np.array_equal(native_labels, expected):
                    raise ValueError("complete-action canonical labels differ from frozen evaluator labels")
                for local, action in enumerate(query_action_values):
                    target = public_transition(grid, current_states[local], int(action), rule)
                    if target != target_states[local] or not np.array_equal(public_render(grid, target), query_successor[local]):
                        raise ValueError("complete-action canonical successor differs from frozen public target")
            # Independent public goals are encoded once per environment/WM,
            # and reused across K. Target latents are never passed to the head.
            native_goals = model.encode(torch.from_numpy(calibration_images[environment]).to(device))
        elif head is not None:
            target_distance = torch.tensor([
                (
                    dm_control_goal_distance(
                        grid, state, goal_position, velocity_scale,
                    ) / 0.02
                    if isinstance(grid, DMControlEnvironment) else
                    continuous_shortest_path_distance(
                        grid, state, goal_position,
                    ) / grid.step_size
                    if continuous else goal_distance[state]
                )
                for state in target_states
            ], device=device) / distance_spec["normalization"]
        target_position = np.asarray([
            public_state_id(state, grid) for state in target_states
        ])
        current_position = np.asarray([
            public_state_id(state, grid) for state in current_states
        ])
        changed = target_position != current_position
        state_flat = np.asarray([public_state_id(state, grid) for state in states])
        if args.mg_mechanism_effect_audit:
            source_rules = experiment_data_spec(config, experiment_id)['source_rules']
            audit_rules = [public_rule_from_name(name, grid) for name in ['repeat_1', *source_rules]]
            audit_successors = np.asarray([
                [public_state_id(public_transition(grid, state, int(action), candidate), grid)
                 for state, action in zip(current_states, query_action_values, strict=True)]
                for candidate in audit_rules
            ])
        rollout_starts = min(args.rollout_starts, len(query_current))
        rollout_targets = []
        if rollout_starts:
            rng = np.random.default_rng(args.rollout_seed + environment)
            rollout_actions = (
                rng.uniform(
                    -1.0, 1.0,
                    size=(rollout_starts, rollout_horizon, model.config.action_dim),
                ).astype(np.float32)
                if continuous else
                rng.integers(
                    model.config.num_actions,
                    size=(rollout_starts, rollout_horizon),
                )
            )
            true_positions = list(current_states[:rollout_starts])
            # The evaluator-only target trajectory depends on the public
            # action sequence and the hidden simulator, but not on K.  Build
            # it once so different context counts are compared against the
            # exact same rendered targets without repeating MuJoCo work.
            simulated = list(true_positions)
            for depth in range(rollout_horizon):
                actions = rollout_actions[:, depth]
                simulated = [
                    public_transition(
                        grid, position,
                        action if continuous else int(action), rule,
                    )
                    for position, action in zip(simulated, actions, strict=True)
                ]
                target_observation = np.stack([
                    public_render(grid, state) for state in simulated
                ])
                target = np.asarray([
                    public_state_id(state, grid) for state in simulated
                ])
                target_distance_at_depth = None
                if head is not None:
                    target_distance_at_depth = np.asarray([
                        (
                            dm_control_goal_distance(
                                grid, state, goal_position, velocity_scale,
                            ) / 0.02
                            if isinstance(grid, DMControlEnvironment) else
                            continuous_shortest_path_distance(
                                grid, state, goal_position,
                            ) / grid.step_size
                            if continuous else goal_distance[state]
                        ) / distance_spec["normalization"]
                        for state in simulated
                    ], dtype=np.float32)
                rollout_targets.append({
                    "observation": target_observation,
                    "state_id": target,
                    "changed_from_previous": np.asarray([
                        public_state_id(before, grid)
                        != public_state_id(after, grid)
                        for before, after in zip(
                            true_positions if depth == 0 else previous_simulated,
                            simulated, strict=True,
                        )
                    ]),
                    "distance": target_distance_at_depth,
                })
                previous_simulated = list(simulated)
        fixed_unseen = None
        if args.paired_unmatched_query_audit:
            reference_count = max(args.context_counts)
            full_current, full_action, _, _ = intervened_context_records(
                arrays, environment, reference_count, len(rules), intervention,
            )
            full_position = np.asarray([
                public_state_id(public_observation_state(row, grid), grid)
                for row in full_current
            ])
            fixed_unseen = unseen_pair_mask(
                current_position, query_action_values, full_position, full_action,
            )
        paired_K0_correct = None
        for count in args.context_counts:
            (context_current, context_action, context_successor,
             context_environment) = intervened_context_records(
                arrays, environment, count, len(rules), intervention,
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
            if complete_action_mode:
                prediction_batches = [active_model.predict_latent(latent, query_action[batch], tokens)
                                      for latent, batch in zip(query_latent_batches, native_batches, strict=True)]
                prediction = restore_complete_action_rows(prediction_batches, native_batches, len(query_current))
                complete_action_executed_rows += sum(map(len, native_batches))
                nearest = restore_complete_action_rows(
                    [nearest_state_indices(value, code_latent, distance_compute_mode) for value in prediction_batches],
                    native_batches, len(query_current),
                ).cpu().numpy()
            else:
                prediction = active_model.predict_latent(query_latent, query_action, tokens)
                nearest = nearest_state_indices(prediction, code_latent, distance_compute_mode).cpu().numpy()
            correct = state_flat[nearest] == target_position
            if args.paired_unmatched_query_audit and count == 0:
                paired_K0_correct = correct.copy()
            latent_squared_error = float(
                (prediction - target_latent).square().mean(dim=1).sum()
            )
            if cohort_mode:
                errors = (prediction - target_latent).square().mean(dim=1).cpu().tolist()
                scales = target_latent.square().mean(dim=1).cpu().tolist()
                distances = torch.cdist(prediction, code_latent, compute_mode=distance_compute_mode)
                ties = (distances == distances.min(dim=1).values[:, None]).sum(dim=1).cpu().tolist()
                dispersion = latent_dispersion_diagnostics(prediction, target_latent)
                for local, query_index in enumerate(indices):
                    annotation = cohort_rows[environment, query_index]
                    per_query_rows.append({
                        **annotation, "input_context_records": int(count),
                        "target_latent_mse": errors[local],
                        "target_latent_mean_square": scales[local],
                        "nearest_state_correct": bool(correct[local]),
                        "nearest_state_id": int(state_flat[nearest[local]]),
                        "target_state_id": int(target_position[local]),
                        "exact_minimum_distance_ties": ties[local],
                        "environment_dispersion": dispersion,
                    })
            distance_absolute_error = None
            if calibration_mode:
                errors = (prediction - target_latent).square().mean(dim=1).cpu().tolist()
                scales = target_latent.square().mean(dim=1).cpu().tolist()
                for local, query_index in enumerate(indices):
                    per_query_rows.append({**calibration_rows[environment, query_index],
                        "input_context_records": int(count), "target_latent_mse": errors[local],
                        "target_latent_mean_square": scales[local]})
                for g in range(2):
                    if complete_action_mode:
                        scores = restore_complete_action_rows(
                            [score_distance_head(head, value, native_goals[g:g+1].expand(len(value), -1))
                             for value in prediction_batches], native_batches, len(query_current),
                        ).cpu().tolist()
                    else:
                        scores = score_distance_head(
                            head, prediction, native_goals[g:g+1].expand(len(prediction), -1),
                        ).cpu().tolist()
                    goal_row = calibration_goals[environment, g]
                    for local, query_index in enumerate(indices):
                        label_actions = int(native_labels[g, local])
                        label = label_actions / 32.0
                        head_score_rows.append({**calibration_rows[environment, query_index],
                            "input_context_records": int(count), "goal_index": g,
                            "public_goal_RGB_sha256": goal_row["public_goal_RGB_sha256"],
                            "label_actions": label_actions, "label_normalized": label,
                            "predicted_distance_normalized": scores[local],
                            "absolute_error_normalized": abs(scores[local] - label),
                            "absolute_error_actions": abs(scores[local] * 32.0 - label_actions)})
            elif head is not None:
                assert goal_latent is not None and target_distance is not None
                distance_absolute_error = float((
                    score_distance_head(
                        head, prediction,
                        goal_latent.expand(len(prediction), -1), tokens,
                        current_latent=query_latent, action=query_action,
                    )
                    - target_distance
                ).abs().sum())
            if isinstance(grid, DMControlEnvironment):
                context_position = np.asarray([
                    int.from_bytes(hashlib.sha256(
                        np.ascontiguousarray(row).tobytes()
                    ).digest()[:8], "little")
                    for row in context_current
                ])
                current_for_unseen = np.asarray([
                    int.from_bytes(hashlib.sha256(
                        np.ascontiguousarray(row).tobytes()
                    ).digest()[:8], "little")
                    for row in current_images
                ])
            else:
                context_position = np.asarray([
                    public_state_id(public_observation_state(row, grid), grid)
                    for row in context_current
                ])
                current_for_unseen = current_position
            unseen = unseen_pair_mask(
                current_for_unseen, query_action_values,
                context_position, context_action,
            )
            rows.append({
                "environment_index": environment,
                "map_seed": seed,
                "rule_name": str(rules[environment % len(rules)]),
                "context_rule_name": str(
                    context_rules[context_environment % len(context_rules)]
                ),
                "context_map_seed": int(
                    context_seeds[context_environment // len(context_rules)]
                ),
                "context_intervention_id": intervention["intervention_id"],
                "input_context_records": int(count),
                "correct": int(correct.sum()),
                "queries": len(correct),
                "changed_correct": int(correct[changed].sum()),
                "changed_queries": int(changed.sum()),
                **(mechanism_effect_counts(state_flat[nearest], target_position,
                                          audit_successors[0], audit_successors[1:])
                   if args.mg_mechanism_effect_audit else {}),
                "unseen_correct": int(correct[unseen].sum()),
                "unseen_queries": int(unseen.sum()),
                **(paired_unseen_reference_counts(paired_K0_correct, correct, unseen)
                   if args.paired_unmatched_query_audit else {}),
                **({
                    "fixed_unseen_reference_context_records": int(max(args.context_counts)),
                    "fixed_unseen_correct": int(correct[fixed_unseen].sum()),
                    "fixed_unseen_queries": int(fixed_unseen.sum()),
                    "fixed_unseen_K0_correct": int(paired_K0_correct[fixed_unseen].sum()),
                } if args.paired_unmatched_query_audit else {}),
                "distance_absolute_error": distance_absolute_error,
                "target_latent_squared_error": latent_squared_error,
                "adaptation": (
                    asdict(adaptation_result)
                    if adaptation_result is not None else None
                ),
            })
            if rollout_starts:
                latent = active_model.encode(query_current[:rollout_starts])
                prefix_correct = np.ones(rollout_starts, dtype=bool)
                ever_changed = np.zeros(rollout_starts, dtype=bool)
                for depth, rollout_target in enumerate(rollout_targets):
                    actions = rollout_actions[:, depth]
                    previous_latent = latent
                    action_tensor = torch.from_numpy(actions).to(device)
                    latent = active_model.predict_latent(
                        latent, action_tensor, tokens,
                    )
                    target_observation = torch.from_numpy(
                        rollout_target["observation"]
                    ).to(device)
                    target_latent_at_depth = active_model.encode(
                        target_observation
                    )
                    depth_code_latent = code_latent
                    depth_state_flat = state_flat
                    if continuous:
                        depth_code_latent = target_latent_at_depth
                        depth_state_flat = rollout_target["state_id"]
                    nearest = nearest_state_indices(
                        latent, depth_code_latent, distance_compute_mode,
                    ).cpu().numpy()
                    target = rollout_target["state_id"]
                    correct_at_depth = depth_state_flat[nearest] == target
                    prefix_correct &= correct_at_depth
                    ever_changed |= rollout_target["changed_from_previous"]
                    rollout_latent_squared_error = float((
                        latent - target_latent_at_depth
                    ).square().mean(dim=1).sum())
                    dispersion = latent_dispersion_diagnostics(
                        latent, target_latent_at_depth,
                    )
                    rollout_distance_error = None
                    if head is not None:
                        assert goal_latent is not None
                        rollout_target_distance = torch.from_numpy(
                            rollout_target["distance"]
                        ).to(device)
                        rollout_distance_error = float((
                            score_distance_head(
                                head, latent,
                                goal_latent.expand(len(latent), -1), tokens,
                                current_latent=previous_latent,
                                action=action_tensor,
                            )
                            - rollout_target_distance
                        ).abs().sum())
                    rollout_rows.append({
                        "environment_index": environment,
                        "map_seed": seed,
                        "rule_name": str(rules[environment % len(rules)]),
                        "input_context_records": int(count),
                        "depth": depth + 1,
                        "correct": int(correct_at_depth.sum()),
                        "queries": rollout_starts,
                        "prefix_correct": int(prefix_correct.sum()),
                        "nontrivial_prefix_correct": int(
                            prefix_correct[ever_changed].sum()
                        ),
                        "nontrivial_queries": int(ever_changed.sum()),
                        "distance_absolute_error": rollout_distance_error,
                        "target_latent_squared_error": (
                            rollout_latent_squared_error
                        ),
                        **dispersion,
                    })
        print(json.dumps({'prediction_environment_completed':int(environment)+1,
                          'prediction_environments':environments,'map_seed':seed,'rule_name':rule_name,
                          'native_replay_cache_hit':replay_cache_proofs[-1]['hit'] if replay_cache_proofs else None}),flush=True)
    summary=prediction_summaries(rows,args.context_counts,head is not None and not calibration_mode,distance_supervision)
    rollout_summary = []
    for count in args.context_counts:
        for depth in range(1, rollout_horizon + 1):
            selected = [row for row in rollout_rows if
                        row["input_context_records"] == count and row["depth"] == depth]
            if selected:
                correct = sum(row["correct"] for row in selected)
                queries = sum(row["queries"] for row in selected)
                prediction_variance = float(np.mean([
                    row["prediction_candidate_variance"] for row in selected
                ]))
                target_variance = float(np.mean([
                    row["target_candidate_variance"] for row in selected
                ]))
                rollout_summary.append({
                    "input_context_records": int(count), "depth": depth,
                    "correct": correct, "queries": queries,
                    "nearest_state_accuracy": correct / queries,
                    "all_prefix_trajectory_success": (
                        sum(row["prefix_correct"] for row in selected) / queries
                    ),
                    "nontrivial_all_prefix_trajectory_success": (
                        sum(
                            row["nontrivial_prefix_correct"] for row in selected
                        ) / sum(row["nontrivial_queries"] for row in selected)
                        if sum(row["nontrivial_queries"] for row in selected)
                        else None
                    ),
                    "nontrivial_queries": sum(
                        row["nontrivial_queries"] for row in selected
                    ),
                    "target_latent_mse": (
                        sum(row["target_latent_squared_error"] for row in selected)
                        / queries
                    ),
                    "prediction_candidate_variance": prediction_variance,
                    "target_candidate_variance": target_variance,
                    "prediction_to_target_variance_ratio": (
                        prediction_variance / max(
                            target_variance, np.finfo(np.float64).eps,
                        )
                    ),
                    "prediction_mean_latent_norm": float(np.mean([
                        row["prediction_mean_latent_norm"] for row in selected
                    ])),
                    "target_mean_latent_norm": float(np.mean([
                        row["target_mean_latent_norm"] for row in selected
                    ])),
                    **distance_error_summary(
                        sum(row["distance_absolute_error"] for row in selected) / queries
                        if head is not None else None,
                        distance_supervision,
                    ),
                })
    output = {
        "schema": (
            "world-model-icl-adaptation-prediction-v1"
            if adaptation is not None else "world-model-icl-prediction-v2"
        ),
        "classification": (
            "registered retrospective adaptation replay; not untouched final confirmation" if args.adaptation_replay_id is not None else
            "posthoc source-map complete-five-action WM/head diagnostic; not actual SGD, original available-query pool or new final" if complete_action_mode else
            "available source-training pool native composed WM/head calibration; not actual SGD residual or new final" if calibration_mode else
            "source-training shared-query cohort diagnostic; not checkpoint selection or whole-pool accuracy" if cohort_mode else
            "source-training seen-query diagnostic; never checkpoint or allocation selection" if args.training_prefix_diagnostic else
            "source-validation diagnostic" if args.evaluation_split == "validation" else
            "development-only" if args.evaluation_split == "development" else
            "untouched held-out final evaluation"
        ),
        "evaluation_split": args.evaluation_split,
        "environment_offset": args.environment_offset,
        "environment_limit": environments-args.environment_offset,
        "evaluation_parallelism": args.evaluation_parallelism,
        "training_prefix_diagnostic": training_audit,
        "nearest_state_distance_compute_mode": distance_compute_mode,
        **({"evaluation_numerical_control": numerical_control} if numerical_control is not None else {}),
        "execution": execution_metadata(device, model),
        "world_model_sha256": file_sha256(args.world_model),
        "distance_head_sha256": (
            file_sha256(args.distance_head) if args.distance_head is not None else None
        ),
        "checkpoint_seed": model_manifest["seed"],
        "experiment_id": experiment_id,
        "distance_head_experiment_id": (
            head_experiment_id if head is not None else None
        ),
        "target_experiment_id": target_experiment_id,
        "target_setting_sha256": setting_sha256(config, target_experiment_id),
        "benchmark": experiment.get("benchmark", "mechanism_grid"),
        "distance_error_reference": {
            "definition": "legacy geometric geodesic or continuous task-space distance",
            "head_supervision": distance_supervision,
            "matches_head_supervision": distance_supervision == "geodesic",
            "raw_distance_absolute_error_uses_this_reference": True,
        } if not calibration_mode else {
            "definition": "native mechanism-action shortest successor-to-frozen-goal distance / 32",
            "head_supervision": distance_supervision, "matches_head_supervision": True,
            "raw_distance_absolute_error_uses_this_reference": False,
            "calibration_head_score_rows_use_this_reference": True,
        },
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
        "evaluation_data_sha256": file_sha256(args.evaluation_data),
        "config_sha256": config_hash,
        "setting_sha256": setting_sha256(config, experiment_id),
        "adaptation": (
            None if adaptation is None else {
                **adaptation,
                "selection_path": str(args.adaptation_selection),
                "selection_sha256": file_sha256(args.adaptation_selection),
            }
        ),
        "test_weight_updates": (
            adaptation_update_budget(adaptation)
            if adaptation is not None else 0
        ),
        "test_weight_update_scope": (
            "fresh successor-predictor copy per environment and K"
            if adaptation is not None
            and adaptation["method_id"] == "B4" else "none"
        ),
        "command": shlex.join(sys.argv),
        "evaluator_sha256": file_sha256(Path(__file__)),
        "environment_sha256": file_sha256(ROOT / "src/world_model_icl/environment.py"),
        "summary": summary,
        **({'native_query_replay_cache':replay_cache_proofs} if args.native_replay_cache is not None else {}),
        "rollout_starts_per_environment": args.rollout_starts,
        "rollout_seed": args.rollout_seed,
        "navigation_task": navigation_task,
        "rollout_horizon": rollout_horizon,
        "rollout_summary": rollout_summary,
        "rollout_rows": rollout_rows,
        "rows": rows,
        **({"source_query_cohort": cohort_proof, "per_query_rows": per_query_rows} if cohort_mode else {}),
        **({"source_head_calibration": calibration_proof, "per_query_rows": per_query_rows,
            "head_score_rows": head_score_rows,
            "work_counts": {"WM_successor_prediction_rows": complete_action_executed_rows if complete_action_mode else len(per_query_rows),
                            "main_head_query_goal_score_rows": 2 * complete_action_executed_rows if complete_action_mode else len(head_score_rows),
                            "independent_goal_images_encoded": 2 * len(environment_indices),
                            "context_records_encoded": len(environment_indices) * sum(args.context_counts),
                            "true_successor_head_input_calls": 0, "CEM_calls": 0,
                            "new_policy_episodes": 0, "weight_updates": 0,
                            **({"unique_reported_WM_prediction_rows": len(per_query_rows),
                                "unique_reported_head_score_rows": len(head_score_rows),
                                "duplicate_native_query_rows_executed": complete_action_executed_rows - len(per_query_rows)}
                               if complete_action_mode else {})}}
           if calibration_mode else {}),
        **({"source_complete_action": calibration_proof} if complete_action_mode else {}),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
