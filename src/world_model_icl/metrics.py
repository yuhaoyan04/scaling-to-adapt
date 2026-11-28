"""Evaluator-only latent diagnostics, never learner or planner inputs."""
import torch
import numpy as np
from collections import Counter
from world_model_icl.environment import goal_reachable_distances, public_goal_distances


def mechanism_effect_counts(predicted, target, plain, source_successors):
    """Count fixed-query mechanism effects using evaluator-only state IDs."""
    predicted, target, plain = map(np.asarray, (predicted, target, plain))
    source_successors = np.asarray(source_successors)
    if (predicted.ndim != 1 or predicted.shape != target.shape
            or plain.shape != target.shape or source_successors.ndim != 2
            or source_successors.shape[1] != len(target)
            or not source_successors.shape[0]):
        raise ValueError('mechanism audit requires aligned query and source-rule arrays')
    mechanism_effect = target != plain
    novel = (source_successors != target[None]).all(axis=0)
    source_prediction = (source_successors == predicted[None]).any(axis=0)
    correct = predicted == target
    return {
        'mechanism_effect_queries': int(mechanism_effect.sum()),
        'mechanism_effect_correct': int(correct[mechanism_effect].sum()),
        'source_novel_queries': int(novel.sum()),
        'source_novel_correct': int(correct[novel].sum()),
        'source_novel_predicted_seen_rule': int(source_prediction[novel].sum()),
        'mechanism_effect_predicted_plain': int((predicted[mechanism_effect] == plain[mechanism_effect]).sum()),
    }


def minimum_tie_hit(costs, targets):
    """Expected optimal-action hit under uniform cost-minimum tie breaking."""
    costs, targets = np.asarray(costs), np.asarray(targets)
    if (costs.ndim != 1 or costs.shape != targets.shape or not len(costs)
            or not np.isfinite(costs).all() or not np.isfinite(targets).all()):
        raise ValueError('invalid finite action-cost arrays')
    choices = np.flatnonzero(costs == costs.min())
    optimal = np.isclose(targets, targets.min(), rtol=0, atol=1e-8)
    return float(optimal[choices].mean())


def discrete_action_ranking_metrics(costs, targets, current_distance, reachable):
    """Evaluator-only expected decisions; unreachable states are never optima.

    Costs are scores from frozen predicted latents. Targets and reachability
    are exact mechanism-action labels supplied only after prediction. Average
    over *all* score-minimum ties, matching the greedy planner's uniform tie
    rule without consuming its RNG. Goal/unreachable predecessors are retained
    but excluded explicitly from decision-quality denominators.
    """
    costs = np.asarray(costs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    reachable = np.asarray(reachable, dtype=bool)
    hit = minimum_tie_hit(costs, targets)
    if reachable.shape != costs.shape:
        raise ValueError('action reachability does not align with costs')
    choices = np.flatnonzero(costs == costs.min())
    result = dict(minimum_tie_count=len(choices), decision_eligible=False,
                  optimal_action_hit=None, expected_regret=None,
                  strict_progress_rate=None, unreachable_selection_rate=None)
    if current_distance is None or current_distance == 0:
        return result
    if (not np.isfinite(current_distance) or current_distance < 0
            or not reachable.any() or not reachable[np.argmin(targets)]):
        raise ValueError('invalid reachable predecessor or successor costs')
    result.update(decision_eligible=True, optimal_action_hit=hit,
                  expected_regret=float(np.mean(targets[choices] - targets.min())),
                  strict_progress_rate=float(np.mean(
                      reachable[choices] & (targets[choices] < current_distance))),
                  unreachable_selection_rate=float(np.mean(~reachable[choices])))
    return result


def verified_dm_control_query_states(environment, rule, seed, rule_name,
                                     current, actions, successor, cache_directory=None):
    """Cache only evaluator state reconstruction after exact public-RGB replay.

    No cache value is a model, distance-head or planner input. A cache miss uses
    the original deterministic simulator and byte-exact RGB/action checks.
    Data bytes, environment/rule, simulator versions and implementation bind
    every entry. The exclusive per-entry lock avoids duplicate replay work.
    """
    import fcntl, hashlib, json, os
    from dataclasses import asdict
    from importlib.metadata import version
    from pathlib import Path
    import world_model_icl.environment as public
    from world_model_icl.paths import ensure_writable_output

    def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
    def reconstruct():
        records=public.dm_control_transition_records(
            environment,rule,seed,rule_name,len(successor),1,'query')
        replay_current=np.stack([public.public_render(environment,row[0]) for row in records])
        replay_action=np.stack([row[1] for row in records])
        replay_successor=np.stack([public.public_render(environment,row[2]) for row in records])
        if (not np.array_equal(replay_current,current) or not np.array_equal(replay_action,actions)
                or not np.array_equal(replay_successor,successor)):
            raise ValueError('dm_control query replay does not match public arrays')
        return [row[0] for row in records],[row[2] for row in records]
    if cache_directory is None:
        before,after=reconstruct();return before,after,None
    binding={'schema':'verified-native-query-replay-v1','environment':asdict(environment),
        'rule':asdict(rule),'seed':int(seed),'rule_name':rule_name,
        'environment_sha256':hashlib.sha256(Path(public.__file__).read_bytes()).hexdigest(),
        'runtime':{name:version(name) for name in ['numpy','mujoco','dm-control']},
        'arrays':{name:{'shape':list(array.shape),'dtype':str(array.dtype),
            'sha256':hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()}
            for name,array in [('current',current),('actions',actions),('successor',successor)]}}
    # Normalize tuples to the same JSON representation used when reading entries.
    binding=json.loads(encoded(binding));key=hashlib.sha256(encoded(binding)).hexdigest()
    path=ensure_writable_output(Path(cache_directory)/key[:2]/(key+'.json'))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        hit=path.exists()
        if hit:
            entry=json.loads(path.read_text())
            if entry['binding']!=binding:raise ValueError('native replay cache binding changed')
            if hashlib.sha256(encoded(entry['states'])).hexdigest()!=entry['states_sha256']:
                raise ValueError('native replay cache state bytes changed')
        else:
            before,after=reconstruct()
            states={'current':[asdict(state) for state in before],
                    'successor':[asdict(state) for state in after]}
            entry={'binding':binding,'states':states,'states_sha256':hashlib.sha256(encoded(states)).hexdigest()}
            temporary=path.with_suffix('.'+str(os.getpid())+'.tmp')
            temporary.write_bytes(encoded(entry)+b'\n');temporary.replace(path)
        states=entry['states']
        if any(len(states[name])!=len(actions) for name in ['current','successor']):
            raise ValueError('native replay cache query count changed')
        def restore(items):
            return [public.DMControlState(tuple(row['previous']),tuple(row['current']),row['step']) for row in items]
        return restore(states['current']),restore(states['successor']),{
            'entry':str(path),'binding_sha256':key,'states_sha256':entry['states_sha256'],'hit':hit}


def distance_error_summary(reference_mae, supervision_type):
    """Keep the legacy geometric reference distinct from a head's own target."""
    return {'predicted_scalar_distance_mae':reference_mae if supervision_type=='geodesic' else None,
            'geometric_reference_distance_mae':reference_mae}


def prediction_summaries(rows,modes,has_head=False,supervision_type=None):
    """Aggregate original-order environment rows identically in serial/shards."""
    summary=[]
    for count in modes:
        selected=[row for row in rows if row['input_context_records']==count]
        queries=sum(row['queries'] for row in selected)
        changed=sum(row['changed_queries'] for row in selected)
        unseen=sum(row['unseen_queries'] for row in selected)
        summary.append({'input_context_records':count,'queries':queries,
            'nearest_state_accuracy':sum(row['correct'] for row in selected)/queries,
            'changed_queries':changed,
            'changed_query_accuracy':sum(row['changed_correct'] for row in selected)/changed if changed else None,
            'unseen_query_accuracy':sum(row['unseen_correct'] for row in selected)/unseen if unseen else None,
            'unseen_queries':unseen,
            'target_latent_mse':sum(row['target_latent_squared_error'] for row in selected)/queries,
            **distance_error_summary(sum(row['distance_absolute_error'] for row in selected)/queries if has_head else None,
                                     supervision_type)})
    return summary


def latent_dispersion_diagnostics(
    prediction: torch.Tensor, target: torch.Tensor,
) -> dict[str, float]:
    """Measure candidate-set collapse/expansion without exposing it to planning."""
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("latent dispersion inputs must share [B,D] shape")
    prediction_variance = prediction.var(dim=0, unbiased=False).mean()
    target_variance = target.var(dim=0, unbiased=False).mean()
    denominator = target_variance.clamp_min(torch.finfo(target.dtype).eps)
    return {
        "prediction_candidate_variance": float(prediction_variance),
        "target_candidate_variance": float(target_variance),
        "prediction_to_target_variance_ratio": float(
            prediction_variance / denominator
        ),
        "prediction_mean_latent_norm": float(prediction.norm(dim=1).mean()),
        "target_mean_latent_norm": float(target.norm(dim=1).mean()),
    }


def actual_dynamics_goal_distances(environment, rule, states, goal):
    """Evaluator labels only; never passed to WM, head or planning."""
    if isinstance(environment, np.ndarray):
        return goal_reachable_distances(environment, rule, goal)
    return public_goal_distances(environment, goal, rule)


def actual_dynamics_action_metrics(state, successors, action, distances):
    if state not in distances or distances[state] == 0:
        return Counter()
    values = [distances.get(following) for following in successors]
    best = min(value for value in values if value is not None)
    chosen = values[action]
    result = Counter({
        "actual_goal_reachable_states": 1,
        "actual_dynamics_optimal_action": int(chosen is not None and chosen == best),
        "actual_dynamics_strict_progress": int(chosen is not None and chosen < distances[state]),
        "actual_dynamics_unreachable_successor": int(chosen is None),
    })
    if chosen is not None:
        result["actual_dynamics_reachable_selected_states"] = 1
        result["actual_dynamics_action_regret_sum"] = chosen - best
    return result


def navigation_summaries(rows, modes, online_modes, online):
    """Canonical navigation aggregates in original row order, serial or sharded."""
    summary = []
    for count in modes:
        selected = [r for r in rows if r["input_context_records"] == count]
        summary.append({
            "input_context_records": (
                count if count in online_modes else int(count)
            ),
            "episodes": len(selected),
            "success_rate": float(np.mean([r["success"] for r in selected])),
            "spl": float(np.mean([r["spl"] for r in selected])),
        })
    online_prediction_summary = []
    if online:
        predictions = [prediction for row in rows
                       for prediction in (row["online_prediction"] or [])]
        prediction_keys = sorted({
            (row["online_mode"], row["context_records"])
            for row in predictions
        })
        for online_mode, observed_count in prediction_keys:
            selected = [row for row in predictions
                        if (row["online_mode"], row["context_records"])
                        == (online_mode, observed_count)]
            changed = [row for row in selected if row["changed"]]
            classified = [row for row in selected if row["correct"] is not None]
            classified_changed = [
                row for row in classified if row["changed"]
            ]
            online_prediction_summary.append({
                "online_mode": online_mode,
                "context_records": observed_count,
                "queries": len(selected),
                "correct": (
                    sum(row["correct"] for row in classified)
                    if classified else None
                ),
                "changed_queries": len(changed),
                "changed_correct": (
                    sum(row["correct"] for row in classified_changed)
                    if classified else None
                ),
                "latent_mse": float(np.mean([
                    row["latent_mse"] for row in selected
                ])),
            })
    return summary, online_prediction_summary
