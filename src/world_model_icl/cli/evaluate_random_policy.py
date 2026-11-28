#!/usr/bin/env python3
"""Evaluate an action-uniform navigation baseline with evaluator-only dynamics."""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np

from world_model_icl.paths import project_root, ensure_writable_output

ROOT = project_root()

from world_model_icl.data import (  # noqa: E402
    experiment_data_spec, experiment_distance_head_spec,
    experiment_navigation_task_spec, experiment_planner_spec, file_sha256,
    load_config, setting_sha256, logical_seeds_for_split,
)
from world_model_icl.environment import (  # noqa: E402
    ContinuousLayout, DMControlEnvironment, public_environment_from_spec,
    public_navigation_task, public_rule_from_name, public_success,
    public_transition,
)


def registered_random_experiments(config: dict) -> set[str]:
    """Return registered conditions whose public task spec can be evaluated."""
    return (
        set(config["experiments"])
        | set(config.get("planner_studies", {}))
        | set(config.get("navigation_studies", {}))
        | set(config.get("training_studies", {}))
        | set(config.get("final_evaluation_studies", {}))
        | {f"ISOFLOP_{phase}_DATA" for phase in config.get("isoflop_scaling", {}).get("phases", {})}
        | set(config.get("isoflop_scaling", {}).get("evaluation_targets", {}))
    )


def random_task_partition(spec: dict, split: str) -> tuple[list[int], list[str]]:
    """Use the same registered map/rule partition as the learned evaluator."""
    if split == "validation":
        if ('validation_logical_map_seed_range' not in spec
                and 'validation_logical_map_seed_blocks' not in spec):
            spec = {**spec, 'validation_logical_map_seed_range': spec['validation_map_seed_range']}
            if 'validation_map_seed_blocks' in spec:
                spec['validation_logical_map_seed_blocks'] = spec['validation_map_seed_blocks']
        rules = spec["source_rules"]
    elif split in ("development", "final"):
        rules = spec["development_rules"]
    else:
        raise ValueError("random evaluation requires validation,development or final")
    return logical_seeds_for_split(spec, split), rules


def random_policy_hitting_times(
    environment, rule_name, start, goal, episode_budget, trials, seed,
    dm_control_angular_velocity_scale=0.0, *, rng_policy="independent_trials",
):
    """One real random rollout per trial; first hit defines every budget prefix.

    Independent trial streams make shorter-budget prefixes invariant to the
    maximum budget and to success in another trial. The legacy shared stream
    remains available for exact replay of old single-budget baselines.
    """
    if episode_budget < 1 or trials < 1:
        raise ValueError("positive episode budget and trial count required")
    if rng_policy not in ("independent_trials", "legacy_shared_stream"):
        raise ValueError("unknown random trial RNG policy")
    rule = public_rule_from_name(rule_name, environment)
    continuous = isinstance(environment, (ContinuousLayout, DMControlEnvironment))
    shared = np.random.default_rng(seed)
    hits = []
    for trial in range(trials):
        rng = (shared if rng_policy == "legacy_shared_stream" else
               np.random.default_rng(np.random.SeedSequence([int(seed), trial])))
        state = start
        hit = 0 if public_success(environment, state, goal, dm_control_angular_velocity_scale) else -1
        for step in range(1, episode_budget + 1):
            if hit >= 0: break
            action = (rng.uniform(-1.0, 1.0,
                       size=(environment.action_dim if isinstance(environment, DMControlEnvironment) else 2)).astype(np.float32)
                      if continuous else int(rng.integers(5)))
            state = public_transition(environment, state, action, rule)
            if public_success(environment, state, goal, dm_control_angular_velocity_scale):
                hit = step
        hits.append(hit)
    return hits


def random_policy_successes(
    environment, rule_name, start, goal, episode_budget, trials, seed,
    dm_control_angular_velocity_scale=0.0,
):
    """Exact legacy single-budget random baseline using the shared RNG stream."""
    hits=random_policy_hitting_times(environment,rule_name,start,goal,episode_budget,
                                    trials,seed,dm_control_angular_velocity_scale,
                                    rng_policy="legacy_shared_stream")
    return sum(hit >= 0 for hit in hits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "src/world_model_icl/configs/strict_mechanism_grid.json")
    parser.add_argument("--experiments", nargs="+")
    parser.add_argument("--trials-per-task", type=int, default=None)
    parser.add_argument(
        "--evaluation-split", choices=("validation", "development", "final"),
        default="development",
    )
    parser.add_argument("--seed", type=int, default=2026100600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode-budgets", type=int, nargs="+", help="Paired first-hit curves on the same fixed tasks;not a task-difficulty override")
    parser.add_argument("--environment-limit", type=int, default=0)
    parser.add_argument("--environment-offset", type=int, default=0)
    args = parser.parse_args()
    ensure_writable_output(args.output)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    config = load_config(args.config)
    if args.trials_per_task is None:
        args.trials_per_task = int(config.get("evaluation", {}).get(
            "random_policy_trials_per_task", 128,
        ))
    if args.trials_per_task < 1:
        raise ValueError("trials per task must be positive")
    experiments = args.experiments or config.get(
        "active_experiments", list(config["experiments"]),
    )
    registered = registered_random_experiments(config)
    if not experiments or not set(experiments) <= registered:
        raise ValueError(
            "random baseline requires a registered experiment or study"
        )

    if args.episode_budgets is not None and (not args.episode_budgets or
            args.episode_budgets != sorted(set(args.episode_budgets)) or min(args.episode_budgets)<1):
        raise ValueError("episode budgets must be distinct increasing positive integers")
    if args.environment_limit<0 or args.environment_offset<0:raise ValueError("invalid environment slice")
    rows = []
    for experiment_index, experiment_id in enumerate(experiments):
        spec = experiment_data_spec(config, experiment_id)
        planner = experiment_planner_spec(config, experiment_id)
        task_spec = experiment_navigation_task_spec(config, experiment_id)
        velocity_scale = float(experiment_distance_head_spec(
            config, experiment_id,
        ).get("dm_control_angular_velocity_scale", 0.0))
        task_spec = {
            **task_spec,
            "dm_control_angular_velocity_scale": velocity_scale,
        }
        map_seeds, rules = random_task_partition(spec, args.evaluation_split)
        successes = episodes = 0
        per_rule = {rule: [0, 0] for rule in rules}
        oracle_steps = []; task_rows = []
        budgets=args.episode_budgets or [planner['episode_budget']]
        per_budget={budget:0 for budget in budgets}
        for map_index, map_seed in enumerate(map_seeds):
            grid = public_environment_from_spec(map_seed, spec)
            for rule_index, rule_name in enumerate(rules):
                environment_index=map_index*len(rules)+rule_index
                if environment_index<args.environment_offset:continue
                if args.environment_limit and environment_index>=args.environment_offset+args.environment_limit:continue
                start, goal, oracle = public_navigation_task(
                    grid, map_seed, rule_name, task_spec,
                )
                oracle_steps.append(oracle)
                trial_seed = (args.seed + experiment_index * 10_000_019
                              + map_seed * 1_009 + rule_index)
                hits=random_policy_hitting_times(
                    grid,rule_name,start,goal,max(budgets),args.trials_per_task,trial_seed,velocity_scale,
                    rng_policy="independent_trials" if args.episode_budgets else "legacy_shared_stream")
                by_budget={budget:sum(0<=hit<=budget for hit in hits) for budget in budgets}
                for budget,number in by_budget.items():per_budget[budget]+=number
                found=by_budget[max(budgets)]
                successes += found
                episodes += args.trials_per_task
                per_rule[rule_name][0] += found
                per_rule[rule_name][1] += args.trials_per_task
                task_rows.append({"map_seed": map_seed, "rule_name": rule_name,
                                  "oracle_steps": oracle, "successes": found,
                                  "episodes": args.trials_per_task, "seed": trial_seed,
                                  "successes_by_budget":by_budget,
                                  "first_hitting_steps":hits})
        if not episodes:raise ValueError("environment slice contains no tasks")
        rows.append({
            "experiment_id": experiment_id,
            "setting_sha256": setting_sha256(config, experiment_id),
            "successes": successes,
            "episodes": episodes,
            "success_rate": successes / episodes,
            "success_rate_budget":max(budgets),
            "by_budget":[{"episode_budget":b,"successes":v,"episodes":episodes,"success_rate":v/episodes} for b,v in per_budget.items()],
            "oracle_steps": {
                "minimum": min(oracle_steps),
                "mean": float(np.mean(oracle_steps)),
                "maximum": max(oracle_steps),
            },
            "per_rule": [
                {"rule": rule, "successes": value[0], "episodes": value[1],
                 "success_rate": value[0] / value[1] if value[1] else None}
                for rule, value in per_rule.items()
            ],
            "task_rows": task_rows,
        })
    payload = {
        "schema": "paired-random-budget-curves-v1" if args.episode_budgets else "uniform-random-navigation-baseline-v1",
        "episode_budgets": args.episode_budgets,
        "environment_limit":args.environment_limit,"environment_offset":args.environment_offset,
        "rng_policy":"independent_trials" if args.episode_budgets else "legacy_shared_stream",
        "classification": (
            "retrospective final-task budget diagnostic" if args.episode_budgets else "untouched held-out final evaluation-only baseline"
            if args.evaluation_split == "final" else
            "source-validation evaluation-only baseline" if args.evaluation_split == "validation" else
            "development evaluation-only baseline"
        ),
        "evaluation_split": args.evaluation_split,
        "trials_per_task": args.trials_per_task,
        "seed": args.seed,
        "command": shlex.join(sys.argv),
        "config_sha256": file_sha256(args.config),
        "evaluator_sha256": file_sha256(Path(__file__)),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
