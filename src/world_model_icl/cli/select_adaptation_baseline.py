#!/usr/bin/env python3
"""Select B4/B5 hyperparameters using source validation transitions only."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import shlex
import sys
from pathlib import Path

import torch

from world_model_icl.paths import project_root, ensure_writable_output

ROOT = project_root()

from world_model_icl.adaptation import (  # noqa: E402
    gradient_adapted_world_model, ridge_adapted_world_model,
)
from world_model_icl.checkpoint import load_world_model  # noqa: E402
from world_model_icl.data import (  # noqa: E402
    baseline_comparison_spec, baseline_confirmation_spec,
    evenly_spaced_environment_indices,
    file_sha256, load_config, load_dataset, manifest_matches_setting,
)


def candidates(config: dict, method_id: str) -> list[dict]:
    spec = config["baseline_screening"]["methods"][method_id]
    if method_id == "B4":
        return [
            {"learning_rate": float(learning_rate), "gradient_steps": int(steps)}
            for steps, learning_rate in itertools.product(
                spec["gradient_step_candidates"],
                spec["learning_rate_candidates"],
            )
        ]
    if method_id == "B5":
        return [
            {"regularization": float(value)}
            for value in spec["regularization_candidates"]
        ]
    raise ValueError("selection is defined only for B4 and B5")


def fit(
    method_id: str, model, current, action, successor, candidate: dict,
):
    function = (
        gradient_adapted_world_model if method_id == "B4"
        else ridge_adapted_world_model
    )
    return function(model, current, action, successor, **candidate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("B4", "B5"), required=True)
    parser.add_argument("--sentinel", required=True)
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--confirmation", action="store_true",
        help="Select one stable setting over the complete nonzero K grid",
    )
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "src/world_model_icl/configs/strict_mechanism_grid.json",
    )
    args = parser.parse_args()
    ensure_writable_output(args.output)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    config = load_config(args.config)
    comparison = (
        baseline_confirmation_spec(
            config, "MAIN", args.sentinel,
            config["baseline_screening"]["seed"],
        ) if args.confirmation else
        baseline_comparison_spec(config, "MAIN", args.sentinel)
    )
    source = comparison["source_experiment"]
    protocol = config["baseline_screening"][
        "confirmation_source_validation_selection"
        if args.confirmation else "source_validation_selection"
    ]
    device = torch.device(args.device)
    model, model_manifest = load_world_model(args.world_model, device)
    arrays, validation_manifest = load_dataset(args.validation, "validation")
    for manifest, label in (
        (model_manifest, "world model"),
        (validation_manifest, "validation data"),
    ):
        if not manifest_matches_setting(manifest, config, source, args.config):
            raise ValueError(f"{label} does not match registered main source")
        if manifest.get("experiment_id") != source:
            raise ValueError(f"{label} belongs to another experiment")
    query_count = int(protocol["queries_per_environment"])
    if arrays["query_action"].shape[1] < query_count:
        raise ValueError("source validation has too few registered queries")
    environment_indices = evenly_spaced_environment_indices(
        len(arrays["query_action"]), int(protocol["environment_count"]),
    )
    candidate_rows = []
    for candidate in candidates(config, args.method):
        by_k = []
        total_squared_error = 0.0
        total_values = 0
        for count in protocol["context_counts"]:
            squared_error = 0.0
            values = 0
            for environment in environment_indices:
                index = int(environment)
                current = torch.from_numpy(
                    arrays["context_current"][index:index + 1, :count]
                ).to(device)
                action = torch.from_numpy(
                    arrays["context_action"][index:index + 1, :count]
                ).to(device)
                successor = torch.from_numpy(
                    arrays["context_successor"][index:index + 1, :count]
                ).to(device)
                adapted, tokens, _ = fit(
                    args.method, model, current, action, successor, candidate,
                )
                query_current = torch.from_numpy(
                    arrays["query_current"][index, :query_count]
                ).to(device)
                query_action = torch.from_numpy(
                    arrays["query_action"][index, :query_count]
                ).to(device)
                query_successor = torch.from_numpy(
                    arrays["query_successor"][index, :query_count]
                ).to(device)
                with torch.inference_mode():
                    prediction = adapted.predict_latent(
                        adapted.encode(query_current), query_action, tokens,
                    )
                    target = adapted.encode(query_successor)
                    squared_error += float((prediction - target).square().sum())
                    values += prediction.numel()
            by_k.append({
                "input_context_records": int(count),
                "mean_next_latent_mse": squared_error / values,
                "latent_values": values,
            })
            total_squared_error += squared_error
            total_values += values
        mean_mse = total_squared_error / total_values
        finite = math.isfinite(mean_mse) and all(
            math.isfinite(row["mean_next_latent_mse"]) for row in by_k
        )
        candidate_rows.append({
            **candidate,
            "status": "ok" if finite else "nonfinite",
            "mean_next_latent_mse": mean_mse if finite else None,
            "by_k": [
                {
                    **row,
                    "mean_next_latent_mse": (
                        row["mean_next_latent_mse"]
                        if math.isfinite(row["mean_next_latent_mse"]) else None
                    ),
                }
                for row in by_k
            ],
        })
        print(json.dumps(candidate_rows[-1], allow_nan=False), flush=True)
    if args.method == "B4":
        tie_break = lambda row: (
            row["mean_next_latent_mse"], row["gradient_steps"],
            row["learning_rate"],
        )
    else:
        tie_break = lambda row: (
            row["mean_next_latent_mse"], row["regularization"],
        )
    eligible = [row for row in candidate_rows if row["status"] == "ok"]
    if not eligible:
        raise RuntimeError("every registered adaptation candidate was nonfinite")
    selected = min(eligible, key=tie_break)
    selected_by_k = []
    if args.confirmation:
        for index, count in enumerate(protocol["context_counts"]):
            candidates_at_k = []
            for row in candidate_rows:
                metric = row["by_k"][index]["mean_next_latent_mse"]
                if metric is not None:
                    candidates_at_k.append({
                        **{
                            key: value for key, value in row.items()
                            if key not in (
                                "by_k", "status", "mean_next_latent_mse",
                            )
                        },
                        "mean_next_latent_mse": metric,
                    })
            if not candidates_at_k:
                raise RuntimeError(
                    f"every adaptation candidate was nonfinite at K={count}"
                )
            selected_at_k = min(candidates_at_k, key=tie_break)
            selected_by_k.append({
                "input_context_records": int(count), **selected_at_k,
            })
    output = {
        "schema": (
            "world-model-icl-source-validation-adaptation-confirmation-selection-v3"
            if args.confirmation else
            "world-model-icl-source-validation-adaptation-selection-v1"
        ),
        "classification": (
            "source-validation-only full-K baseline confirmation selection"
            if args.confirmation else "source-validation-only baseline selection"
        ),
        "method_id": args.method,
        "sentinel_id": args.sentinel,
        "source_experiment": source,
        "target_experiment": comparison["target_experiment"],
        "seed": comparison["seed"],
        "selection_protocol": protocol,
        **(
            {"selected_by_k": selected_by_k} if args.confirmation else
            {"selected": {
                key: value for key, value in selected.items()
                if key not in ("by_k", "status")
            }}
        ),
        "candidates": candidate_rows,
        "world_model_sha256": file_sha256(args.world_model),
        "source_validation_sha256": file_sha256(args.validation),
        "config_sha256": file_sha256(args.config),
        "selector_sha256": file_sha256(Path(__file__)),
        "adaptation_module_sha256": file_sha256(
            ROOT / "src/world_model_icl/adaptation.py"
        ),
        "command": shlex.join(sys.argv),
        "target_or_development_data_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "selected_by_k": output["selected_by_k"]
        if args.confirmation else None,
        "selected": output["selected"] if not args.confirmation else None,
    }, indent=2))


if __name__ == "__main__":
    main()
