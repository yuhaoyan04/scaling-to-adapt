"""Deterministic training-budget arithmetic shared by scaling orchestration."""
from __future__ import annotations

import math
import os
import platform
import resource
import hashlib
import json

import numpy as np


def ordered_training_context_counts(counts,permutation=None,order='step_sequence'):
    """Preserve legacy per-step K or move K with its original whole query batch."""
    values=np.asarray(counts,dtype=np.int64)
    if values.ndim!=1 or np.any(values<0):raise ValueError('invalid training context sequence')
    if order=='step_sequence':return values.tolist()
    if order!='paired_batch'or permutation is None:raise ValueError('paired K requires a source batch permutation')
    positions=np.asarray(permutation)
    if(positions.shape!=values.shape or not np.issubdtype(positions.dtype,np.integer)
            or not np.array_equal(np.sort(positions),np.arange(len(values)))):
        raise ValueError('batch/context permutation must be complete and bijective')
    return values[positions].tolist()


def training_profile_signature(model_spec: dict, training_spec: dict, data_spec: dict) -> str:
    """Bind measured operators to their objective, public interface and batch.

    The endpoint changes with C; it does not change a batch's operators. Keep
    auxiliary objectives and environment dimensions in the signature so a pure
    WM profile cannot silently fund an auxiliary training run.
    """
    scope = {"model": model_spec, "data": data_spec, "training": {
        key: value for key, value in training_spec.items()
        if key not in {"steps", "compute_budget"}
    }}
    return hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()


def configure_evaluation_numerics(config: dict, identifier: str | None, target: str) -> dict | None:
    """Explicit evaluator-only precision control;legacy calls change no flags."""
    if identifier is None:
        return None
    registration = config.get("evaluation_numerics_studies", {}).get(identifier)
    if (not isinstance(registration, dict)
            or set(registration) != {"target_experiment_id", "float32_matmul", "classification"}
            or registration["target_experiment_id"] != target
            or registration["float32_matmul"] != "ieee_float32"
            or registration["classification"] != "retrospective numerical robustness control"):
        raise ValueError("unregistered or mismatched evaluation numerical control")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"id": identifier, **registration, "training_numerics_changed": False}


def configure_execution(config: dict) -> None:
    """Apply the registered scaling execution policy before CUDA initialization."""
    if "isoflop_scaling" not in config:
        return
    import torch
    policy = config["isoflop_scaling"]["execution"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = policy["cublas_workspace_config"]
    torch.set_num_threads(int(policy["cpu_threads_per_job"]))
    torch.use_deterministic_algorithms(bool(policy["deterministic_algorithms"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(policy["deterministic_algorithms"])
    torch.backends.cuda.matmul.allow_tf32 = bool(policy["allow_tf32_matmul"])
    torch.backends.cudnn.allow_tf32 = bool(policy["allow_tf32_cudnn"])
    if policy["attention_backend"] != "math":
        raise ValueError("the calibrated scaling protocol requires math attention")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def execution_metadata(device, module=None) -> dict:
    """Record precision and runtime policy rather than relying on implicit defaults."""
    import torch
    return {
        "python": platform.python_version(), "numpy": np.__version__,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "parameter_dtype": "float32", "autocast": False,
        "convolution_memory_format": next((
            "channels_last" if parameter.is_contiguous(memory_format=torch.channels_last)
            else "contiguous_format"
            for parameter in module.parameters() if parameter.ndim == 4
        ), None) if module is not None else None,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "flash_attention_enabled": torch.backends.cuda.flash_sdp_enabled(),
        "memory_efficient_attention_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cpu_threads": torch.get_num_threads(),
        "grouped_frozen_cross_attention": bool(getattr(module, "_grouped_frozen_cross_attention", False)) if module is not None else False,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "peak_host_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
    }


def configure_module_execution(module, config: dict) -> None:
    """Use the registered convolution layout without changing model semantics."""
    import torch
    layout = config["isoflop_scaling"]["execution"]["convolution_memory_format"]
    if layout != "channels_last":
        raise ValueError("the calibrated scaling protocol requires channels_last convolutions")
    module.to(memory_format=torch.channels_last)
    module._grouped_frozen_cross_attention = bool(
        config["isoflop_scaling"]["navigation"].get("grouped_frozen_cross_attention", False)
    )


def training_step_flops(by_k: dict, counts) -> np.ndarray:
    """Interpolate measured major-operator FLOPs at the actual context counts."""
    keys = sorted(int(key) for key in by_k)
    values = [float(by_k[str(key)]) for key in keys]
    counts = np.asarray(counts, dtype=np.int64)
    if np.any(counts < keys[0]) or np.any(counts > keys[-1]):
        raise ValueError("context count lies outside the measured FLOP range")
    return np.rint(np.interp(counts, keys, values)).astype(np.int64)


def compute_schedule(training: dict, seed: int) -> dict:
    """Choose a nonovershooting endpoint using a seed-specific fixed K stream."""
    from world_model_icl.data import sample_training_context_count
    budget = training["compute_budget"]
    # Older budget-only callers omitted the policy and used the full integer
    # interval. Explicit recipes must use the same public sampler as training.
    sampling = {**training, "context_count_sampling": training.get(
        "context_count_sampling", "uniform_integer")}
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4B]))
    target = budget.get("target_flops")
    if target is None:
        counts = sample_training_context_count(sampling, rng, size=int(training["steps"]))
    else:
        chunks = []
        used = 0
        while True:
            values = sample_training_context_count(sampling, rng, size=65536)
            cumulative = np.cumsum(training_step_flops(budget["by_k"], values))
            keep = int(np.searchsorted(cumulative, float(target) - used, side="right"))
            chunks.append(values[:keep])
            if keep < len(values):
                break
            used += int(cumulative[-1])
        counts = np.concatenate(chunks)
    if not len(counts):
        raise ValueError("compute budget cannot fund one complete training batch")
    costs = training_step_flops(budget["by_k"], counts)
    actual = int(costs.sum())
    if target is not None and (
        actual > target or (target - actual) / target > budget["tolerance"]
    ):
        raise ValueError("whole-batch FLOP matching exceeds the registered tolerance")
    reuse = training.get("source_query_reuse", {})
    if "prefix_steps" in reuse:
        # Fixed-data optimization diagnosis: repeat the original complete K
        # stream, rather than consuming extra unique queries at a larger C.
        prefix, epochs = reuse["prefix_steps"], reuse["epochs"]
        if (type(prefix) is not int or prefix != len(counts)
                or type(epochs) is not int or not 2 <= epochs <= 16
                or training.get("query_sampling") != "topology_interleaved_repeated_prefix"
                or training.get("learning_rate_schedule") is not None):
            raise ValueError("fixed-data replay must preserve the original prefix and constant learning rate")
        counts = np.tile(counts, epochs)
        costs = np.tile(costs, epochs)
        actual = int(costs.sum())
    return {"context_counts": counts, "step_flops": costs, "actual_flops": actual}


def scheduled_learning_rate(step: int, total: int, peak: float, schedule: dict | None) -> float:
    """Evaluate a constant rate or registered cosine schedule without hidden state."""
    if not 1 <= step <= total:
        raise ValueError("invalid learning-rate step")
    if schedule is None:return peak
    if schedule["kind"] != "cosine":
        raise ValueError("invalid cosine step or schedule")
    warmup = max(1, min(
        int(schedule["maximum_warmup_steps"]),
        math.ceil(total * float(schedule["warmup_fraction"])),
    ))
    if step <= warmup:
        return peak * step / warmup
    fraction = (step - warmup) / max(1, total - warmup)
    floor = float(schedule["minimum_ratio"])
    return peak * (floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2)
