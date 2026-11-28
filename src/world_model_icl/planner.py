"""Goal-distance planning in a frozen world-model latent space."""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import copy
import threading
import weakref

import torch
from torch import nn

from world_model_icl.distance import (score_distance_head,ScalarDistanceHead,GlobalDistanceFieldHead,FrozenOracleDistanceScorer,LatentL2DistanceHead)
from world_model_icl.model import GenericLatentWorldModel


@dataclass(frozen=True)
class CEMPlan:
    action: int
    predicted_trajectory_cost: float
    horizon: int
    population: int
    iterations: int
    elites: int


@dataclass(frozen=True)
class BeamPlan:
    action: int
    predicted_trajectory_cost: float
    horizon: int
    beam_width: int
    rollout_evaluations: int


@dataclass(frozen=True)
class ContinuousCEMPlan:
    action: tuple[float, ...]
    predicted_trajectory_cost: float
    horizon: int
    population: int
    iterations: int
    elites: int


def _sample_categorical(probabilities, samples, generator):
    """Sample rows with replacement, including deterministic CUDA execution.

    This PyTorch version rejects floating CUDA cumsum under deterministic
    algorithms. Prefix reductions give the same categorical law without that
    unsupported kernel. The default execution retains the historical RNG path.
    """
    if not torch.are_deterministic_algorithms_enabled():
        if probabilities.ndim == 1:
            return torch.multinomial(probabilities, samples, replacement=True, generator=generator)
        return torch.stack([_sample_categorical(row, samples, generator) for row in probabilities])
    count = probabilities.shape[-1]
    mask = torch.ones(count, count, device=probabilities.device, dtype=probabilities.dtype).tril()
    cumulative = (probabilities.unsqueeze(-2) * mask).sum(dim=-1)
    cumulative = cumulative / cumulative[..., -1:]
    draws = torch.rand(*probabilities.shape[:-1], samples, 1,
                       device=probabilities.device, dtype=probabilities.dtype, generator=generator)
    return (draws >= cumulative.unsqueeze(-2)).sum(dim=-1).clamp_max(count - 1)


def _refine_categorical_distribution(probabilities, elite, pseudocount, smoothing):
    """Update every horizon position with fixed-shape public-action counts."""
    num_actions = probabilities.shape[-1]
    counts = torch.nn.functional.one_hot(
        elite, num_classes=num_actions,
    ).sum(dim=0).to(probabilities.dtype)
    fresh = (counts + pseudocount) / (
        counts.sum(dim=-1, keepdim=True) + pseudocount * num_actions
    )
    return (1 - smoothing) * probabilities + smoothing * fresh


def _predict_successor_for_distance(
    model: GenericLatentWorldModel,
    distance_head: nn.Module,
    current_latent: torch.Tensor,
    action: torch.Tensor,
    context_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep recursive observation state separate from the head-facing state."""
    representation = getattr(
        distance_head, "successor_representation", "observation_latent",
    )
    return model.predict_latent_and_representation(
        current_latent, action, context_tokens,
        representation=representation,
    )


def discrete_beam_rollout_evaluations(
    num_actions: int, horizon: int, beam_width: int,
) -> int:
    """Return the exact number of imagined successor evaluations."""
    if num_actions < 1 or horizon < 1 or beam_width < 1:
        raise ValueError("actions, horizon, and beam width must be positive")
    beam_count = 1
    evaluations = 0
    for _ in range(horizon):
        candidates = beam_count * num_actions
        evaluations += candidates
        beam_count = min(beam_width, candidates)
    return evaluations


@torch.inference_mode()
def select_action_by_distance_beam(
    model: GenericLatentWorldModel,
    distance_head: nn.Module,
    current_observation: torch.Tensor,
    goal_observation: torch.Tensor,
    context_tokens: torch.Tensor,
    *,
    horizon: int = 8,
    beam_width: int = 166,
    trajectory_cost_mode: str = "mean",
    trajectory_discount: float = 1.0,
) -> BeamPlan:
    """Search imagined action prefixes using only the frozen WM and head.

    This is sequence-space beam search, not graph search: candidates are never
    decoded, matched to public states, deduplicated, or passed to an
    environment transition.  At every depth it retains the prefixes with the
    lowest accumulated learned goal-distance cost.
    """
    if model.training or distance_head.training:
        raise RuntimeError("distance-beam planning requires eval-mode modules")
    if model.config.action_type != "discrete":
        raise ValueError("discrete beam search requires a discrete-action world model")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("distance-beam planning requires a frozen world model")
    if any(parameter.requires_grad for parameter in distance_head.parameters()):
        raise RuntimeError("distance-beam planning requires a frozen distance head")
    if current_observation.ndim != 4 or current_observation.shape[0] != 1:
        raise ValueError("current observation must have shape [1,C,H,W]")
    if goal_observation.shape != current_observation.shape:
        raise ValueError("goal observation must share the public [1,C,H,W] shape")
    if context_tokens.ndim != 3 or context_tokens.shape[0] != 1:
        raise ValueError("planner requires exactly one context set")
    if horizon < 1 or beam_width < 1:
        raise ValueError("beam horizon and width must be positive")
    if trajectory_cost_mode not in ("mean", "terminal"):
        raise ValueError(
            "distance-beam trajectory cost must be 'mean' or 'terminal'"
        )
    if (isinstance(trajectory_discount, bool)
            or not isinstance(trajectory_discount, (int, float))
            or not 0 < trajectory_discount <= 1):
        raise ValueError("trajectory discount must be in (0,1]")

    device = current_observation.device
    num_actions = model.config.num_actions
    latent = model.encode(current_observation)
    goal_latent = model.encode(goal_observation)
    cumulative_cost = torch.zeros(1, device=device)
    first_action = torch.zeros(1, dtype=torch.long, device=device)
    weights = torch.tensor(
        [trajectory_discount ** step for step in range(horizon)],
        device=device,
    )
    weights /= weights.sum()
    rollout_evaluations = 0

    for step in range(horizon):
        beam_count = latent.shape[0]
        candidate_actions = torch.arange(
            num_actions, dtype=torch.long, device=device,
        ).repeat(beam_count)
        candidate_current = latent.repeat_interleave(num_actions, dim=0)
        if getattr(distance_head, "rollout_tree_action_policy", False):
            levels = model.predict_discrete_action_tree(
                latent, context_tokens,
                depth=distance_head.rollout_tree_depth,
            )
            candidate_latent = levels[0].reshape(beam_count * num_actions, -1)
            distance = distance_head.forward_tree(
                latent, levels, goal_latent.expand(beam_count, -1),
                context_tokens,
            ).reshape(-1)
        else:
            candidate_latent, candidate_representation = (
                _predict_successor_for_distance(
                    model, distance_head, candidate_current,
                    candidate_actions, context_tokens,
                )
            )
            candidate_goal = goal_latent.expand(candidate_latent.shape[0], -1)
            distance = score_distance_head(
                distance_head,
                candidate_representation, candidate_goal, context_tokens,
                current_latent=candidate_current, action=candidate_actions,
            )
        candidate_cost = (
            cumulative_cost.repeat_interleave(num_actions)
            + weights[step] * distance
            if trajectory_cost_mode == "mean" else distance
        )
        if step == 0:
            candidate_first_action = candidate_actions
        else:
            candidate_first_action = first_action.repeat_interleave(num_actions)
        keep = min(beam_width, candidate_cost.shape[0])
        keep_index = torch.topk(
            candidate_cost, k=keep, largest=False, sorted=True,
        ).indices
        latent = candidate_latent[keep_index]
        cumulative_cost = candidate_cost[keep_index]
        first_action = candidate_first_action[keep_index]
        rollout_evaluations += int(candidate_latent.shape[0])

    return BeamPlan(
        action=int(first_action[0]),
        predicted_trajectory_cost=float(cumulative_cost[0]),
        horizon=int(horizon),
        beam_width=int(beam_width),
        rollout_evaluations=rollout_evaluations,
    )


@torch.inference_mode()
def select_action_by_distance_greedy(
    model, distance_head, current_observation, goal_observation, context_tokens,
    *, generator=None,
) -> CEMPlan:
    """Solve the discrete H1 objective exactly over every public action."""
    if (model.training or distance_head.training
            or any(p.requires_grad for p in model.parameters())
            or any(p.requires_grad for p in distance_head.parameters())):
        raise RuntimeError("greedy planning requires frozen eval-mode modules")
    if (model.config.action_type != "discrete" or current_observation.shape[0] != 1
            or goal_observation.shape != current_observation.shape):
        raise ValueError("greedy planning requires one discrete public observation pair")
    actions = torch.arange(model.config.num_actions, device=current_observation.device)
    current = model.encode(current_observation).expand(len(actions), -1)
    goal = model.encode(goal_observation).expand(len(actions), -1)
    _, successor = _predict_successor_for_distance(
        model, distance_head, current, actions, context_tokens,
    )
    costs = score_distance_head(distance_head, successor, goal, context_tokens)
    choices = torch.where(costs == costs.min())[0]
    index = choices[torch.randint(len(choices), (1,), device=choices.device, generator=generator)]
    return CEMPlan(int(actions[index].item()), float(costs[index].item()), 1,
                   model.config.num_actions, 1, 1)


class _DiscreteCEMRolloutScorer(nn.Module):
    """The single canonical imagined-sequence objective for discrete CEM."""

    def __init__(self, model, distance_head, auxiliary_terminal_head, mean_weights, **options):
        super().__init__()
        self.model=model;self.distance_head=distance_head
        self.auxiliary_terminal_head=auxiliary_terminal_head
        self.register_buffer('mean_weights',mean_weights)
        self.options=options

    def forward(self, initial, goal_latent, context_tokens, sequence):
        model=self.model;distance_head=self.distance_head
        auxiliary_terminal_head=self.auxiliary_terminal_head;mean_weights=self.mean_weights
        horizon=self.options['horizon']
        population=self.options['population']
        num_actions=self.options['num_actions']
        trajectory_cost_mode=self.options['trajectory_cost_mode']
        terminal_distance_weight=self.options['terminal_distance_weight']
        minimum_distance_weight=self.options['minimum_distance_weight']
        action_energy_cost_mode=self.options['action_energy_cost_mode']
        auxiliary_terminal_weight=self.options['auxiliary_terminal_weight']
        device=initial.device
        expanded_goal=goal_latent.expand(population,-1)
        latent = initial.expand(population, -1)
        cost = torch.zeros(population, device=device)
        minimum_cost = torch.full(
            (population,), float("inf"), device=device,
        )
        if trajectory_cost_mode == "minimum":
            cost.fill_(float("inf"))
        for step in range(horizon):
            current_latent = latent
            if action_energy_cost_mode == "within_state_nll":
                # CEM contains many repeated prefixes.  Score each distinct
                # imagined state once without changing the sequence objective.
                unique_current, inverse = torch.unique(
                    current_latent, dim=0, return_inverse=True,
                )
                unique_count = unique_current.shape[0]
                all_actions = torch.arange(
                    num_actions, dtype=torch.long, device=device,
                ).repeat(unique_count)
                all_current = unique_current.repeat_interleave(
                    num_actions, dim=0,
                )
                all_latent, all_representation = (
                    _predict_successor_for_distance(
                        model, distance_head, all_current, all_actions,
                        context_tokens,
                    )
                )
                all_distance = score_distance_head(
                    distance_head, all_representation,
                    goal_latent.expand(all_latent.shape[0], -1),
                    context_tokens, current_latent=all_current,
                    action=all_actions,
                ).reshape(unique_count, num_actions)
                selected_action = sequence[:, step]
                selected = inverse * num_actions + selected_action
                latent = all_latent[selected]
                successor_representation = all_representation[selected]
                action_cost = -torch.log_softmax(-all_distance, dim=1)
                distance = action_cost[inverse, selected_action]
            elif getattr(distance_head, "rollout_tree_action_policy", False):
                levels = model.predict_discrete_action_tree(
                    current_latent, context_tokens,
                    depth=distance_head.rollout_tree_depth,
                )
                all_latent = levels[0].reshape(
                    population * num_actions, -1,
                )
                all_distance = distance_head.forward_tree(
                    current_latent, levels, expanded_goal, context_tokens,
                ).reshape(-1)
                selected = (
                    torch.arange(population, device=device) * num_actions
                    + sequence[:, step]
                )
                latent = all_latent[selected]
                successor_representation = latent
                distance = all_distance[selected]
            elif getattr(distance_head, "joint_action_comparison", False):
                all_actions = torch.arange(
                    num_actions, dtype=torch.long, device=device,
                ).repeat(population)
                all_current = current_latent.repeat_interleave(
                    num_actions, dim=0,
                )
                all_latent, all_representation = (
                    _predict_successor_for_distance(
                        model, distance_head, all_current, all_actions,
                        context_tokens,
                    )
                )
                all_distance = score_distance_head(
                    distance_head, all_representation,
                    expanded_goal.repeat_interleave(num_actions, dim=0),
                    context_tokens, current_latent=all_current,
                    action=all_actions,
                )
                selected = (
                    torch.arange(population, device=device) * num_actions
                    + sequence[:, step]
                )
                latent = all_latent[selected]
                successor_representation = all_representation[selected]
                distance = all_distance[selected]
            else:
                latent, successor_representation = (
                    _predict_successor_for_distance(
                        model, distance_head, latent, sequence[:, step],
                        context_tokens,
                    )
                )
                distance = score_distance_head(
                    distance_head, successor_representation, expanded_goal,
                    context_tokens, current_latent=current_latent,
                    action=sequence[:, step],
                )
            if trajectory_cost_mode == "mean_plus_minimum":
                minimum_cost = torch.minimum(minimum_cost, distance)
            if trajectory_cost_mode in (
                "mean", "mean_plus_terminal", "mean_plus_minimum",
            ):
                cost += distance * (
                    1.0 / horizon if mean_weights is None
                    else mean_weights[step]
                )
            elif trajectory_cost_mode == "minimum":
                cost = torch.minimum(cost, distance)
            elif step == horizon - 1:
                cost = distance
        if auxiliary_terminal_head is not None:
            auxiliary_distance = score_distance_head(
                auxiliary_terminal_head, successor_representation,
                expanded_goal, context_tokens,
                current_latent=current_latent,
                action=sequence[:, -1],
            )
            cost += float(auxiliary_terminal_weight) * auxiliary_distance
        if trajectory_cost_mode == "mean_plus_terminal":
            cost += terminal_distance_weight * distance
        elif trajectory_cost_mode == "mean_plus_minimum":
            cost = (
                (1.0 - minimum_distance_weight) * cost
                + minimum_distance_weight * minimum_cost
            )
        return cost


_CEM_GRAPH_CACHE = OrderedDict()
_CEM_GRAPH_CACHE_LOCK = threading.RLock()


def clear_rollout_execution_cache():
    """Release implementation-only buffers;no policy history is stored."""
    with _CEM_GRAPH_CACHE_LOCK:
        _CEM_GRAPH_CACHE.clear()


def _materialize_rollout_memory(model, context_tokens, population):
    if context_tokens.shape[1] == 0:
        return model.null_context.expand(1,-1,-1).repeat_interleave(population,dim=0)
    return context_tokens.repeat_interleave(population,dim=0)


class _CapturedCEMRollout:
    """Frozen pure-function execution cache;all environment inputs are replaced."""

    def __init__(self, source, initial, goal, context_tokens):
        self.lock=threading.Lock()
        self.source_head=weakref.ref(source.distance_head)
        self.oracle=isinstance(source.distance_head,FrozenOracleDistanceScorer)
        private_head=copy.deepcopy(source.distance_head).eval().requires_grad_(False)
        self.scorer=_DiscreteCEMRolloutScorer(source.model,private_head,None,
            source.mean_weights.clone() if source.mean_weights is not None else None,**source.options).eval()
        population=source.options['population'];horizon=source.options['horizon']
        self.initial=initial.clone();self.goal=goal.clone()
        self.memory=_materialize_rollout_memory(source.model,context_tokens,population)
        self.sequence=torch.zeros((population,horizon),dtype=torch.long,device=initial.device)
        index=initial.device.index if initial.device.index is not None else torch.cuda.current_device()
        # Construction has no sampling semantics and must preserve all global RNGs.
        with torch.cuda.device(initial.device),torch.random.fork_rng(devices=[index]),torch.jit.optimized_execution(False):
            self.traced=torch.jit.trace(self.scorer,(self.initial,self.goal,self.memory,self.sequence),check_trace=False)
            for _ in range(3):self.traced(self.initial,self.goal,self.memory,self.sequence)
            torch.cuda.synchronize(initial.device)
            self.graph=torch.cuda.CUDAGraph()
            self.capture_stream=torch.cuda.Stream(device=initial.device)
            with torch.cuda.graph(self.graph,stream=self.capture_stream):
                self.output=self.traced(self.initial,self.goal,self.memory,self.sequence)

    def evaluate(self, source, initial, goal, context_tokens, sequence):
        with self.lock:
            private=self.scorer.distance_head.state_dict();actual=source.distance_head.state_dict()
            if private.keys()!=actual.keys():raise ValueError('captured head state differs')
            for name,tensor in private.items():tensor.copy_(actual[name])
            self.initial.copy_(initial);self.goal.copy_(goal)
            self.memory.copy_(_materialize_rollout_memory(source.model,context_tokens,source.options['population']))
            self.sequence.copy_(sequence);self.graph.replay()
            # Each call retains ordinary fresh-output semantics.
            return self.output.clone()


def _evaluate_discrete_rollouts(scorer,initial,goal,context_tokens,sequence,execution,cache_entries):
    if execution == 'eager' or initial.device.type != 'cuda':
        return scorer(initial,goal,context_tokens,sequence)
    model=scorer.model;head=scorer.distance_head
    if (type(head) not in (ScalarDistanceHead,GlobalDistanceFieldHead,FrozenOracleDistanceScorer,LatentL2DistanceHead)
            or getattr(head,'context_conditioning','none')!='none'
            or getattr(head,'transition_conditioning','none')!='none'
            or getattr(head,'successor_representation','observation_latent')!='observation_latent'
            or scorer.auxiliary_terminal_head is not None
            or scorer.options['action_energy_cost_mode']!='raw_scalar'
            or model.context_summary_attention is not None):
        raise ValueError('graph rollout requires the registered frozen two-input or oracle interface')
    model._check_action(sequence,(scorer.options['population'],scorer.options['horizon']))
    source_key=(type(head),getattr(head,'distance_compute_mode',None),tuple((name,tuple(value.shape),value.dtype)
                for name,value in head.state_dict().items())) if isinstance(head,FrozenOracleDistanceScorer) else (type(head),id(head))
    if initial.dtype!=torch.float32 or goal.dtype!=torch.float32 or torch.is_autocast_enabled():
        raise ValueError('graph rollout requires registered float32 inference without autocast')
    if any(t.device!=initial.device for t in head.state_dict().values()):
        raise ValueError('graph head tensors must share the query device')
    weights=None if scorer.mean_weights is None else tuple(scorer.mean_weights.tolist())
    policy=(torch.are_deterministic_algorithms_enabled(),torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(),torch.cuda.current_stream(initial.device).cuda_stream)
    key=(id(model),source_key,initial.device,initial.dtype,tuple(initial.shape),tuple(goal.shape),
         tuple(context_tokens.shape),context_tokens.dtype,tuple(sorted(scorer.options.items())),weights,policy)
    with _CEM_GRAPH_CACHE_LOCK:
        entry=_CEM_GRAPH_CACHE.pop(key,None)
        if entry is not None and not entry.oracle and entry.source_head() is not head:entry=None
        if entry is None:entry=_CapturedCEMRollout(scorer,initial,goal,context_tokens)
        _CEM_GRAPH_CACHE[key]=entry
        while len(_CEM_GRAPH_CACHE)>cache_entries:_CEM_GRAPH_CACHE.popitem(last=False)
    with torch.cuda.device(initial.device):
        return entry.evaluate(scorer,initial,goal,context_tokens,sequence)


@torch.inference_mode()
def select_action_by_distance_cem(
    model: GenericLatentWorldModel,
    distance_head: nn.Module,
    current_observation: torch.Tensor,
    goal_observation: torch.Tensor,
    context_tokens: torch.Tensor,
    *,
    horizon: int = 4,
    population: int = 128,
    iterations: int = 3,
    elites: int = 16,
    distribution_smoothing: float = 1.0,
    categorical_pseudocount: float = 1e-3,
    sample_final_action: bool = False,
    final_action_selection: str | None = None,
    action_energy_cost_mode: str = "raw_scalar",
    trajectory_cost_mode: str = "mean",
    terminal_distance_weight: float = 1.0,
    minimum_distance_weight: float = 0.5,
    trajectory_discount: float = 1.0,
    auxiliary_terminal_head: nn.Module | None = None,
    auxiliary_terminal_weight: float = 0.0,
    generator: torch.Generator | None = None,
    rollout_execution: str = "eager",
    rollout_cache_entries: int = 96,
    trace: dict | None = None,
) -> CEMPlan:
    """Plan only with frozen WM rollouts and goal-conditioned distances.

    The registered trajectory objective aggregates learned distances from
    predicted states to the fixed goal. No true transition, decoded state, map
    graph, collision flag, or episode memory is available to this function.
    """
    if model.training or distance_head.training:
        raise RuntimeError("distance-CEM planning requires eval-mode modules")
    if model.config.action_type != "discrete":
        raise ValueError("discrete CEM requires a discrete-action world model")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("distance-CEM planning requires a frozen world model")
    if any(parameter.requires_grad for parameter in distance_head.parameters()):
        raise RuntimeError("distance-CEM planning requires a frozen distance head")
    if (auxiliary_terminal_head is not None
            and (auxiliary_terminal_head.training or any(
                parameter.requires_grad
                for parameter in auxiliary_terminal_head.parameters()
            ))):
        raise RuntimeError(
            "distance-CEM planning requires a frozen auxiliary terminal head"
        )
    if current_observation.ndim != 4 or current_observation.shape[0] != 1:
        raise ValueError("current observation must have shape [1,C,H,W]")
    if goal_observation.shape != current_observation.shape:
        raise ValueError("goal observation must share the public [1,C,H,W] shape")
    if context_tokens.ndim != 3 or context_tokens.shape[0] != 1:
        raise ValueError("planner requires exactly one context set")
    if horizon < 1 or population < 2 or iterations < 1:
        raise ValueError("invalid CEM horizon, population, or iterations")
    if elites < 1 or elites > population:
        raise ValueError("elites must be in [1,population]")
    if not 0 < distribution_smoothing <= 1:
        raise ValueError("distribution smoothing must be in (0,1]")
    if not 0 < categorical_pseudocount < float("inf"):
        raise ValueError("categorical pseudocount must be finite and positive")
    if trajectory_cost_mode not in (
        "mean", "terminal", "mean_plus_terminal", "minimum",
        "mean_plus_minimum",
    ):
        raise ValueError(
            "trajectory cost mode must be 'mean', 'terminal', "
            "'mean_plus_terminal', 'minimum', or 'mean_plus_minimum'"
        )
    if (isinstance(terminal_distance_weight, bool)
            or not isinstance(terminal_distance_weight, (int, float))
            or terminal_distance_weight <= 0):
        raise ValueError("terminal distance weight must be positive")
    if (isinstance(minimum_distance_weight, bool)
            or not isinstance(minimum_distance_weight, (int, float))
            or not 0 <= minimum_distance_weight <= 1):
        raise ValueError("minimum distance weight must lie in [0,1]")
    if (isinstance(trajectory_discount, bool)
            or not isinstance(trajectory_discount, (int, float))
            or not 0 < trajectory_discount <= 1):
        raise ValueError("trajectory discount must be in (0,1]")
    if final_action_selection not in (None, "distribution_mode"):
        raise ValueError("unsupported final CEM action selection")
    if action_energy_cost_mode not in ("raw_scalar", "within_state_nll"):
        raise ValueError("unsupported action-energy cost mode")
    if (isinstance(auxiliary_terminal_weight, bool)
            or not isinstance(auxiliary_terminal_weight, (int, float))
            or auxiliary_terminal_weight < 0
            or ((auxiliary_terminal_head is None)
                != (auxiliary_terminal_weight == 0))):
        raise ValueError(
            "auxiliary terminal head and positive weight must be supplied together"
        )
    if rollout_execution not in ('eager','cuda_graph'):
        raise ValueError('unsupported rollout execution')
    if isinstance(rollout_cache_entries,bool) or not isinstance(rollout_cache_entries,int) or rollout_cache_entries<1:
        raise ValueError('rollout cache entries must be positive')
    if trace is not None and (type(trace) is not dict or trace):
        raise ValueError('CEM trace requires an empty output dictionary')
    device = current_observation.device
    # A passive output only: no callback, labels, extra model calls, or RNG draws.
    # Clone cached rollout outputs before their storage can be reused.
    trace_iterations = [] if trace is not None else None
    if trace is not None:
        rng_before = (generator.get_state().clone() if generator is not None else
            torch.cuda.get_rng_state(device) if device.type == 'cuda' else torch.get_rng_state())
    num_actions = model.config.num_actions
    probabilities = torch.full(
        (horizon, num_actions), 1.0 / num_actions, device=device
    )
    initial = model.encode(current_observation)
    goal_latent = model.encode(goal_observation)
    best_cost = torch.tensor(float("inf"), device=device)
    best_sequence = torch.zeros(horizon, dtype=torch.long, device=device)
    expanded_goal = goal_latent.expand(population, -1)
    if trajectory_discount == 1.0:
        mean_weights = None
    else:
        mean_weights = torch.tensor(
            [trajectory_discount ** step for step in range(horizon)],
            device=device,
        )
        mean_weights /= mean_weights.sum()

    scorer = _DiscreteCEMRolloutScorer(model, distance_head, auxiliary_terminal_head, mean_weights,
        horizon=horizon,
        population=population,
        num_actions=num_actions,
        trajectory_cost_mode=trajectory_cost_mode,
        terminal_distance_weight=terminal_distance_weight,
        minimum_distance_weight=minimum_distance_weight,
        action_energy_cost_mode=action_energy_cost_mode,
        auxiliary_terminal_weight=auxiliary_terminal_weight,
    )

    for _ in range(iterations):
        sequence = _sample_categorical(probabilities, population, generator).transpose(0, 1)
        cost = _evaluate_discrete_rollouts(scorer,initial,goal_latent,context_tokens,sequence,rollout_execution,rollout_cache_entries)
        local_cost, local_index = cost.min(dim=0)
        if local_cost < best_cost:
            best_cost = local_cost
            best_sequence = sequence[local_index].clone()
        elite_index = torch.topk(
            cost, k=elites, largest=False, sorted=False
        ).indices
        elite = sequence[elite_index]
        if trace_iterations is not None:
            trace_iterations.append(dict(sequences=sequence.detach().clone(),
                costs=cost.detach().clone(), elite_indices=elite_index.detach().clone(),
                probabilities_before=probabilities.detach().clone()))
        probabilities = _refine_categorical_distribution(
            probabilities, elite, categorical_pseudocount,
            distribution_smoothing,
        )
        if trace_iterations is not None:
            trace_iterations[-1]['probabilities_after'] = probabilities.detach().clone()

    if final_action_selection == "distribution_mode":
        action = int(probabilities[0].argmax())
    elif sample_final_action:
        action = int(_sample_categorical(probabilities[0], 1, generator))
    else:
        action = int(best_sequence[0])

    if trace is not None:
        trace.update(iterations=trace_iterations,
            final_probabilities=probabilities.detach().clone(),
            best_sequence=best_sequence.detach().clone(),
            best_cost=float(best_cost), selected_action=action,
            rng_state_before=rng_before,
            rng_state_after=(generator.get_state().clone() if generator is not None else
                torch.cuda.get_rng_state(device) if device.type == 'cuda' else torch.get_rng_state()),
            predicted_transition_rows=horizon*population*iterations)

    return CEMPlan(
        action=action,
        predicted_trajectory_cost=float(best_cost),
        horizon=int(horizon),
        population=int(population),
        iterations=int(iterations),
        elites=int(elites),
    )


@torch.inference_mode()
def select_continuous_action_by_distance_cem(
    model: GenericLatentWorldModel,
    distance_head: nn.Module,
    current_observation: torch.Tensor,
    goal_observation: torch.Tensor,
    context_tokens: torch.Tensor,
    *,
    horizon: int = 4,
    population: int = 128,
    iterations: int = 4,
    elites: int = 16,
    distribution_smoothing: float = 0.5,
    initial_std: float = 0.8,
    minimum_std: float = 0.08,
    trajectory_cost_mode: str = "mean_plus_terminal",
    terminal_distance_weight: float = 1.0,
    trajectory_discount: float = 1.0,
    sampling_mode: str = "gaussian",
    action_noise_correlation: float = 0.0,
    final_action_selection: str = "best_sequence",
    generator: torch.Generator | None = None,
) -> ContinuousCEMPlan:
    """Gaussian CEM over bounded vectors using only frozen learned modules."""
    if model.training or distance_head.training:
        raise RuntimeError("distance-CEM planning requires eval-mode modules")
    if model.config.action_type != "continuous":
        raise ValueError("continuous CEM requires a continuous-action world model")
    if getattr(distance_head, "joint_action_comparison", False):
        raise ValueError("joint discrete-action energy is not a continuous head")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("distance-CEM planning requires a frozen world model")
    if any(parameter.requires_grad for parameter in distance_head.parameters()):
        raise RuntimeError("distance-CEM planning requires a frozen distance head")
    if current_observation.ndim != 4 or current_observation.shape[0] != 1:
        raise ValueError("current observation must have shape [1,C,H,W]")
    if goal_observation.shape != current_observation.shape:
        raise ValueError("goal observation must share the public [1,C,H,W] shape")
    if context_tokens.ndim != 3 or context_tokens.shape[0] != 1:
        raise ValueError("planner requires exactly one context set")
    if horizon < 1 or population < 2 or iterations < 1:
        raise ValueError("invalid CEM horizon, population, or iterations")
    if elites < 1 or elites > population:
        raise ValueError("elites must be in [1,population]")
    if not 0 < distribution_smoothing <= 1:
        raise ValueError("distribution smoothing must be in (0,1]")
    if not 0 < minimum_std <= initial_std <= 1:
        raise ValueError("continuous CEM stds must satisfy 0 < min <= initial <= 1")
    if trajectory_cost_mode not in (
        "mean", "terminal", "mean_plus_terminal", "minimum",
    ):
        raise ValueError("unsupported trajectory cost mode")
    if terminal_distance_weight <= 0 or not 0 < trajectory_discount <= 1:
        raise ValueError("invalid continuous trajectory weighting")
    if sampling_mode not in ("gaussian", "sobol"):
        raise ValueError("continuous CEM sampling mode must be 'gaussian' or 'sobol'")
    if (isinstance(action_noise_correlation, bool)
            or not 0.0 <= action_noise_correlation < 1.0):
        raise ValueError("continuous CEM action-noise correlation must be in [0,1)")
    if final_action_selection not in ("best_sequence", "distribution_mean"):
        raise ValueError("unsupported continuous CEM final action selection")

    device = current_observation.device
    action_dim = model.config.action_dim
    mean = torch.zeros((horizon, action_dim), device=device)
    std = torch.full_like(mean, float(initial_std))
    initial = model.encode(current_observation)
    goal_latent = model.encode(goal_observation).expand(population, -1)
    best_cost = torch.tensor(float("inf"), device=device)
    best_sequence = torch.zeros((horizon, action_dim), device=device)
    weights = torch.tensor([
        trajectory_discount ** step for step in range(horizon)
    ], device=device)
    weights /= weights.sum()
    sobol = (
        torch.quasirandom.SobolEngine(
            dimension=horizon * action_dim, scramble=False,
        )
        if sampling_mode == "sobol" else None
    )

    for _ in range(iterations):
        if sobol is None:
            noise = torch.randn(
                (population, horizon, action_dim), device=device,
                generator=generator,
            )
        else:
            # Map deterministic low-discrepancy points to N(0,1). Clipping
            # keeps the first Sobol point finite without changing CEM bounds.
            uniform = sobol.draw(population).to(device=device)
            uniform = uniform.clamp_(1e-7, 1.0 - 1e-7)
            noise = (
                torch.erfinv(2.0 * uniform - 1.0) * (2.0 ** 0.5)
            ).reshape(population, horizon, action_dim)
        if action_noise_correlation:
            innovation_scale = (1.0 - action_noise_correlation ** 2) ** 0.5
            correlated = noise.clone()
            for step in range(1, horizon):
                correlated[:, step] = (
                    action_noise_correlation * correlated[:, step - 1]
                    + innovation_scale * noise[:, step]
                )
            noise = correlated
        sequence = (mean[None] + std[None] * noise).clamp(-1.0, 1.0)
        latent = initial.expand(population, -1)
        cost = torch.zeros(population, device=device)
        if trajectory_cost_mode == "minimum":
            cost.fill_(float("inf"))
        distance = None
        for step in range(horizon):
            current_latent = latent
            latent, successor_representation = _predict_successor_for_distance(
                model, distance_head, latent, sequence[:, step], context_tokens,
            )
            distance = score_distance_head(
                distance_head, successor_representation, goal_latent,
                context_tokens, current_latent=current_latent,
                action=sequence[:, step],
            )
            if trajectory_cost_mode in ("mean", "mean_plus_terminal"):
                cost += weights[step] * distance
            elif trajectory_cost_mode == "minimum":
                cost = torch.minimum(cost, distance)
            elif step == horizon - 1:
                cost = distance
        assert distance is not None
        if trajectory_cost_mode == "mean_plus_terminal":
            cost += terminal_distance_weight * distance
        local_cost, local_index = cost.min(dim=0)
        if local_cost < best_cost:
            best_cost = local_cost
            best_sequence = sequence[local_index].clone()
        elite = sequence[torch.topk(
            cost, k=elites, largest=False, sorted=False,
        ).indices]
        fresh_mean = elite.mean(dim=0)
        fresh_std = elite.std(dim=0, unbiased=False).clamp_min(minimum_std)
        mean = (
            (1 - distribution_smoothing) * mean
            + distribution_smoothing * fresh_mean
        )
        std = (
            (1 - distribution_smoothing) * std
            + distribution_smoothing * fresh_std
        ).clamp_min(minimum_std)

    selected_action = (
        mean[0] if final_action_selection == "distribution_mean"
        else best_sequence[0]
    )
    return ContinuousCEMPlan(
        action=tuple(map(float, selected_action.cpu())),
        predicted_trajectory_cost=float(best_cost),
        horizon=int(horizon), population=int(population),
        iterations=int(iterations), elites=int(elites),
    )
