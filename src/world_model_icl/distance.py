"""Registered scalar costs between a successor and a public goal latent."""
from __future__ import annotations

import math
import copy

import torch
import torch.nn.functional as F
from torch import nn


class GlobalDistanceFieldHead(nn.Module):
    """Two-public-latent goal field with a learned successor-location readout.

    The source-only dense field and visible successor cell supervise this
    decoder after WM freezing. Inference never indexes with a true position,
    reads a context token, or receives a ground-truth field or obstacle mask.
    """

    def __init__(self, latent_dim: int, hidden_dim: int, grid_shape=(17, 17),
                 position_loss_weight: float = 0.1):
        super().__init__()
        if latent_dim < 1 or hidden_dim < 1 or len(grid_shape) != 2 or min(grid_shape) < 1:
            raise ValueError("invalid global distance-field dimensions")
        self.latent_dim = int(latent_dim)
        self.grid_shape = tuple(map(int, grid_shape))
        self.position_loss_weight = float(position_loss_weight)
        self.context_dim = 0
        self.context_conditioning = "none"
        cells = math.prod(self.grid_shape)
        self.field_decoder = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, cells), nn.Softplus(),
        )
        self.position_decoder = nn.Linear(latent_dim, cells)

    def predict_field(self, successor, goal):
        if (successor.ndim != 2 or successor.shape != goal.shape
                or successor.shape[1] != self.latent_dim):
            raise ValueError("distance field requires two matching public [B,D] latents")
        field = self.field_decoder(torch.cat((successor, goal), dim=-1))
        return field.reshape(-1, *self.grid_shape), self.position_decoder(successor)

    def forward(self, predicted_successor_latent, goal_latent, context_tokens=None):
        field, logits = self.predict_field(predicted_successor_latent, goal_latent)
        return (field.flatten(1) * logits.softmax(dim=-1)).sum(dim=-1)

    def supervised_loss(self, successor, goal, target):
        field, logits = self.predict_field(successor, goal)
        return F.smooth_l1_loss(field, target["field"]) + (
            self.position_loss_weight * F.cross_entropy(logits, target["position"])
        )


class FrozenOracleDistanceScorer(nn.Module):
    """Evaluator-constructed immutable latent codebook and exact cost table.

    This privileged diagnostic has no environment object or transition/search
    callback. The evaluator computes tables before planning. Predicted latents
    remain uncorrected during recursive WM rollouts.
    """

    def __init__(self, codebook: torch.Tensor, distances: torch.Tensor, *,
                 compute_mode: str = "use_mm_for_euclid_dist_if_necessary"):
        super().__init__()
        if codebook.ndim != 2 or distances.shape != (len(codebook),) or not len(codebook):
            raise ValueError("oracle codebook and distances do not align")
        if not torch.isfinite(distances).all() or (distances < 0).any():
            raise ValueError("oracle costs must be finite and nonnegative")
        if compute_mode not in ("use_mm_for_euclid_dist_if_necessary",
                                "use_mm_for_euclid_dist", "donot_use_mm_for_euclid_dist"):
            raise ValueError("unsupported oracle nearest-state distance computation mode")
        self.distance_compute_mode = compute_mode
        self.register_buffer("codebook", codebook.detach().clone())
        self.register_buffer("distances", distances.detach().clone())

    def forward(self, predicted_successor_latent, goal_latent, context_tokens=None):
        index = torch.cdist(predicted_successor_latent, self.codebook,
                            compute_mode=self.distance_compute_mode).argmin(dim=-1)
        return self.distances[index]


class ScalarDistanceHead(nn.Module):
    """A goal-conditioned scalar probe trained after the world model is frozen."""

    def __init__(
        self, latent_dim: int, hidden_dim: int | None = None,
        hidden_layers: int = 1, pair_features: str = "concat",
        output_activation: str = "softplus", context_dim: int = 0,
        context_conditioning: str = "mean_encoded_transition",
        context_attention_heads: int = 4,
        context_attention_layers: int = 1,
        context_self_attention_layers: int = 0,
        successor_dim: int | None = None,
        successor_representation: str = "observation_latent",
        transition_conditioning: str = "none",
        num_actions: int = 0,
    ) -> None:
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("distance head requires at least one hidden layer")
        hidden = 2 * latent_dim if hidden_dim is None else int(hidden_dim)
        if hidden < 1:
            raise ValueError("distance head hidden width must be positive")
        if pair_features not in ("concat", "concat_abs_product"):
            raise ValueError("unsupported distance-head pair features")
        if output_activation not in ("softplus", "sigmoid", "identity"):
            raise ValueError("unsupported distance-head output activation")
        if context_dim < 0:
            raise ValueError("distance-head context width cannot be negative")
        if context_conditioning not in (
            "none", "mean_encoded_transition", "learned_cross_attention",
            "successor_goal_cross_attention",
        ):
            raise ValueError("unsupported distance-head context conditioning")
        if context_dim and context_conditioning == "none":
            raise ValueError("positive context width requires context conditioning")
        if (context_attention_heads < 1
                or (context_dim and context_dim % context_attention_heads)):
            raise ValueError("invalid distance-head context attention heads")
        if context_attention_layers < 1:
            raise ValueError("distance-head context attention depth must be positive")
        if context_self_attention_layers < 0:
            raise ValueError("distance-head context self-attention depth cannot be negative")
        self.pair_features = pair_features
        self.output_activation = output_activation
        self.context_dim = int(context_dim)
        self.context_conditioning = context_conditioning
        self.context_attention_heads = int(context_attention_heads)
        self.context_attention_layers = int(context_attention_layers)
        self.context_self_attention_layers = int(context_self_attention_layers)
        self.goal_dim = int(latent_dim)
        self.successor_dim = (
            self.goal_dim if successor_dim is None else int(successor_dim)
        )
        if self.successor_dim < self.goal_dim:
            raise ValueError("successor width cannot be smaller than goal width")
        if successor_representation not in (
            "observation_latent", "observation_latent_and_context_delta",
            "observation_latent_and_context_summary",
        ):
            raise ValueError("unsupported successor representation")
        if ((successor_representation == "observation_latent")
                != (self.successor_dim == self.goal_dim)):
            raise ValueError("successor representation and width disagree")
        self.successor_representation = successor_representation
        if transition_conditioning not in (
            "none", "current_latent", "current_latent_and_action",
        ):
            raise ValueError("unsupported distance-head transition conditioning")
        self.transition_conditioning = transition_conditioning
        self.num_actions = int(num_actions)
        if (transition_conditioning == "current_latent_and_action"
                and self.num_actions < 2):
            raise ValueError("action-conditioned head requires a public vocabulary")
        self.context_query: nn.Parameter | None = None
        self.context_query_projection: nn.Linear | None = None
        self.context_attention: nn.MultiheadAttention | None = None
        if context_dim and context_conditioning in (
            "learned_cross_attention", "successor_goal_cross_attention",
        ):
            self.context_attention = nn.MultiheadAttention(
                context_dim, context_attention_heads, batch_first=True,
            )
        refinement_count = (
            self.context_attention_layers - 1
            if self.context_attention is not None else 0
        )
        self.context_refinement_attention = nn.ModuleList([
            nn.MultiheadAttention(
                context_dim, context_attention_heads, batch_first=True,
            ) for _ in range(refinement_count)
        ])
        self.context_refinement_norm = nn.ModuleList([
            nn.LayerNorm(context_dim) for _ in range(refinement_count)
        ])
        self.context_refinement_feedforward = nn.ModuleList([
            nn.Sequential(
                nn.Linear(context_dim, 2 * context_dim), nn.GELU(),
                nn.Linear(2 * context_dim, context_dim),
            ) for _ in range(refinement_count)
        ])
        self.context_refinement_feedforward_norm = nn.ModuleList([
            nn.LayerNorm(context_dim) for _ in range(refinement_count)
        ])
        self.context_self_attention = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=context_dim,
                nhead=context_attention_heads,
                dim_feedforward=2 * context_dim,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            ) for _ in range(
                self.context_self_attention_layers if context_dim else 0
            )
        ])
        pair_dim = self.successor_dim + self.goal_dim
        if transition_conditioning in (
            "current_latent", "current_latent_and_action",
        ):
            pair_dim += self.goal_dim
        if transition_conditioning == "current_latent_and_action":
            pair_dim += self.num_actions
        if pair_features == "concat_abs_product":
            pair_dim += 2 * self.goal_dim
        if (context_dim
                and context_conditioning == "learned_cross_attention"):
            self.context_query = nn.Parameter(torch.empty(1, 1, context_dim))
            nn.init.normal_(self.context_query, std=context_dim ** -0.5)
        elif (context_dim
              and context_conditioning == "successor_goal_cross_attention"):
            self.context_query_projection = nn.Linear(pair_dim, context_dim)
        input_dim = pair_dim + self.context_dim
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden), nn.GELU()]
        for _ in range(hidden_layers - 1):
            layers.extend((nn.Linear(hidden, hidden), nn.GELU()))
        activation: nn.Module = {
            "softplus": nn.Softplus(),
            "sigmoid": nn.Sigmoid(),
            "identity": nn.Identity(),
        }[output_activation]
        layers.extend((nn.Linear(hidden, 1), activation))
        self.network = nn.Sequential(*layers)

    def _features(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (predicted_successor_latent.ndim != 2 or goal_latent.ndim != 2
                or predicted_successor_latent.shape[0] != goal_latent.shape[0]
                or predicted_successor_latent.shape[1] != self.successor_dim
                or goal_latent.shape[1] != self.goal_dim):
            raise ValueError("predicted successor and goal widths do not match the head")
        pair_features = [predicted_successor_latent, goal_latent]
        if self.transition_conditioning in (
            "current_latent", "current_latent_and_action",
        ):
            if (current_latent is None or current_latent.ndim != 2
                    or current_latent.shape != goal_latent.shape):
                raise ValueError(
                    "transition-conditioned head requires current [B,D] latent"
                )
            pair_features.insert(0, current_latent)
        elif current_latent is not None:
            raise ValueError(
                "current latent supplied to a transition-independent head"
            )
        if self.transition_conditioning == "current_latent_and_action":
            if (action is None or action.ndim != 1
                    or action.shape[0] != goal_latent.shape[0]
                    or action.dtype not in (torch.int32, torch.int64)
                    or bool(((action < 0) | (action >= self.num_actions)).any())):
                raise ValueError(
                    "action-conditioned head requires public action indices [B]"
                )
            pair_features.append(F.one_hot(
                action.to(torch.int64), num_classes=self.num_actions,
            ).to(goal_latent.dtype))
        elif action is not None:
            raise ValueError("action supplied to an action-independent head")
        if self.pair_features == "concat_abs_product":
            observation_latent = predicted_successor_latent[:, :self.goal_dim]
            pair_features.extend((
                (observation_latent - goal_latent).abs(),
                observation_latent * goal_latent,
            ))
        pair = torch.cat(pair_features, dim=-1)
        features = [pair]
        if self.context_dim:
            if context_tokens is None or context_tokens.ndim != 3:
                raise ValueError(
                    "context-conditioned distance head requires [G,K,C] tokens"
                )
            groups, count, width = context_tokens.shape
            batch = predicted_successor_latent.shape[0]
            if width != self.context_dim or groups < 1 or batch % groups:
                raise ValueError("distance-head context token shape mismatch")
            attended_context = context_tokens
            for layer in self.context_self_attention:
                attended_context = layer(attended_context)
            if (count and self.context_attention is not None
                    and self.context_query_projection is not None):
                queries = self.context_query_projection(pair).reshape(
                    groups, batch // groups, width,
                )
                context = self.context_attention(
                    queries, attended_context, attended_context,
                    need_weights=False,
                )[0]
                for attention, norm, feedforward, feedforward_norm in zip(
                    self.context_refinement_attention,
                    self.context_refinement_norm,
                    self.context_refinement_feedforward,
                    self.context_refinement_feedforward_norm,
                ):
                    context = norm(context + attention(
                        context, attended_context, attended_context,
                        need_weights=False,
                    )[0])
                    context = feedforward_norm(context + feedforward(context))
                context = context.reshape(batch, width)
            elif count and self.context_attention is not None:
                assert self.context_query is not None
                context = self.context_attention(
                    self.context_query.expand(groups, -1, -1),
                    attended_context, attended_context, need_weights=False,
                )[0]
                for attention, norm, feedforward, feedforward_norm in zip(
                    self.context_refinement_attention,
                    self.context_refinement_norm,
                    self.context_refinement_feedforward,
                    self.context_refinement_feedforward_norm,
                ):
                    context = norm(context + attention(
                        context, attended_context, attended_context,
                        need_weights=False,
                    )[0])
                    context = feedforward_norm(context + feedforward(context))
                context = context[:, 0]
            else:
                context = (
                    context_tokens.mean(dim=1)
                    if count else context_tokens.new_zeros((groups, width))
                )
            if groups != batch and context.shape[0] == groups:
                context = context.repeat_interleave(batch // groups, dim=0)
            features.append(context)
        return torch.cat(features, dim=-1)

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self._features(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent, action=action,
        )
        return self.network(features).squeeze(-1)


class OrdinalDistanceHead(ScalarDistanceHead):
    """Distributional scalar value over ordered integer-distance thresholds.

    The public interface remains one scalar cost.  Training uses the same
    source-only geodesic label, represented by cumulative ordinal targets so
    that a one-step value difference is not attenuated by normalization.
    """

    ordinal_action_value = True

    def __init__(self, *args, ordinal_thresholds: int = 64, **kwargs) -> None:
        if ordinal_thresholds < 2:
            raise ValueError("ordinal distance requires at least two thresholds")
        super().__init__(*args, **kwargs)
        self.ordinal_thresholds = int(ordinal_thresholds)
        layers = list(self.network.children())
        linear_index = max(
            index for index, layer in enumerate(layers)
            if isinstance(layer, nn.Linear)
        )
        output = layers[linear_index]
        layers[linear_index] = nn.Linear(
            output.in_features, self.ordinal_thresholds,
        )
        if isinstance(layers[-1], (nn.Softplus, nn.Sigmoid, nn.Identity)):
            layers = layers[:-1]
        self.network = nn.Sequential(*layers)

    def forward_logits(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self._features(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent, action=action,
        )
        return self.network(features)

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != self.ordinal_thresholds:
            raise ValueError("ordinal distance logits must be [B,T]")
        return logits.sigmoid().sum(dim=-1) / float(self.ordinal_thresholds)

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.expected_value(self.forward_logits(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent, action=action,
        ))


class EndpointContextDistanceHead(nn.Module):
    """Attend current, successor, and goal endpoints to context separately.

    Every endpoint attends to every supplied frozen-WM context token with
    ordinary cross-attention.  The three attended endpoint tokens then reason
    jointly before emitting the same scalar value used by CEM.
    """

    endpoint_context_reasoning = True

    def __init__(
        self, latent_dim: int, hidden_dim: int | None = None,
        hidden_layers: int = 1, pair_features: str = "concat",
        output_activation: str = "softplus", context_dim: int = 0,
        context_conditioning: str = "successor_goal_cross_attention",
        context_attention_heads: int = 4,
        context_attention_layers: int = 1,
        context_self_attention_layers: int = 0,
        endpoint_reasoning_layers: int = 1,
        endpoint_global_context_token: bool = False,
        successor_dim: int | None = None,
        successor_representation: str = "observation_latent",
        transition_conditioning: str = "current_latent",
        num_actions: int = 0,
    ) -> None:
        super().__init__()
        hidden = 2 * latent_dim if hidden_dim is None else int(hidden_dim)
        if hidden_layers < 1 or hidden < 1:
            raise ValueError("endpoint head requires positive depth and width")
        if pair_features not in ("concat", "concat_abs_product"):
            raise ValueError("unsupported endpoint pair features")
        if output_activation not in ("softplus", "sigmoid", "identity"):
            raise ValueError("unsupported endpoint output activation")
        if context_dim < 1 or hidden % context_attention_heads:
            raise ValueError("endpoint head requires divisible context attention")
        if (context_attention_layers < 1 or context_self_attention_layers
                or not 1 <= endpoint_reasoning_layers <= 4):
            raise ValueError(
                "endpoint head requires positive cross-attention and no "
                "context self-attention"
            )
        successor_width = latent_dim if successor_dim is None else successor_dim
        if (successor_width != latent_dim
                or successor_representation != "observation_latent"):
            raise ValueError("endpoint head requires observation latents")
        if transition_conditioning not in ("none", "current_latent") or num_actions:
            raise ValueError("endpoint head requires Markov or current conditioning")
        self.goal_dim = int(latent_dim)
        self.successor_dim = int(successor_width)
        self.successor_representation = successor_representation
        self.transition_conditioning = transition_conditioning
        self.endpoint_include_current = transition_conditioning == "current_latent"
        self.num_actions = 0
        self.context_dim = int(context_dim)
        self.context_conditioning = context_conditioning
        self.context_attention_heads = int(context_attention_heads)
        self.context_attention_layers = int(context_attention_layers)
        self.context_self_attention_layers = 0
        self.endpoint_reasoning_layers = int(endpoint_reasoning_layers)
        self.endpoint_global_context_token = bool(
            endpoint_global_context_token
        )
        self.pair_features = pair_features
        self.output_activation = output_activation
        self.state_projection = nn.Linear(latent_dim, hidden)
        self.context_projection = nn.Linear(context_dim, hidden)
        self.global_context_token = (
            nn.Parameter(torch.empty(1, 1, hidden))
            if self.endpoint_global_context_token else None
        )
        if self.global_context_token is not None:
            nn.init.normal_(self.global_context_token, std=hidden ** -0.5)
        self.cross_attention = nn.ModuleList([
            nn.MultiheadAttention(
                hidden, context_attention_heads, batch_first=True,
            ) for _ in range(context_attention_layers)
        ])
        self.cross_norm = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(context_attention_layers)
        ])
        self.cross_feedforward = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, 2 * hidden), nn.GELU(),
                nn.Linear(2 * hidden, hidden),
            ) for _ in range(context_attention_layers)
        ])
        self.cross_feedforward_norm = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(context_attention_layers)
        ])
        def endpoint_layer() -> nn.TransformerEncoderLayer:
            return nn.TransformerEncoderLayer(
                d_model=hidden, nhead=context_attention_heads,
                dim_feedforward=2 * hidden, dropout=0.0,
                batch_first=True, norm_first=True,
            )
        self.endpoint_reasoning: nn.Module = (
            endpoint_layer() if endpoint_reasoning_layers == 1 else
            nn.ModuleList([
                endpoint_layer() for _ in range(endpoint_reasoning_layers)
            ])
        )
        endpoint_tokens = (3 if self.endpoint_include_current else 2) + int(
            self.endpoint_global_context_token
        )
        feature_tokens = endpoint_tokens + (
            2 if pair_features == "concat_abs_product" else 0
        )
        layers: list[nn.Module] = [
            nn.Linear(feature_tokens * hidden, hidden), nn.GELU(),
        ]
        for _ in range(hidden_layers - 1):
            layers.extend((nn.Linear(hidden, hidden), nn.GELU()))
        activation: nn.Module = {
            "softplus": nn.Softplus(), "sigmoid": nn.Sigmoid(),
            "identity": nn.Identity(),
        }[output_activation]
        layers.extend((nn.Linear(hidden, 1), activation))
        self.network = nn.Sequential(*layers)

    def _endpoint_features(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (predicted_successor_latent.ndim != 2
                or goal_latent.shape != predicted_successor_latent.shape
                or context_tokens is None or context_tokens.ndim != 3
                or (self.endpoint_include_current and (
                    current_latent is None
                    or current_latent.shape != goal_latent.shape
                ))
                or (not self.endpoint_include_current
                    and current_latent is not None)):
            raise ValueError("invalid endpoint-context head inputs")
        batch = predicted_successor_latent.shape[0]
        groups, count, width = context_tokens.shape
        if (width != self.context_dim or groups < 1 or batch % groups):
            raise ValueError("endpoint-context token shape mismatch")
        endpoint_values = (
            (current_latent, predicted_successor_latent, goal_latent)
            if self.endpoint_include_current else
            (predicted_successor_latent, goal_latent)
        )
        endpoints = self.state_projection(torch.stack(endpoint_values, dim=1))
        if self.global_context_token is not None:
            endpoints = torch.cat((
                endpoints,
                self.global_context_token.expand(batch, -1, -1),
            ), dim=1)
        endpoint_count = len(endpoint_values)
        endpoint_count += int(self.global_context_token is not None)
        hidden = endpoints.shape[-1]
        queries = endpoints.reshape(groups, -1, hidden)
        if count:
            context = self.context_projection(context_tokens)
            for attention, norm, feedforward, feedforward_norm in zip(
                self.cross_attention, self.cross_norm,
                self.cross_feedforward, self.cross_feedforward_norm,
            ):
                queries = norm(queries + attention(
                    queries, context, context, need_weights=False,
                )[0])
                queries = feedforward_norm(queries + feedforward(queries))
        endpoints = queries.reshape(batch, endpoint_count, hidden)
        if isinstance(self.endpoint_reasoning, nn.ModuleList):
            for layer in self.endpoint_reasoning:
                endpoints = layer(endpoints)
        else:
            endpoints = self.endpoint_reasoning(endpoints)
        features = [endpoints]
        if self.pair_features == "concat_abs_product":
            successor_index = -3 if self.global_context_token is not None else -2
            goal_index = -2 if self.global_context_token is not None else -1
            successor, goal = (
                endpoints[:, successor_index], endpoints[:, goal_index]
            )
            features.extend(((successor - goal).abs()[:, None],
                             (successor * goal)[:, None]))
        return torch.cat(features, dim=1).flatten(1)

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if action is not None:
            raise ValueError("endpoint scalar head does not read actions")
        return self.network(self._endpoint_features(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent,
        )).squeeze(-1)


class MixtureEndpointDistanceHead(EndpointContextDistanceHead):
    """Route one calibrated scalar through context-conditioned value experts.

    Endpoint/context reasoning is shared.  A learned public-context query
    attends every frozen-WM context record and produces one expert mixture per
    environment; no mechanism identifier or hand-written record selection is
    used.  The resulting single scalar remains compatible with the canonical
    CEM interface.
    """

    context_conditioned_value_mixture = True

    def __init__(self, *args, mixture_experts: int = 4, **kwargs) -> None:
        if mixture_experts < 2 or mixture_experts > 16:
            raise ValueError("endpoint mixture requires 2--16 experts")
        super().__init__(*args, **kwargs)
        self.mixture_experts = int(mixture_experts)
        first = self.network
        self.experts = nn.ModuleList([
            first, *(copy.deepcopy(first) for _ in range(mixture_experts - 1)),
        ])
        del self.network
        hidden = self.context_projection.out_features
        self.router_query = nn.Parameter(torch.zeros(1, 1, hidden))
        nn.init.normal_(self.router_query, std=hidden ** -0.5)
        self.router_attention = nn.MultiheadAttention(
            hidden, self.context_attention_heads, batch_first=True,
        )
        self.router_norm = nn.LayerNorm(hidden)
        self.router_output = nn.Linear(hidden, self.mixture_experts)
        nn.init.zeros_(self.router_output.weight)
        nn.init.zeros_(self.router_output.bias)

    def initialize_from_endpoint_head(
        self, base: EndpointContextDistanceHead, noise_std: float = 1e-4,
    ) -> None:
        """Clone a calibrated endpoint head and break expert symmetry softly."""
        if (isinstance(base, MixtureEndpointDistanceHead)
                or base.transition_conditioning != self.transition_conditioning
                or base.context_dim != self.context_dim
                or len(base.network) != len(self.experts[0])):
            raise ValueError("mixture initialization requires a matching endpoint head")
        base_state = base.state_dict()
        state = self.state_dict()
        for name, value in base_state.items():
            if name.startswith("network."):
                suffix = name.removeprefix("network.")
                for index in range(self.mixture_experts):
                    state[f"experts.{index}.{suffix}"] = value.clone()
            elif name in state:
                state[name] = value.clone()
            else:
                raise ValueError(f"unmatched endpoint parameter {name}")
        self.load_state_dict(state, strict=True)
        with torch.no_grad():
            for index, expert in enumerate(self.experts):
                sign = -1.0 if index % 2 else 1.0
                scale = sign * noise_std * (1 + index // 2)
                for parameter in expert.parameters():
                    parameter.add_(scale * torch.randn_like(parameter))

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if action is not None or context_tokens is None:
            raise ValueError("endpoint mixture requires context and no direct action")
        features = self._endpoint_features(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent,
        )
        groups, count, _ = context_tokens.shape
        if groups < 1 or len(features) % groups:
            raise ValueError("endpoint mixture context groups do not align")
        query = self.router_query.expand(groups, -1, -1)
        if count:
            context = self.context_projection(context_tokens)
            routed = self.router_attention(
                query, context, context, need_weights=False,
            )[0]
            query = self.router_norm(query + routed)
        weights = torch.softmax(self.router_output(query[:, 0]), dim=-1)
        weights = weights.repeat_interleave(len(features) // groups, dim=0)
        values = torch.stack([
            expert(features).squeeze(-1) for expert in self.experts
        ], dim=-1)
        return (weights * values).sum(dim=-1)


class JointEndpointActionValueHead(EndpointContextDistanceHead):
    """Jointly compare all five endpoint-conditioned public action values."""

    joint_action_comparison = True

    def __init__(
        self, *args, num_actions: int,
        candidate_action_embedding: bool = True, **kwargs,
    ) -> None:
        if num_actions < 2:
            raise ValueError("joint endpoint values require public actions")
        kwargs["transition_conditioning"] = "current_latent"
        kwargs["num_actions"] = 0
        super().__init__(*args, **kwargs)
        self.transition_conditioning = "current_latent_and_action"
        self.num_actions = int(num_actions)
        feature_dim = self.network[0].in_features
        hidden = self.network[0].out_features
        self.candidate_projection = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.GELU(),
        )
        self.candidate_action_embedding = bool(candidate_action_embedding)
        self.action_projection = (
            nn.Linear(self.num_actions, hidden)
            if self.candidate_action_embedding else None
        )
        self.candidate_attention = nn.MultiheadAttention(
            hidden, self.context_attention_heads, batch_first=True,
        )
        self.candidate_norm = nn.LayerNorm(hidden)
        activation: nn.Module = {
            "softplus": nn.Softplus(), "sigmoid": nn.Sigmoid(),
            "identity": nn.Identity(),
        }[self.output_activation]
        self.candidate_output = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1), activation,
        )
        del self.network

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if action is None or action.ndim != 1:
            raise ValueError("joint endpoint values require action indices")
        expected = torch.arange(
            self.num_actions, device=action.device,
        ).repeat(len(action) // self.num_actions)
        if (len(action) % self.num_actions
                or not torch.equal(action.to(expected.dtype), expected)):
            raise ValueError("joint endpoint actions must be complete and ordered")
        features = self._endpoint_features(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent,
        )
        tokens = self.candidate_projection(features)
        if self.action_projection is not None:
            tokens = tokens + self.action_projection(
                F.one_hot(action.to(torch.int64), self.num_actions).to(
                    features.dtype
                )
            )
        tokens = tokens.reshape(-1, self.num_actions, tokens.shape[-1])
        compared = self.candidate_attention(
            tokens, tokens, tokens, need_weights=False,
        )[0]
        return self.candidate_output(
            self.candidate_norm(tokens + compared)
        ).reshape(-1)


class ResidualEndpointDecisionHead(nn.Module):
    """Frozen endpoint value plus a jointly compared decision residual.

    The frozen base preserves calibrated successor-to-goal costs.  A
    zero-initialized correction sees the same public endpoints and complete
    public action set, so action-ranking supervision can improve decisions
    without first relearning the value function.
    """

    joint_action_comparison = True

    def __init__(
        self, base_head: EndpointContextDistanceHead, latent_dim: int,
        hidden_dim: int | None = None, hidden_layers: int = 1,
        pair_features: str = "concat", context_dim: int = 0,
        context_conditioning: str = "successor_goal_cross_attention",
        context_attention_heads: int = 4,
        context_attention_layers: int = 1,
        context_self_attention_layers: int = 0,
        endpoint_reasoning_layers: int = 1,
        endpoint_global_context_token: bool = False,
        num_actions: int = 5,
        uncertainty_gate_power: float = 0.0,
        advantage_bound: float = 0.0,
        candidate_action_embedding: bool = True,
        reuse_base_features: bool = False,
        residual_rollout_depth: int = 0,
    ) -> None:
        super().__init__()
        if isinstance(base_head, JointEndpointActionValueHead):
            raise ValueError("residual decision base must emit one scalar value")
        if (base_head.transition_conditioning != "current_latent"
                or base_head.context_dim != context_dim):
            raise ValueError("residual decision base interface mismatch")
        if residual_rollout_depth not in (0, 2):
            raise ValueError("residual rollout depth must be zero or two")
        self.base_head = base_head.eval().requires_grad_(False)
        self.rollout_tree_depth = int(residual_rollout_depth)
        self.rollout_tree_action_policy = bool(self.rollout_tree_depth)
        self.reuse_base_features = bool(reuse_base_features)
        hidden = 2 * latent_dim if hidden_dim is None else int(hidden_dim)
        if self.rollout_tree_action_policy:
            if self.reuse_base_features:
                raise ValueError(
                    "rollout residual already reuses frozen base values"
                )
            self.correction = None
            self.rollout_scalar_projection = nn.Sequential(
                nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, hidden),
            )
            self.rollout_branch_attention = nn.MultiheadAttention(
                hidden, context_attention_heads, batch_first=True,
            )
            self.rollout_branch_norm = nn.LayerNorm(hidden)
            self.rollout_branch_projection = nn.Sequential(
                nn.Linear(2 * hidden, hidden), nn.GELU(),
            )
            self.rollout_candidate_attention = nn.MultiheadAttention(
                hidden, context_attention_heads, batch_first=True,
            )
            self.rollout_candidate_norm = nn.LayerNorm(hidden)
            self.rollout_output = nn.Sequential(
                nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1),
            )
            final = self.rollout_output[-1]
        elif self.reuse_base_features:
            feature_dim = int(base_head.network[0].in_features)
            self.correction = None
            self.feature_projection = nn.Sequential(
                nn.Linear(feature_dim, hidden), nn.GELU(),
            )
            self.feature_attention = nn.MultiheadAttention(
                hidden, context_attention_heads, batch_first=True,
            )
            self.feature_norm = nn.LayerNorm(hidden)
            self.feature_output = nn.Sequential(
                nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1),
            )
            final = self.feature_output[-1]
        else:
            self.correction = JointEndpointActionValueHead(
                latent_dim=latent_dim, hidden_dim=hidden_dim,
                hidden_layers=hidden_layers, pair_features=pair_features,
                output_activation="identity", context_dim=context_dim,
                context_conditioning=context_conditioning,
                context_attention_heads=context_attention_heads,
                context_attention_layers=context_attention_layers,
                context_self_attention_layers=context_self_attention_layers,
                endpoint_reasoning_layers=endpoint_reasoning_layers,
                endpoint_global_context_token=endpoint_global_context_token,
                num_actions=num_actions,
                candidate_action_embedding=candidate_action_embedding,
            )
            final = next(
                layer for layer in reversed(self.correction.candidate_output)
                if isinstance(layer, nn.Linear)
            )
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.goal_dim = int(latent_dim)
        self.successor_dim = int(latent_dim)
        self.successor_representation = "observation_latent"
        self.transition_conditioning = "current_latent_and_action"
        self.num_actions = int(num_actions)
        self.context_dim = int(context_dim)
        self.context_conditioning = context_conditioning
        self.context_attention_heads = int(context_attention_heads)
        self.context_attention_layers = int(context_attention_layers)
        self.context_self_attention_layers = int(context_self_attention_layers)
        self.endpoint_reasoning_layers = int(endpoint_reasoning_layers)
        self.endpoint_global_context_token = bool(
            endpoint_global_context_token
        )
        self.pair_features = pair_features
        self.output_activation = "identity"
        if uncertainty_gate_power < 0:
            raise ValueError("residual uncertainty gate power must be nonnegative")
        self.uncertainty_gate_power = float(uncertainty_gate_power)
        if advantage_bound < 0 or advantage_bound > 1:
            raise ValueError("residual advantage bound must lie in [0,1]")
        self.advantage_bound = float(advantage_bound)
        self.candidate_action_embedding = bool(candidate_action_embedding)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_head.eval()
        return self

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.rollout_tree_action_policy:
            raise ValueError(
                "rollout residual must be called with forward_tree"
            )
        if current_latent is None or action is None:
            raise ValueError("residual decision head requires current and action")
        expected = torch.arange(
            self.num_actions, device=action.device,
        ).repeat(len(action) // self.num_actions)
        if (action.ndim != 1 or len(action) % self.num_actions
                or not torch.equal(action.to(expected.dtype), expected)):
            raise ValueError(
                "residual decision actions must be complete and ordered"
            )
        if self.reuse_base_features:
            features = self.base_head._endpoint_features(
                predicted_successor_latent, goal_latent, context_tokens,
                current_latent=current_latent,
            )
            base = self.base_head.network(features).squeeze(-1)
            tokens = self.feature_projection(features).reshape(
                -1, self.num_actions,
                self.feature_projection[0].out_features,
            )
            compared = self.feature_attention(
                tokens, tokens, tokens, need_weights=False,
            )[0]
            correction = self.feature_output(
                self.feature_norm(tokens + compared)
            ).reshape(-1)
        else:
            base = self.base_head(
                predicted_successor_latent, goal_latent, context_tokens,
                current_latent=current_latent,
            )
            assert self.correction is not None
            correction = self.correction(
                predicted_successor_latent, goal_latent, context_tokens,
                current_latent=current_latent, action=action,
            )
        if self.advantage_bound:
            # Preserve the frozen value scale across imagined states.  The
            # learned branch may only express a bounded, zero-mean advantage
            # over the complete public action set at one state.
            grouped_correction = correction.reshape(-1, self.num_actions)
            grouped_correction = torch.tanh(grouped_correction)
            grouped_correction = (
                grouped_correction
                - grouped_correction.mean(dim=1, keepdim=True)
            )
            grouped_correction = grouped_correction / grouped_correction.abs(
            ).amax(dim=1, keepdim=True).clamp_min(1.0)
            grouped_correction = grouped_correction * self.advantage_bound
            correction = grouped_correction.reshape(-1)
        if self.uncertainty_gate_power:
            grouped = base.reshape(-1, self.num_actions)
            standardized = (
                (grouped - grouped.mean(dim=1, keepdim=True))
                / grouped.std(
                    dim=1, keepdim=True, unbiased=False,
                ).clamp_min(1e-6)
            )
            probability = torch.softmax(-standardized, dim=1)
            uncertainty = -(
                probability * probability.clamp_min(1e-8).log()
            ).sum(dim=1) / math.log(self.num_actions)
            gate = uncertainty.pow(self.uncertainty_gate_power)[:, None]
            correction = (
                correction.reshape(-1, self.num_actions) * gate
            ).reshape(-1)
        return base + correction

    def forward_tree(
        self, current_latent: torch.Tensor,
        rollout_levels: tuple[torch.Tensor, ...], goal_latent: torch.Tensor,
        context_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Correct frozen first-step values from a complete depth-two tree."""
        if not self.rollout_tree_action_policy or len(rollout_levels) != 2:
            raise ValueError("rollout residual requires a depth-two tree")
        first, second = rollout_levels
        batch = current_latent.shape[0]
        actions = self.num_actions
        if (current_latent.shape != (batch, self.goal_dim)
                or goal_latent.shape != (batch, self.goal_dim)
                or first.shape != (batch, actions, self.goal_dim)
                or second.shape != (
                    batch, actions, actions, self.goal_dim,
                )):
            raise ValueError("invalid residual rollout-tree inputs")
        first_current = current_latent.repeat_interleave(actions, dim=0)
        first_goal = goal_latent.repeat_interleave(actions, dim=0)
        first_value = self.base_head(
            first.reshape(batch * actions, -1), first_goal,
            context_tokens, current_latent=first_current,
        ).reshape(batch, actions)
        second_current = first.reshape(
            batch * actions, -1,
        ).repeat_interleave(actions, dim=0)
        second_goal = goal_latent.repeat_interleave(
            actions * actions, dim=0,
        )
        second_value = self.base_head(
            second.reshape(batch * actions * actions, -1), second_goal,
            context_tokens, current_latent=second_current,
        ).reshape(batch, actions, actions)
        second_tokens = self.rollout_scalar_projection(
            second_value[..., None]
        ).reshape(batch * actions, actions, -1)
        compared = self.rollout_branch_attention(
            second_tokens, second_tokens, second_tokens, need_weights=False,
        )[0]
        second_summary = self.rollout_branch_norm(
            second_tokens + compared
        ).mean(dim=1).reshape(batch, actions, -1)
        first_token = self.rollout_scalar_projection(first_value[..., None])
        candidates = self.rollout_branch_projection(torch.cat(
            (first_token, second_summary), dim=-1,
        ))
        compared = self.rollout_candidate_attention(
            candidates, candidates, candidates, need_weights=False,
        )[0]
        correction = self.rollout_output(
            self.rollout_candidate_norm(candidates + compared)
        ).squeeze(-1)
        if self.advantage_bound:
            correction = torch.tanh(correction)
            correction = correction - correction.mean(dim=1, keepdim=True)
            correction = correction / correction.abs().amax(
                dim=1, keepdim=True,
            ).clamp_min(1.0)
            correction = correction * self.advantage_bound
        return first_value + correction


class PairwiseEndpointPreferenceHead(nn.Module):
    """Antisymmetric local action comparisons on frozen endpoint features.

    The frozen endpoint head supplies a context-conditioned representation for
    each predicted successor.  One shared comparator evaluates every ordered
    candidate pair; antisymmetrization makes preferences exact opposites and
    a Borda-style sum produces the five planner energies.  No globally
    calibrated distance target is required.
    """

    joint_action_comparison = True

    def __init__(
        self, base_head: EndpointContextDistanceHead, latent_dim: int,
        hidden_dim: int | None = None, num_actions: int = 5,
    ) -> None:
        super().__init__()
        if (base_head.transition_conditioning != "current_latent"
                or num_actions < 2):
            raise ValueError("pairwise preferences require endpoint features")
        self.base_head = base_head.eval().requires_grad_(False)
        feature_dim = int(base_head.network[0].in_features)
        hidden = 2 * latent_dim if hidden_dim is None else int(hidden_dim)
        self.comparator = nn.Sequential(
            nn.Linear(4 * feature_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )
        self.goal_dim = int(latent_dim)
        self.successor_dim = int(latent_dim)
        self.successor_representation = "observation_latent"
        self.transition_conditioning = "current_latent_and_action"
        self.num_actions = int(num_actions)
        self.context_dim = int(base_head.context_dim)
        self.context_conditioning = base_head.context_conditioning
        self.context_attention_heads = base_head.context_attention_heads
        self.context_attention_layers = base_head.context_attention_layers
        self.context_self_attention_layers = 0
        self.pair_features = "antisymmetric_pairwise_endpoint"
        self.output_activation = "identity"

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_head.eval()
        return self

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor, context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if current_latent is None or action is None:
            raise ValueError("pairwise preferences require current and action")
        expected = torch.arange(
            self.num_actions, device=action.device,
        ).repeat(len(action) // self.num_actions)
        if (len(action) % self.num_actions
                or not torch.equal(action.to(expected.dtype), expected)):
            raise ValueError("pairwise actions must be complete and ordered")
        features = self.base_head._endpoint_features(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent,
        ).reshape(-1, self.num_actions,
                  self.base_head.network[0].in_features)
        left = features[:, :, None].expand(-1, -1, self.num_actions, -1)
        right = features[:, None].expand(-1, self.num_actions, -1, -1)
        pair = torch.cat((left, right, left - right, (left - right).abs()), dim=-1)
        raw = self.comparator(pair).squeeze(-1)
        preference = raw - raw.transpose(1, 2)
        return (-preference.sum(dim=2) / self.num_actions).reshape(-1)


class RolloutTreeActionHead(nn.Module):
    """Rank first actions from a complete depth-two frozen-WM rollout tree.

    Unlike an independently calibrated scalar value, this head is trained and
    queried only as one categorical decision over the complete public action
    set.  Its mechanism evidence is the frozen WM's predicted branch geometry;
    all supplied public context records still enter through their ordinary,
    permutation-invariant token mean.  No decoded state or evaluator metadata
    is available to the head.
    """

    rollout_tree_action_policy = True
    joint_action_comparison = True
    rollout_tree_depth = 2

    def __init__(
        self, latent_dim: int, hidden_dim: int | None = None,
        hidden_layers: int = 2, pair_features: str = "concat",
        output_activation: str = "identity", context_dim: int = 0,
        context_conditioning: str = "mean_encoded_transition",
        context_attention_heads: int = 4,
        context_attention_layers: int = 1,
        context_self_attention_layers: int = 0,
        successor_dim: int | None = None,
        successor_representation: str = "observation_latent",
        transition_conditioning: str = "current_latent_and_action",
        num_actions: int = 0,
    ) -> None:
        super().__init__()
        hidden = 2 * latent_dim if hidden_dim is None else int(hidden_dim)
        if num_actions < 2 or hidden_layers < 1:
            raise ValueError("rollout-tree policy requires actions and depth")
        if hidden % context_attention_heads:
            raise ValueError("rollout-tree width must divide attention heads")
        if (successor_dim not in (None, latent_dim)
                or successor_representation != "observation_latent"):
            raise ValueError("rollout-tree policy requires observation latents")
        if transition_conditioning != "current_latent_and_action":
            raise ValueError("rollout-tree policy requires current and actions")
        if output_activation != "identity":
            raise ValueError("rollout-tree policy emits unconstrained logits")
        if pair_features not in ("concat", "concat_abs_product"):
            raise ValueError("unsupported rollout-tree pair features")
        if context_dim < 1:
            raise ValueError("rollout-tree policy requires public context tokens")
        if context_conditioning not in (
            "mean_encoded_transition", "learned_cross_attention",
            "successor_goal_cross_attention",
        ):
            raise ValueError("unsupported rollout-tree context conditioning")
        if context_self_attention_layers:
            raise ValueError("rollout-tree policy uses no context pre-filter")
        self.goal_dim = int(latent_dim)
        self.successor_dim = int(latent_dim)
        self.successor_representation = successor_representation
        self.transition_conditioning = transition_conditioning
        self.num_actions = int(num_actions)
        self.context_dim = int(context_dim)
        self.context_conditioning = context_conditioning
        self.context_attention_heads = int(context_attention_heads)
        self.context_attention_layers = int(context_attention_layers)
        self.context_self_attention_layers = 0
        self.pair_features = pair_features
        self.output_activation = output_activation
        self.hidden_layers = int(hidden_layers)

        self.state_projection = nn.Linear(latent_dim, hidden)
        self.context_projection = nn.Linear(context_dim, hidden)
        self.action_embedding = nn.Embedding(self.num_actions, hidden)
        # CLS, current, first successor, A second successors, goal, context.
        token_count = self.num_actions + 5
        self.role_embedding = nn.Parameter(torch.empty(1, 1, token_count, hidden))
        self.class_token = nn.Parameter(torch.empty(1, 1, 1, hidden))
        nn.init.normal_(self.role_embedding, std=hidden ** -0.5)
        nn.init.normal_(self.class_token, std=hidden ** -0.5)
        self.branch_reasoning = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden, nhead=context_attention_heads,
                dim_feedforward=2 * hidden, dropout=0.0,
                batch_first=True, norm_first=True,
            ) for _ in range(hidden_layers)
        ])
        self.candidate_attention = nn.MultiheadAttention(
            hidden, context_attention_heads, batch_first=True,
        )
        self.candidate_norm = nn.LayerNorm(hidden)
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )

    def forward_tree(
        self, current_latent: torch.Tensor,
        rollout_levels: tuple[torch.Tensor, ...], goal_latent: torch.Tensor,
        context_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if len(rollout_levels) != self.rollout_tree_depth:
            raise ValueError("rollout-tree policy requires exactly two levels")
        first, second = rollout_levels
        batch = current_latent.shape[0]
        expected_first = (batch, self.num_actions, self.goal_dim)
        expected_second = (
            batch, self.num_actions, self.num_actions, self.goal_dim,
        )
        if (current_latent.shape != (batch, self.goal_dim)
                or goal_latent.shape != (batch, self.goal_dim)
                or first.shape != expected_first
                or second.shape != expected_second
                or context_tokens.ndim != 3
                or context_tokens.shape[-1] != self.context_dim
                or batch % context_tokens.shape[0]):
            raise ValueError("invalid rollout-tree policy inputs")
        device = current_latent.device
        action_ids = torch.arange(self.num_actions, device=device)
        first_action = self.action_embedding(action_ids)[None, :, None]
        second_action = self.action_embedding(action_ids)[None, None]
        branch_action = first_action.expand(batch, -1, -1, -1)

        current = self.state_projection(current_latent)[:, None, None].expand(
            -1, self.num_actions, -1, -1,
        )
        first_token = self.state_projection(first)[:, :, None] + branch_action
        second_token = self.state_projection(second) + branch_action + second_action
        goal = self.state_projection(goal_latent)[:, None, None].expand(
            -1, self.num_actions, -1, -1,
        )
        context_summary = (
            context_tokens.mean(dim=1)
            if context_tokens.shape[1] else
            current_latent.new_zeros((context_tokens.shape[0], self.context_dim))
        )
        context = self.context_projection(context_summary)
        if context.shape[0] != batch:
            context = context.repeat_interleave(batch // context.shape[0], dim=0)
        context = context[:, None, None].expand(-1, self.num_actions, -1, -1)
        cls = self.class_token.expand(batch, self.num_actions, -1, -1)
        tokens = torch.cat((
            cls + branch_action, current, first_token, second_token, goal,
            context,
        ), dim=2) + self.role_embedding
        tokens = tokens.reshape(
            batch * self.num_actions, tokens.shape[2], tokens.shape[3],
        )
        if (self.context_conditioning != "mean_encoded_transition"
                and context_tokens.shape[1]):
            # The configured decision head must consume every public context
            # record through ordinary cross-attention.  Sharing this attention
            # block with the later candidate comparison keeps the interface and
            # checkpoint parameterization unchanged while fixing the former
            # mean-only context bottleneck.
            groups = context_tokens.shape[0]
            token_count = tokens.shape[1]
            queries = tokens.reshape(groups, -1, tokens.shape[-1])
            memory = self.context_projection(context_tokens)
            attended = self.candidate_attention(
                queries, memory, memory, need_weights=False,
            )[0]
            tokens = self.candidate_norm(queries + attended).reshape(
                batch * self.num_actions, token_count, -1,
            )
        for layer in self.branch_reasoning:
            tokens = layer(tokens)
        candidate = tokens[:, 0].reshape(batch, self.num_actions, -1)
        compared = self.candidate_attention(
            candidate, candidate, candidate, need_weights=False,
        )[0]
        candidate = self.candidate_norm(candidate + compared)
        return self.output(candidate).squeeze(-1)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        raise ValueError("rollout-tree policy must be called with forward_tree")


class LatentTokenDistanceHead(ScalarDistanceHead):
    """Reason over learned latent-pair tokens before emitting one scalar.

    This changes only the head's inductive bias.  Its inputs and supervision
    are identical to :class:`ScalarDistanceHead`; the learned tokens do not
    carry coordinates, semantic planes, or any additional observation.
    """

    latent_token_reasoning = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        input_dim = self.network[0].in_features
        token_width = self.network[0].out_features
        if token_width % self.context_attention_heads:
            raise ValueError(
                "latent-token width must divide the registered attention heads"
            )
        self.token_count = 8
        self.token_projection = nn.Linear(
            input_dim, self.token_count * token_width,
        )
        self.token_position = nn.Parameter(torch.zeros(
            1, self.token_count, token_width,
        ))
        nn.init.normal_(self.token_position, std=token_width ** -0.5)
        self.token_reasoning = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=token_width,
                nhead=self.context_attention_heads,
                dim_feedforward=2 * token_width,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            ) for _ in range(2)
        ])
        activation: nn.Module = {
            "softplus": nn.Softplus(),
            "sigmoid": nn.Sigmoid(),
            "identity": nn.Identity(),
        }[self.output_activation]
        self.token_output = nn.Sequential(
            nn.LayerNorm(token_width), nn.Linear(token_width, 1), activation,
        )
        del self.network

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self._features(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent, action=action,
        )
        tokens = self.token_projection(features).reshape(
            features.shape[0], self.token_count, -1,
        ) + self.token_position
        for layer in self.token_reasoning:
            tokens = layer(tokens)
        return self.token_output(tokens.mean(dim=1)).squeeze(-1)


class JointActionEnergyHead(ScalarDistanceHead):
    """Compare every public discrete-action successor before assigning energy.

    Inputs remain frozen-WM predictions and public observations/actions.  The
    only difference from independent scalar scoring is one permutation-aware
    self-attention operation over the complete candidate-action set.
    """

    joint_action_comparison = True

    def __init__(self, *args, num_actions: int, **kwargs) -> None:
        if num_actions < 2:
            raise ValueError("joint action energy requires a public vocabulary")
        super().__init__(*args, num_actions=num_actions, **kwargs)
        hidden = self.network[0].out_features
        if hidden % self.context_attention_heads:
            raise ValueError("joint action hidden width must divide attention heads")
        input_dim = self.network[0].in_features
        self.action_projection = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(),
        )
        self.action_attention = nn.MultiheadAttention(
            hidden, self.context_attention_heads, batch_first=True,
        )
        self.action_norm = nn.LayerNorm(hidden)
        activation: nn.Module = {
            "softplus": nn.Softplus(),
            "sigmoid": nn.Sigmoid(),
            "identity": nn.Identity(),
        }[self.output_activation]
        layers: list[nn.Module] = []
        for _ in range(max(0, len([
            layer for layer in self.network if isinstance(layer, nn.GELU)
        ]) - 1)):
            layers.extend((nn.Linear(hidden, hidden), nn.GELU()))
        layers.extend((nn.Linear(hidden, 1), activation))
        self.action_output = nn.Sequential(*layers)
        del self.network

    def _joint_tokens(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self._features(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent, action=action,
        )
        if features.shape[0] % self.num_actions:
            raise ValueError("joint action candidates must form complete groups")
        if action is None:
            raise ValueError("joint action energy requires action indices")
        expected = torch.arange(
            self.num_actions, device=action.device,
        ).repeat(features.shape[0] // self.num_actions)
        if not torch.equal(action.to(expected.dtype), expected):
            raise ValueError(
                "joint action candidates must be ordered by public action ID"
            )
        tokens = self.action_projection(features).reshape(
            -1, self.num_actions, self.action_projection[0].out_features,
        )
        compared = self.action_attention(
            tokens, tokens, tokens, need_weights=False,
        )[0]
        return self.action_norm(tokens + compared)

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self._joint_tokens(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent, action=action,
        )
        return self.action_output(tokens).reshape(-1)


class JointOrdinalActionValueHead(JointActionEnergyHead):
    """Joint public-action Q head with an ordered distance distribution."""

    ordinal_action_value = True

    def __init__(self, *args, ordinal_thresholds: int = 32, **kwargs) -> None:
        if ordinal_thresholds < 1:
            raise ValueError("ordinal Q head requires positive thresholds")
        super().__init__(*args, **kwargs)
        self.ordinal_thresholds = int(ordinal_thresholds)
        final = next(
            layer for layer in reversed(self.action_output)
            if isinstance(layer, nn.Linear)
        )
        replacement = nn.Linear(final.in_features, self.ordinal_thresholds)
        layers = list(self.action_output.children())
        linear_index = max(
            index for index, layer in enumerate(layers)
            if isinstance(layer, nn.Linear)
        )
        layers[linear_index] = replacement
        if isinstance(layers[-1], (nn.Softplus, nn.Sigmoid, nn.Identity)):
            layers = layers[:-1]
        self.action_output = nn.Sequential(*layers)

    def forward_logits(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self._joint_tokens(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent, action=action,
        )
        return self.action_output(tokens).reshape(-1, self.ordinal_thresholds)

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != self.ordinal_thresholds:
            raise ValueError("ordinal Q logits must be [B,T]")
        return logits.sigmoid().sum(dim=-1) / float(self.ordinal_thresholds)

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        current_latent: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.expected_value(self.forward_logits(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent, action=action,
        ))


def score_distance_head(
    head: nn.Module,
    predicted_successor_latent: torch.Tensor,
    goal_latent: torch.Tensor,
    context_tokens: torch.Tensor | None = None,
    *,
    current_latent: torch.Tensor | None = None,
    action: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score one imagined transition with the head's registered interface."""
    conditioning = getattr(head, "transition_conditioning", "none")
    if conditioning in ("current_latent", "current_latent_and_action"):
        return head(
            predicted_successor_latent, goal_latent, context_tokens,
            current_latent=current_latent,
            action=(action if conditioning == "current_latent_and_action" else None),
        )
    return head(predicted_successor_latent, goal_latent, context_tokens)


class LatentL2DistanceHead(nn.Module):
    """Parameter-free latent geometry baseline with the learned-head interface."""

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (predicted_successor_latent.ndim != 2
                or predicted_successor_latent.shape != goal_latent.shape):
            raise ValueError("predicted successor and goal must share [B,D]")
        return torch.sqrt(torch.mean(
            (predicted_successor_latent - goal_latent).square(), dim=-1,
        ).clamp_min(1e-12))


class ProjectedGoalMetricHead(nn.Module):
    """Learn a structured endpoint metric instead of an arbitrary scalar value.

    Public successor and goal representations are projected into one common
    space; their Euclidean separation is the only planner score. Mechanism
    context may enter through the frozen-WM successor representation only.
    """

    def __init__(
        self, latent_dim: int, hidden_dim: int | None = None,
        hidden_layers: int = 1, *, successor_dim: int | None = None,
        successor_representation: str = "observation_latent",
    ) -> None:
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("projected metric requires at least one hidden layer")
        hidden = 2 * latent_dim if hidden_dim is None else int(hidden_dim)
        if hidden < 1:
            raise ValueError("projected metric hidden width must be positive")
        self.goal_dim = int(latent_dim)
        self.successor_dim = (
            self.goal_dim if successor_dim is None else int(successor_dim)
        )
        if self.successor_dim < self.goal_dim:
            raise ValueError("successor width cannot be smaller than goal width")
        if successor_representation not in (
            "observation_latent", "observation_latent_and_context_delta",
            "observation_latent_and_context_summary",
        ):
            raise ValueError("unsupported successor representation")
        if ((successor_representation == "observation_latent")
                != (self.successor_dim == self.goal_dim)):
            raise ValueError("successor representation and width disagree")
        self.successor_representation = successor_representation
        self.transition_conditioning = "none"
        self.context_dim = 0
        self.context_conditioning = "none"
        self.num_actions = 0

        def projection(input_dim: int) -> nn.Sequential:
            layers: list[nn.Module] = [nn.Linear(input_dim, hidden), nn.GELU()]
            for _ in range(hidden_layers - 1):
                layers.extend((nn.Linear(hidden, hidden), nn.GELU()))
            layers.append(nn.Linear(hidden, self.goal_dim))
            return nn.Sequential(*layers)

        self.successor_projection = projection(self.successor_dim)
        self.goal_projection = projection(self.goal_dim)

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (predicted_successor_latent.ndim != 2 or goal_latent.ndim != 2
                or predicted_successor_latent.shape[0] != goal_latent.shape[0]
                or predicted_successor_latent.shape[1] != self.successor_dim
                or goal_latent.shape[1] != self.goal_dim):
            raise ValueError("projected successor and goal widths do not match")
        successor = self.successor_projection(predicted_successor_latent)
        goal = self.goal_projection(goal_latent)
        return torch.sqrt(torch.mean(
            (successor - goal).square(), dim=-1,
        ).clamp_min(1e-12))


class ResidualContextDistanceHead(nn.Module):
    """Frozen geometric scalar plus a zero-initialized public-context residual."""

    def __init__(
        self, base_head: ScalarDistanceHead, latent_dim: int,
        hidden_dim: int | None = None, hidden_layers: int = 1,
        pair_features: str = "concat_abs_product", context_dim: int = 0,
        context_conditioning: str = "successor_goal_cross_attention",
        context_attention_heads: int = 4,
    ) -> None:
        super().__init__()
        if base_head.context_dim:
            raise ValueError("residual base head must be context independent")
        self.base_head = base_head.eval().requires_grad_(False)
        self.correction = ScalarDistanceHead(
            latent_dim, hidden_dim, hidden_layers, pair_features,
            "softplus", context_dim, context_conditioning,
            context_attention_heads,
        )
        output = self.correction.network[-2]
        if not isinstance(output, nn.Linear):
            raise TypeError("scalar correction must end in a linear projection")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_head.eval()
        return self

    def forward(
        self, predicted_successor_latent: torch.Tensor,
        goal_latent: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.base_head(
            predicted_successor_latent, goal_latent,
        ) + self.correction(
            predicted_successor_latent, goal_latent, context_tokens,
        )


def scalar_distance_loss(
    prediction: torch.Tensor, target: torch.Tensor,
    underestimation_weight: float = 1.0,
) -> torch.Tensor:
    if prediction.ndim != 1 or prediction.shape != target.shape:
        raise ValueError("predicted and target distances must share [B]")
    if (isinstance(underestimation_weight, bool)
            or not isinstance(underestimation_weight, (int, float))
            or underestimation_weight < 1):
        raise ValueError("distance underestimation weight must be at least one")
    per_item = F.smooth_l1_loss(prediction, target, reduction="none")
    weights = torch.where(
        prediction < target,
        torch.as_tensor(
            underestimation_weight, dtype=prediction.dtype,
            device=prediction.device,
        ),
        torch.ones((), dtype=prediction.dtype, device=prediction.device),
    )
    return (per_item * weights).mean()


def binary_distance_loss(
    prediction: torch.Tensor, target: torch.Tensor,
) -> torch.Tensor:
    """Binary random-frame cost for the named temporal-contrast ablation."""
    if prediction.ndim != 1 or prediction.shape != target.shape:
        raise ValueError("predicted and target binary costs must share [B]")
    if bool(((target < 0) | (target > 1)).any()):
        raise ValueError("binary distance targets must lie in [0,1]")
    return F.binary_cross_entropy(prediction, target)


def pairwise_distance_order_loss(
    prediction: torch.Tensor, target: torch.Tensor,
) -> torch.Tensor:
    """Preserve scalar target ordering without adding another head output.

    The margin is the observed normalized distance gap.  Only unordered pairs
    with distinct targets contribute, so tied geodesic labels impose no
    arbitrary ordering.
    """
    if prediction.ndim != 1 or prediction.shape != target.shape:
        raise ValueError("predicted and target distances must share [B]")
    target_gap = target[:, None] - target[None, :]
    mask = torch.triu(target_gap.abs() > 1e-8, diagonal=1)
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    prediction_gap = prediction[:, None] - prediction[None, :]
    signed_prediction_gap = target_gap.sign() * prediction_gap
    return F.relu(target_gap.abs() - signed_prediction_gap)[mask].mean()


def multi_optimal_action_energy_loss(
    energy: torch.Tensor, optimal_action_mask: torch.Tensor,
    temperature: float = 1.0,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Tie-aware listwise loss over candidate successor-goal energies.

    Each row is one public current/goal pair and each column is one public
    discrete action.  Source dynamics are used only to construct the boolean
    optimal-action label; the head still reads only frozen WM-predicted
    successor and public goal latents.
    """
    if energy.ndim != 2 or optimal_action_mask.shape != energy.shape:
        raise ValueError("action energies and optimal mask must share [B,A]")
    if optimal_action_mask.dtype != torch.bool:
        raise ValueError("optimal action mask must be boolean")
    if energy.shape[1] < 2 or not bool(optimal_action_mask.any(dim=1).all()):
        raise ValueError("every action group must contain an optimum")
    if (isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature <= 0):
        raise ValueError("action-energy temperature must be positive")
    if (isinstance(focal_gamma, bool)
            or not isinstance(focal_gamma, (int, float))
            or focal_gamma < 0):
        raise ValueError("action-energy focal gamma cannot be negative")
    targets = optimal_action_mask.to(energy.dtype)
    targets = targets / targets.sum(dim=1, keepdim=True)
    log_probability = F.log_softmax(-energy / float(temperature), dim=1)
    per_group = -(targets * log_probability).sum(dim=1)
    if focal_gamma:
        optimal_probability = (
            log_probability.exp() * optimal_action_mask
        ).sum(dim=1)
        weights = (1.0 - optimal_probability).detach().pow(focal_gamma)
        return (weights * per_group).sum() / weights.sum().clamp_min(1e-8)
    return per_group.mean()


def action_value_distribution_loss(
    energy: torch.Tensor, action_value: torch.Tensor,
    target_temperature: float,
) -> torch.Tensor:
    """Match the complete within-state action ordering as a distribution.

    Source values are labels only.  Their Boltzmann distribution retains
    graded information about near-optimal and clearly harmful actions while
    the learned output remains an uncalibrated categorical decision energy.
    """
    if (energy.ndim != 2 or action_value.shape != energy.shape
            or not energy.is_floating_point()
            or not action_value.is_floating_point()):
        raise ValueError("action energies and values must share floating [B,A]")
    if (isinstance(target_temperature, bool)
            or not isinstance(target_temperature, (int, float))
            or target_temperature <= 0):
        raise ValueError("action-value target temperature must be positive")
    target = torch.softmax(-action_value / float(target_temperature), dim=1)
    return -(target * torch.log_softmax(-energy, dim=1)).sum(dim=1).mean()
