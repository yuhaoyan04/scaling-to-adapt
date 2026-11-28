"""A task-agnostic context-conditioned latent world model.

The model consumes only public observations and public action identifiers.  It
does not know observation-channel meanings, compare action identifiers, build
displacement features, filter context records, or contain benchmark-specific
output heads. Every supplied transition is encoded by the same learned visual
network. The registered main method uses ordinary cross-attention; named
baselines replace only this aggregation operation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import gcd

import torch
from torch import nn


@dataclass(frozen=True)
class GenericLatentWorldModelConfig:
    observation_channels: int
    height: int = 64
    width: int = 64
    hidden_channels: int = 64
    latent_dim: int = 128
    num_actions: int = 5
    action_type: str = "discrete"
    action_dim: int = 2
    attention_heads: int = 4
    attention_layers: int = 2
    feedforward_dim: int = 256
    dropout: float = 0.1
    spatial_size: int = 8
    attention_dim: int | None = None
    spatial_latent_channels: int | None = None
    transition_pooling: str = "flatten"
    residual_prediction: bool = False
    context_aggregator: str = "cross_attention"
    predictor_fusion: str = "base_and_attended"
    context_summary: str = "none"
    context_summary_fusion: str = "append_memory"
    visual_backbone: str = "learned_cnn"
    normalization_group_cap: int = 8

    def __post_init__(self) -> None:
        if self.normalization_group_cap < 1:
            raise ValueError("normalization_group_cap must be positive")
        if self.action_type not in ("discrete", "continuous"):
            raise ValueError("action_type must be discrete or continuous")
        if self.num_actions < 2:
            raise ValueError("num_actions must be at least two")
        if self.action_dim < 1:
            raise ValueError("action_dim must be positive")
        if self.context_dim % self.attention_heads:
            raise ValueError("attention width must be divisible by attention_heads")
        if self.attention_layers < 1:
            raise ValueError("attention_layers must be positive")
        if self.transition_pooling not in ("flatten", "global_average"):
            raise ValueError("unsupported transition pooling")
        if self.context_aggregator not in (
            "cross_attention", "deepsets", "cadm_global_latent",
        ):
            raise ValueError("unsupported context aggregator")
        if self.predictor_fusion not in (
            "base_and_attended", "attended_only",
        ):
            raise ValueError("unsupported predictor fusion")
        if self.context_summary not in (
            "none", "learned_cross_attention",
        ):
            raise ValueError("unsupported context summary")
        if self.context_summary_fusion not in (
            "append_memory", "query_residual",
        ):
            raise ValueError("unsupported context summary fusion")
        if self.visual_backbone not in (
            "learned_cnn", "resnet18_imagenet_v1_frozen",
            "resnet18_imagenet_v1_frozen_stem_spatial",
        ):
            raise ValueError("unsupported visual backbone")
        if (self.context_summary == "none"
                and self.context_summary_fusion != "append_memory"):
            raise ValueError("context summary fusion requires a context summary")
        if not 1 <= self.spatial_size <= 16:
            raise ValueError("spatial_size must be in [1,16]")
        if self.spatial_latent_channels is not None:
            if self.spatial_latent_channels < 1:
                raise ValueError("spatial_latent_channels must be positive")
            expected = self.spatial_latent_channels * self.spatial_size ** 2
            if self.latent_dim != expected:
                raise ValueError(
                    "spatial latent width must equal channels * spatial_size ** 2"
                )
        if self.visual_backbone == "resnet18_imagenet_v1_frozen" and (
            self.observation_channels != 3 or self.hidden_channels != 64
            or self.spatial_size != 16 or self.latent_dim != 512
            or self.spatial_latent_channels is not None
        ):
            raise ValueError(
                "frozen ResNet18 requires RGB, hidden width 64, spatial size 16, "
                "and latent width 512"
            )
        if self.visual_backbone == "resnet18_imagenet_v1_frozen_stem_spatial" and (
            self.observation_channels != 3 or self.hidden_channels != 64
            or self.spatial_size != 16 or self.latent_dim != 512
            or self.spatial_latent_channels is not None
        ):
            raise ValueError(
                "frozen ResNet18 spatial stem requires RGB, hidden width 64, "
                "spatial size 16, and latent width 512"
            )

    @property
    def context_dim(self) -> int:
        return self.latent_dim if self.attention_dim is None else self.attention_dim

    def to_dict(self) -> dict[str, int | float | bool | str | None]:
        return asdict(self)


class VisualEncoder(nn.Module):
    """Shared CNN for complete observations; no channel is treated specially."""

    def __init__(self, config: GenericLatentWorldModelConfig) -> None:
        super().__init__()
        hidden = config.hidden_channels
        self.expected_shape = (
            config.observation_channels, config.height, config.width
        )
        self.frozen_stem: nn.Module | None = None
        self.frozen_deep: nn.Module | None = None
        if config.visual_backbone in (
            "resnet18_imagenet_v1_frozen",
            "resnet18_imagenet_v1_frozen_stem_spatial",
        ):
            from torchvision.models import ResNet18_Weights, resnet18

            backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self.frozen_stem = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
                backbone.layer1,
            )
            self.features = nn.Identity()
            if config.visual_backbone == "resnet18_imagenet_v1_frozen":
                self.frozen_deep = nn.Sequential(
                    backbone.layer2, backbone.layer3, backbone.layer4,
                    backbone.avgpool, nn.Flatten(),
                )
                self.project = nn.Identity()
            else:
                # Keep the public image's spatial layout while preserving the
                # same 512-D latent width. The frozen generic ResNet stem is
                # followed by a learned pointwise channel projection; it has
                # no task labels, coordinates, or environment-specific input.
                self.project = nn.Sequential(
                    nn.Conv2d(hidden, 2, 1),
                    nn.Flatten(),
                    nn.LayerNorm(config.latent_dim),
                )
            self.register_buffer(
                "imagenet_mean",
                torch.tensor((0.485, 0.456, 0.406))[None, :, None, None],
            )
            self.register_buffer(
                "imagenet_std",
                torch.tensor((0.229, 0.224, 0.225))[None, :, None, None],
            )
            self.frozen_stem.requires_grad_(False)
            if self.frozen_deep is not None:
                self.frozen_deep.requires_grad_(False)
            return
        self.register_buffer("imagenet_mean", None)
        self.register_buffer("imagenet_std", None)
        feature_height = (config.height + 3) // 4
        feature_width = (config.width + 3) // 4
        # Divisible adaptive-average bins are exactly ordinary average pooling.
        # Its CUDA backward is deterministic; adaptive pooling's backward is not.
        spatial_pool = (
            nn.AvgPool2d((feature_height // config.spatial_size,
                          feature_width // config.spatial_size))
            if feature_height % config.spatial_size == 0
            and feature_width % config.spatial_size == 0
            else nn.AdaptiveAvgPool2d((config.spatial_size, config.spatial_size))
        )
        self.features = nn.Sequential(
            nn.Conv2d(config.observation_channels, hidden, 5, stride=2, padding=2),
            nn.GroupNorm(gcd(config.normalization_group_cap, hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1),
            nn.GroupNorm(gcd(config.normalization_group_cap, hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, stride=1, padding=1),
            nn.GroupNorm(gcd(config.normalization_group_cap, hidden), hidden),
            nn.GELU(),
            spatial_pool,
        )
        if config.spatial_latent_channels is None:
            self.project = nn.Sequential(
                nn.Flatten(),
                nn.Linear(
                    hidden * config.spatial_size * config.spatial_size,
                    config.latent_dim,
                ),
                nn.LayerNorm(config.latent_dim),
            )
        else:
            # Preserve the learned spatial feature lattice in the WM latent.
            # This remains a generic visual representation: no channel or
            # location is assigned benchmark semantics.
            self.project = nn.Sequential(
                nn.Conv2d(hidden, config.spatial_latent_channels, 1),
                nn.Flatten(),
                nn.LayerNorm(config.latent_dim),
            )

    def forward(
        self, observation: torch.Tensor, *, return_spatial: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if observation.ndim != 4:
            raise ValueError("observation must have shape [B,C,H,W]")
        if tuple(observation.shape[1:]) != self.expected_shape:
            raise ValueError(
                f"expected [B,{self.expected_shape}], got {tuple(observation.shape)}"
            )
        if observation.dtype == torch.uint8:
            observation = observation.float().div_(255.0)
        elif not observation.is_floating_point():
            raise ValueError("observation must contain uint8 pixels or normalized floats")
        if self.frozen_stem is not None:
            assert self.imagenet_mean is not None and self.imagenet_std is not None
            spatial = self.frozen_stem(
                (observation - self.imagenet_mean) / self.imagenet_std
            )
            latent = (
                self.frozen_deep(spatial)
                if self.frozen_deep is not None else self.project(spatial)
            )
            return (latent, spatial) if return_spatial else latent
        spatial = self.features(observation)
        latent = self.project(spatial)
        return (latent, spatial) if return_spatial else latent

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen_stem is not None:
            self.frozen_stem.eval()
            if self.frozen_deep is not None:
                self.frozen_deep.eval()
        return self


class CrossAttentionBlock(nn.Module):
    """Standard query-to-set attention with no hand-written attention bias."""

    def __init__(self, config: GenericLatentWorldModelConfig) -> None:
        super().__init__()
        width = config.context_dim
        self.attention = nn.MultiheadAttention(
            width,
            config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(width)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.feedforward = nn.Sequential(
            nn.Linear(width, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, width),
        )
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward_dropout = nn.Dropout(config.dropout)

    def forward(
        self, query: torch.Tensor, memory: torch.Tensor
    ) -> torch.Tensor:
        update, _ = self.attention(
            query, memory, memory, need_weights=False
        )
        query = self.attention_norm(
            query + self.attention_dropout(update)
        )
        update = self.feedforward(query)
        return self.feedforward_norm(
            query + self.feedforward_dropout(update)
        )


class DeepSetsBlock(nn.Module):
    """Permutation-invariant set aggregation over every transition record."""

    def __init__(self, config: GenericLatentWorldModelConfig) -> None:
        super().__init__()
        width = config.context_dim
        self.element = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, width),
        )
        self.set_projection = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, width),
        )
        self.output_norm = nn.LayerNorm(width)
        self.output_dropout = nn.Dropout(config.dropout)

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        pooled = self.element(memory).mean(dim=1, keepdim=True)
        update = self.set_projection(pooled)
        return self.output_norm(query + self.output_dropout(update))


class CaDMGlobalLatentBlock(nn.Module):
    """CaDM-style global system latent inferred from an unordered context set."""

    def __init__(self, config: GenericLatentWorldModelConfig) -> None:
        super().__init__()
        width = config.context_dim
        self.identifier = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, width),
        )
        self.system_latent = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.modulation = nn.Linear(width, 2 * width)
        self.query_norm = nn.LayerNorm(width)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        system = self.identifier(memory).mean(dim=1)
        system = self.system_latent(system)
        scale, shift = self.modulation(system).chunk(2, dim=-1)
        conditioned = self.query_norm(query[:, 0]) * (
            1.0 + torch.tanh(scale)
        ) + shift
        return self.output_norm(conditioned)[:, None]


class GenericLatentWorldModel(nn.Module):
    """Predict the successor latent from a query and all K transitions."""

    def __init__(self, config: GenericLatentWorldModelConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_channels
        latent = config.latent_dim
        context = config.context_dim
        self.encoder = VisualEncoder(config)
        self.action_embedding = (
            nn.Embedding(config.num_actions, context)
            if config.action_type == "discrete" else
            nn.Sequential(
                nn.Linear(config.action_dim, context),
                nn.LayerNorm(context),
                nn.GELU(),
                nn.Linear(context, context),
            )
        )
        self.state_to_context = (
            nn.Identity() if latent == context else nn.Sequential(
                nn.Linear(latent, context), nn.LayerNorm(context),
            )
        )

        self.transition_visual: nn.Module | None = None
        self.transition_spatial_projection: nn.Module | None = None
        self.transition_token = nn.Sequential(
            nn.Linear(3 * context, context),
            nn.LayerNorm(context),
            nn.GELU(),
            nn.Linear(context, context),
        )
        # A conventional spatiotemporal CNN reads the two learned feature
        # maps. It contains no semantic selection or explicit difference,
        # correlation, coordinate, or displacement operation.
        layers: list[nn.Module] = []
        in_channels = 2 * hidden
        for dilation in (1, 2, 3, 1):
            layers.extend((
                nn.Conv2d(
                    in_channels, hidden, 3,
                    padding=dilation, dilation=dilation,
                ),
                nn.GroupNorm(gcd(config.normalization_group_cap, hidden), hidden),
                nn.GELU(),
            ))
            in_channels = hidden
        self.transition_visual = nn.Sequential(*layers)
        if config.transition_pooling == "global_average":
            self.transition_spatial_projection = nn.Sequential(
                nn.AvgPool2d(config.spatial_size),
                nn.Flatten(),
                nn.Linear(hidden, context),
                nn.LayerNorm(context),
                nn.GELU(),
            )
        else:
            self.transition_spatial_projection = nn.Sequential(
                nn.Flatten(),
                nn.Linear(
                    hidden * config.spatial_size * config.spatial_size,
                    context,
                ),
                nn.LayerNorm(context),
                nn.GELU(),
            )
        self.query_token = nn.Sequential(
            nn.Linear(latent, context),
            nn.LayerNorm(context),
            nn.GELU(),
            nn.Linear(context, context),
        )
        block_type = {
            "cross_attention": CrossAttentionBlock,
            "deepsets": DeepSetsBlock,
            "cadm_global_latent": CaDMGlobalLatentBlock,
        }[config.context_aggregator]
        self.attention = nn.ModuleList(
            block_type(config) for _ in range(config.attention_layers)
        )
        self.context_summary_query: nn.Parameter | None = None
        self.context_summary_attention: nn.Module | None = None
        if config.context_summary == "learned_cross_attention":
            self.context_summary_query = nn.Parameter(
                torch.zeros(1, 1, context)
            )
            self.context_summary_attention = CrossAttentionBlock(config)
        self.null_context = nn.Parameter(torch.zeros(1, 1, context))
        predictor_width = (
            2 * context
            if config.predictor_fusion == "base_and_attended" else context
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(predictor_width),
            nn.Linear(predictor_width, config.feedforward_dim),
            nn.GELU(),
            nn.Linear(config.feedforward_dim, latent),
        )

    def encode(self, observation: torch.Tensor) -> torch.Tensor:
        return self.encoder(observation)

    def _check_action(self, action: torch.Tensor, prefix: tuple[int, ...]) -> None:
        expected = (
            prefix if self.config.action_type == "discrete"
            else (*prefix, self.config.action_dim)
        )
        if tuple(action.shape) != expected:
            raise ValueError(f"action must have shape {expected}")
        if self.config.action_type == "discrete":
            if action.dtype not in (torch.int32, torch.int64):
                raise ValueError("discrete action must contain integer identifiers")
            if bool(((action < 0) | (action >= self.config.num_actions)).any()):
                raise ValueError("action is outside the public vocabulary")
        elif (not action.is_floating_point() or not bool(torch.isfinite(action).all())
              or bool((action.abs() > 1.000001).any())):
            raise ValueError("continuous action must be finite and bounded by [-1,1]")

    def encode_context(
        self,
        current: torch.Tensor,
        action: torch.Tensor,
        successor: torch.Tensor,
    ) -> torch.Tensor:
        if current.ndim != 5 or current.shape != successor.shape:
            raise ValueError("context observations must share shape [B,K,C,H,W]")
        batch, count = current.shape[:2]
        self._check_action(action, (batch, count))
        if count == 0:
            return current.new_empty((batch, 0, self.config.context_dim))
        before, before_spatial = self.encoder(
            current.flatten(0, 1), return_spatial=True
        )
        after, after_spatial = self.encoder(
            successor.flatten(0, 1), return_spatial=True
        )
        assert self.transition_visual is not None
        assert self.transition_spatial_projection is not None
        temporal = self.transition_visual(
            torch.cat((before_spatial, after_spatial), dim=1)
        )
        temporal = self.transition_spatial_projection(temporal)
        visual_input = torch.cat((
            self.state_to_context(before), self.state_to_context(after), temporal,
        ), dim=-1)
        visual = self.transition_token(visual_input).reshape(batch, count, -1)
        return visual + self.action_embedding(action)

    def predict_latent(
        self,
        current_latent: torch.Tensor,
        action: torch.Tensor,
        context_tokens: torch.Tensor,
    ) -> torch.Tensor:
        features = self.predictor_features(
            current_latent, action, context_tokens,
        )
        update = self.predictor(features)
        return (
            current_latent + update
            if self.config.residual_prediction else update
        )

    def successor_representation_dim(self, representation: str) -> int:
        """Width of one registered WM-produced successor representation."""
        if representation == "observation_latent":
            return self.config.latent_dim
        if representation in (
            "observation_latent_and_context_delta",
            "observation_latent_and_context_summary",
        ):
            return self.config.latent_dim + self.config.context_dim
        raise ValueError("unsupported successor representation")

    def summarize_context(self, context_tokens: torch.Tensor) -> torch.Tensor:
        """Return the registered context-only system belief for each group."""
        if context_tokens.ndim != 3:
            raise ValueError("context_tokens must have shape [G,K,D]")
        if context_tokens.shape[-1] != self.config.context_dim:
            raise ValueError("context token width mismatch")
        if self.context_summary_attention is None:
            raise ValueError("model has no learned context summary")
        assert self.context_summary_query is not None
        groups = context_tokens.shape[0]
        memory = (
            context_tokens if context_tokens.shape[1]
            else self.null_context.expand(groups, -1, -1)
        )
        return self.context_summary_attention(
            self.context_summary_query.expand(groups, -1, -1), memory,
        )[:, 0]

    def _attended_query(self, features: torch.Tensor) -> torch.Tensor:
        """Extract the ordinary cross-attention state used by the predictor."""
        if self.config.predictor_fusion == "base_and_attended":
            return features[:, self.config.context_dim:]
        return features

    def compose_successor_representation(
        self,
        successor_latent: torch.Tensor,
        current_latent: torch.Tensor,
        action: torch.Tensor,
        context_tokens: torch.Tensor,
        *,
        representation: str = "observation_latent",
        attended_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Expose a predicted observation or its learned belief-state form.

        The belief component is the causal effect of the complete public
        context set on the WM's own attended predictor state.  It is computed
        by subtracting the same frozen WM query evaluated with an empty
        context.  Raw records never bypass the WM or enter the distance head.
        """
        if successor_latent.ndim != 2:
            raise ValueError("successor_latent must have shape [B,D]")
        if representation == "observation_latent":
            return successor_latent
        if representation == "observation_latent_and_context_summary":
            summary = self.summarize_context(context_tokens)
            if successor_latent.shape[0] % summary.shape[0]:
                raise ValueError("context groups must divide successor batch")
            if summary.shape[0] != successor_latent.shape[0]:
                summary = summary.repeat_interleave(
                    successor_latent.shape[0] // summary.shape[0], dim=0,
                )
            return torch.cat((successor_latent, summary), dim=-1)
        if representation != "observation_latent_and_context_delta":
            raise ValueError("unsupported successor representation")
        if context_tokens.ndim != 3:
            raise ValueError("context_tokens must have shape [G,K,D]")
        actual = (
            self.predictor_features(current_latent, action, context_tokens)
            if attended_features is None else attended_features
        )
        empty = context_tokens[:, :0]
        counterfactual = self.predictor_features(
            current_latent, action, empty,
        )
        context_delta = (
            self._attended_query(actual)
            - self._attended_query(counterfactual)
        )
        return torch.cat((successor_latent, context_delta), dim=-1)

    def predict_latent_and_representation(
        self,
        current_latent: torch.Tensor,
        action: torch.Tensor,
        context_tokens: torch.Tensor,
        *,
        representation: str = "observation_latent",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the recursive observation latent and the head-facing state."""
        features = self.predictor_features(
            current_latent, action, context_tokens,
        )
        update = self.predictor(features)
        successor = (
            current_latent + update
            if self.config.residual_prediction else update
        )
        exposed = self.compose_successor_representation(
            successor, current_latent, action, context_tokens,
            representation=representation, attended_features=features,
        )
        return successor, exposed

    def predictor_features(
        self,
        current_latent: torch.Tensor,
        action: torch.Tensor,
        context_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Build the canonical frozen input to the successor predictor."""
        if current_latent.ndim != 2:
            raise ValueError("current_latent must have shape [B,D]")
        batch = current_latent.shape[0]
        self._check_action(action, (batch,))
        if context_tokens.ndim != 3:
            raise ValueError("context_tokens must have shape [G,K,D]")
        groups = context_tokens.shape[0]
        if groups < 1 or batch % groups:
            raise ValueError("context groups must divide the query batch")
        if context_tokens.shape[-1] != self.config.context_dim:
            raise ValueError("context token width mismatch")
        action_latent = self.action_embedding(action)
        base_query = self.query_token(current_latent) + action_latent
        query = base_query[:, None]
        memory = (
            context_tokens if context_tokens.shape[1]
            else self.null_context.expand(groups, -1, -1)
        )
        if self.context_summary_attention is not None:
            summary = self.summarize_context(context_tokens)[:, None]
            if self.config.context_summary_fusion == "append_memory":
                memory = torch.cat((memory, summary), dim=1)
            else:
                if groups != batch:
                    summary = summary.repeat_interleave(batch // groups, dim=0)
                query = query + summary
        # Frozen continuous rollouts share one complete context set across many
        # candidate queries. Cross-attention has no query-to-query interaction:
        # [G*Q,1,D] with repeated memory equals [G,Q,D] with shared memory.
        # Keep SGD, validation with trainable parameters, and legacy evaluation
        # on their original arithmetic path. This changes execution only.
        grouped_frozen = (
            getattr(self, "_grouped_frozen_cross_attention", False)
            and self.config.action_type == "continuous"
            and self.config.context_aggregator == "cross_attention"
            and not self.training
            and not any(parameter.requires_grad for parameter in self.parameters())
        )
        if grouped_frozen:
            query = query.reshape(groups, batch // groups, self.config.context_dim)
        elif groups != batch:
            memory = memory.repeat_interleave(batch // groups, dim=0)
        for block in self.attention:
            query = block(query, memory)
        attended = query.reshape(batch, self.config.context_dim) if grouped_frozen else query[:, 0]
        return (
            torch.cat((base_query, attended), dim=-1)
            if self.config.predictor_fusion == "base_and_attended"
            else attended
        )

    def rollout_latent(
        self, current_latent: torch.Tensor, actions: torch.Tensor,
        context_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Compose the canonical transition for a candidate action sequence."""
        expected_ndim = 2 if self.config.action_type == "discrete" else 3
        if (actions.ndim != expected_ndim
                or actions.shape[0] != current_latent.shape[0]
                or actions.shape[1] < 1
                or (self.config.action_type == "continuous"
                    and actions.shape[2] != self.config.action_dim)):
            suffix = "" if self.config.action_type == "discrete" else ",A"
            raise ValueError(
                f"rollout actions must have nonempty [B,H{suffix}] shape"
            )
        latent = current_latent
        for action in actions.unbind(dim=1):
            latent = self.predict_latent(latent, action, context_tokens)
        return latent

    def predict_discrete_action_tree(
        self, current_latent: torch.Tensor, context_tokens: torch.Tensor,
        *, depth: int = 2,
    ) -> tuple[torch.Tensor, ...]:
        """Expand a complete, shallow public-action tree with the frozen WM.

        The returned tensors contain observation latents only.  At depth one
        the shape is ``[B,A,D]``; every later tensor appends one action axis,
        so depth two is ``[B,A,A,D]``.  This helper deliberately performs no
        decoding, state matching, environment calls, or branch pruning.
        """
        if self.config.action_type != "discrete":
            raise ValueError("complete action trees require discrete actions")
        if current_latent.ndim != 2:
            raise ValueError("current_latent must have shape [B,D]")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("action-tree depth must be a positive integer")
        batch, width = current_latent.shape
        actions = self.config.num_actions
        frontier = current_latent
        levels: list[torch.Tensor] = []
        branch_count = 1
        for _ in range(depth):
            candidate_actions = torch.arange(
                actions, dtype=torch.long, device=current_latent.device,
            ).repeat(batch * branch_count)
            frontier = self.predict_latent(
                frontier.reshape(batch * branch_count, width)
                .repeat_interleave(actions, dim=0),
                candidate_actions,
                context_tokens,
            )
            branch_count *= actions
            levels.append(frontier.reshape(
                batch, *([actions] * len(levels + [None])), width,
            ))
        return tuple(levels)

    def forward(
        self,
        current: torch.Tensor,
        action: torch.Tensor,
        context_current: torch.Tensor,
        context_action: torch.Tensor,
        context_successor: torch.Tensor,
    ) -> torch.Tensor:
        tokens = self.encode_context(
            context_current, context_action, context_successor
        )
        return self.predict_latent(self.encode(current), action, tokens)
