"""Explicit transition-only adaptation baselines for frozen visual WMs."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from world_model_icl.model import GenericLatentWorldModel


@dataclass(frozen=True)
class AdaptationResult:
    method_id: str
    context_records: int
    fit_loss_before: float | None
    fit_loss_after: float | None
    learning_rate: float | None = None
    gradient_steps: int | None = None
    regularization: float | None = None


def empty_context_tokens(
    model: GenericLatentWorldModel, groups: int, device: torch.device,
) -> torch.Tensor:
    if groups < 1:
        raise ValueError("context groups must be positive")
    return torch.empty(
        (groups, 0, model.config.context_dim), device=device,
    )


def _flatten_public_context(
    model: GenericLatentWorldModel,
    current: torch.Tensor,
    action: torch.Tensor,
    successor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if current.ndim != 5 or current.shape != successor.shape:
        raise ValueError("adaptation observations must have shape [G,K,C,H,W]")
    groups, count = current.shape[:2]
    expected_action_shape = (
        (groups, count) if model.config.action_type == "discrete"
        else (groups, count, model.config.action_dim)
    )
    if tuple(action.shape) != expected_action_shape:
        raise ValueError("adaptation action shape does not match the public WM action")
    if groups != 1:
        raise ValueError("one adapted model must correspond to one transition set")
    return current.flatten(0, 1), action.flatten(0, 1), successor.flatten(0, 1)


class ExplicitlyAdaptedWorldModel(nn.Module):
    """Frozen successor model whose context was consumed only during fitting."""

    def __init__(
        self, base: GenericLatentWorldModel, method_id: str,
        predictor: nn.Module | None = None,
        ridge_coefficient: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if method_id not in ("B4", "B5"):
            raise ValueError("unsupported explicit adaptation method")
        if (method_id == "B4") != (predictor is not None):
            raise ValueError("B4 requires exactly one adapted predictor")
        if (method_id == "B5") != (ridge_coefficient is not None):
            raise ValueError("B5 requires exactly one ridge coefficient")
        self.base = base
        self.method_id = method_id
        self.predictor = predictor
        coefficient = (
            ridge_coefficient if ridge_coefficient is not None
            else torch.empty(0, device=next(base.parameters()).device)
        )
        self.register_buffer("ridge_coefficient", coefficient)
        self.eval().requires_grad_(False)

    @property
    def config(self):
        return self.base.config

    def encode(self, observation: torch.Tensor) -> torch.Tensor:
        return self.base.encode(observation)

    def encode_context(
        self, current: torch.Tensor, action: torch.Tensor,
        successor: torch.Tensor,
    ) -> torch.Tensor:
        # Validate the complete public-record interface, then expose no token to
        # planning. The records have already been consumed by explicit fitting.
        _flatten_public_context(self.base, current, action, successor)
        return empty_context_tokens(self.base, 1, current.device)

    def _require_empty(self, tokens: torch.Tensor) -> None:
        if tokens.ndim != 3 or tokens.shape[1] != 0:
            raise ValueError("explicit adaptation cannot also condition on context tokens")

    def _ridge_features(
        self, current_latent: torch.Tensor, action: torch.Tensor,
    ) -> torch.Tensor:
        action_latent = self.base.action_embedding(action)
        return torch.cat((
            current_latent, action_latent,
            torch.ones(
                (len(current_latent), 1), device=current_latent.device,
                dtype=current_latent.dtype,
            ),
        ), dim=-1)

    def predict_latent(
        self, current_latent: torch.Tensor, action: torch.Tensor,
        context_tokens: torch.Tensor,
    ) -> torch.Tensor:
        self._require_empty(context_tokens)
        empty = empty_context_tokens(self.base, 1, current_latent.device)
        if self.method_id == "B4":
            assert self.predictor is not None
            features = self.base.predictor_features(
                current_latent, action, empty,
            )
            update = self.predictor(features)
            return (
                current_latent + update
                if self.config.residual_prediction else update
            )
        prior = self.base.predict_latent(current_latent, action, empty)
        correction = self._ridge_features(current_latent, action).matmul(
            self.ridge_coefficient
        )
        return prior + correction

    def rollout_latent(
        self, current_latent: torch.Tensor, actions: torch.Tensor,
        context_tokens: torch.Tensor,
    ) -> torch.Tensor:
        latent = current_latent
        for action in actions.unbind(dim=1):
            latent = self.predict_latent(latent, action, context_tokens)
        return latent


@torch.inference_mode(False)
def gradient_adapted_world_model(
    model: GenericLatentWorldModel,
    current: torch.Tensor,
    action: torch.Tensor,
    successor: torch.Tensor,
    *, learning_rate: float, gradient_steps: int,
) -> tuple[ExplicitlyAdaptedWorldModel, torch.Tensor, AdaptationResult]:
    """Fit only a fresh copy of the successor predictor on K public records."""
    if learning_rate <= 0 or gradient_steps < 1:
        raise ValueError("B4 learning rate and gradient steps must be positive")
    flat_current, flat_action, flat_successor = _flatten_public_context(
        model, current, action, successor,
    )
    count = len(flat_action)
    predictor = deepcopy(model.predictor).to(flat_current.device)
    predictor.train().requires_grad_(True)
    if count:
        with torch.no_grad():
            current_latent = model.encode(flat_current).detach()
            target = model.encode(flat_successor).detach()
            features = model.predictor_features(
                current_latent, flat_action,
                empty_context_tokens(model, 1, flat_current.device),
            ).detach()
        optimizer = torch.optim.SGD(predictor.parameters(), lr=learning_rate)
        prediction = predictor(features)
        if model.config.residual_prediction:
            prediction = current_latent + prediction
        before = float(torch.nn.functional.mse_loss(prediction, target).detach())
        for _ in range(gradient_steps):
            prediction = predictor(features)
            if model.config.residual_prediction:
                prediction = current_latent + prediction
            loss = torch.nn.functional.mse_loss(prediction, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        prediction = predictor(features)
        if model.config.residual_prediction:
            prediction = current_latent + prediction
        after = float(torch.nn.functional.mse_loss(prediction, target).detach())
    else:
        before = after = None
    predictor.eval().requires_grad_(False)
    adapted = ExplicitlyAdaptedWorldModel(model, "B4", predictor=predictor)
    tokens = empty_context_tokens(model, 1, flat_current.device)
    return adapted, tokens, AdaptationResult(
        method_id="B4", context_records=count,
        fit_loss_before=before, fit_loss_after=after,
        learning_rate=float(learning_rate),
        gradient_steps=int(gradient_steps) if count else 0,
    )


@torch.inference_mode()
def ridge_adapted_world_model(
    model: GenericLatentWorldModel,
    current: torch.Tensor,
    action: torch.Tensor,
    successor: torch.Tensor,
    *, regularization: float,
) -> tuple[ExplicitlyAdaptedWorldModel, torch.Tensor, AdaptationResult]:
    """Fit a latent linear correction to the frozen K=0 successor prior."""
    if regularization <= 0:
        raise ValueError("B5 regularization must be positive")
    flat_current, flat_action, flat_successor = _flatten_public_context(
        model, current, action, successor,
    )
    count = len(flat_action)
    latent = model.config.latent_dim
    feature_dim = latent + model.config.context_dim + 1
    if count:
        current_latent = model.encode(flat_current)
        target_latent = model.encode(flat_successor)
        empty = empty_context_tokens(model, 1, flat_current.device)
        prior = model.predict_latent(current_latent, flat_action, empty)
        features = torch.cat((
            current_latent, model.action_embedding(flat_action),
            torch.ones(
                (count, 1), device=flat_current.device,
                dtype=current_latent.dtype,
            ),
        ), dim=-1)
        residual = target_latent - prior
        gram = features.matmul(features.T)
        gram.diagonal().add_(float(regularization))
        coefficient = features.T.matmul(torch.linalg.solve(gram, residual))
        before = float(residual.square().mean())
        after = float((features.matmul(coefficient) - residual).square().mean())
    else:
        coefficient = torch.zeros(
            (feature_dim, latent), device=flat_current.device,
        )
        before = after = None
    adapted = ExplicitlyAdaptedWorldModel(
        model, "B5", ridge_coefficient=coefficient,
    )
    tokens = empty_context_tokens(model, 1, flat_current.device)
    return adapted, tokens, AdaptationResult(
        method_id="B5", context_records=count,
        fit_loss_before=before, fit_loss_after=after,
        regularization=float(regularization),
    )


def explicitly_adapted_world_model(
    method_id: str,
    model: GenericLatentWorldModel,
    current: torch.Tensor,
    action: torch.Tensor,
    successor: torch.Tensor,
    hyperparameters: dict,
) -> tuple[ExplicitlyAdaptedWorldModel, torch.Tensor, AdaptationResult]:
    """Dispatch one registered explicit-adaptation baseline."""
    if method_id == "B4":
        return gradient_adapted_world_model(
            model, current, action, successor, **hyperparameters,
        )
    if method_id == "B5":
        return ridge_adapted_world_model(
            model, current, action, successor, **hyperparameters,
        )
    raise ValueError("explicit adaptation method must be B4 or B5")


def adaptation_hyperparameters_for_context(
    adaptation: dict, context_records: int,
) -> dict:
    """Resolve a source-selected static setting or registered per-K schedule."""
    if "hyperparameters" in adaptation:
        return dict(adaptation["hyperparameters"])
    schedule = adaptation.get("hyperparameters_by_context_records")
    if not isinstance(schedule, dict) or not schedule:
        raise ValueError("adaptation hyperparameters are missing")
    if context_records == 0:
        # Empty context returns before fitting, so the values are never used.
        return dict(schedule[min(schedule)])
    if context_records not in schedule:
        raise ValueError(
            f"no source-selected adaptation setting for K={context_records}"
        )
    return dict(schedule[context_records])


def adaptation_update_budget(adaptation: dict) -> int:
    """Report the largest registered gradient budget used by an adaptation."""
    settings = (
        [adaptation["hyperparameters"]]
        if "hyperparameters" in adaptation else
        list(adaptation.get("hyperparameters_by_context_records", {}).values())
    )
    return max((int(item.get("gradient_steps", 0)) for item in settings), default=0)


@torch.inference_mode()
def nearest_public_transition_prediction(
    query_latent: torch.Tensor, query_action_embedding: torch.Tensor,
    context_current_latent: torch.Tensor,
    context_action_embedding: torch.Tensor,
    context_successor_latent: torch.Tensor,
    *, action_weight: float, transfer: str,
) -> torch.Tensor:
    """Named retrieval baseline only;never replaces the ordinary attention WM.

    Every public transition is a candidate. Source validation chooses the action
    weight and either successor copying or transport of its encoded transition.
    No rule/state labels,geometry,learned test weights or query answers enter.
    """
    import math
    if not math.isfinite(action_weight) or action_weight < 0:
        raise ValueError('finite nonnegative action weight required')
    if transfer not in ('successor_copy', 'latent_delta'):
        raise ValueError('unknown public transition transfer')
    values = [query_latent, query_action_embedding, context_current_latent,
              context_action_embedding, context_successor_latent]
    if any(x.ndim != 2 or not len(x) or not torch.isfinite(x).all() for x in values):
        raise ValueError('nonempty finite latent/action matrices required')
    if (query_latent.shape[0] != query_action_embedding.shape[0]
            or context_current_latent.shape != context_successor_latent.shape
            or context_current_latent.shape[0] != context_action_embedding.shape[0]
            or query_latent.shape[1] != context_current_latent.shape[1]
            or query_action_embedding.shape[1] != context_action_embedding.shape[1]):
        raise ValueError('public retrieval matrix shapes disagree')
    distance = torch.cdist(query_latent, context_current_latent,
        compute_mode='donot_use_mm_for_euclid_dist').square() / query_latent.shape[1]
    distance += action_weight * torch.cdist(query_action_embedding,
        context_action_embedding, compute_mode='donot_use_mm_for_euclid_dist').square() / query_action_embedding.shape[1]
    index = distance.argmin(1)
    successor = context_successor_latent[index]
    return (successor if transfer == 'successor_copy'
            else query_latent + successor - context_current_latent[index])
