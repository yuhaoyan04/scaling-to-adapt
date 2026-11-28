"""The complete training objective for the context-conditioned world model."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from world_model_icl.environment import (
    AGENT_RGB, CELL_SIZE, HEIGHT, IMAGE_MARGIN, KEY_RGB, WIDTH,
    grid_raster_layout,
)
from world_model_icl.model import GenericLatentWorldModel


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian regularizer used only to prevent collapse."""

    def __init__(
        self,
        knots: int = 17,
        num_proj: int = 1024,
        *,
        latent_dim: int | None = None,
        projection_seed: int | None = None,
    ) -> None:
        super().__init__()
        if knots < 2 or num_proj < 1:
            raise ValueError("SIGReg requires at least two knots and one projection")
        if (latent_dim is None) != (projection_seed is None):
            raise ValueError(
                "fixed SIGReg projection requires latent_dim and projection_seed"
            )
        if latent_dim is not None and latent_dim < 1:
            raise ValueError("SIGReg latent_dim must be positive")
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        delta = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * delta, dtype=torch.float32)
        weights[[0, -1]] = delta
        gaussian = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", gaussian)
        self.register_buffer("weights", weights * gaussian)
        projection = None
        if latent_dim is not None:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(projection_seed))
            projection = torch.randn(
                latent_dim, num_proj, generator=generator, dtype=torch.float32,
            )
            projection = projection / projection.norm(dim=0).clamp_min(1e-8)
        self.register_buffer("fixed_projection", projection)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        if embedding.ndim != 3:
            raise ValueError("SIGReg input must have shape [T,B,D]")
        projection = self.fixed_projection
        if projection is None:
            projection = torch.randn(
                embedding.shape[-1], self.num_proj, device=embedding.device
            )
            projection = projection / projection.norm(dim=0).clamp_min(1e-8)
        elif projection.shape[0] != embedding.shape[-1]:
            raise ValueError("fixed SIGReg projection has the wrong latent dimension")
        value = (embedding @ projection).unsqueeze(-1) * self.t
        error = (
            (value.cos().mean(-3) - self.phi).square()
            + value.sin().mean(-3).square()
        )
        statistic = (error @ self.weights) * embedding.shape[-2]
        return statistic.mean()


def _public_rgb_mask(observation: torch.Tensor, color) -> torch.Tensor:
    value = torch.as_tensor(color, device=observation.device)
    if observation.dtype == torch.uint8:
        value = value.to(torch.uint8)
    elif observation.is_floating_point():
        value = value.to(observation.dtype).div(255.0)
    else:
        raise ValueError("public observation must be uint8 or normalized float")
    return observation.eq(value[None, :, None, None]).all(dim=1)


class MechanismGridPublicPositionAuxiliary(nn.Module):
    """Keep predicted latents locally identifiable from public successor RGB.

    The cell class is extracted online from the visible blue agent pixels.  It
    is never stored in a dataset or supplied to the world model or planner.
    This source-training-only decoder is discarded with the KeyDoor decoder.
    """

    loss_key = "mechanism_grid_position_auxiliary"

    def __init__(self, latent_dim: int, grid_shape: tuple[int, int]) -> None:
        super().__init__()
        if (len(grid_shape) != 2
                or any(isinstance(value, bool) or value < 1 for value in grid_shape)):
            raise ValueError("MechanismGrid auxiliary requires a positive grid shape")
        self.grid_shape = tuple(map(int, grid_shape))
        self.position = nn.Linear(latent_dim, self.grid_shape[0] * self.grid_shape[1])

    def targets(self, successor_observation: torch.Tensor) -> torch.Tensor:
        if successor_observation.ndim != 4 or tuple(
            successor_observation.shape[1:]
        ) != (3, 64, 64):
            raise ValueError("MechanismGrid auxiliary expects public RGB [B,3,64,64]")
        agent = _public_rgb_mask(successor_observation, AGENT_RGB)
        if not bool(agent.flatten(1).any(dim=1).all()):
            raise ValueError("public successor has no visible agent")
        pixel = agent.flatten(1).to(torch.float32).argmax(dim=1)
        pixel_row = torch.div(pixel, 64, rounding_mode="floor")
        pixel_column = pixel.remainder(64)
        cell_size, row_margin, column_margin = grid_raster_layout(self.grid_shape)
        row = torch.div(pixel_row - row_margin, cell_size, rounding_mode="floor")
        column = torch.div(
            pixel_column - column_margin, cell_size, rounding_mode="floor",
        )
        if not bool(
            ((0 <= row) & (row < self.grid_shape[0])
             & (0 <= column) & (column < self.grid_shape[1])).all()
        ):
            raise ValueError("visible agent lies outside the registered grid")
        return (row * self.grid_shape[1] + column).long()

    def forward(
        self,
        predicted_successor: torch.Tensor,
        successor_observation: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        loss = F.cross_entropy(
            self.position(predicted_successor), self.targets(successor_observation),
        )
        return {self.loss_key: loss}


class KeyDoorPublicStateAuxiliary(nn.Module):
    """Decode visible successor state factors from a predicted WM latent.

    Targets are extracted from the public RGB successor used by the base latent
    prediction loss.  The decoder is source-training-only and is discarded
    before distance-head training and planning.
    """

    loss_key = "keydoor_auxiliary"

    def __init__(
        self,
        latent_dim: int,
        num_keys: int,
        *,
        position_weight: float = 1.0,
        inventory_weight: float = 0.4,
        key_location_weight: float = 0.5,
    ) -> None:
        super().__init__()
        if num_keys not in (1, 2):
            raise ValueError("KeyDoor auxiliary supports one or two keys")
        weights = (position_weight, inventory_weight, key_location_weight)
        if any(weight < 0 for weight in weights) or not any(weights):
            raise ValueError("KeyDoor auxiliary weights must be nonnegative and nonzero")
        self.num_keys = num_keys
        self.position_weight = float(position_weight)
        self.inventory_weight = float(inventory_weight)
        self.key_location_weight = float(key_location_weight)
        cells = HEIGHT * WIDTH
        self.position = nn.Linear(latent_dim, cells)
        self.inventory = nn.Linear(latent_dim, 1 << num_keys)
        self.key_locations = nn.ModuleList(
            nn.Linear(latent_dim, cells + 1) for _ in range(num_keys)
        )

    @staticmethod
    def _mask(observation: torch.Tensor, color) -> torch.Tensor:
        return _public_rgb_mask(observation, color)

    def targets(
        self, successor_observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        if successor_observation.ndim != 4 or tuple(
            successor_observation.shape[1:]
        ) != (3, 64, 64):
            raise ValueError("KeyDoor auxiliary expects public RGB [B,3,64,64]")
        agent = self._mask(successor_observation, AGENT_RGB)
        if not bool(agent.flatten(1).any(dim=1).all()):
            raise ValueError("public successor has no visible agent")
        pixel = agent.flatten(1).to(torch.float32).argmax(dim=1)
        pixel_row = torch.div(pixel, 64, rounding_mode="floor")
        pixel_column = pixel.remainder(64)
        row = torch.div(
            pixel_row - IMAGE_MARGIN, CELL_SIZE, rounding_mode="floor"
        )
        column = torch.div(
            pixel_column - IMAGE_MARGIN, CELL_SIZE, rounding_mode="floor"
        )
        position = (row * WIDTH + column).long()

        inventory = torch.zeros(
            len(successor_observation), dtype=torch.long,
            device=successor_observation.device,
        )
        key_locations = []
        cells = HEIGHT * WIDTH
        playable = torch.zeros_like(agent)
        end = IMAGE_MARGIN + HEIGHT * CELL_SIZE
        playable[:, IMAGE_MARGIN:end, IMAGE_MARGIN:end] = True
        for index in range(self.num_keys):
            color_mask = self._mask(successor_observation, KEY_RGB[index])
            badge = color_mask[:, 0, 2 + index * 4]
            inventory = inventory | (badge.long() << index)
            visible = color_mask & playable
            if not bool((visible.flatten(1).any(dim=1) | badge).all()):
                raise ValueError("public successor has neither visible nor held key")
            key_pixel = visible.flatten(1).to(torch.float32).argmax(dim=1)
            key_row = torch.div(
                torch.div(key_pixel, 64, rounding_mode="floor") - IMAGE_MARGIN,
                CELL_SIZE,
                rounding_mode="floor",
            )
            key_column = torch.div(
                key_pixel.remainder(64) - IMAGE_MARGIN,
                CELL_SIZE,
                rounding_mode="floor",
            )
            key_cell = (key_row * WIDTH + key_column).long()
            key_locations.append(
                torch.where(badge, torch.full_like(key_cell, cells), key_cell)
            )

        return position, inventory, key_locations

    def forward(
        self,
        predicted_successor: torch.Tensor,
        successor_observation: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        position, inventory, key_locations = self.targets(successor_observation)
        position_loss = F.cross_entropy(self.position(predicted_successor), position)
        inventory_loss = F.cross_entropy(
            self.inventory(predicted_successor), inventory
        )
        key_location_loss = sum(
            F.cross_entropy(head(predicted_successor), target)
            for head, target in zip(
                self.key_locations, key_locations, strict=True,
            )
        )
        loss = (
            self.position_weight * position_loss
            + self.inventory_weight * inventory_loss
            + self.key_location_weight * key_location_loss
        )
        return {
            "keydoor_auxiliary": loss,
            "keydoor_position": position_loss,
            "keydoor_inventory": inventory_loss,
            "keydoor_key_location": key_location_loss,
        }


def generic_latent_world_model_loss(
    model: GenericLatentWorldModel,
    current_observation: torch.Tensor,
    action: torch.Tensor,
    next_observation: torch.Tensor,
    context_current: torch.Tensor,
    context_action: torch.Tensor,
    context_successor: torch.Tensor,
    sigreg: SIGReg,
    *,
    sigreg_weight: float = 0.09,
    prediction_target_gradient: str = "joint",
    public_state_auxiliary: nn.Module | None = None,
    public_state_auxiliary_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Registered next-latent MSE plus SIGReg objective."""
    current = model.encode(current_observation)
    context = model.encode_context(
        context_current, context_action, context_successor
    )
    target = model.encode(next_observation)
    prediction = model.predict_latent(current, action, context)
    if prediction_target_gradient not in ("joint", "stop"):
        raise ValueError("prediction target gradient must be 'joint' or 'stop'")
    prediction_target = (
        target.detach() if prediction_target_gradient == "stop" else target
    )
    prediction_loss = F.mse_loss(prediction, prediction_target)
    regularizer = sigreg(torch.stack((current, target), dim=0))
    loss = prediction_loss + float(sigreg_weight) * regularizer
    losses = {
        "loss": loss,
        "prediction": prediction_loss,
        "sigreg": regularizer,
    }
    if public_state_auxiliary is not None:
        if public_state_auxiliary_weight <= 0:
            raise ValueError("public-state auxiliary weight must be positive")
        auxiliary_losses = public_state_auxiliary(
            prediction, next_observation,
        )
        loss_key = public_state_auxiliary.loss_key
        loss = loss + float(public_state_auxiliary_weight) * auxiliary_losses[loss_key]
        losses.update(auxiliary_losses)
        losses["loss"] = loss
    return losses


def generic_latent_world_model_rollout_loss(
    model: GenericLatentWorldModel,
    current_observation: torch.Tensor,
    actions: torch.Tensor,
    next_observations: torch.Tensor,
    context_current: torch.Tensor,
    context_action: torch.Tensor,
    context_successor: torch.Tensor,
    sigreg: SIGReg,
    *,
    sigreg_weight: float = 0.09,
    rollout_discount: float = 1.0,
    prediction_target_gradient: str = "joint",
    prediction_sigreg_weight: float = 0.0,
    public_state_auxiliary: nn.Module | None = None,
    public_state_auxiliary_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Recursive multi-step next-latent MSE for a named source-only study."""
    if (next_observations.ndim != 5 or actions.ndim not in (2, 3)
            or actions.shape[:2] != next_observations.shape[:2]
            or actions.shape[1] < 2):
        raise ValueError("rollout loss requires aligned [B,H,...] transitions")
    batch, horizon = actions.shape[:2]
    current = model.encode(current_observation)
    context = model.encode_context(
        context_current, context_action, context_successor,
    )
    targets = model.encode(next_observations.flatten(0, 1)).reshape(
        batch, horizon, -1,
    )
    if prediction_target_gradient not in ("joint", "stop"):
        raise ValueError("prediction target gradient must be 'joint' or 'stop'")
    prediction_targets = (
        targets.detach() if prediction_target_gradient == "stop" else targets
    )
    latent = current
    depth_losses = []
    predictions = []
    for depth in range(horizon):
        latent = model.predict_latent(latent, actions[:, depth], context)
        predictions.append(latent)
        depth_losses.append(F.mse_loss(latent, prediction_targets[:, depth]))
    if not 0 < float(rollout_discount) <= 1:
        raise ValueError("rollout discount must be in (0,1]")
    weights = torch.tensor(
        [float(rollout_discount) ** depth for depth in range(horizon)],
        device=actions.device,
    )
    weights /= weights.sum()
    prediction_loss = (torch.stack(depth_losses) * weights).sum()
    regularizer = sigreg(torch.cat((current[:, None], targets), dim=1).transpose(0, 1))
    loss = prediction_loss + float(sigreg_weight) * regularizer
    if not 0 <= float(prediction_sigreg_weight) < 1:
        raise ValueError("prediction SIGReg weight must be in [0,1)")
    prediction_regularizer = None
    if prediction_sigreg_weight:
        prediction_regularizer = sigreg(torch.stack(predictions))
        loss = loss + float(prediction_sigreg_weight) * prediction_regularizer
    losses = {
        "loss": loss,
        "prediction": prediction_loss,
        "sigreg": regularizer,
        **{
            f"prediction_depth_{depth + 1}": value
            for depth, value in enumerate(depth_losses)
        },
    }
    if prediction_regularizer is not None:
        losses["prediction_sigreg"] = prediction_regularizer
    if public_state_auxiliary is not None:
        if public_state_auxiliary_weight <= 0:
            raise ValueError("public-state auxiliary weight must be positive")
        auxiliary_losses = public_state_auxiliary(
            torch.stack(predictions, dim=1).flatten(0, 1),
            next_observations.flatten(0, 1),
        )
        loss_key = public_state_auxiliary.loss_key
        losses.update(auxiliary_losses)
        losses["loss"] = losses["loss"] + (
            float(public_state_auxiliary_weight) * auxiliary_losses[loss_key]
        )
    return losses
