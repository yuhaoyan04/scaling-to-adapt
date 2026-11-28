"""Small, explicit checkpoint loaders shared by training and evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from world_model_icl.data import file_sha256
from world_model_icl.distance import (
    EndpointContextDistanceHead, MixtureEndpointDistanceHead,
    JointEndpointActionValueHead,
    JointActionEnergyHead, JointOrdinalActionValueHead,
    LatentL2DistanceHead, LatentTokenDistanceHead, ResidualContextDistanceHead,
    OrdinalDistanceHead, ProjectedGoalMetricHead,
    PairwiseEndpointPreferenceHead, ResidualEndpointDecisionHead,
    RolloutTreeActionHead, ScalarDistanceHead,
    GlobalDistanceFieldHead,
)
from world_model_icl.model import GenericLatentWorldModel, GenericLatentWorldModelConfig


def _canonical_joint_endpoint_state(
    state: dict[str, torch.Tensor], endpoint_reasoning_layers: int,
) -> dict[str, torch.Tensor]:
    """Read the older one-element reasoning ModuleList without changing weights."""
    if endpoint_reasoning_layers != 1 or not any(
        name.startswith("endpoint_reasoning.0.") for name in state
    ):
        return state
    return {
        name.replace("endpoint_reasoning.0.", "endpoint_reasoning.", 1)
        if name.startswith("endpoint_reasoning.0.") else name: value
        for name, value in state.items()
    }


def load_world_model(
    checkpoint: Path, device: torch.device
) -> tuple[GenericLatentWorldModel, dict]:
    manifest_path = checkpoint.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("checkpoint_sha256") != file_sha256(checkpoint):
        raise ValueError("world-model checkpoint hash mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model_config = dict(payload["config"])
    # Development pilots briefly registered these rejected branches. Additive
    # state-action query attention is the sole canonical implementation.
    for obsolete in (
        "action_fusion", "attention_query", "context_attention_layers",
    ):
        model_config.pop(obsolete, None)
    model = GenericLatentWorldModel(
        GenericLatentWorldModelConfig(**model_config)
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval().requires_grad_(False)
    return model, manifest


def save_endpoint_training_auxiliary(auxiliary, world_model_checkpoint, training, completed_steps):
    """Save an already trained decoder at the exact budget endpoint.

    This runs only after WM training and serialization, so it cannot change
    optimization, sampling, RNG consumption, or the selected WM tensors.
    """
    if (auxiliary is None or training.get('checkpoint_policy')!='budget_endpoint'
            or completed_steps!=int(training['steps'])):
        raise ValueError('auxiliary export requires the complete budget-endpoint WM')
    kind=next((name for name in ['keydoor_auxiliary','mechanism_grid_position_auxiliary']if training.get(name)),None)
    if kind is None:raise ValueError('no registered training auxiliary')
    path=Path(world_model_checkpoint).parent/'training_auxiliary.pt'
    if path.exists():raise FileExistsError(path)
    payload=dict(schema='source-training-auxiliary-v1',kind=kind,specification=training[kind],
        module_class=type(auxiliary).__name__,world_model_sha256=file_sha256(Path(world_model_checkpoint)),
        completed_steps=int(completed_steps),checkpoint_policy='budget_endpoint',
        state={name:value.detach().cpu().clone()for name,value in auxiliary.state_dict().items()},
        public_successor_RGB_targets_only=True)
    torch.save(payload,path)
    return dict(filename=path.name,sha256=file_sha256(path),world_model_sha256=payload['world_model_sha256'],
        completed_steps=int(completed_steps),kind=kind,specification=training[kind])


def load_training_auxiliary(path,world_model_checkpoint,wm_manifest,training,auxiliary):
    """Load only the decoder bound to this exact WM and registered objective."""
    path=Path(path);info=wm_manifest.get('training_auxiliary')
    if not isinstance(info,dict)or file_sha256(path)!=info.get('sha256'):
        raise ValueError('saved training auxiliary hash/manifest differs')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    kind=next((name for name in ['keydoor_auxiliary','mechanism_grid_position_auxiliary']if training.get(name)),None)
    wm_sha=file_sha256(Path(world_model_checkpoint))
    if (auxiliary is None or payload.get('schema')!='source-training-auxiliary-v1'
            or payload.get('kind')!=kind or info.get('kind')!=kind
            or payload.get('specification')!=training.get(kind) or info.get('specification')!=training.get(kind)
            or payload.get('world_model_sha256')!=wm_sha or info.get('world_model_sha256')!=wm_sha
            or payload.get('module_class')!=type(auxiliary).__name__
            or payload.get('checkpoint_policy')!='budget_endpoint'
            or training.get('checkpoint_policy')!='budget_endpoint'
            or payload.get('completed_steps')!=wm_manifest.get('completed_training_steps')
            or payload.get('completed_steps')!=wm_manifest.get('steps')
            or wm_manifest.get('checkpoint_policy')!='budget_endpoint'
            or payload.get('completed_steps')!=info.get('completed_steps')
            or payload.get('public_successor_RGB_targets_only')is not True):
        raise ValueError('saved training auxiliary belongs to another WM or objective')
    auxiliary.load_state_dict(payload['state'],strict=True)
    return auxiliary.eval().requires_grad_(False)


def load_distance_head(
    checkpoint: Path,
    world_model: GenericLatentWorldModel,
    world_model_checkpoint: Path,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    manifest_path = checkpoint.with_suffix(checkpoint.suffix + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("checkpoint_sha256") != file_sha256(checkpoint):
        raise ValueError("distance-head checkpoint hash mismatch")
    if manifest.get("world_model_sha256") != file_sha256(world_model_checkpoint):
        raise ValueError("distance head belongs to another world model")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    head_type = payload.get("head_type")
    if head_type == "global_successor_goal_distance_field_v1":
        if int(payload.get("context_dim", 0)):
            raise ValueError("strict global field must retain the two-input interface")
        head = GlobalDistanceFieldHead(
            world_model.config.latent_dim, int(payload["hidden_dim"]),
            payload["grid_shape"], float(payload["position_loss_weight"]),
        ).to(device)
        head.load_state_dict(payload["distance_head"])
    elif head_type == "latent_l2_goal_distance_v1":
        head: nn.Module = LatentL2DistanceHead().to(device)
        if payload.get("distance_head") != {}:
            raise ValueError("latent L2 baseline must not contain learned parameters")
    elif head_type == "projected_successor_goal_metric_v1":
        if int(payload.get("context_dim", 0)):
            raise ValueError("projected metric context must enter through the WM")
        head = ProjectedGoalMetricHead(
            latent_dim=world_model.config.latent_dim,
            hidden_dim=payload.get("hidden_dim"),
            hidden_layers=payload.get("hidden_layers", 1),
            successor_dim=payload.get("successor_dim"),
            successor_representation=payload.get(
                "successor_representation", "observation_latent",
            ),
        ).to(device)
        head.load_state_dict(payload["distance_head"])
    elif head_type in (
        "scalar_predicted_successor_goal_latents_v1",
        "scalar_predicted_successor_goal_context_latents_v1",
        "joint_predicted_successor_action_energies_v1",
        "joint_ordinal_successor_action_values_v1",
        "ordinal_successor_goal_value_v1",
        "endpoint_context_successor_goal_value_v1",
        "mixture_endpoint_context_successor_goal_value_v1",
        "joint_endpoint_successor_action_values_v1",
        "rollout_tree_action_policy_v1",
        "latent_token_successor_goal_value_v1",
    ):
        context_dim = int(payload.get("context_dim", 0))
        if (head_type not in (
                "joint_predicted_successor_action_energies_v1",
                "joint_ordinal_successor_action_values_v1",
                "ordinal_successor_goal_value_v1",
                "endpoint_context_successor_goal_value_v1",
                "mixture_endpoint_context_successor_goal_value_v1",
                "joint_endpoint_successor_action_values_v1",
                "rollout_tree_action_policy_v1",
                "latent_token_successor_goal_value_v1",
        )
                and (head_type.endswith("context_latents_v1"))
                != (context_dim > 0)):
            raise ValueError("distance-head type and context width disagree")
        head_class = {
            "joint_predicted_successor_action_energies_v1": JointActionEnergyHead,
            "joint_ordinal_successor_action_values_v1": JointOrdinalActionValueHead,
            "ordinal_successor_goal_value_v1": OrdinalDistanceHead,
            "endpoint_context_successor_goal_value_v1": EndpointContextDistanceHead,
            "mixture_endpoint_context_successor_goal_value_v1": MixtureEndpointDistanceHead,
            "joint_endpoint_successor_action_values_v1": JointEndpointActionValueHead,
            "rollout_tree_action_policy_v1": RolloutTreeActionHead,
            "latent_token_successor_goal_value_v1": LatentTokenDistanceHead,
        }.get(head_type, ScalarDistanceHead)
        head = head_class(
            latent_dim=world_model.config.latent_dim,
            hidden_dim=payload.get("hidden_dim"),
            hidden_layers=payload.get("hidden_layers", 1),
            pair_features=payload.get("pair_features", "concat"),
            output_activation=payload.get("output_activation", "softplus"),
            context_dim=context_dim,
            context_conditioning=payload.get(
                "context_conditioning", "mean_encoded_transition",
            ),
            context_attention_heads=payload.get(
                "context_attention_heads", world_model.config.attention_heads,
            ),
            context_attention_layers=payload.get("context_attention_layers", 1),
            context_self_attention_layers=payload.get(
                "context_self_attention_layers", 0,
            ),
            successor_dim=payload.get("successor_dim"),
            successor_representation=payload.get(
                "successor_representation", "observation_latent",
            ),
            transition_conditioning=payload.get(
                "transition_conditioning", "none",
            ),
            num_actions=payload.get("num_actions", 0),
            **({"ordinal_thresholds": int(payload["ordinal_thresholds"])}
               if head_type in (
                   "joint_ordinal_successor_action_values_v1",
                   "ordinal_successor_goal_value_v1",
               )
               else {}),
            **({"endpoint_reasoning_layers": int(payload.get(
                "endpoint_reasoning_layers", 1,
            )), "endpoint_global_context_token": bool(payload.get(
                "endpoint_global_context_token", False,
            ))} if head_type in (
                "endpoint_context_successor_goal_value_v1",
                "mixture_endpoint_context_successor_goal_value_v1",
                "joint_endpoint_successor_action_values_v1",
            )
               else {}),
            **({"candidate_action_embedding": bool(payload.get(
                "candidate_action_embedding", True,
            ))} if head_type == "joint_endpoint_successor_action_values_v1"
               else {}),
            **({"mixture_experts": int(payload.get("mixture_experts", 4))}
               if head_type
               == "mixture_endpoint_context_successor_goal_value_v1"
               else {}),
        ).to(device)
        state = payload["distance_head"]
        if head_type == "joint_endpoint_successor_action_values_v1":
            state = _canonical_joint_endpoint_state(
                state, int(payload.get("endpoint_reasoning_layers", 1)),
            )
        head.load_state_dict(state)
    elif head_type in (
        "endpoint_value_joint_decision_residual_v1",
        "endpoint_pairwise_preference_policy_v1",
    ):
        base = payload.get("residual_base_head")
        if (not isinstance(base, dict)
                or base.get("head_type")
                != "endpoint_context_successor_goal_value_v1"):
            raise ValueError(
                "residual decision checkpoint requires an endpoint base"
            )
        base_head = EndpointContextDistanceHead(
            world_model.config.latent_dim,
            base.get("hidden_dim"), base.get("hidden_layers", 1),
            base.get("pair_features", "concat"),
            base.get("output_activation", "softplus"),
            int(base.get("context_dim", 0)),
            base.get(
                "context_conditioning", "successor_goal_cross_attention",
            ),
            base.get(
                "context_attention_heads", world_model.config.attention_heads,
            ),
            base.get("context_attention_layers", 1),
            base.get("context_self_attention_layers", 0),
            base.get("endpoint_reasoning_layers", 1),
            base.get("endpoint_global_context_token", False),
            successor_dim=base.get("successor_dim"),
            successor_representation=base.get(
                "successor_representation", "observation_latent",
            ),
            transition_conditioning=base.get(
                "transition_conditioning", "current_latent",
            ),
            num_actions=base.get("num_actions", 0),
        ).to(device)
        base_head.load_state_dict(base["distance_head"])
        context_dim = int(payload.get("context_dim", 0))
        head = (
            ResidualEndpointDecisionHead(
            base_head, world_model.config.latent_dim,
            payload.get("hidden_dim"), payload.get("hidden_layers", 1),
            payload.get("pair_features", "concat"), context_dim,
            payload.get(
                "context_conditioning", "successor_goal_cross_attention",
            ),
            payload.get(
                "context_attention_heads", world_model.config.attention_heads,
            ),
            payload.get("context_attention_layers", 1),
            payload.get("context_self_attention_layers", 0),
            payload.get("endpoint_reasoning_layers", 1),
            payload.get("endpoint_global_context_token", False),
            payload.get("num_actions", world_model.config.num_actions),
            payload.get("uncertainty_gate_power", 0.0),
            payload.get("advantage_bound", 0.0),
            payload.get("candidate_action_embedding", True),
            payload.get("reuse_base_features", False),
            payload.get("residual_rollout_depth", 0),
            )
            if head_type == "endpoint_value_joint_decision_residual_v1" else
            PairwiseEndpointPreferenceHead(
                base_head, world_model.config.latent_dim,
                payload.get("hidden_dim"),
                payload.get("num_actions", world_model.config.num_actions),
            )
        ).to(device)
        head.load_state_dict(payload["distance_head"])
    elif head_type == "scalar_geometric_base_context_residual_v1":
        base = payload.get("residual_base_head")
        if not isinstance(base, dict) or int(base.get("context_dim", 0)):
            raise ValueError("residual checkpoint requires a context-free base head")
        base_head = ScalarDistanceHead(
            world_model.config.latent_dim,
            base.get("hidden_dim"), base.get("hidden_layers", 1),
            base.get("pair_features", "concat"),
            base.get("output_activation", "softplus"),
        ).to(device)
        base_head.load_state_dict(base["distance_head"])
        context_dim = int(payload.get("context_dim", 0))
        head = ResidualContextDistanceHead(
            base_head, world_model.config.latent_dim,
            payload.get("hidden_dim"), payload.get("hidden_layers", 1),
            payload.get("pair_features", "concat_abs_product"),
            context_dim,
            payload.get(
                "context_conditioning", "successor_goal_cross_attention",
            ),
            payload.get(
                "context_attention_heads", world_model.config.attention_heads,
            ),
        ).to(device)
        head.load_state_dict(payload["distance_head"])
    else:
        raise ValueError("distance head uses an unregistered target definition")
    head.eval().requires_grad_(False)
    return head, manifest


def validate_head_source_identity(config,head_manifest,model_manifest):
    """Accept a metadata alias only for identical weights and complete WM settings.

    load_distance_head has already checked the actual checkpoint bytes. A
    head-only study may preserve those exact bytes under its own study name;
    data/model/training scope must also be identical before accepting it.
    """
    from world_model_icl.data import world_model_setting_sha256
    actual=model_manifest.get('experiment_id','M0')
    registered=head_manifest.get('world_model_experiment_id',actual)
    if registered==actual:return
    if (not model_manifest.get('checkpoint_sha256') or
            head_manifest.get('world_model_sha256')!=model_manifest['checkpoint_sha256'] or
            world_model_setting_sha256(config,registered)!=world_model_setting_sha256(config,actual)):
        raise ValueError('distance head was registered for another world model')
