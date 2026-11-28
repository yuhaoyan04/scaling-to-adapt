"""Minimal implementation of context-conditioned world-model planning."""

from world_model_icl.distance import (
    JointActionEnergyHead, JointOrdinalActionValueHead,
    LatentL2DistanceHead, ResidualContextDistanceHead,
    MixtureEndpointDistanceHead,
    PairwiseEndpointPreferenceHead, ProjectedGoalMetricHead,
    ResidualEndpointDecisionHead,
    RolloutTreeActionHead, ScalarDistanceHead,
    action_value_distribution_loss, binary_distance_loss,
    multi_optimal_action_energy_loss, scalar_distance_loss,
)
from world_model_icl.model import (
    GenericLatentWorldModel,
    GenericLatentWorldModelConfig,
)
from world_model_icl.objective import (
    KeyDoorPublicStateAuxiliary, MechanismGridPublicPositionAuxiliary,
    SIGReg,
    generic_latent_world_model_loss, generic_latent_world_model_rollout_loss,
)
from world_model_icl.planner import (
    BeamPlan, CEMPlan, ContinuousCEMPlan,
    discrete_beam_rollout_evaluations, select_action_by_distance_beam,
    select_action_by_distance_cem,
    select_continuous_action_by_distance_cem,
)

__all__ = [
    "BeamPlan",
    "CEMPlan",
    "ContinuousCEMPlan",
    "discrete_beam_rollout_evaluations",
    "ScalarDistanceHead",
    "RolloutTreeActionHead",
    "JointActionEnergyHead",
    "JointOrdinalActionValueHead",
    "ResidualContextDistanceHead",
    "MixtureEndpointDistanceHead",
    "ResidualEndpointDecisionHead",
    "PairwiseEndpointPreferenceHead",
    "LatentL2DistanceHead",
    "ProjectedGoalMetricHead",
    "GenericLatentWorldModel",
    "GenericLatentWorldModelConfig",
    "KeyDoorPublicStateAuxiliary",
    "MechanismGridPublicPositionAuxiliary",
    "SIGReg",
    "scalar_distance_loss",
    "binary_distance_loss",
    "action_value_distribution_loss",
    "multi_optimal_action_energy_loss",
    "generic_latent_world_model_loss",
    "generic_latent_world_model_rollout_loss",
    "select_action_by_distance_beam",
    "select_action_by_distance_cem",
    "select_continuous_action_by_distance_cem",
]
