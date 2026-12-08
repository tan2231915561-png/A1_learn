from __future__ import annotations

from pathlib import Path

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class GogoDreamWaQActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "DreamWaQActorCritic"
    history_length: int = 5
    history_includes_current: bool = False
    current_obs_dim: int = 45
    velocity_dim: int = 3
    context_dim: int = 16
    history_obs_group: str = "policy"
    actor_conditioning_group: str | None = None
    critic_velocity_slice: tuple[int, int] = (45, 48)
    velocity_target_group: str | None = None
    reconstruction_target_group: str | None = None
    actor_obs_term_dims: list[int] = [3, 3, 3, 12, 12, 12]
    actor_cenet_mode: str = "deterministic"
    cenet_sample_velocity: bool = False
    detach_cenet_for_actor: bool = False
    min_action_std: float = 0.10
    max_action_std: float = 2.0
    cenet_encoder_hidden_dims: list[int] = [128, 64]
    cenet_decoder_hidden_dims: list[int] = [64, 128]
    velocity_target_normalization: bool = False


@configclass
class GogoDreamWaQPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "DreamWaQPPO"
    min_learning_rate: float = 1.0e-5
    max_learning_rate: float = 1.0e-2
    cenet_estimation_coef: float = 1.0
    cenet_reconstruction_coef: float = 1.0
    cenet_learning_rate: float = 1.0e-3
    cenet_kl_beta: float = 1.0
    cenet_reconstruction_target: str = "next"
    adaboot: bool = True
    adaboot_reward_buffer_size: int = 256
    adaboot_min_probability: float = 0.0
    adaboot_max_probability: float = 1.0


@configclass
class GogoDreamWaQAMPAlgorithmCfg(GogoDreamWaQPPOAlgorithmCfg):
    """参考 IsaacGym 的 AMP 参数；CENet 仍使用独立 optimizer。"""

    class_name: str = "DreamWaQAMPPPO"
    amp_enabled: bool = True
    amp_manifest_path: str = str(
        Path(__file__).resolve().parents[3]
        / "data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343/manifest.json"
    )
    amp_reward_coef: float = 2.0
    amp_discriminator_hidden_dims: list[int] = [1024, 512]
    amp_discriminator_lr: float | None = None
    amp_replay_buffer_size: int = 1_000_000
    amp_batch_size: int = 24576
    amp_gradient_penalty_coef: float = 10.0
    amp_instance_noise_std: float = 0.0
    # A1 policy/control period: sim.dt=0.002 * decimation=10 = 0.02 s.
    amp_time_step: float = 0.02
    amp_task_reward_lerp: float = 0.3
    amp_reward_mode: str = "lerp"
    # Independent coefficients used only by DreamWaQ's weighted reward mode.
    amp_task_reward_weight: float = 1.0
    amp_style_reward_weight: float = 1.0


@configclass
class GogoA1FlatStudentPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 50
    experiment_name = "gogo_a1_flat_student_elegant_trot"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.6,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[128, 128, 128],
        critic_hidden_dims=[128, 128, 128],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
@configclass
class GogoA1DreamWaQPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    # Match the reference legged-gym contract: clip before env.step(), then
    # expose the same clipped action through last_action observations.
    clip_actions = 100.0
    experiment_name = "gogo_a1_dreamwaq_rough_v0"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=0.6,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        critic_velocity_slice=(45, 48),
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
    )
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        adaboot=True,
    )


@configclass
class GogoA1DreamWaQWarmupPPORunnerCfg(GogoA1DreamWaQPPORunnerCfg):
    max_iterations = 600
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_warmup_v0"
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=0.45,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        critic_velocity_slice=(45, 48),
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
    )
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=0.5,
        cenet_kl_beta=0.05,
        adaboot=True,
    )


@configclass
class GogoA1DreamWaQForwardPPORunnerCfg(GogoA1DreamWaQWarmupPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_forward_v0"
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=0.65,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        critic_velocity_slice=(45, 48),
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
    )
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.012,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=0.5,
        cenet_kl_beta=0.05,
        adaboot=True,
    )


@configclass
class GogoA1DreamWaQMidRoughPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_midrough_v0"


@configclass
class GogoA1DreamWaQHardRoughPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_hardrough_v0"


@configclass
class GogoA1DreamWaQRoughGeoPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_v0"


@configclass
class GogoA1DreamWaQRoughGeoHardPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_hard_v0"


@configclass
class GogoA1DreamWaQRoughGeoMidHighPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_midhigh_v0"


@configclass
class GogoA1DreamWaQRoughGeoMidLowPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_midlow_v0"


@configclass
class GogoA1DreamWaQRoughGeoMidPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_mid_v0"


@configclass
class GogoA1DreamWaQRoughGeoDownStairsPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_downstairs_v0"


@configclass
class GogoA1DreamWaQRoughGeoDownStairsSlowPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_downstairs_slow_v0"


@configclass
class GogoA1DreamWaQRoughGeoDownStairsMidGeomPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_downstairs_midgeom_v0"


@configclass
class GogoA1DreamWaQRoughGeoInvStairsMixPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_invstairs_mix_v0"


@configclass
class GogoA1DreamWaQRoughGeoTableIHeightPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_tablei_height_v0"


@configclass
class GogoA1DreamWaQRoughGeoTableIHeightA1TargetPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_tablei_height_a1target_v0"


@configclass
class GogoA1DreamWaQRoughGeoPositiveRewardPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_positive_reward_v0"


@configclass
class GogoA1DreamWaQRoughGeoPositiveRewardA1HeightPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_positive_reward_a1height_v0"


@configclass
class GogoA1DreamWaQRoughGeoPublicTerrainLevel3PPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_publicterrain_l3_v0"


@configclass
class GogoA1DreamWaQRoughGeoPublicTerrainLevel5PPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_publicterrain_l5_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg(GogoA1DreamWaQPPORunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 50
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_v0"
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        critic_velocity_slice=(45, 48),
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
    )
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        adaboot=True,
    )


@configclass
class GogoA1DreamWaQFromScratchPaperLikeStage0PPORunnerCfg(GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_stage0_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeStage1PPORunnerCfg(GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_stage1_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeStage3PPORunnerCfg(GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_stage3_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeStage5PPORunnerCfg(GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_stage5_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStatePPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateStage0PPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20PPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateStage0A1PD20PPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateStage0A1PD20DofLimitPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_doflimit_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicReconPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_publicrecon_v0"
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        cenet_reconstruction_target="current",
        adaboot=True,
    )


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicSamplePPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_publicsample_v0"
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=0.6,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        critic_velocity_slice=(45, 48),
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
        actor_cenet_mode="sample",
    )


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicCENetPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_publiccenet_v0"
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        critic_velocity_slice=(45, 48),
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
        actor_cenet_mode="sample",
        cenet_sample_velocity=True,
    )
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        cenet_reconstruction_target="current",
        adaboot=True,
    )


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicCENetNoAdaBootPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicCENetPPORunnerCfg
):
    experiment_name = (
        "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_"
        "publiccenet_noadaboot_v0"
    )
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        cenet_reconstruction_target="current",
        adaboot=False,
    )


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsUpBiasPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_upbias_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsLowUpPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_lowup_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateStage0A1PD20DofLimitHfStairsPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg
):
    experiment_name = "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_doflimit_hfstairs_v0"


@configclass
class GogoA1DreamWaQFromScratchPaperLikeFullStateStage0A1PD20DofLimitHfStairsPublicCENetNoAdaBootPPORunnerCfg(
    GogoA1DreamWaQFromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicCENetNoAdaBootPPORunnerCfg
):
    experiment_name = (
        "gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_doflimit_hfstairs_"
        "publiccenet_noadaboot_v0"
    )


@configclass
class GogoA1DreamWaQRoughGeoTableIFootClearancePPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_tablei_footclear_v0"


@configclass
class GogoA1DreamWaQRoughGeoTableIFullPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_tablei_full_v0"


@configclass
class GogoA1DreamWaQRoughGeoTableIHeightInvStairsMixPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_roughgeo_tablei_height_invstairs_mix_v0"


@configclass
class GogoA1DreamWaQFlatStartPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_a1_dreamwaq_flat_start_v0"
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=0.6,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        critic_velocity_slice=(45, 48),
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
    )
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=0.25,
        cenet_kl_beta=0.02,
        adaboot=True,
    )


@configclass
class GogoA1PaceDreamWaQFlatStartPPORunnerCfg(GogoA1DreamWaQFlatStartPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_flat_start_v0"


@configclass
class GogoA1PaceDreamWaQFlatStartOnlineRMSPPORunnerCfg(GogoA1PaceDreamWaQFlatStartPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_flat_start_online_rms_v0"

    def __post_init__(self) -> None:
        self.policy.actor_obs_normalization = True
        self.policy.critic_obs_normalization = True
        self.policy.velocity_target_normalization = True


@configclass
class GogoA1PaceDreamWaQFlatStartOnlineRMSDetachedPPORunnerCfg(
    GogoA1PaceDreamWaQFlatStartOnlineRMSPPORunnerCfg
):
    experiment_name = "gogo_a1_pace_dreamwaq_flat_start_online_rms_detached_v0"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.policy.detach_cenet_for_actor = True


@configclass
class GogoA1PaceDreamWaQMinimalPPORunnerCfg(
    GogoA1PaceDreamWaQFlatStartOnlineRMSDetachedPPORunnerCfg
):
    """最小奖励、OnlineRMS、CENet actor 路径断梯度的从头训练 runner。"""

    experiment_name = "gogo_a1_pace_dreamwaq_minimal_from_scratch_v0"
    max_iterations = 500
    save_interval = 25


@configclass
class GogoA1PaceDreamWaQMinimalFullSpeedPPORunnerCfg(GogoA1PaceDreamWaQMinimalPPORunnerCfg):
    """只改变命令范围的 FullSpeed 续训实验。"""

    experiment_name = "gogo_a1_pace_dreamwaq_minimal_full_speed_v0"


@configclass
class GogoA1PaceDreamWaQMinimalFullSpeedJointPowerPPORunnerCfg(
    GogoA1PaceDreamWaQMinimalFullSpeedPPORunnerCfg
):
    """FullSpeed joint-power A/B 治疗组 runner。"""

    experiment_name = "gogo_a1_pace_dreamwaq_minimal_full_speed_joint_power_v0"


@configclass
class GogoA1PaceDreamWaQPaperRewardsFullSpeedPPORunnerCfg(GogoA1PaceDreamWaQMinimalFullSpeedPPORunnerCfg):
    """PaperRewards FullSpeed 随机初始化训练 runner。"""

    experiment_name = "gogo_a1_pace_dreamwaq_paper_rewards_full_speed_v0"
    max_iterations = 1000


@configclass
class GogoA1PaceDreamWaQPaperRewardsMixedTerrainPPORunnerCfg(
    GogoA1PaceDreamWaQPaperRewardsFullSpeedPPORunnerCfg
):
    """只改变实验目录和训练时长的混合地形 runner。"""

    experiment_name = "gogo_a1_pace_dreamwaq_paper_rewards_mixed_terrain_v0"
    max_iterations = 500


@configclass
class GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PPORunnerCfg(
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainPPORunnerCfg
):
    """从 model_299 接入混合地形、初始等级 0～3 的兼容 runner。"""

    # CENet 使用独立 Adam；自定义 runner 才能在断点中保存/恢复其状态。
    class_name = "DreamWaQOnPolicyRunner"
    experiment_name = "gogo_a1_pace_dreamwaq_paper_rewards_mixed_terrain_init_level3_v0"
    max_iterations = 500
    save_interval = 25


@configclass
class GogoA1PaceDreamWaQAMPRunnerCfg(GogoA1PaceDreamWaQPaperRewardsMixedTerrainPPORunnerCfg):
    """参考 IsaacGym 的 DreamWaQ + AMP 联合训练 runner。"""

    class_name = "DreamWaQAMPOnPolicyRunner"
    experiment_name = "gogo_a1_pace_dreamwaq_amp_v0"
    max_iterations = 20_000
    save_interval = 500
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=1.0,
        min_action_std=0.10,
        max_action_std=2.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        velocity_target_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        # Reference observation group 展开为 6 帧：CENet 使用前 5 帧，Actor
        # 将第 6 帧作为当前观测。
        history_length=5,
        history_includes_current=True,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        velocity_target_group="velocity_target",
        critic_velocity_slice=None,
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
        actor_cenet_mode="deterministic",
        cenet_sample_velocity=False,
        detach_cenet_for_actor=True,
    )
    algorithm = GogoDreamWaQAMPAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        cenet_reconstruction_target="current",
        adaboot=False,
        amp_reward_coef=0.5,
    )

    def __post_init__(self) -> None:
        # 父类包含旧的 OnlineRMS 设置；这里在最后一道配置钩子中覆盖，
        # 保证训练 checkpoint 的网络结构与 AMP-Play 完全一致。
        super().__post_init__()
        self.policy.init_noise_std = 1.0
        self.policy.actor_obs_normalization = False
        self.policy.critic_obs_normalization = False
        self.policy.velocity_target_normalization = False
        self.policy.cenet_decoder_hidden_dims = [128, 128]
        self.policy.history_length = 5
        self.policy.history_includes_current = True
        self.policy.velocity_target_group = "velocity_target"
        self.policy.critic_velocity_slice = None
        self.policy.detach_cenet_for_actor = True
        self.algorithm.adaboot = False


@configclass
class GogoA1PaceDreamWaQAMPContinuationRunnerCfg(
    GogoA1PaceDreamWaQPaperRewardsMixedTerrainInitLevel3PPORunnerCfg
):
    """默认 A1 AMP 训练：复用已有 MixedTerrain DreamWaQ 网络作为起点。"""

    class_name = "DreamWaQAMPOnPolicyRunner"
    experiment_name = "gogo_a1_pace_dreamwaq_amp_continuation_v0"
    max_iterations = 20_000
    save_interval = 500
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=1.0,
        min_action_std=0.10,
        max_action_std=2.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        velocity_target_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        history_includes_current=True,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        reconstruction_target_group="cenet_target",
        critic_velocity_slice=(45, 48),
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
        actor_cenet_mode="deterministic",
        cenet_sample_velocity=False,
        cenet_decoder_hidden_dims=[64, 128],
        detach_cenet_for_actor=True,
    )
    algorithm = GogoDreamWaQAMPAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        cenet_learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        cenet_reconstruction_target="current",
        adaboot=False,
        amp_reward_coef=2.0,
        # Lerp semantics: task=0.1, AMP=0.9.
        amp_task_reward_lerp=0.1,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.policy.init_noise_std = 1.0
        self.policy.actor_obs_normalization = True
        self.policy.critic_obs_normalization = True
        self.policy.velocity_target_normalization = True
        self.policy.history_length = 5
        self.policy.history_includes_current = True
        self.policy.reconstruction_target_group = "cenet_target"
        self.policy.critic_velocity_slice = (45, 48)
        self.policy.velocity_target_group = None
        self.policy.cenet_decoder_hidden_dims = [64, 128]
        self.policy.detach_cenet_for_actor = True
        self.algorithm.adaboot = False
        self.algorithm.amp_reward_coef = 2.0
        self.algorithm.amp_task_reward_lerp = 0.1


@configclass
class GogoA1PaceDreamWaQAMPReferenceParityRunnerCfg(
    GogoA1PaceDreamWaQAMPContinuationRunnerCfg
):
    """Continuation-compatible runner with the reference-parity AMP contract."""

    experiment_name = "gogo_a1_pace_dreamwaq_amp_reference_parity_v0"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.amp_reward_coef = 2.0
        self.algorithm.amp_task_reward_lerp = 0.1
        self.algorithm.amp_reward_mode = "lerp"


@configclass
class GogoA1PaceDreamWaQReferencePPORunnerCfg(GogoA1PaceDreamWaQPaperRewardsMixedTerrainPPORunnerCfg):
    """稳定起点：低探索噪声、确定性 CENet，并逐步启用真实速度引导。"""

    class_name = "DreamWaQOnPolicyRunner"
    experiment_name = "gogo_a1_pace_dreamwaq_reference_v0"
    max_iterations = 20_000
    save_interval = 500
    policy = GogoDreamWaQActorCriticCfg(
        init_noise_std=0.6,
        min_action_std=0.10,
        max_action_std=2.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        velocity_target_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        history_length=5,
        history_includes_current=True,
        current_obs_dim=45,
        velocity_dim=3,
        context_dim=16,
        history_obs_group="policy",
        velocity_target_group="velocity_target",
        critic_velocity_slice=None,
        actor_obs_term_dims=[3, 3, 3, 12, 12, 12],
        actor_cenet_mode="deterministic",
        cenet_sample_velocity=False,
        cenet_decoder_hidden_dims=[128, 128],
        detach_cenet_for_actor=True,
    )
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        cenet_learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        cenet_reconstruction_target="current",
        adaboot=True,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        # Re-assert Reference's contract after parent post-init hooks.
        self.policy.init_noise_std = 0.6
        self.policy.actor_cenet_mode = "deterministic"
        self.policy.cenet_sample_velocity = False
        self.policy.detach_cenet_for_actor = True
        self.policy.actor_obs_normalization = False
        self.policy.critic_obs_normalization = False
        self.policy.velocity_target_normalization = False
        self.algorithm.adaboot = True


@configclass
class GogoA1PaceDreamWaQAMPPlayRunnerCfg(GogoA1PaceDreamWaQAMPRunnerCfg):
    """AMP checkpoint 的纯 DreamWaQ 推理配置，不加载专家数据或判别器。"""

    class_name = "DreamWaQOnPolicyRunner"
    experiment_name = "gogo_a1_pace_dreamwaq_amp_play_v0"
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        cenet_learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        cenet_reconstruction_target="current",
        adaboot=False,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.adaboot = False


@configclass
class GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg(
    GogoA1PaceDreamWaQAMPContinuationRunnerCfg
):
    """Continuation AMP checkpoint 的纯 DreamWaQ 推理 runner。"""

    class_name = "DreamWaQOnPolicyRunner"
    experiment_name = "gogo_a1_pace_dreamwaq_amp_continuation_play_v0"
    algorithm = GogoDreamWaQPPOAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        cenet_learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        cenet_estimation_coef=1.0,
        cenet_reconstruction_coef=1.0,
        cenet_kl_beta=1.0,
        cenet_reconstruction_target="current",
        adaboot=False,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.adaboot = False


@configclass
class GogoA1PaceDreamWaQReferenceTaskWeightedPPORunnerCfg(GogoA1PaceDreamWaQReferencePPORunnerCfg):
    """A/B 组：提高速度和姿态权重的短期验证 runner。"""

    experiment_name = "gogo_a1_pace_dreamwaq_reference_task_weighted_v0"
    max_iterations = 100
    save_interval = 25


@configclass
class GogoA1PaceDreamWaQReferenceVelocityWeightedPPORunnerCfg(GogoA1PaceDreamWaQReferencePPORunnerCfg):
    """只提高速度跟踪奖励的单变量 A/B runner。"""

    experiment_name = "gogo_a1_pace_dreamwaq_reference_velocity_weighted_v0"
    max_iterations = 100
    save_interval = 25


@configclass
class GogoA1PaceDreamWaQReferenceInit0PPORunnerCfg(GogoA1PaceDreamWaQReferencePPORunnerCfg):
    """最低初始地形等级的严格 Reference 诊断 runner。"""

    experiment_name = "gogo_a1_pace_dreamwaq_reference_init0_v0"
    max_iterations = 500
    save_interval = 25


@configclass
class GogoA1PaceDreamWaQFlatStartFixedScalePPORunnerCfg(GogoA1PaceDreamWaQFlatStartPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_flat_start_fixed_scale_v0"

    def __post_init__(self) -> None:
        self.policy.actor_obs_normalization = False
        self.policy.critic_obs_normalization = False
        self.policy.velocity_target_normalization = False


@configclass
class GogoA1PaceDreamWaQForwardPPORunnerCfg(GogoA1DreamWaQForwardPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_forward_v0"


@configclass
class GogoA1PaceDreamWaQMidRoughPPORunnerCfg(GogoA1DreamWaQMidRoughPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_midrough_v0"


@configclass
class GogoA1PaceDreamWaQRoughGeoPPORunnerCfg(GogoA1DreamWaQRoughGeoPPORunnerCfg):
    experiment_name = "gogo_a1_pace_dreamwaq_roughgeo_v0"


@configclass
class GogoA1FlatFastElegantPPORunnerCfg(GogoA1FlatStudentPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 5000
    experiment_name = "gogo_a1_flat_fast_elegant_v1"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.6,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )


@configclass
class GogoA1FlatFastRobustPPORunnerCfg(GogoA1FlatFastElegantPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 1600
    save_interval = 25
    experiment_name = "gogo_a1_flat_fast_elegant_v1"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.45,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.16,
        entropy_coef=0.004,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.006,
        max_grad_norm=0.8,
    )


@configclass
class GogoA1PaceFlatRobustPPORunnerCfg(GogoA1FlatFastRobustPPORunnerCfg):
    max_iterations = 1600
    save_interval = 25
    experiment_name = "gogo_a1_pace_flat_robust_v0"


@configclass
class GogoA1PacePaperFlatPPORunnerCfg(GogoA1FlatFastRobustPPORunnerCfg):
    max_iterations = 2400
    save_interval = 25
    experiment_name = "gogo_a1_pace_paper_flat_v0"


@configclass
class GogoA1PacePaperFlatSpeedPPORunnerCfg(GogoA1PacePaperFlatPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 900
    save_interval = 25
    experiment_name = "gogo_a1_pace_paper_flat_speed_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.28,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.14,
        entropy_coef=0.0025,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.2e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.004,
        max_grad_norm=0.75,
    )


@configclass
class GogoA1PacePaperFlatSpeedImpactPPORunnerCfg(GogoA1PacePaperFlatSpeedPPORunnerCfg):
    max_iterations = 600
    save_interval = 25
    experiment_name = "gogo_a1_pace_paper_flat_speed_impact_v0"


@configclass
class GogoDogServoFlatFastElegantPPORunnerCfg(GogoA1FlatFastElegantPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 5000
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_fast_elegant_v1"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.36,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.16,
        entropy_coef=0.0035,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.5e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.008,
        max_grad_norm=0.8,
    )


@configclass
class GogoDogServoFlatMLPPPORunnerCfg(GogoDogServoFlatFastElegantPPORunnerCfg):
    """Backward-compatible alias for the flat fast/elegant servo-dog MLP runner."""


@configclass
class GogoDogServoFlatFastAgilePPORunnerCfg(GogoDogServoFlatFastElegantPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 5000
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_fast_agile_v2"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.30,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.16,
        entropy_coef=0.0030,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.5e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.008,
        max_grad_norm=0.8,
    )


@configclass
class GogoDogServoFlatForwardWarmupPPORunnerCfg(GogoDogServoFlatFastElegantPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 2500
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_forward_warmup_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.48,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.18,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=0.9,
    )


@configclass
class GogoDogServoFlatStableStepPPORunnerCfg(GogoDogServoFlatForwardWarmupPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 1200
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_stable_step_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.18,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.14,
        entropy_coef=0.0020,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.006,
        max_grad_norm=0.75,
    )


@configclass
class GogoDogServoFlatTorqueSafePPORunnerCfg(GogoDogServoFlatStableStepPPORunnerCfg):
    max_iterations = 1000
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_torque_safe_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.08,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.10,
        entropy_coef=0.0008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.004,
        max_grad_norm=0.60,
    )


@configclass
class GogoDogServoFlatTorqueSafeStage2PPORunnerCfg(GogoDogServoFlatTorqueSafePPORunnerCfg):
    max_iterations = 600
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_torque_safe_stage2_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.05,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.0003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=7.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.003,
        max_grad_norm=0.50,
    )


@configclass
class GogoDogServoFlatTorqueSafeStage3PPORunnerCfg(GogoDogServoFlatTorqueSafeStage2PPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_torque_safe_stage3_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.04,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.07,
        entropy_coef=0.0002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0025,
        max_grad_norm=0.45,
    )


@configclass
class GogoDogServoFlatHardwareLimitOneKgPPORunnerCfg(GogoDogServoFlatTorqueSafeStage2PPORunnerCfg):
    max_iterations = 700
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_hardware_limit_1kg_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.045,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.07,
        entropy_coef=0.00025,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=6.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0025,
        max_grad_norm=0.45,
    )


@configclass
class GogoDogServoFlatHardwareLimitOneKgStageAPPORunnerCfg(GogoDogServoFlatHardwareLimitOneKgPPORunnerCfg):
    max_iterations = 500
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_hardware_limit_1kg_stage_a_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.035,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.06,
        entropy_coef=0.00012,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=4.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0020,
        max_grad_norm=0.40,
    )


@configclass
class GogoDogServoFlatBackYawLiftPPORunnerCfg(GogoDogServoFlatFastElegantPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 1400
    save_interval = 25
    experiment_name = "gogo_dog_servo_flat_backyaw_lift_v1"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.12,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.13,
        entropy_coef=0.0012,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=4.5e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0028,
        max_grad_norm=0.65,
    )


@configclass
class GogoA1StairClimbPPORunnerCfg(GogoA1FlatStudentPPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 8000
    save_interval = 50
    experiment_name = "gogo_a1_stair_climb_v0"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.35,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=7.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class GogoA1StairApproachPPORunnerCfg(GogoA1FlatFastElegantPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 1600
    save_interval = 25
    experiment_name = "gogo_a1_stair_approach_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.28,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.18,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.006,
        max_grad_norm=0.8,
    )


@configclass
class GogoA1StairApproachGoalPPORunnerCfg(GogoA1StairApproachPPORunnerCfg):
    max_iterations = 1800
    save_interval = 25
    experiment_name = "gogo_a1_stair_approach_goal_v0"


@configclass
class GogoA1StairBridgePPORunnerCfg(GogoA1StairClimbPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 3000
    save_interval = 25
    experiment_name = "gogo_a1_stair_bridge_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.22,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.008,
        max_grad_norm=1.0,
    )


@configclass
class GogoA1StairBridgeX058ToX070RealPPORunnerCfg(GogoA1StairBridgePPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 2200
    save_interval = 10
    experiment_name = "gogo_a1_stair_bridge_x058_to_x070_real_v47"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.08,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.10,
        entropy_coef=0.0012,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=8.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0015,
        max_grad_norm=0.55,
    )


@configclass
class GogoA1StairBridgeX058ToX068CenteredPPORunnerCfg(GogoA1StairBridgeX058ToX070RealPPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_bridge_x058_to_x068_centered_v49"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.07,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.10,
        entropy_coef=0.0010,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=6.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0012,
        max_grad_norm=0.50,
    )


@configclass
class GogoA1StairFinisherX070PPORunnerCfg(GogoA1StairClimbPPORunnerCfg):
    num_steps_per_env = 32
    max_iterations = 1800
    save_interval = 25
    experiment_name = "gogo_a1_stair_finisher_x070_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.16,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.16,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.004,
        max_grad_norm=0.8,
    )


@configclass
class GogoA1StairFinisherX070MediumResetActionPPORunnerCfg(GogoA1StairFinisherX070PPORunnerCfg):
    max_iterations = 1400
    save_interval = 25
    experiment_name = "gogo_a1_stair_finisher_x070_medium_resetaction_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.12,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.14,
        entropy_coef=0.0015,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.003,
        max_grad_norm=0.7,
    )


@configclass
class GogoA1StairFinisherX068CenteredResetActionPPORunnerCfg(GogoA1StairFinisherX070PPORunnerCfg):
    max_iterations = 1500
    save_interval = 25
    experiment_name = "gogo_a1_stair_finisher_x068_centered_resetaction_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.12,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.14,
        entropy_coef=0.0015,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.003,
        max_grad_norm=0.7,
    )


@configclass
class GogoA1StairClimbMixedApproachX068PPORunnerCfg(GogoA1StairClimbPPORunnerCfg):
    max_iterations = 1200
    save_interval = 25
    experiment_name = "gogo_a1_stair_climb_mixed_approach_x068_v0"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.10,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.12,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=6.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.002,
        max_grad_norm=0.6,
    )


@configclass
class GogoA1StairClimbMixedApproachX068YawPPORunnerCfg(GogoA1StairClimbMixedApproachX068PPORunnerCfg):
    max_iterations = 1200
    save_interval = 25
    experiment_name = "gogo_a1_stair_climb_mixed_approach_x068_yaw_v36"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.07,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.10,
        entropy_coef=0.0007,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0012,
        max_grad_norm=0.5,
    )


@configclass
class GogoA1StairClimbCurriculumX068PPORunnerCfg(GogoA1StairClimbMixedApproachX068YawPPORunnerCfg):
    max_iterations = 2000
    save_interval = 25
    experiment_name = "gogo_a1_stair_climb_curriculum_x068_v37"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.08,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.11,
        entropy_coef=0.0008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=4.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0015,
        max_grad_norm=0.55,
    )


@configclass
class GogoA1StairClimbRandomLowMidX068PPORunnerCfg(GogoA1StairClimbMixedApproachX068YawPPORunnerCfg):
    max_iterations = 1600
    save_interval = 25
    experiment_name = "gogo_a1_stair_climb_random_lowmid_x068_v38"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.06,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.09,
        entropy_coef=0.0005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.5e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.001,
        max_grad_norm=0.5,
    )


@configclass
class GogoA1StairClimbLowStepStableX068PPORunnerCfg(GogoA1StairClimbMixedApproachX068YawPPORunnerCfg):
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_lowstep_stable_x068_v39"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.05,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.00035,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0008,
        max_grad_norm=0.45,
    )


@configclass
class GogoA1StairClimbSwitchNearLowX068PPORunnerCfg(GogoA1StairClimbMixedApproachX068YawPPORunnerCfg):
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_switch_near_low_x068_v40"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.06,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.09,
        entropy_coef=0.00055,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.001,
        max_grad_norm=0.5,
    )


@configclass
class GogoA1StairClimbNearFinisherLowX068PPORunnerCfg(GogoA1StairClimbSwitchNearLowX068PPORunnerCfg):
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_near_finisher_low_x068_v41"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.05,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.00035,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0008,
        max_grad_norm=0.45,
    )


@configclass
class GogoA1StairClimbNearFinisherRelaxedX068PPORunnerCfg(GogoA1StairClimbNearFinisherLowX068PPORunnerCfg):
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_near_finisher_relaxed_x068_v42"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.045,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.0003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0008,
        max_grad_norm=0.45,
    )


@configclass
class GogoA1StairClimbNearFinisherEdgeX068PPORunnerCfg(GogoA1StairClimbNearFinisherRelaxedX068PPORunnerCfg):
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_near_finisher_edge_x068_v43"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.04,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.07,
        entropy_coef=0.00025,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.5e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0007,
        max_grad_norm=0.42,
    )


@configclass
class GogoA1StairBridgeX058ToHighX080CenteredPPORunnerCfg(GogoA1StairBridgeX058ToX068CenteredPPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_bridge_x058_to_high_x080_centered_v51"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.065,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.09,
        entropy_coef=0.0008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=4.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0010,
        max_grad_norm=0.50,
    )


@configclass
class GogoA1StairBridgeX058ToMidX068HighPPORunnerCfg(GogoA1StairBridgeX058ToHighX080CenteredPPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 1200
    save_interval = 10
    experiment_name = "gogo_a1_stair_bridge_x058_to_mid_x068_high_v52"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.060,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.09,
        entropy_coef=0.0007,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0010,
        max_grad_norm=0.50,
    )


@configclass
class GogoA1StairBridgeX058ToMidX072HoldPPORunnerCfg(GogoA1StairBridgeX058ToMidX068HighPPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 1200
    save_interval = 10
    experiment_name = "gogo_a1_stair_bridge_x058_to_mid_x072_hold_v53"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.055,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.00065,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=4.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0009,
        max_grad_norm=0.48,
    )


@configclass
class GogoA1StairBridgeX058ToMidX070HoldPPORunnerCfg(GogoA1StairBridgeX058ToMidX068HighPPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 1200
    save_interval = 10
    experiment_name = "gogo_a1_stair_bridge_x058_to_mid_x070_hold_v54"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.055,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.00065,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=4.5e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00095,
        max_grad_norm=0.50,
    )


@configclass
class GogoA1StairBridgeX058ToMidX070HoldResetMixPPORunnerCfg(GogoA1StairBridgeX058ToMidX068HighPPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 1400
    save_interval = 10
    experiment_name = "gogo_a1_stair_bridge_x058_to_mid_x070_hold_resetmix_v55"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.060,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.09,
        entropy_coef=0.00075,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0010,
        max_grad_norm=0.50,
    )


@configclass
class GogoA1StairBridgeX058ToMidX066LiftPPORunnerCfg(GogoA1StairBridgeX058ToMidX070HoldResetMixPPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 1300
    save_interval = 10
    experiment_name = "gogo_a1_stair_bridge_x058_to_mid_x066_lift_v56"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.058,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.09,
        entropy_coef=0.00070,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.5e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0010,
        max_grad_norm=0.50,
    )


@configclass
class GogoA1StairClimbSwitchNearEdgeX068PPORunnerCfg(GogoA1StairClimbSwitchNearLowX068PPORunnerCfg):
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_switch_near_edge_x068_v44"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.045,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.00035,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0008,
        max_grad_norm=0.45,
    )


@configclass
class GogoA1StairClimbSwitchX058EdgeX068PPORunnerCfg(GogoA1StairClimbSwitchNearEdgeX068PPORunnerCfg):
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_switch_x058_edge_x068_v45"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.045,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.00035,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0008,
        max_grad_norm=0.45,
    )


@configclass
class GogoA1StairClimbSwitchX070EdgeX068PPORunnerCfg(GogoA1StairClimbSwitchNearEdgeX068PPORunnerCfg):
    max_iterations = 1800
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_switch_x070_edge_x068_v46"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.04,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.07,
        entropy_coef=0.00028,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.5e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0007,
        max_grad_norm=0.42,
    )


@configclass
class GogoA1StairClimbBridgeHandoffEdgeX068PPORunnerCfg(GogoA1StairClimbSwitchX070EdgeX068PPORunnerCfg):
    max_iterations = 1600
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_bridge_handoff_edge_x068_v48"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.045,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.00035,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.2e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.0008,
        max_grad_norm=0.45,
    )


@configclass
class GogoA1StairClimbBridgeHandoffCenteredX068PPORunnerCfg(GogoA1StairClimbBridgeHandoffEdgeX068PPORunnerCfg):
    max_iterations = 1600
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_bridge_handoff_centered_x068_v50"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.04,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.07,
        entropy_coef=0.00030,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.8e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00075,
        max_grad_norm=0.42,
    )


@configclass
class GogoA1StairClimbSwitchX058EdgeBridgeAssistX068PPORunnerCfg(
    GogoA1StairClimbSwitchX058EdgeX068PPORunnerCfg
):
    max_iterations = 1700
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_switch_x058_edge_bridgeassist_x068_v57"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.046,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.08,
        entropy_coef=0.00042,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.2e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00085,
        max_grad_norm=0.45,
    )


@configclass
class GogoA1StairClimbSwitchX058EdgeBridgeAssistTightX068PPORunnerCfg(
    GogoA1StairClimbSwitchX058EdgeBridgeAssistX068PPORunnerCfg
):
    experiment_name = "gogo_a1_stair_climb_switch_x058_edge_bridgeassist_tight_x068_v58"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.042,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.075,
        entropy_coef=0.00034,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.4e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00075,
        max_grad_norm=0.42,
    )


@configclass
class GogoA1StairClimbSwitchX058RearCatchX068PPORunnerCfg(
    GogoA1StairClimbSwitchX058EdgeBridgeAssistTightX068PPORunnerCfg
):
    experiment_name = "gogo_a1_stair_climb_switch_x058_rearcatch_x068_v59"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.050,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.085,
        entropy_coef=0.00055,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00090,
        max_grad_norm=0.45,
    )


@configclass
class GogoA1StairClimbSwitchX058RearCatchStageX068PPORunnerCfg(
    GogoA1StairClimbSwitchX058RearCatchX068PPORunnerCfg
):
    max_iterations = 1900
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_switch_x058_rearcatch_stage_x068_v60"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.060,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.090,
        entropy_coef=0.00070,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=4.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00105,
        max_grad_norm=0.50,
    )


@configclass
class GogoA1StairClimbFlatStartX058RearStrictX068PPORunnerCfg(GogoA1StairClimbSwitchX058RearCatchX068PPORunnerCfg):
    num_steps_per_env = 48
    max_iterations = 2600
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_flatstart_x058_rearstrict_x068_v61"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.075,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.10,
        entropy_coef=0.00090,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00115,
        max_grad_norm=0.52,
    )


@configclass
class GogoA1StairClimbFlatEdgeCommitX058X068PPORunnerCfg(
    GogoA1StairClimbFlatStartX058RearStrictX068PPORunnerCfg
):
    num_steps_per_env = 48
    max_iterations = 1850
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_flatedge_commit_x058_x068_v62"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.070,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.10,
        entropy_coef=0.00085,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.5e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00110,
        max_grad_norm=0.52,
    )


@configclass
class GogoA1StairClimbFlatEdgeFrontContactX058X068PPORunnerCfg(
    GogoA1StairClimbFlatEdgeCommitX058X068PPORunnerCfg
):
    num_steps_per_env = 48
    max_iterations = 2100
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_flatedge_frontcontact_x058_x068_v63"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.080,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.11,
        entropy_coef=0.00110,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=7.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00135,
        max_grad_norm=0.55,
    )


@configclass
class GogoA1StairClimbFlatEdgeFrontFootOnlyX058X068PPORunnerCfg(
    GogoA1StairClimbFlatEdgeFrontContactX058X068PPORunnerCfg
):
    num_steps_per_env = 48
    max_iterations = 2350
    save_interval = 10
    experiment_name = "gogo_a1_stair_climb_flatedge_frontfootonly_x058_x068_v64"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.095,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.12,
        entropy_coef=0.00135,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=8.0e-6,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.00155,
        max_grad_norm=0.58,
    )


@configclass
class GogoA1AMPMLPAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Reference-style AMP algorithm for the isolated flat pure-MLP path."""

    class_name: str = "AMPMLPPPO"
    amp_manifest_path: str = str(
        Path(__file__).resolve().parents[3]
        / "data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343/manifest.json"
    )
    amp_reward_coef: float = 0.5
    amp_discriminator_hidden_dims: list[int] = [1024, 512]
    amp_replay_buffer_size: int = 1_000_000
    amp_batch_size: int = 24_576
    amp_gradient_penalty_coef: float = 10.0
    amp_instance_noise_std: float = 0.0
    amp_time_step: float = 0.02
    amp_task_reward_lerp: float = 0.1
    amp_reward_mode: str = "lerp"


@configclass
class GogoA1PaceAMPMLPFlatRunnerCfg(RslRlOnPolicyRunnerCfg):
    """Flat reference-parity AMP runner using only standard MLP actor/critic."""

    class_name: str = "AMPMLPOnPolicyRunner"
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    # Match the reference AMP/DreamWaQ action interface.
    clip_actions = 100.0
    experiment_name = "gogo_a1_pace_amp_mlp_flat_fulltask_mix01_v0"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = GogoA1AMPMLPAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class GogoA1PaceAMPMLPFlatPlayRunnerCfg(GogoA1PaceAMPMLPFlatRunnerCfg):
    """Play configuration for a pure-MLP AMP flat checkpoint."""

    max_iterations = 1
    save_interval = 1
    experiment_name = "gogo_a1_pace_amp_mlp_flat_play_v0"
