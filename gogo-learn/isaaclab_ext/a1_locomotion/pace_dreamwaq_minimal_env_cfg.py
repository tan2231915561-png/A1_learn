"""采用最小奖励集合的 PACE A1 DreamWaQ 平地从头训练环境。"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import patterns
from isaaclab.utils import configclass

from . import mdp as gogo_mdp
from .pace_dreamwaq_env_cfg import GogoA1PaceDreamWaQFlatStartEnvCfg


MINIMAL_REWARD_WEIGHTS = {
    "track_lin_vel_xy_exp": 1.0,
    "track_ang_vel_z_exp": 0.5,
    "lin_vel_z_l2": -2.0,
    "ang_vel_xy_l2": -0.05,
    "flat_orientation_l2": -0.2,
    "action_rate_l2": -0.01,
}

PAPER_REWARD_WEIGHTS = {
    **MINIMAL_REWARD_WEIGHTS,
    "dof_acc_l2": -2.5e-7,
    "joint_power": -2.0e-5,
    "base_height_l2": -1.0,
    "dreamwaq_foot_clearance": -0.01,
    "action_smoothness": -0.01,
    "power_distribution": -1.0e-5,
}


def _apply_minimal_reward_contract(cfg: GogoA1PaceDreamWaQMinimalEnvCfg) -> None:
    """用白名单关闭父配置中继承的所有额外奖励。"""

    for name in vars(cfg.rewards):
        term = getattr(cfg.rewards, name)
        if name not in MINIMAL_REWARD_WEIGHTS:
            setattr(cfg.rewards, name, None)
        elif term is None:
            raise ValueError(f"最小奖励项不存在: {name}")
        else:
            term.weight = MINIMAL_REWARD_WEIGHTS[name]


def _apply_paper_reward_contract(cfg: GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg) -> None:
    """只保留 DreamWaQ Table-I 的十二项奖励。"""

    for name in vars(cfg.rewards):
        term = getattr(cfg.rewards, name)
        if name not in PAPER_REWARD_WEIGHTS:
            setattr(cfg.rewards, name, None)
        elif term is None:
            raise ValueError(f"论文奖励项不存在: {name}")
        else:
            term.weight = PAPER_REWARD_WEIGHTS[name]
    cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.5
    cfg.rewards.track_ang_vel_z_exp.params["std"] = 0.5
    base_height_scanner = cfg.scene.height_scanner.copy()
    base_height_scanner.pattern_cfg = patterns.GridPatternCfg(resolution=0.05, size=[0.3, 0.3])
    base_height_scanner.debug_vis = False
    cfg.scene.base_height_scanner = base_height_scanner
    cfg.rewards.base_height_l2.func = gogo_mdp.finite_base_height_l2
    cfg.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("base_height_scanner")
    cfg.rewards.base_height_l2.params["target_height"] = 0.36
    cfg.rewards.dreamwaq_foot_clearance.params["desired_clearance"] = 0.08


@configclass
class GogoA1PaceDreamWaQMinimalEnvCfg(GogoA1PaceDreamWaQFlatStartEnvCfg):
    """保留全向命令和训练随机化，不使用相位或足端塑形奖励。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (-0.20, 0.35)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.12, 0.12)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.30, 0.30)
        _apply_minimal_reward_contract(self)


@configclass
class GogoA1PaceDreamWaQMinimalPlayEnvCfg(GogoA1PaceDreamWaQMinimalEnvCfg):
    """用于固定条件评估的标称最小奖励环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.actuator_gains = None
        if getattr(self.events, "base_com", None) is not None:
            self.events.base_com = None


@configclass
class GogoA1PaceDreamWaQMinimalFullSpeedEnvCfg(GogoA1PaceDreamWaQMinimalEnvCfg):
    """只扩大命令范围的最小奖励单变量实验。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (-0.30, 0.65)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.25, 0.25)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.60, 0.60)


@configclass
class GogoA1PaceDreamWaQMinimalFullSpeedPlayEnvCfg(GogoA1PaceDreamWaQMinimalFullSpeedEnvCfg):
    """FullSpeed 单变量实验的标称评估环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.actuator_gains = None
        if getattr(self.events, "base_com", None) is not None:
            self.events.base_com = None


@configclass
class GogoA1PaceDreamWaQMinimalFullSpeedJointPowerEnvCfg(GogoA1PaceDreamWaQMinimalFullSpeedEnvCfg):
    """FullSpeed A/B 治疗组，仅加入论文 joint-power 成本。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.joint_power = RewTerm(func=gogo_mdp.joint_power_l1, weight=-2.0e-5)


@configclass
class GogoA1PaceDreamWaQMinimalFullSpeedJointPowerPlayEnvCfg(
    GogoA1PaceDreamWaQMinimalFullSpeedJointPowerEnvCfg
):
    """JointPower A/B 治疗组的标称评估环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.actuator_gains = None
        if getattr(self.events, "base_com", None) is not None:
            self.events.base_com = None


@configclass
class GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg(GogoA1PaceDreamWaQFlatStartEnvCfg):
    """采用 DreamWaQ Table-I 完整奖励的 FullSpeed 从头训练环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (-0.30, 0.65)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.25, 0.25)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.60, 0.60)
        _apply_paper_reward_contract(self)


@configclass
class GogoA1PaceDreamWaQPaperRewardsFullSpeedPlayEnvCfg(GogoA1PaceDreamWaQPaperRewardsFullSpeedEnvCfg):
    """PaperRewards FullSpeed 的标称评估环境。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False
        self.observations.critic.enable_corruption = False
        self.events.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.actuator_gains = None
        if getattr(self.events, "base_com", None) is not None:
            self.events.base_com = None
