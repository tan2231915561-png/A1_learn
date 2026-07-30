from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.actuators.actuator_pd import DCMotor
from isaaclab.actuators.actuator_pd_cfg import DCMotorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions


class DelayedDCMotor(DCMotor):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self._position_command = torch.zeros(self._num_envs, self.num_joints, device=self._device)
        self._position_command_valid = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)

    def reset(self, env_ids: Sequence[int] | None):
        super().reset(env_ids)
        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)

        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)
        self.velocities_delay_buffer.set_time_lag(time_lags, env_ids)
        self.efforts_delay_buffer.set_time_lag(time_lags, env_ids)
        self.positions_delay_buffer.reset(env_ids)
        self.velocities_delay_buffer.reset(env_ids)
        self.efforts_delay_buffer.reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._position_command_valid[env_ids] = False

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> ArticulationActions:
        delayed_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        invalid_envs = ~self._position_command_valid
        if torch.any(invalid_envs):
            self._position_command[invalid_envs] = joint_pos[invalid_envs]
            self._position_command_valid[invalid_envs] = True

        position_delta = delayed_positions - self._position_command
        if self.cfg.position_deadband > 0.0:
            position_delta = torch.where(
                torch.abs(position_delta) < self.cfg.position_deadband,
                torch.zeros_like(position_delta),
                position_delta,
            )
        if self.cfg.max_position_step is not None:
            position_delta = torch.clamp(
                position_delta,
                min=-self.cfg.max_position_step,
                max=self.cfg.max_position_step,
            )
        self._position_command = self._position_command + position_delta
        control_action.joint_positions = self._position_command
        if control_action.joint_velocities is None:
            control_action.joint_velocities = torch.zeros_like(joint_vel)
        else:
            control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        if control_action.joint_efforts is None:
            control_action.joint_efforts = torch.zeros_like(joint_pos)
        else:
            control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)


@configclass
class DelayedDCMotorCfg(DCMotorCfg):
    """DC motor actuator with randomized command latency.

    This approximates a hobby servo position loop: low stall torque, torque
    drop-off with speed, Coulomb/viscous joint losses, and stale setpoints.
    """

    class_type: type = DelayedDCMotor
    min_delay: int = 0
    max_delay: int = 0
    position_deadband: float = 0.0
    max_position_step: float | None = None
