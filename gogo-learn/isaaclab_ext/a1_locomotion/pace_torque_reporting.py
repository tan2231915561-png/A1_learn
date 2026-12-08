"""PACE torque reporting adapter for explicitly selected trials."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pace_sim2real.utils.pace_actuator import PaceDCMotor

if TYPE_CHECKING:
    import torch

    from isaaclab.utils.types import ArticulationActions


class ReportedPaceDCMotor(PaceDCMotor):
    """Report delayed output effort while retaining undelayed computed effort.

    Motor dynamics, delay history, and reset behavior remain owned by PACE.
    """

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        control_action_sim = super().compute(control_action, joint_pos, joint_vel)
        self.applied_effort = control_action_sim.joint_efforts
        return control_action_sim
