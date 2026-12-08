"""The phase task rewards the commanded axis and penalizes drift."""

import torch

from gogo_learn.gogo2.dreamwaq_rewards import AxisVelocityTracking


def test_equivalent_axis_errors_have_equivalent_normalized_scores():
    tracking = AxisVelocityTracking(3, "cpu", (0.04, 0.012, 0.15), 0.02)
    scale = torch.diag(torch.tensor([0.04, 0.012, 0.15]))
    command = 2 * scale
    xy, yaw = tracking.compute(command, 0 * command, 0 * command)
    scores = torch.stack((xy[0], xy[1], yaw[2]))
    torch.testing.assert_close(scores, torch.exp(torch.full((3,), -4.0)))


def test_only_commanded_axes_get_full_weight_while_moving():
    command = torch.tensor([[0.00, 0.00, 0.25], [0.0, 0.0, 0.0]])
    velocity = torch.tensor([[0.04, 0.00, 0.00], [0.04, 0.00, 0.00]])
    omega = command.clone()
    tracking = AxisVelocityTracking(2, "cpu", (0.04, 0.012, 0.15), 0.02)
    for _ in range(160):
        xy, yaw = tracking.compute(command, velocity, omega)
    axis_loss = 1.0 - torch.exp(torch.tensor(-1.0))
    torch.testing.assert_close(xy, 1.0 - axis_loss * torch.tensor([0.15, 1.0]))
    torch.testing.assert_close(yaw, torch.ones(2))


def test_tracking_prefers_target_to_stand_and_reverse():
    tracking = AxisVelocityTracking(12, "cpu", (0.04, 0.012, 0.15), 0.02)
    commands = torch.diag(torch.tensor([0.06, 0.024, 0.25])).repeat(4, 1)
    velocities = torch.cat((commands[:3], 0.5 * commands[:3], 0 * commands[:3], -commands[:3]))
    for _ in range(160):
        xy, yaw = tracking.compute(commands, velocities, velocities)
    selected = torch.stack((xy[0::3], xy[1::3], yaw[2::3]))
    assert (selected[:, :-1] > selected[:, 1:]).all()


def test_velocity_filter_clears_only_reset_environments_and_braking_is_immediate():
    tracking = AxisVelocityTracking(2, "cpu", (0.04, 0.012, 0.15), 0.02)
    moving = torch.tensor([[0.04, 0.00, 0.00], [0.04, 0.00, 0.00]])
    zero = torch.zeros_like(moving)
    for _ in range(160):
        tracking.compute(moving, moving, zero)
    tracking.reset(torch.tensor([0]))
    xy, _ = tracking.compute(moving, zero, zero)
    assert xy[0] < xy[1]
    xy, _ = tracking.compute(zero, moving, zero)
    torch.testing.assert_close(xy, torch.full((2,), torch.exp(torch.tensor(-1.0))))
