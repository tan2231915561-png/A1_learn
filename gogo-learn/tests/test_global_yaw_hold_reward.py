from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from tests.pace_test_app import simulation_app  # noqa: F401,E402


class GlobalYawHoldRewardTest(unittest.TestCase):
    def test_zero_yaw_command_penalty_covers_forward_speed_but_preserves_turning(self) -> None:
        from isaaclab_ext.a1_locomotion import mdp

        asset = SimpleNamespace(data=SimpleNamespace(
            root_ang_vel_b=torch.tensor([[0.0, 0.0, 0.2], [0.0, 0.0, 0.2], [0.0, 0.0, 0.2]])
        ))
        commands = torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.6, 0.0, 0.5]])
        env = SimpleNamespace(scene={"robot": asset}, command_manager=SimpleNamespace(
            get_command=lambda _: commands
        ))
        values = mdp.yaw_hold_no_command_l2(env, SimpleNamespace(name="robot"))
        self.assertTrue(torch.allclose(values, torch.tensor([0.04, 0.04, 0.0])))


if __name__ == "__main__":
    unittest.main()
