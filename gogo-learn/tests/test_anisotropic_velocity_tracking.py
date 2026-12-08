from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


class AnisotropicVelocityTrackingTest(unittest.TestCase):
    def reward(self, velocities, commands, std=0.20, std_y=0.15):
        path = Path(__file__).parents[1] / "isaaclab_ext/a1_locomotion/mdp.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name == "track_lin_vel_xy_exp_anisotropic"]
        self.assertEqual(len(functions), 1, "anisotropic velocity reward is missing")
        namespace = {"torch": torch, "math": math,
                     "SceneEntityCfg": lambda name: SimpleNamespace(name=name)}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        data = SimpleNamespace(
            root_lin_vel_b=torch.tensor(velocities, dtype=torch.float32),
            root_lin_vel_w=torch.full((len(velocities), 3), 99.0),
        )
        env = SimpleNamespace(
            scene={"robot": SimpleNamespace(data=data)},
            command_manager=SimpleNamespace(get_command=lambda name: torch.tensor(commands, dtype=torch.float32)),
        )
        return namespace["track_lin_vel_xy_exp_anisotropic"](
            env, std=std, std_y=std_y, command_name="base_velocity")

    def test_exact_forward_standing_and_lateral_commands_earn_full_reward(self):
        velocities = [[0.0, 0.0, 0.4], [0.8, 0.0, 0.0], [0.0, 0.25, 0.0], [0.4, -0.25, 0.0]]
        commands = [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [0.0, 0.25, 0.0], [0.4, -0.25, 0.0]]
        torch.testing.assert_close(self.reward(velocities, commands), torch.ones(4))

    def test_equal_lateral_error_is_costlier_than_forward_error(self):
        values = self.reward([[0.05, 0.0, 0.0], [0.0, 0.05, 0.0]], [[0.0, 0.0, 0.0]] * 2)
        self.assertLess(values[1].item(), values[0].item())

    def test_tightening_y_does_not_change_pure_forward_tracking(self):
        velocities = [[0.1, 0.0, 0.0], [0.4, 0.2, 0.0]]
        commands = [[0.0, 0.0, 0.0], [0.3, 0.2, 0.0]]
        torch.testing.assert_close(self.reward(velocities, commands, std_y=0.15),
                                   self.reward(velocities, commands, std_y=0.20))

    def test_tracking_depends_on_residual_instead_of_absolute_lateral_velocity(self):
        values = self.reward([[0.0, 0.05, 0.0], [0.8, 0.30, 0.0]],
                             [[0.0, 0.0, 0.0], [0.8, 0.25, 0.0]])
        torch.testing.assert_close(values[0], values[1])

    def test_equal_widths_reproduce_isotropic_tracking(self):
        value = self.reward([[0.5, 0.3, 0.0]], [[0.4, 0.2, 0.0]], std_y=0.20)
        torch.testing.assert_close(value, torch.tensor([math.exp(-0.5)]))

    def test_invalid_widths_raise_before_generating_nan_rewards(self):
        for name in ("std", "std_y"):
            for value in (0.0, -0.1, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, "positive|finite"):
                    self.reward([[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], **{name: value})


if __name__ == "__main__":
    unittest.main()
