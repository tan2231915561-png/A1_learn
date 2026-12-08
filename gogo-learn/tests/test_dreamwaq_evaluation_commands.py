from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class EvaluationCommandTest(unittest.TestCase):
    def test_fixed_evaluation_replaces_categorical_sampler(self):
        from gogo_learn.dreamwaq.evaluation_metrics import configure_fixed_velocity_command

        # Isaac Lab requires a running simulator to import. Stub only its class export;
        # the real rollout separately verifies reset/step command consistency.
        velocity_module = ModuleType("isaaclab.envs.mdp.commands.velocity_command")
        uniform_type = type("UniformVelocityCommand", (), {})
        velocity_module.UniformVelocityCommand = uniform_type
        categorical_type = type("CategoricalVelocityCommand", (uniform_type,), {})
        cfg = SimpleNamespace(
            class_type=categorical_type,
            ranges=SimpleNamespace(lin_vel_x=(-1, 1), lin_vel_y=(-1, 1), ang_vel_z=(-1, 1)),
        )
        with patch.dict("sys.modules", {velocity_module.__name__: velocity_module}):
            configure_fixed_velocity_command(cfg, (0.3, 0.0, 0.0))
        self.assertIs(cfg.class_type, uniform_type)

    def test_fixed_command_survives_sampling_and_standing_logic(self):
        from gogo_learn.dreamwaq import evaluation_metrics

        configure = getattr(evaluation_metrics, "configure_fixed_velocity_command", None)
        self.assertTrue(callable(configure), "fixed evaluation must disable command changes inside env.step")
        cfg = SimpleNamespace(
            heading_command=True, rel_heading_envs=1.0, rel_standing_envs=1.0,
            resampling_time_range=(1.0, 2.0),
            ranges=SimpleNamespace(lin_vel_x=(-1, 1), lin_vel_y=(-1, 1), ang_vel_z=(-1, 1)),
        )
        configure(cfg, (0.6, 0.0, 0.0))
        # Any draw from these ranges gives the requested command, including on reset.
        self.assertEqual(cfg.ranges.lin_vel_x, (0.6, 0.6))
        self.assertEqual(cfg.ranges.lin_vel_y, (0.0, 0.0))
        self.assertEqual(cfg.ranges.ang_vel_z, (0.0, 0.0))
        self.assertFalse(cfg.heading_command)
        self.assertEqual(cfg.rel_heading_envs, 0.0)
        self.assertEqual(cfg.rel_standing_envs, 0.0)
        self.assertGreater(cfg.resampling_time_range[0], 1000)


if __name__ == "__main__":
    unittest.main()
