from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_height_functions():
    path = ROOT / "isaaclab_ext/a1_locomotion/mdp.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"amp_base_height", "finite_base_height_l1", "finite_base_height_l2", "reference_base_height_l1"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"torch": torch, "SceneEntityCfg": lambda name: SimpleNamespace(name=name)}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def height_env():
    root = torch.zeros(3, 3)
    root[:, 2] = torch.tensor([0.414, 1.314, 2.0])
    local = torch.zeros(3, 3, 3)
    local[..., 2] = torch.tensor([[0.1, 0.1, float("inf")], [0.9, 1.1, float("nan")],
                                 [float("inf"), float("nan"), float("-inf")]])
    broad = torch.zeros_like(local)
    broad[..., 2] = -0.5
    params = {"sensor_cfg": SimpleNamespace(name="base_height_scanner")}
    return SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=root)),
               "base_height_scanner": SimpleNamespace(data=SimpleNamespace(ray_hits_w=local)),
               "height_scanner": SimpleNamespace(data=SimpleNamespace(ray_hits_w=broad))},
        cfg=SimpleNamespace(observations=SimpleNamespace(
            amp_state=SimpleNamespace(base_height=SimpleNamespace(params=params)))),
    )


class SharedAMPHeightTest(unittest.TestCase):
    def test_l1_height_cost_is_linear_on_both_sides_of_target_and_ignores_missed_rays(self):
        functions = load_height_functions()
        self.assertIn("finite_base_height_l1", functions)
        env = height_env()
        sensor = SimpleNamespace(name="base_height_scanner")
        env.scene["robot"].data.root_pos_w[:2, 2] += torch.tensor([0.05, -0.10])
        penalty = functions["finite_base_height_l1"](env, 0.314, sensor_cfg=sensor)
        torch.testing.assert_close(penalty, torch.tensor([0.05, 0.10, 0.0]))
        torch.testing.assert_close(-5 * penalty, torch.tensor([-0.25, -0.50, 0.0]))

    def test_height_penalty_uses_amp_measurement_and_ignores_all_missed_rays(self):
        functions = load_height_functions()
        env = height_env()
        sensor = SimpleNamespace(name="base_height_scanner")
        height = functions["amp_base_height"](env, sensor_cfg=sensor).squeeze(-1)
        torch.testing.assert_close(height, torch.tensor([0.314, 0.314, 2.0]))
        penalty = functions["finite_base_height_l2"](env, 0.314, sensor_cfg=sensor)
        torch.testing.assert_close(penalty, torch.zeros(3), atol=1e-12, rtol=0)
        env.scene["robot"].data.root_pos_w[:2, 2] += 0.1
        penalty = functions["finite_base_height_l2"](env, 0.314, sensor_cfg=sensor)
        torch.testing.assert_close(penalty, torch.tensor([0.01, 0.01, 0.0]))

    def test_reward_delegates_to_same_height_estimator(self):
        functions = load_height_functions()
        calls = []

        def measured_height(env, **kwargs):
            calls.append(kwargs)
            return torch.full((3, 1), 0.414)

        functions["amp_base_height"] = measured_height
        result = functions["finite_base_height_l2"](height_env(), 0.314)
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(result, torch.tensor([0.01, 0.01, 0.0]))

    def test_terminal_height_follows_observation_sensor_and_estimator(self):
        functions = load_height_functions()
        path = ROOT / "isaaclab_ext/a1_locomotion/envs.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DreamWaQAMPEnv")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_base_height_relative")
        namespace = {"torch": torch}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        module = ModuleType("isaaclab_ext.a1_locomotion.mdp")
        module.amp_base_height = functions["amp_base_height"]
        env = height_env()
        with patch.dict("sys.modules", {module.__name__: module}):
            terminal = namespace["_base_height_relative"](env)
        ordinary = functions["amp_base_height"](env, **env.cfg.observations.amp_state.base_height.params).squeeze(-1)
        torch.testing.assert_close(terminal, ordinary)
        self.assertTrue(torch.isfinite(terminal).all())


if __name__ == "__main__":
    unittest.main()
