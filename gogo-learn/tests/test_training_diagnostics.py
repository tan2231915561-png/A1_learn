from __future__ import annotations

import importlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class ScalarReads(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


class TrainingDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        # Missing implementation must be a failing assertion during the red step.
        from gogo_learn import dreamwaq
        self.assertIsNotNone(importlib.util.find_spec(dreamwaq.__name__ + '.training_diagnostics'),
                             'training diagnostics implementation is missing')
        self.diag = importlib.import_module(dreamwaq.__name__ + '.training_diagnostics')

    def test_healthy_finite_checks_read_one_scalar_per_device(self):
        tensors = [torch.arange(10, dtype=torch.float32) for _ in range(20)]
        with ScalarReads() as reads:
            result = self.diag.tensors_are_finite(tensors)
        self.assertTrue(result)
        self.assertEqual(reads.count, 1)
        self.assertTrue(self.diag.tensors_are_finite([]))

    def test_nan_inf_and_empty_tensors(self):
        for invalid in (float('nan'), float('inf'), -float('inf')):
            self.assertFalse(self.diag.tensors_are_finite([torch.ones(4), torch.tensor([invalid])]))
        self.assertTrue(self.diag.tensors_are_finite([torch.empty(0)]))

    def test_ppo_checks_keep_failure_details_and_batch_healthy_parameters(self):
        from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO
        parameters = [torch.nn.Parameter(torch.ones(3)) for _ in range(20)]
        for parameter in parameters:
            parameter.grad = torch.ones_like(parameter)
        with patch.dict(os.environ, {'GOGO_FAST_TRAINING_DIAGNOSTICS': '1'}):
            with ScalarReads() as reads:
                DreamWaQPPO._require_finite_gradients('PPO', parameters)
            self.assertEqual(reads.count, 1)
            parameters[7].grad[1] = float('nan')
            with self.assertRaisesRegex(FloatingPointError, r'parameter indices \[7\]'):
                DreamWaQPPO._require_finite_gradients('PPO', parameters)
            with self.assertRaisesRegex(FloatingPointError, 'critic.*bad=1/3'):
                DreamWaQPPO._require_finite_observations('observations', {
                    'policy': torch.ones(4), 'critic': torch.tensor([1., float('inf'), 0.])})

    def test_baseline_and_optimized_produce_identical_learning_update(self):
        from tests.test_amp_enable_switch import AmpEnableSwitchTest
        outcomes = []
        for mode in ('0', '1'):
            with patch.dict(os.environ, {'GOGO_FAST_TRAINING_DIAGNOSTICS': mode}):
                torch.manual_seed(97)
                algorithm, obs = AmpEnableSwitchTest().make_algorithm(False)
                algorithm.init_storage('rl', 4, 2, obs, [12])
                with torch.inference_mode():
                    for _ in range(2):
                        algorithm.act(obs)
                        algorithm.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})
                    algorithm.compute_returns(obs)
                losses = algorithm.update()
                outcomes.append(({k: v.detach().clone() for k, v in algorithm.policy.state_dict().items()}, losses))
        for key, value in outcomes[0][0].items():
            torch.testing.assert_close(value, outcomes[1][0][key], rtol=0, atol=0)
        self.assertEqual(outcomes[0][1], outcomes[1][1])

    def test_episode_reductions_preserve_entry_weight_and_missing_terms(self):
        infos = [
            {'a': torch.tensor([1., 3.]), 'b': 4., 'empty': torch.empty(0)},
            {'a': torch.tensor(8.), 'late': torch.tensor([2., 6.])},
            {'b': torch.tensor(10.), 'late': 10.},
        ]
        means = self.diag.aggregate_episode_metrics(infos)
        self.assertAlmostEqual(means['a'], 4.)
        self.assertAlmostEqual(means['b'], 7.)
        self.assertAlmostEqual(means['late'], 6.)
        self.assertNotIn('empty', means)
        self.assertEqual(infos[0]['a'].shape, (2,))
        self.assertEqual(self.diag.aggregate_episode_metrics([]), {})
        precise = self.diag.aggregate_episode_metrics([
            {'double': torch.tensor([1e12 + 1, 1e12 + 3], dtype=torch.float64)}])
        self.assertEqual(precise['double'], 1e12 + 2)

    def make_terrain(self):
        return SimpleNamespace(
            terrain_levels=torch.tensor([0, 2, 1, 3, 2]),
            terrain_types=torch.tensor([0, 1, 2, 3, 3]),
            terrain_origins=torch.zeros(4, 4, 3),
            cfg=SimpleNamespace(terrain_generator=SimpleNamespace(num_cols=4, sub_terrains={
                'flat': SimpleNamespace(proportion=.5),
                'stairs': SimpleNamespace(proportion=.5),
                'empty': SimpleNamespace(proportion=0.),
            })),
        )

    def test_terrain_statistics_match_masks_and_update_with_state(self):
        terrain = self.make_terrain()
        for _ in range(2):
            names, labels = self.diag.terrain_family_labels(terrain)
            values = self.diag.terrain_level_metrics(terrain)
            for i, name in enumerate(names):
                selected = terrain.terrain_levels[labels == i].float()
                self.assertAlmostEqual(values[name + '/mean_level'], float(selected.mean()) if len(selected) else 0.)
                self.assertAlmostEqual(values[name + '/env_fraction'], len(selected) / 5.)
                for level in range(4):
                    expected = float((selected == level).float().mean()) if len(selected) else 0.
                    self.assertAlmostEqual(values[f'{name}/level_{level}_fraction'], expected)
            terrain.terrain_levels.add_(1).remainder_(4)
            terrain.terrain_types.copy_(torch.tensor([3, 3, 1, 0, 0]))

    def test_mapping_cache_invalidates_config_changes(self):
        terrain = self.make_terrain()
        _, labels = self.diag.terrain_family_labels(terrain)
        torch.testing.assert_close(labels, torch.tensor([0, 0, 1, 1, 1]))
        terrain.cfg.terrain_generator.sub_terrains['flat'].proportion = .25
        terrain.cfg.terrain_generator.sub_terrains['stairs'].proportion = .75
        _, labels = self.diag.terrain_family_labels(terrain)
        torch.testing.assert_close(labels, torch.tensor([0, 1, 1, 1, 1]))

    def test_complex_mean_excludes_flat_and_all_flat_falls_back(self):
        terrain = self.make_terrain()
        self.assertAlmostEqual(float(self.diag.complex_terrain_mean(terrain)), 2.)
        terrain.terrain_types.zero_()
        self.assertAlmostEqual(float(self.diag.complex_terrain_mean(terrain)), 1.6, places=6)


if __name__ == '__main__':
    unittest.main()
