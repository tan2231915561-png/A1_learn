"""Behavioral checks for posture costs that must release recovery motions."""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace as NS
import unittest

import torch


def make_env(n=8):
    generator = NS(curriculum=True, num_cols=8, sub_terrains={
        name: NS(proportion=p) for name, p in (
            ('flat', .25), ('pyramid_stairs', .125), ('pyramid_stairs_variable', .125),
            ('boxes', .125), ('random_rough', .125), ('hf_pyramid_slope', .25))})
    data = NS(
        joint_pos=torch.tensor([[.1, -.1, .1, -.1] + [0.] * 8]).repeat(n, 1),
        default_joint_pos=torch.tensor([[.1, -.1, .1, -.1] + [0.] * 8]).repeat(n, 1),
        projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(n, 1),
        root_ang_vel_b=torch.zeros(n, 3), root_lin_vel_b=torch.zeros(n, 3),
        root_pos_w=torch.tensor([[0., 0., .314]]).repeat(n, 1))
    terrain = NS(cfg=NS(terrain_type='generator', terrain_generator=generator),
                 terrain_types=torch.arange(n) % 8)
    rays = torch.zeros(n, 4, 3)
    command = torch.tensor([[.5, 0., 0.]]).repeat(n, 1)
    scene = {'robot': NS(data=data), 'base_height_scanner': NS(data=NS(ray_hits_w=rays))}
    class Scene(dict):
        pass
    scene = Scene(scene)
    scene.terrain = terrain
    return NS(scene=scene, device='cpu', num_envs=n, step_dt=.02,
              common_step_counter=120, episode_length_buf=torch.full((n,), 100),
              command_manager=NS(get_command=lambda _: command))


ASSET = NS(name='robot', joint_ids=[0, 1, 2, 3])
SENSOR = NS(name='base_height_scanner')


class TerrainPostureTest(unittest.TestCase):
    def setUp(self):
        name = 'gogo_learn.dreamwaq.terrain_posture'
        self.assertIsNotNone(importlib.util.find_spec(name), 'Terrain-aware posture feature is missing')
        self.p = __import__(name, fromlist=['*'])
        self.env = make_env()

    def test_only_flat_and_random_rough_columns_are_selected_and_types_are_live(self):
        expected = torch.tensor([True, True, False, False, False, True, False, False])
        torch.testing.assert_close(self.p.simple_terrain_mask(self.env), expected)
        self.env.scene.terrain.terrain_types = torch.tensor([7, 5, 4, 3, 2, 1, 0, 6])
        torch.testing.assert_close(self.p.simple_terrain_mask(self.env), expected[self.env.scene.terrain.terrain_types])

    def test_plane_is_simple_but_random_generator_cannot_be_misclassified(self):
        self.env.scene.terrain.cfg.terrain_type = 'plane'
        self.assertTrue(self.p.simple_terrain_mask(self.env).all())
        self.env.scene.terrain.cfg.terrain_type = 'generator'
        self.env.scene.terrain.cfg.terrain_generator.curriculum = False
        with self.assertRaisesRegex(ValueError, 'curriculum'):
            self.p.simple_terrain_mask(self.env)

    def test_recovery_release_for_tilt_inversion_angular_vertical_reset_and_push(self):
        data = self.env.scene['robot'].data
        data.projected_gravity_b[1] = torch.tensor([.6, 0., -.8])
        data.projected_gravity_b[2] = torch.tensor([0., 0., 1.])
        data.root_ang_vel_b[3, 0] = 3.
        data.root_lin_vel_b[4, 2] = 1.
        self.env.episode_length_buf[5] = 10
        self.p.mark_posture_push(self.env, torch.tensor([6]), grace_seconds=1.)
        gate = self.p.recovery_gate(self.env, ASSET)
        torch.testing.assert_close(gate, torch.tensor([1., 0., 0., 0., 0., 0., 0., 1.]))
        self.env.common_step_counter += 50
        self.assertEqual(float(self.p.recovery_gate(self.env, ASSET)[6]), 1.)

    def test_recovery_gate_releases_smoothly_and_does_not_suppress_commanded_yaw(self):
        data = self.env.scene['robot'].data
        data.root_ang_vel_b[:, 0] = torch.tensor([0., 1., 1.5, 2., 2.5, 3., 4., 5.])
        data.root_ang_vel_b[:, 2] = 5.
        gate = self.p.recovery_gate(self.env, ASSET)
        self.assertTrue((gate[:-1] >= gate[1:]).all())
        self.assertEqual(float(gate[0]), 1.)
        self.assertGreater(float(gate[3]), 0.)
        self.assertLess(float(gate[3]), 1.)

    def test_hip_cost_is_relative_to_defaults_continuous_and_four_legged(self):
        self.env.scene.terrain.cfg.terrain_type = 'plane'
        data = self.env.scene['robot'].data
        for i, delta in enumerate((0., .1, .2, .3, .4, .5, .6, .7)):
            data.joint_pos[i, :4] += delta
        cost = self.p.hip_excess_penalty(self.env, ASSET)
        torch.testing.assert_close(cost[:3], torch.zeros(3), atol=1e-12, rtol=0)
        self.assertTrue((cost[3:] > cost[2:-1]).all())
        for joint in range(4):
            data.joint_pos[:] = data.default_joint_pos
            data.joint_pos[:, joint] += .4
            torch.testing.assert_close(self.p.hip_excess_penalty(self.env, ASSET), torch.full((8,), .25))
        self.assertEqual(data.joint_pos.shape[1], 12)

    def test_complex_and_emergency_actions_receive_zero_added_cost(self):
        data = self.env.scene['robot'].data
        data.joint_pos[:, :4] += .6
        data.root_pos_w[:, 2] = .20
        data.root_ang_vel_b[0, 0] = 3.
        self.p.mark_posture_push(self.env, torch.tensor([1]))
        hip = self.p.hip_excess_penalty(self.env, ASSET)
        height = self.p.low_height_penalty(self.env, ASSET, SENSOR)
        torch.testing.assert_close(hip[[0, 1, 2, 3, 4, 6, 7]], torch.zeros(7))
        torch.testing.assert_close(height[[0, 1, 2, 3, 4, 6, 7]], torch.zeros(7))
        self.assertGreater(float(hip[5]), 0.)
        self.assertGreater(float(height[5]), 0.)

    def test_height_floor_is_lower_only_terrain_relative_and_ignores_invalid_rays(self):
        self.env.scene.terrain.cfg.terrain_type = 'plane'
        data = self.env.scene['robot'].data
        data.root_pos_w[:, 2] = torch.tensor([.35, .30, .275, .25, 1.25, .25, .25, .25])
        rays = self.env.scene[SENSOR.name].data.ray_hits_w
        rays[4, :, 2] = 1.
        rays[5, :, 2] = float('nan')
        rays[6, :, 2] = float('inf')
        rays[7, 0, 2] = float('inf')
        torch.testing.assert_close(self.p.low_height_penalty(self.env, ASSET, SENSOR),
                                   torch.tensor([0., 0., .25, 1., 1., 0., 0., 1.]), atol=1e-5, rtol=1e-5)

    def test_complex_retains_59486_baseline_coefficients_for_existing_costs(self):
        data = self.env.scene['robot'].data
        data.root_pos_w[:, 2] += .1
        data.projected_gravity_b[:, 0] = .1
        data.root_ang_vel_b[:, 0] = .5
        simple = self.p.simple_terrain_mask(self.env)
        factor = torch.where(simple, 1., .5)
        torch.testing.assert_close(self.p.adaptive_height_l2(self.env, .314, ASSET, SENSOR), .01 * factor)
        torch.testing.assert_close(self.p.adaptive_orientation_l2(self.env, ASSET), .01 * factor)
        torch.testing.assert_close(self.p.adaptive_ang_vel_xy_l2(self.env, ASSET), .25 * factor)
        data.root_ang_vel_b[:, 0] = 3.
        torch.testing.assert_close(self.p.adaptive_ang_vel_xy_l2(self.env, ASSET), torch.full((8,), 4.5))

    def test_diagnostics_report_raw_posture_by_terrain_and_command_even_when_gated(self):
        data = self.env.scene['robot'].data
        data.root_pos_w[:, 2] = .25
        data.joint_pos[:, :4] += .4
        cmd = self.env.command_manager.get_command('base_velocity')
        cmd[0, 0] = -.5
        cmd[1] = torch.tensor([0., 0., -.5])
        self.p.hip_excess_penalty(self.env, ASSET)
        self.p.low_height_penalty(self.env, ASSET, SENSOR)
        log = self.p.posture_diagnostics(self.env)
        self.assertEqual(float(log['Posture/simple/backward/low_height_fraction']), 1.)
        self.assertEqual(float(log['Posture/simple/turn/hip_excess_fraction']), 1.)
        self.assertEqual(float(log['Posture/complex/added_gate_max']), 0.)
        self.assertTrue(all(torch.isfinite(v).all() for v in log.values()))
        self.env.common_step_counter += 1
        self.assertEqual(self.p.posture_diagnostics(self.env), {})

    def test_orientation_complex_scale_changes_only_complex_terrain_including_recovery(self):
        data = self.env.scene['robot'].data
        data.projected_gravity_b[:, 0] = .3
        data.root_ang_vel_b[[0, 2], 0] = 3.
        self.env.episode_length_buf[1] = 0
        original = self.p.adaptive_orientation_l2(self.env, ASSET)
        simple = self.p.simple_terrain_mask(self.env)
        adjusted = self.p.adaptive_orientation_l2(self.env, ASSET, complex_scale=.25)
        torch.testing.assert_close(adjusted[simple], original[simple], rtol=0, atol=0)
        torch.testing.assert_close(adjusted[~simple], original[~simple] * .5)
        torch.testing.assert_close(self.p.adaptive_orientation_l2(self.env, ASSET, complex_scale=.5), original, rtol=0, atol=0)
        # Independent height and angular terms retain their historical factors.
        torch.testing.assert_close(self.p.adaptive_height_l2(self.env, .314, ASSET, SENSOR), torch.zeros(8))
        angular = self.p.adaptive_ang_vel_xy_l2(self.env, ASSET)
        self.assertEqual(float(angular[2]), 4.5)
        self.assertEqual(float(angular[0]), 4.5)

    def test_orientation_complex_scale_validates_and_never_relaxes_plane(self):
        self.env.scene.terrain.cfg.terrain_type = 'plane'
        self.env.scene['robot'].data.projected_gravity_b[:, 0] = .2
        original = self.p.adaptive_orientation_l2(self.env, ASSET)
        for scale in (0., .25, .5, 1.):
            torch.testing.assert_close(self.p.adaptive_orientation_l2(self.env, ASSET, complex_scale=scale), original, rtol=0, atol=0)
        for scale in (-.1, 1.1, float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'complex_scale'):
                self.p.adaptive_orientation_l2(self.env, ASSET, complex_scale=scale)

    def test_height_term_keeps_diagnostics_when_hip_reward_is_disabled(self):
        self.env.scene['robot'].data.joint_pos[:, :4] += .4
        self.env.scene['robot'].data.root_pos_w[:, 2] = .25
        self.p.low_height_penalty(self.env, ASSET, SENSOR, hip_asset_cfg=ASSET)
        log = self.p.posture_diagnostics(self.env)
        self.assertIn('Posture/simple/forward/hip_excess_fraction',log)
        self.assertEqual(float(log['Posture/simple/forward/hip_excess_fraction']),1.)
        self.assertEqual(float(log['Posture/complex/added_gate_max']),0.)


if __name__ == '__main__':
    unittest.main()
