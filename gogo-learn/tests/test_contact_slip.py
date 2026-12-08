"""Slip shaping targets loaded world motion with selected recovery gates."""
import importlib.util
from types import SimpleNamespace as NS
import unittest

import torch

from tests.test_terrain_posture import make_env


ASSET = NS(name='robot', body_ids=[4, 0, 6, 2])
SENSOR = NS(name='contact_forces', body_ids=[7, 3, 8, 1])


class ContactSlipTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('gogo_learn.dreamwaq.contact_slip'),
                             'Contact-slip reward is not implemented')
        from gogo_learn.dreamwaq.contact_slip import contact_foot_slip
        self.fn = contact_foot_slip
        self.env = make_env()
        self.env.scene.terrain.cfg.terrain_type = 'plane'
        self.data = self.env.scene['robot'].data
        self.data.body_lin_vel_w = torch.zeros(8, 7, 3)
        self.forces = torch.zeros(8, 9, 3)
        self.forces[:, SENSOR.body_ids, 2] = 10.
        self.env.scene.sensors = {'contact_forces': NS(data=NS(
            net_forces_w=self.forces,
            net_forces_w_history=torch.full((8, 3, 9, 3), 100.)))}

    def reward(self):
        return self.fn(self.env, ASSET, SENSOR)

    def test_stationary_world_feet_are_free_under_body_translation(self):
        self.data.root_lin_vel_b[:, 1] = .3
        torch.testing.assert_close(self.reward(), torch.zeros(8))

    def test_one_loaded_sliding_foot_is_penalized_with_independent_sensor_indices(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids[0], 0] = .23
        torch.testing.assert_close(self.reward(), torch.full((8,), .2))
        self.forces[:, SENSOR.body_ids[0], 2] = 0.
        torch.testing.assert_close(self.reward(), torch.zeros(8))

    def test_unloaded_swing_and_stale_contact_history_do_not_create_slip(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids, 1] = 1.
        self.forces.zero_()
        torch.testing.assert_close(self.reward(), torch.zeros(8))

    def test_vertical_foot_motion_is_not_planar_slip(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids, 2] = 1.
        torch.testing.assert_close(self.reward(), torch.zeros(8))

    def test_small_speeds_have_a_continuous_deadband_and_feet_are_summed(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids, 0] = torch.tensor([.02, .03, .04, .13])
        torch.testing.assert_close(self.reward(), torch.full((8,), .11))

    def test_vertical_force_threshold_ignores_light_touch_and_horizontal_impact(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids[0], 0] = .23
        self.forces[:, SENSOR.body_ids[0], 0] = 100.
        self.forces[:, SENSOR.body_ids[0], 2] = torch.tensor([0., 1., 4.9, 5., 5.1, 10., 10., 10.])
        torch.testing.assert_close(self.reward(), torch.tensor([0., 0., 0., 0., .2, .2, .2, .2]))

    def test_stand_deadbands_disable_cost_while_lateral_and_both_yaw_signs_activate(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids[0], 0] = .23
        self.env.command_manager.get_command('base_velocity')[:] = torch.tensor([
            [0., 0., 0.], [.03, .03, 0.], [0., 0., .09],
            [0., .2, 0.], [0., -.2, 0.], [0., 0., .8], [0., 0., -.8], [-.2, 0., 0.]])
        torch.testing.assert_close(self.reward(), torch.tensor([0., 0., 0., .2, .2, .2, .2, .2]))

    def test_complex_terrain_receives_quarter_cost_and_terrain_types_are_live(self):
        self.env.scene.terrain.cfg.terrain_type = 'generator'
        self.data.body_lin_vel_w[:, ASSET.body_ids, 0] = .23
        torch.testing.assert_close(self.reward(), torch.tensor([.8, .8, .2, .2, .2, .8, .2, .2]))
        self.env.scene.terrain.terrain_types[:] = 2
        torch.testing.assert_close(self.reward(), torch.full((8,), .2))

    def test_reset_angular_and_push_release_cost_but_tilt_vertical_and_yaw_do_not(self):
        from gogo_learn.dreamwaq.terrain_posture import mark_posture_push
        self.data.body_lin_vel_w[:, ASSET.body_ids[0], 0] = .23
        self.env.episode_length_buf[0] = 10
        self.data.projected_gravity_b[1] = torch.tensor([.6, 0., -.8])
        self.data.root_ang_vel_b[2, 0] = 3.
        self.data.root_lin_vel_b[3, 2] = 1.
        mark_posture_push(self.env, torch.tensor([4]))
        self.data.root_ang_vel_b[5:, 2] = 2.
        torch.testing.assert_close(self.reward(), torch.tensor([0., .2, 0., .2, 0., .2, .2, .2]))
        self.env.common_step_counter += 50
        self.assertAlmostEqual(self.reward()[4].item(), .2)

    def test_complex_sliding_cost_survives_tilt_and_both_vertical_velocity_signs(self):
        self.env.scene.terrain.cfg.terrain_type = 'generator'
        self.env.scene.terrain.terrain_types[:] = 2
        self.data.body_lin_vel_w[:, ASSET.body_ids[0], 0] = .23
        self.data.projected_gravity_b[:] = torch.tensor([.6, 0., -.8])
        self.data.root_lin_vel_b[:, 2] = torch.tensor([-2., -1., -.65, -.3, .3, .65, 1., 2.])
        torch.testing.assert_close(self.reward(), torch.full((8,), .05))

    def test_tilt_and_vertical_gates_can_be_restored_independently(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids[0], 0] = .23
        self.data.projected_gravity_b[0] = torch.tensor([.6, 0., -.8])
        self.data.root_lin_vel_b[1, 2] = 1.
        self.data.projected_gravity_b[2] = torch.tensor([.6, 0., -.8])
        self.data.root_lin_vel_b[2, 2] = -1.
        tilt = self.fn(self.env, ASSET, SENSOR, use_tilt_gate=True)
        vertical = self.fn(self.env, ASSET, SENSOR, use_vertical_velocity_gate=True)
        both = self.fn(self.env, ASSET, SENSOR, use_tilt_gate=True, use_vertical_velocity_gate=True)
        torch.testing.assert_close(tilt, torch.tensor([0., .2, 0., .2, .2, .2, .2, .2]))
        torch.testing.assert_close(vertical, torch.tensor([.2, 0., 0., .2, .2, .2, .2, .2]))
        torch.testing.assert_close(both, torch.tensor([0., 0., 0., .2, .2, .2, .2, .2]))

    def test_angular_taper_still_applies_when_tilt_and_vertical_gates_are_disabled(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids[0], 0] = .23
        self.data.projected_gravity_b[:] = torch.tensor([.6, 0., -.8])
        self.data.root_lin_vel_b[:, 2] = 2.
        self.data.root_ang_vel_b[:, 0] = torch.tensor([0., 1., 1.5, 2., 2.5, 3., 4., 5.])
        torch.testing.assert_close(self.reward(), torch.tensor([.2, .2, .15, .1, .05, 0., 0., 0.]))

    def test_episode_start_boundary_still_applies_during_tilted_sliding(self):
        self.data.body_lin_vel_w[:, ASSET.body_ids[0], 0] = .23
        self.data.projected_gravity_b[:] = torch.tensor([.6, 0., -.8])
        self.env.episode_length_buf[:] = torch.tensor([0, 10, 36, 37, 38, 39, 40, 100])
        torch.testing.assert_close(self.reward(), torch.tensor([0., 0., 0., 0., .2, .2, .2, .2]))


if __name__ == '__main__':
    unittest.main()
