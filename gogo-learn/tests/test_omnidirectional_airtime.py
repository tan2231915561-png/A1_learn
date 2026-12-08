"""Task-level airtime behavior; no simulator required."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from tests.test_optional_feet_air_time import load_function, OptionalFeetAirTimeTest

ROOT = Path(__file__).resolve().parents[1]


class OmnidirectionalAirtimeTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('gogo_learn.dreamwaq.airtime'),
                             'Repaired airtime module is missing')
        from gogo_learn.dreamwaq.airtime import feet_air_time_positive
        self.fn = feet_air_time_positive

    def reward(self, times, contacts, commands, ids=None):
        self.tolerance = None
        def first_contact(dt, abs_tol):
            self.assertEqual(dt, .02)
            self.tolerance = abs_tol
            return torch.tensor(contacts, dtype=torch.bool)
        sensor = NS(data=NS(last_air_time=torch.tensor(times)), compute_first_contact=first_contact)
        env = NS(step_dt=.02, scene=NS(sensors={'contact_forces': sensor}),
                 command_manager=NS(get_command=lambda _: torch.tensor(commands)))
        return self.fn(env, 'base_velocity', NS(name='contact_forces', body_ids=ids or [0,1,2,3]))

    def test_forward_backward_lateral_and_both_pure_turns_earn_expert_flight_reward(self):
        commands = [[.6,0.,0.],[-.6,0.,0.],[0.,.25,0.],[0.,-.25,0.],[0.,0.,.8],[0.,0.,-.8]]
        result = self.reward([[.26,0.,0.,0.]]*6, [[True,False,False,False]]*6, commands)
        torch.testing.assert_close(result, torch.full((6,), .06))

    def test_standing_and_command_deadbands_disable_reward(self):
        result = self.reward([[.3]*4]*4, [[True]*4]*4,
                             [[0.,0.,0.],[.03,.03,0.],[0.,0.,.09],[0.,-.08,0.]])
        torch.testing.assert_close(result, torch.tensor([0.,0.,0.,.4]))

    def test_short_flights_are_nonnegative_and_long_flights_saturate(self):
        result = self.reward([[t,0.,0.,0.] for t in (.05,.20,.24,.35,.8)],
                             [[True,False,False,False]]*5, [[-.4,0.,0.]]*5)
        torch.testing.assert_close(result, torch.tensor([0.,0.,.04,.15,.15]))

    def test_only_selected_feet_at_touchdown_contribute(self):
        result = self.reward([[.35,.26,.35,.35,.30]], [[True,True,True,False,True]],
                             [[0.,0.,-.5]], ids=[1,3,4])
        torch.testing.assert_close(result, torch.tensor([.16]))

    def test_sustained_contact_has_no_repeated_reward(self):
        result = self.reward([[.35]*4], [[False]*4], [[.5,0.,0.]])
        self.assertEqual(result.item(),0.)

    def test_first_contact_comparison_allows_timer_rounding_but_not_a_physics_step(self):
        self.reward([[.26]*4], [[True]*4], [[.5,0.,0.]])
        self.assertGreaterEqual(self.tolerance,1e-6)
        self.assertLess(self.tolerance,.002/10)


class RepairConfigurationTest(OptionalFeetAirTimeTest):
    def configure_repaired(self, cfg, **extra):
        options = {'GOGO_FEET_AIR_TIME_WEIGHT':'1.0',
                   'GOGO_FEET_AIR_TIME_MODE':'omnidirectional_positive', **extra}
        with patch.dict(os.environ, options, clear=True):
            self.configure(cfg)

    def test_repair_mode_selects_new_callable_and_expert_compatible_defaults(self):
        cfg=self.cfg()
        self.configure_repaired(cfg)
        self.assertEqual(cfg.rewards.feet_air_time.func.__name__,'feet_air_time_positive')
        for key,value in dict(threshold=.20,max_air_time=.35,linear_threshold=.05,yaw_threshold=.10).items():
            self.assertEqual(cfg.rewards.feet_air_time.params[key],value)
        self.assertEqual(cfg.rewards.feet_air_time.weight,1.)
        self.assertEqual(cfg.rewards.dreamwaq_foot_clearance.weight,-.75)

    def test_invalid_repair_parameters_do_not_mutate_cfg(self):
        for key,value in (('GOGO_FEET_AIR_TIME_MODE','typo'),
                          ('GOGO_FEET_AIR_TIME_THRESHOLD','.4'),
                          ('GOGO_FEET_AIR_TIME_MAX','nan'),
                          ('GOGO_FEET_AIR_TIME_MAX','-.1'),
                          ('GOGO_FEET_AIR_TIME_LINEAR_THRESHOLD','-.1'),
                          ('GOGO_FEET_AIR_TIME_YAW_THRESHOLD','inf')):
            with self.subTest(key=key,value=value):
                cfg=self.cfg()
                with self.assertRaises(ValueError):
                    self.configure_repaired(cfg,**{key:value})
                self.assertIsNone(cfg.rewards.feet_air_time)
                self.assertFalse(cfg.scene.contact_forces.track_air_time)


class NoHipConfigurationTest(unittest.TestCase):
    def test_disabling_hip_terms_retains_height_and_general_joint_limit_costs(self):
        path=ROOT/'isaaclab_ext/a1_locomotion/terrain_posture_cfg.py'
        disable=load_function(path,'disable_hip_penalties',{})
        hips=('posture_hip_excess','rear_hip_limit','hip_joint_deviation',
              'standing_hip_joint_deviation','pace_hip_abduction_symmetry')
        height,limits=object(),object()
        cfg=NS(rewards=NS(**{k:object() for k in hips},base_height_l2=height,dof_pos_limits=limits))
        disable(cfg)
        self.assertTrue(all(getattr(cfg.rewards,k) is None for k in hips))
        self.assertIs(cfg.rewards.base_height_l2,height)
        self.assertIs(cfg.rewards.dof_pos_limits,limits)


if __name__=='__main__':
    unittest.main()
