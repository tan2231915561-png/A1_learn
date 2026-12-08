import math
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gogo_learn.dreamwaq.terrain_training_monitor import assess_windows, confirm_plateau, remaining_budget, inspect_experiment
from gogo_learn.dreamwaq.amp_reward_config import get_reward_profile


FAMILIES = ('pyramid_stairs', 'pyramid_stairs_inv', 'boxes', 'random_rough', 'hf_pyramid_slope', 'hf_pyramid_slope_inv')


def windows(gains=(0., 0., 0.)):
    return [dict(complex=2.+gain, failure=.1, top_stairs=0., top_stairs_inv=0.,
                 **{name: 2.+gain for name in FAMILIES}) for gain in gains]


class TerrainTrainingMonitorTest(unittest.TestCase):
    def test_boost_profiles_change_only_linear_weight(self):
        original=get_reward_profile('terrain_go2_tracking_no_hip')
        for name,weight in [('terrain_go2_tracking_no_hip_lin120',1.2),('terrain_go2_tracking_no_hip_lin144',1.44)]:
            profile=get_reward_profile(name)
            self.assertEqual(profile['track_lin_vel_xy_exp'],dict(weight=weight,std=.5,std_y=.5))
            self.assertEqual({k:v for k,v in original.items() if k!='track_lin_vel_xy_exp'},
                             {k:v for k,v in profile.items() if k!='track_lin_vel_xy_exp'})

    def test_flat_trend_is_plateau_candidate(self):
        self.assertEqual(assess_windows(windows())['decision'],'plateau_candidate')

    def test_growing_terrain_continues_without_boost(self):
        self.assertEqual(assess_windows(windows((0.,.3,.6)))['decision'],'continue')

    def test_improving_stair_family_prevents_boost(self):
        w=windows(); w[-1]['pyramid_stairs_inv']+=.3
        self.assertEqual(assess_windows(w)['decision'],'continue')

    def test_top_level_recycling_prevents_boost(self):
        w=windows();w[-1]['top_stairs_inv']=.25
        self.assertEqual(assess_windows(w)['decision'],'continue')

    def test_recent_growth_is_not_hidden_by_old_regression(self):
        self.assertEqual(assess_windows(windows((0.,-.3,0.)))['decision'],'continue')

    def test_intermediate_growth_prevents_premature_boost(self):
        self.assertEqual(assess_windows(windows((0.,.5,0.)))['decision'],'continue')

    def test_regressing_stability_requires_attention(self):
        w=windows();w[-1]['failure']=.17
        self.assertEqual(assess_windows(w)['decision'],'attention')

    def test_missing_and_nonfinite_data_cannot_trigger_boost(self):
        for broken in [windows()[:2],windows()]:
            if len(broken)==3: broken[-1]['complex']=math.nan
            self.assertEqual(assess_windows(broken)['decision'],'insufficient')

    def test_plateau_needs_two_well_spaced_fresh_observations(self):
        prior={'step':30000,'time':10000.,'decision':'plateau_candidate'}
        self.assertFalse(confirm_plateau(prior,step=30200,now=11000.))
        self.assertFalse(confirm_plateau(prior,step=30100,now=12000.))
        self.assertTrue(confirm_plateau(prior,step=30200,now=12000.))
        self.assertFalse(confirm_plateau(None,step=30200,now=12000.))

    def test_restart_budget_counts_saved_updates_not_repeated_labels(self):
        self.assertEqual(remaining_budget(10000,0,25499,27000),8498)
        self.assertEqual(remaining_budget(10000,1502,27000,28000),7497)
        with self.assertRaises(ValueError): remaining_budget(10000,0,25499,25498)

    def test_exit_before_first_scalar_is_recorded_as_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'out.log').write_text('')
            (root/'err.log').write_text('')
            state=dict(repo=str(root),boost_stage=0,segments=[dict(index=0,launch=dict(
                RunName='test_run',Stdout=str(root/'out.log'),Stderr=str(root/'err.log')))])
            (root/'experiment.json').write_text(json.dumps(state))
            with patch('psutil.process_iter',return_value=[]):
                report=inspect_experiment(root,record=True)
            self.assertEqual(report['decision'],'failed')
            self.assertEqual(json.loads((root/'monitor_report.json').read_text())['decision'],'failed')


if __name__=='__main__': unittest.main()
