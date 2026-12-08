"""Exercise actual IsaacLab heading feedback, not just saved heading flags."""
import math
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.pace_test_app import simulation_app  # noqa: F401
import pytest
import torch
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab_ext.a1_locomotion.categorical_velocity_command import CategoricalVelocityCommand
from training.isaaclab_train import _gogo_apply_terrain_and_command_overrides


def make_command(heading=True, count=2048):
    cfg = UniformVelocityCommandCfg(
        asset_name='robot', resampling_time_range=(10., 10.), debug_vis=False,
        heading_command=heading, rel_heading_envs=1., rel_standing_envs=0.,
        heading_control_stiffness=.5,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1., 1.2), lin_vel_y=(-.3, .3),
            ang_vel_z=(-2., 2.), heading=(-math.pi, math.pi)),
    )
    cfg.min_abs_x, cfg.min_abs_y, cfg.min_abs_yaw = .1, .08, .12
    robot = NS(data=NS(heading_w=torch.zeros(count), root_lin_vel_b=torch.zeros(count, 3),
                       root_ang_vel_b=torch.zeros(count, 3)))
    env = NS(device='cpu', num_envs=count, step_dt=.02, scene={'robot': robot})
    return CategoricalVelocityCommand(cfg, env)


def test_heading_feedback_preserves_direct_families_through_rotation():
    torch.manual_seed(42)
    cmd = make_command()
    cmd._resample_command(torch.arange(2048))
    direct = cmd.command.clone()
    mixed = (direct != 0.).all(dim=1)
    assert mixed.any() and (~mixed & ~cmd.is_standing_env).any()
    assert torch.equal(cmd.is_heading_env, mixed), 'Only mixed commands may use random heading'
    assert cmd.heading_target.min() < -3. and cmd.heading_target.max() > 3.
    cmd._update_command()
    assert torch.equal(cmd.command[cmd.is_standing_env], torch.zeros_like(cmd.command[cmd.is_standing_env]))
    assert torch.equal(cmd.command[~mixed], direct[~mixed])
    assert torch.allclose(cmd.command[mixed, 2], .5 * cmd.heading_target[mixed], atol=1e-6)
    before = cmd.command[:, 2].clone()
    cmd.robot.data.heading_w.add_(.4)
    cmd._update_command()
    assert not torch.equal(before[mixed], cmd.command[mixed, 2]), 'Heading feedback must react to robot rotation'
    assert torch.equal(cmd.command[~mixed], direct[~mixed])
    cmd._update_metrics()
    assert torch.equal(cmd.metrics['heading_active_fraction'], mixed.float())


def test_all_six_families_keep_their_actual_command_contract():
    cmd = make_command(count=6)
    direct = torch.tensor([[0.,0.,0.], [.4,0.,0.], [0.,.2,0.],
                           [0.,0.,-1.8], [.4,.2,0.], [.4,.2,.8]])
    with patch('isaaclab_ext.a1_locomotion.categorical_velocity_command.sample_velocity_categories',
               return_value=(direct.clone(), torch.arange(6))):
        cmd._resample_command(torch.arange(6))
    cmd.heading_target[:] = 1.
    cmd._update_command()
    torch.testing.assert_close(cmd.command[:5], direct[:5])
    assert cmd.command[5, 2].item() == pytest.approx(.5)
    cmd.robot.data.heading_w[:] = .6
    cmd._update_command()
    torch.testing.assert_close(cmd.command[:5], direct[:5])
    assert cmd.command[5, 2].item() == pytest.approx(.2)


def test_partial_resampling_clears_old_heading_eligibility_without_touching_other_envs():
    cmd = make_command(count=6)
    cmd.cfg.category_probabilities = (0.,0.,0.,0.,0.,1.)
    cmd._resample_command(torch.arange(6))
    previous = cmd.command.clone()
    direct = torch.tensor([[0.,0.,0.], [0.,-.2,0.], [0.,0.,1.8]])
    ids = torch.tensor([4,0,2])
    with patch('isaaclab_ext.a1_locomotion.categorical_velocity_command.sample_velocity_categories',
               return_value=(direct.clone(), torch.tensor([0,2,3]))):
        cmd._resample_command(ids)
    assert not cmd.is_heading_env[ids].any()
    assert cmd.is_heading_env[[1,3,5]].all()
    torch.testing.assert_close(cmd.command[[1,3,5]], previous[[1,3,5]])
    cmd._update_command()
    torch.testing.assert_close(cmd.command[ids], direct)


def test_partial_heading_resample_does_not_touch_other_environment_targets():
    cmd = make_command(count=8)
    cmd.cfg.category_probabilities = (0.,0.,0.,0.,0.,1.)
    cmd.heading_target.fill_(7.)
    ids = torch.tensor([6, 1, 4])
    cmd._resample_command(ids)
    untouched = torch.tensor([0, 2, 3, 5, 7])
    assert cmd.is_heading_env[ids].all()
    assert (cmd.heading_target[ids].abs() <= math.pi).all()
    assert (cmd.heading_target[untouched] == 7.).all()
    assert not cmd.is_heading_env[untouched].any()


def test_heading_disabled_keeps_direct_yaw_and_zero_heading_flags():
    cmd = make_command(heading=False)
    cmd._resample_command(torch.arange(2048))
    assert not cmd.is_heading_env.any()
    before = cmd.command.clone()
    cmd.robot.data.heading_w.add_(1.)
    cmd._update_command()
    assert torch.equal(before, cmd.command)


def test_heading_wraps_error_then_applies_configured_rate_limit():
    cmd = make_command(count=3)
    cmd._resample_command(torch.arange(3))
    cmd.is_standing_env[:] = False
    cmd.is_heading_env[:] = True
    cmd.heading_target[:] = torch.tensor([-math.pi + .1, 3., -3.])
    cmd.robot.data.heading_w[:] = torch.tensor([math.pi - .1, 0., 0.])
    cmd.cfg.ranges.ang_vel_z = (-1., 1.)
    cmd._update_command()
    assert torch.allclose(cmd.command[:, 2], torch.tensor([.1, 1., -1.]), atol=1e-6)


def test_runtime_heading_override_enables_go2_feedback_and_preserves_requested_yaw():
    cfg = NS(commands=NS(base_velocity=make_command().cfg),
             curriculum=NS(command_velocity=NS(params={'max_range_yaw': (-1.5, 1.5)})))
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_heading_envs = 0.
    with patch.dict(os.environ, {'GOGO_HEADING_CONTROL': '1', 'GOGO_COMMAND_RANGE_YAW': '-2,2'}, clear=True):
        _gogo_apply_terrain_and_command_overrides(cfg)
    cmd = cfg.commands.base_velocity
    assert cmd.heading_command and cmd.rel_heading_envs == 1.
    assert cmd.heading_control_stiffness == .5
    assert cmd.resampling_time_range == (10., 10.)
    assert cmd.ranges.heading == (-math.pi, math.pi)
    assert cmd.ranges.ang_vel_z == (-2., 2.)
    assert cfg.curriculum.command_velocity.params['max_range_yaw'] == (-2., 2.)
    assert cfg.curriculum.command_velocity.params['restore_yaw_range'] is False


def test_runtime_heading_rejects_invalid_switch():
    with patch.dict(os.environ, {'GOGO_HEADING_CONTROL': 'maybe'}, clear=True), pytest.raises(ValueError):
        _gogo_apply_terrain_and_command_overrides(NS())


def test_flat50_retains_all_nonflat_families_geometry_and_relative_shares():
    from isaaclab_ext.a1_locomotion.variable_tread_env_cfg import GogoA1PaceDreamWaQAMPVariableTreadZeroOffsetEnvCfg
    with patch.dict(os.environ, {'GOGO_TERRAIN_FLAT_RATIO': '.30', 'GOGO_TRAIN_TERRAIN_PRESET': 'mixed'}):
        old = GogoA1PaceDreamWaQAMPVariableTreadZeroOffsetEnvCfg()
    with patch.dict(os.environ, {'GOGO_TERRAIN_FLAT_RATIO': '.50', 'GOGO_TRAIN_TERRAIN_PRESET': 'mixed'}):
        new = GogoA1PaceDreamWaQAMPVariableTreadZeroOffsetEnvCfg()
    before = old.scene.terrain.terrain_generator.sub_terrains
    after = new.scene.terrain.terrain_generator.sub_terrains
    assert before.keys() == after.keys()
    assert after['flat'].proportion == .50
    assert sum(t.proportion for t in after.values()) == pytest.approx(1.)
    for family in after:
        left, right = before[family].to_dict(), after[family].to_dict()
        a, b = left.pop('proportion'), right.pop('proportion')
        assert left == right
        if family != 'flat':
            assert b == pytest.approx(a * .50 / .70)


def test_contact_slip_runtime_opt_in_retains_clearance_and_recovery_configuration():
    from isaaclab_ext.a1_locomotion.variable_tread_env_cfg import GogoA1PaceDreamWaQAMPVariableTreadZeroOffsetEnvCfg
    options = {'GOGO_TERRAIN_POSTURE':'1', 'GOGO_DISABLE_HIP_PENALTIES':'1',
               'GOGO_TERRAIN_FLAT_RATIO':'.5'}
    with patch.dict(os.environ, options):
        cfg = GogoA1PaceDreamWaQAMPVariableTreadZeroOffsetEnvCfg()
        assert cfg.rewards.pace_foot_slide is None
        clearance = cfg.rewards.dreamwaq_foot_clearance.to_dict()
        with patch.dict(os.environ, {'GOGO_CONTACT_SLIP_WEIGHT':'-.1'}):
            _gogo_apply_terrain_and_command_overrides(cfg)
    term = cfg.rewards.pace_foot_slide
    assert term is not None, 'Contact-slip opt-in must wire the actual training reward'
    assert term.func.__name__ == 'contact_foot_slip'
    assert term.weight == -.1
    assert term.params['contact_threshold'] == 5.
    assert term.params['speed_deadband'] == .03
    assert term.params['complex_scale'] == .25
    assert term.params['asset_cfg'].body_names == ['FL_foot','FR_foot','RL_foot','RR_foot']
    assert term.params['sensor_cfg'].body_names == ['FL_foot','FR_foot','RL_foot','RR_foot']
    assert cfg.events.push_robot.func.__name__ == 'push_with_posture_grace'
    assert cfg.rewards.dreamwaq_foot_clearance.to_dict() == clearance
    assert cfg.rewards.posture_hip_excess is None


@pytest.mark.parametrize('weight', ['0', '.1', 'nan', '-inf'])
def test_invalid_contact_slip_weight_is_rejected_before_mutating_config(weight):
    cfg = NS(rewards=NS(pace_foot_slide=None), terrain_posture_enabled=True)
    with patch.dict(os.environ, {'GOGO_CONTACT_SLIP_WEIGHT':weight}, clear=True), pytest.raises(ValueError):
        _gogo_apply_terrain_and_command_overrides(cfg)
    assert cfg.rewards.pace_foot_slide is None


def test_contact_slip_requires_existing_push_recovery_wiring():
    with patch.dict(os.environ, {'GOGO_CONTACT_SLIP_WEIGHT':'-.1'}, clear=True), pytest.raises(ValueError, match='posture'):
        _gogo_apply_terrain_and_command_overrides(NS())
