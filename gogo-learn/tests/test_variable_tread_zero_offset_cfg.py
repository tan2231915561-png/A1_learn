"""The current terrain continuation must retain the approved motor offsets."""
import importlib
import os
from unittest.mock import patch

from tests.pace_test_app import simulation_app  # noqa: F401
import gymnasium as gym
import isaaclab_ext.a1_locomotion  # noqa: F401
import pytest
import torch
from types import SimpleNamespace
from training.isaaclab_train import _gogo_verify_a1_motor_runtime
from isaaclab_ext.a1_locomotion.pace_actuator_cfg import A1_PACE_JOINT_ORDER
from isaaclab_ext.a1_locomotion.variable_tread_env_cfg import (
    GogoA1PaceDreamWaQAMPVariableTreadEnvCfg,
    GogoA1PaceDreamWaQAMPVariableTreadPlayEnvCfg,
)


@pytest.mark.parametrize('task,parent,training', [
    ('Gogo-A1-PACE-DreamWaQ-AMP-Terrain-VariableTread-ZeroOffset-v0', GogoA1PaceDreamWaQAMPVariableTreadEnvCfg, True),
    ('Gogo-A1-PACE-DreamWaQ-AMP-VariableTread-ZeroOffset-Play-v0', GogoA1PaceDreamWaQAMPVariableTreadPlayEnvCfg, False),
])
def test_only_zero_offset_contract_changes(task, parent, training):
    assert task in gym.registry
    module, name = gym.spec(task).kwargs['env_cfg_entry_point'].split(':')
    cls = getattr(importlib.import_module(module), name)
    with patch.dict(os.environ, {'GOGO_TERRAIN_FLAT_RATIO':'.25','GOGO_TERRAIN_NUM_COLS':'200'}):
        old, new = parent(), cls()
    assert new.scene.robot.actuators['base_legs'].encoder_bias == 0.
    assert new.motor_zero_offset_contract == 'go2_startup_uniform_pm0035_v1'
    if training:
        assert new.events.motor_zero_offset.mode == 'startup'
        assert new.events.motor_zero_offset.params['offset_range'] == (-.035, .035)
    else:
        assert new.events.motor_zero_offset is None
    before, after = old.to_dict(), new.to_dict()
    after.pop('motor_zero_offset_contract')
    after['events'].pop('motor_zero_offset')
    before['scene']['robot']['actuators']['base_legs'].pop('encoder_bias')
    after['scene']['robot']['actuators']['base_legs'].pop('encoder_bias')
    assert before == after, 'Preserve all other terrain/dynamics/reward/observation/AMP settings'


def runtime_env(offset=.02):
    motor = type('PaceDCMotor', (), {})()
    motor.cfg = SimpleNamespace(encoder_bias=0.)
    motor.encoder_bias = torch.full((4,12),offset)
    term = SimpleNamespace(_joint_names=list(A1_PACE_JOINT_ORDER))
    base = SimpleNamespace(scene={'robot':SimpleNamespace(actuators={'base_legs':motor})},
        action_manager=SimpleNamespace(get_term=lambda name:term),physics_dt=.002,
        cfg=SimpleNamespace(sim=SimpleNamespace(dt=.002),decimation=10,
                            motor_zero_offset_contract='go2_startup_uniform_pm0035_v1'))
    return SimpleNamespace(unwrapped=base)


@pytest.mark.parametrize('offset',[.098,float('nan')])
def test_runtime_contract_rejects_fitted_or_nonfinite_offsets(offset):
    with pytest.raises(RuntimeError):
        _gogo_verify_a1_motor_runtime(runtime_env(offset),'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-VariableTread-ZeroOffset-v0')


def test_runtime_contract_records_actual_samples():
    env = runtime_env()
    _gogo_verify_a1_motor_runtime(env,'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-VariableTread-ZeroOffset-v0')
    stats=env.unwrapped._gogo_motor_zero_offset_verification
    assert stats['num_envs']==4 and stats['num_joints']==12
    assert stats['min']==pytest.approx(.02)
    with pytest.raises(RuntimeError):
        _gogo_verify_a1_motor_runtime(env,'Gogo-A1-PACE-DreamWaQ-AMP-VariableTread-ZeroOffset-Play-v0')


def test_nohip_airtime_continuation_wires_actual_task_and_thirty_percent_flat():
    task='Gogo-A1-PACE-DreamWaQ-AMP-Terrain-VariableTread-ZeroOffset-v0'
    module,name=gym.spec(task).kwargs['env_cfg_entry_point'].split(':')
    with patch.dict(os.environ,{
        'GOGO_TERRAIN_FLAT_RATIO':'.30','GOGO_TERRAIN_NUM_COLS':'200',
        'GOGO_TERRAIN_POSTURE':'1','GOGO_DISABLE_HIP_PENALTIES':'1',
        'GOGO_FEET_AIR_TIME_WEIGHT':'1','GOGO_FEET_AIR_TIME_MODE':'omnidirectional_positive',
        'GOGO_FEET_AIR_TIME_THRESHOLD':'.20',
    }):
        cfg=getattr(importlib.import_module(module),name)()
    assert cfg.rewards.feet_air_time.func.__name__=='feet_air_time_positive'
    assert cfg.rewards.feet_air_time.params['threshold']==.20
    assert cfg.rewards.feet_air_time.params['max_air_time']==.35
    for name in ('posture_hip_excess','rear_hip_limit','hip_joint_deviation',
                 'standing_hip_joint_deviation','pace_hip_abduction_symmetry'):
        assert getattr(cfg.rewards,name,None) is None
    assert cfg.rewards.posture_low_height.params['hip_asset_cfg'].joint_names==[
        'FL_hip_joint','FR_hip_joint','RL_hip_joint','RR_hip_joint']
    assert cfg.rewards.base_height_l2.weight==-10.
    assert cfg.rewards.flat_orientation_l2.weight==-1.
    assert cfg.events.motor_zero_offset.params['offset_range']==(-.035,.035)
    generator=cfg.scene.terrain.terrain_generator
    assert generator.sub_terrains['flat'].proportion==.30
    assert sum(t.proportion for t in generator.sub_terrains.values())==pytest.approx(1.)
    import numpy as np
    cumulative=np.cumsum([t.proportion for t in generator.sub_terrains.values()])
    labels=np.searchsorted(cumulative,np.arange(generator.num_cols)/generator.num_cols+.001,side='right')
    assert sum(labels==0)==60


def test_flatrough_preset_changes_only_terrain_families_in_actual_training_task():
    task = 'Gogo-A1-PACE-DreamWaQ-AMP-Terrain-VariableTread-ZeroOffset-v0'
    module, name = gym.spec(task).kwargs['env_cfg_entry_point'].split(':')
    cls = getattr(importlib.import_module(module), name)
    overrides = {'GOGO_TERRAIN_FLAT_RATIO': '.30', 'GOGO_TERRAIN_NUM_COLS': '200',
                 'GOGO_TERRAIN_POSTURE': '1', 'GOGO_DISABLE_HIP_PENALTIES': '1'}
    with patch.dict(os.environ, {**overrides, 'GOGO_TRAIN_TERRAIN_PRESET': 'mixed'}):
        old = cls()
    with patch.dict(os.environ, {**overrides, 'GOGO_TRAIN_TERRAIN_PRESET': 'flat_rough'}):
        new = cls()
    gen = new.scene.terrain.terrain_generator
    assert list(gen.sub_terrains) == ['flat', 'random_rough']
    assert gen.sub_terrains['flat'].proportion == .30
    assert gen.sub_terrains['random_rough'].proportion == pytest.approx(.70)
    before, after = old.to_dict(), new.to_dict()
    old_terrains = before['scene']['terrain']['terrain_generator'].pop('sub_terrains')
    new_terrains = after['scene']['terrain']['terrain_generator'].pop('sub_terrains')
    assert after['scene']['terrain']['terrain_generator']['num_cols'] == 20
    assert before['scene']['terrain']['terrain_generator'].pop('num_cols') == 200
    after['scene']['terrain']['terrain_generator'].pop('num_cols')
    for family in new_terrains:
        original = dict(old_terrains[family])
        original['proportion'] = new_terrains[family]['proportion']
        assert original == new_terrains[family]
    assert before == after
    import numpy as np
    cumulative = np.cumsum([t.proportion for t in gen.sub_terrains.values()])
    labels = np.searchsorted(cumulative, np.arange(gen.num_cols) / gen.num_cols + .001, side='right')
    assert np.bincount(labels).tolist() == [6, 14]
