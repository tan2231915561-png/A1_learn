"""Bounded rough continuation with 30% of each stair family using variable treads."""
from copy import deepcopy
from dataclasses import fields
import os

from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg
from .go2_motor_zero_offset import randomize_go2_motor_zero_offset
from .bounded_rough_env_cfg import (
    GogoA1PaceDreamWaQAMPBoundedRoughEnvCfg,
    GogoA1PaceDreamWaQAMPBoundedRoughPlayEnvCfg,
)
from .variable_tread_terrain import (
    MeshVariableTreadPyramidStairsTerrainCfg,
    MeshVariableTreadInvertedPyramidStairsTerrainCfg,
)


def _apply_variable_treads(cfg):
    generator = cfg.scene.terrain.terrain_generator
    classes = {
        'pyramid_stairs': MeshVariableTreadPyramidStairsTerrainCfg,
        'pyramid_stairs_inv': MeshVariableTreadInvertedPyramidStairsTerrainCfg,
    }
    terrains = {}
    for name, original in generator.sub_terrains.items():
        if name not in classes:
            terrains[name] = original
            continue
        terrains[name] = original.replace(proportion=original.proportion * .7)
        kwargs = {field.name: deepcopy(getattr(original, field.name))
                  for field in fields(original) if field.name != 'function'}
        variable = classes[name](**kwargs)
        variable.proportion = original.proportion * .3
        # Adjacent insertion preserves the parent family's cumulative boundary,
        # hence saved terrain columns retain their family and stair direction.
        terrains[name + '_variable'] = variable
    generator.sub_terrains = terrains


def _apply_training_terrain_preset(cfg):
    """Select the final training families after bounded rough and stair wiring."""
    preset = os.environ.get('GOGO_TRAIN_TERRAIN_PRESET', 'mixed').strip().lower()
    if preset == 'mixed':
        return
    if preset != 'flat_rough':
        raise ValueError('GOGO_TRAIN_TERRAIN_PRESET must be mixed or flat_rough')
    generator = cfg.scene.terrain.terrain_generator
    flat = generator.sub_terrains['flat']
    rough = generator.sub_terrains['random_rough']
    generator.sub_terrains = {
        'flat': flat.replace(proportion=flat.proportion),
        'random_rough': rough.replace(proportion=1.0 - flat.proportion),
    }
    # A rough-heavy200-column height-field mesh can exceed PhysX cooking capacity.
    # Keep per-tile geometry and roughness; bound total terrain triangle count.
    generator.num_cols = min(generator.num_cols, 20)


@configclass
class GogoA1PaceDreamWaQAMPVariableTreadEnvCfg(GogoA1PaceDreamWaQAMPBoundedRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_variable_treads(self)


@configclass
class GogoA1PaceDreamWaQAMPVariableTreadPlayEnvCfg(GogoA1PaceDreamWaQAMPBoundedRoughPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_variable_treads(self)


@configclass
class GogoA1PaceDreamWaQAMPVariableTreadZeroOffsetEnvCfg(GogoA1PaceDreamWaQAMPVariableTreadEnvCfg):
    """Restore the approved startup distribution without changing motor dynamics."""

    motor_zero_offset_contract: str = 'go2_startup_uniform_pm0035_v1'

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators['base_legs'].encoder_bias = 0.0
        _apply_training_terrain_preset(self)
        self.events.motor_zero_offset = EventTermCfg(
            func=randomize_go2_motor_zero_offset,
            mode='startup',
            params={'offset_range':(-.035,.035)},
        )
        if os.environ.get('GOGO_TERRAIN_POSTURE', '0') == '1':
            from .terrain_posture_cfg import apply_terrain_posture
            apply_terrain_posture(self)
        if os.environ.get('GOGO_DISABLE_HIP_PENALTIES', '0') == '1':
            from .terrain_posture_cfg import disable_hip_penalties
            disable_hip_penalties(self)


@configclass
class GogoA1PaceDreamWaQAMPVariableTreadZeroOffsetPlayEnvCfg(GogoA1PaceDreamWaQAMPVariableTreadPlayEnvCfg):
    """Nominal inference uses zero offsets, as in the approved original design."""

    motor_zero_offset_contract: str = 'go2_startup_uniform_pm0035_v1'

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators['base_legs'].encoder_bias = 0.0
        self.events.motor_zero_offset = None
