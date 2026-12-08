"""The user's robot with a 1 kg training mass and explicit servo torque."""
from pathlib import Path
import json
import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from gogo_learn.gogo2.asset_contract import JOINT_ORDER, FOOT_NAMES
from gogo_learn.gogo2.training_asset import MAX_TORQUE_NM, TARGET_MASS_KG
from gogo_learn.gogo2.bam_motor import PARAMS_PATH
from .bam_actuator import FeetechBamActuatorCfg

ASSET = Path(__file__).resolve().parents[2] / 'assets/gogo2/gogo2_training.usda'
MODEL_CONTRACT = json.loads(ASSET.with_name('model_contract.json').read_text(encoding='utf-8'))
JOINT_TARGET_LIMITS = {}
for _joint, (_lower, _upper) in MODEL_CONTRACT['joint_limits_deg'].items():
    _center, _half = math.radians((_lower + _upper) / 2), math.radians((_upper - _lower) / 2) * 0.9
    JOINT_TARGET_LIMITS[_joint] = (_center - _half, _center + _half)
# User-specified maximum torque: 7 kgf*cm = 0.6864655 Nm.


def preview_gain(name, default):
    value = float(os.environ.get(name, default))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return value


MOTOR_MODEL = os.environ.get('GOGO2_MOTOR_MODEL','bam_m2')
if MOTOR_MODEL not in {'pd','bam_m2'}:
    raise ValueError('GOGO2_MOTOR_MODEL must be pd or bam_m2')
BAM_PARAMS = json.loads(PARAMS_PATH.read_text())

GOGO2_CFG = ArticulationCfg(
    prim_path='{ENV_REGEX_NS}/Robot',
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ASSET),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.11), joint_pos={'.*': 0.0}, joint_vel={'.*': 0.0}),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        'legs': ImplicitActuatorCfg(
            joint_names_expr=list(JOINT_ORDER),
            effort_limit_sim=MAX_TORQUE_NM,
            velocity_limit_sim=5.0,
            # Provisional simulation gains only; hardware gains are not identified.
            stiffness=preview_gain('GOGO2_KP', 5.0),
            damping=preview_gain('GOGO2_KD', 0.1),
        ),
    },
)
if MOTOR_MODEL == 'bam_m2':
    GOGO2_CFG.actuators = {'legs': FeetechBamActuatorCfg(
        joint_names_expr=list(JOINT_ORDER),
        effort_limit=MAX_TORQUE_NM, effort_limit_sim=MAX_TORQUE_NM,
        velocity_limit=5.0, velocity_limit_sim=5.0,
        stiffness=0., damping=0., armature=BAM_PARAMS['armature'],
        friction=0., dynamic_friction=0., viscous_friction=0.,
    )}
