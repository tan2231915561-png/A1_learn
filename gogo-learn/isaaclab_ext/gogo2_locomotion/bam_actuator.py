"""Explicit STS3215 effort adapter, evaluated once per PhysX substep."""
from isaaclab.actuators import ActuatorBase, ActuatorBaseCfg
from isaaclab.utils import configclass
from gogo_learn.gogo2.bam_motor import FeetechBamMotor


class FeetechBamActuator(ActuatorBase):
    def __init__(self,cfg,*args,**kwargs):
        super().__init__(cfg,*args,**kwargs)
        self.motor = FeetechBamMotor(self._num_envs,self.num_joints,self._device,
                                    dt=cfg.physics_dt,torque_limit=cfg.torque_cap,
                                    vin=cfg.vin,kp_fw=cfg.kp_fw,
                                    current_limited_stall=cfg.current_limited_stall)

    def reset(self,env_ids):
        self.motor.reset(env_ids)

    def compute(self,control_action,joint_pos,joint_vel):
        self.applied_effort = self.motor.compute(control_action.joint_positions,joint_pos,joint_vel)
        self.computed_effort = self.motor.raw_motor_torque
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class FeetechBamActuatorCfg(ActuatorBaseCfg):
    class_type: type = FeetechBamActuator
    physics_dt: float = .002
    torque_cap: float = .6864655
    vin: float = 7.4
    kp_fw: float = 32.
    current_limited_stall: bool = False
