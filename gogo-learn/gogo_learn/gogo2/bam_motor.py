"""STS3215 BAM M2 firmware/DC law and a PhysX friction approximation.

Ported from Rhoban/bam (Apache-2.0), Marc Duclusaud & Gregoire Passault.
Dry friction is regularized with tanh, not a MuJoCo stiction constraint.
The bundled q_offset is a test-rig offset and is not a robot joint offset.
The optional stall profile bounds current through achievable PWM/voltage;
it does not refit the motor or reinterpret target slew as no-load speed.
"""
import json
import math
from pathlib import Path
import torch

PARAMS_PATH = Path(__file__).resolve().parents[2] / 'assets/actuators/feetech_bam/m2.json'


class FeetechBamMotor:
    def __init__(self, num_envs, num_joints, device, dt=.002, command_delay=True,
                 torque_limit=.6864655, vin=7.4, kp_fw=32., friction_velocity=.01,
                 current_limited_stall=False):
        if dt <= 0 or torque_limit < 0 or vin <= 0 or friction_velocity <= 0:
            raise ValueError('Invalid BAM timestep, torque limit, voltage or friction scale')
        self.params = json.loads(PARAMS_PATH.read_text())
        self.dt, self.limit = dt, torque_limit
        self.vin, self.kp_fw = vin, kp_fw
        self.friction_velocity = friction_velocity
        self.current_limited_stall = current_limited_stall
        self.target = torch.zeros(num_envs,num_joints,device=device)
        self.pending_reset = torch.ones(num_envs,device=device,dtype=torch.bool)
        delay = self.params['command_delay']/dt if command_delay else 0.
        self.lag = int(math.floor(delay))
        self.fraction = delay-self.lag
        self.history = torch.zeros(self.lag+2,num_envs,num_joints,device=device)
        self.compute_count = 0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.pending_reset[ids] = True

    def motor_torque(self, q_target, q, dq):
        mask = self.pending_reset[:,None]
        self.target = torch.where(mask,q,self.target)
        self.history = torch.where(mask.unsqueeze(0),q.unsqueeze(0),self.history)
        self.pending_reset[:] = False
        self.history = torch.roll(self.history,1,0)
        self.history[0] = q_target
        delayed = (1-self.fraction)*self.history[self.lag]+self.fraction*self.history[self.lag+1]
        p = self.params
        max_step = p['max_velocity']*self.dt
        self.target = torch.clamp(delayed,self.target-max_step,self.target+max_step)
        duty = torch.clamp((self.target-q)*self.kp_fw*.166*p['error_gain_ratio'],-.97,.97)
        self.current_limit_feasible = None
        if self.current_limited_stall:
            current_limit = self.limit / p['kt']
            duty_min = (p['kt'] * dq - p['R'] * current_limit) / self.vin
            duty_max = (p['kt'] * dq + p['R'] * current_limit) / self.vin
            self.current_limit_feasible = (duty_min <= .97) & (duty_max >= -.97)
            # Intersect the current interval with available PWM. If back-EMF
            # makes that intersection empty, both clipped endpoints become
            # the same voltage rail, minimizing unavoidable braking current.
            duty = torch.minimum(torch.maximum(duty, duty_min.clamp(-.97, .97)),
                                 duty_max.clamp(-.97, .97))
        self.duty = duty
        self.voltage = self.vin*duty
        self.current = (self.voltage - p['kt'] * dq) / p['R']
        self.raw_motor_torque = p['kt']/p['R']*self.voltage-p['kt']**2/p['R']*dq
        return self.raw_motor_torque

    @property
    def profile_info(self):
        """Scalar profile diagnostics for saturated forward drive (SI units)."""
        p = self.params
        voltage_limit = self.vin * .97
        electrical_no_load = voltage_limit / p['kt']
        lo, hi = 0., electrical_no_load
        for _ in range(64):
            speed = (lo + hi) / 2
            motor = min(self.limit, p['kt'] / p['R'] * (voltage_limit - p['kt'] * speed))
            stribeck = math.exp(-(speed / p['dtheta_stribeck']) ** p['alpha'])
            friction = ((p['friction_base'] + p['friction_stribeck'] * stribeck)
                        * math.tanh(speed / self.friction_velocity) + p['friction_viscous'] * speed)
            if motor > friction:
                lo = speed
            else:
                hi = speed
        return {
            'current_limited_stall': self.current_limited_stall,
            'stall_nm': self.limit,
            'current_limit_a': self.limit / p['kt'],
            'voltage_limit_v': voltage_limit,
            'electrical_no_load_rad_s': electrical_no_load,
            'net_no_load_rad_s': (lo + hi) / 2,
            'target_slew_rate_rad_s': p['max_velocity'],
        }

    def friction_budget(self, dq):
        p=self.params
        stribeck=torch.exp(-(dq.abs()/p['dtheta_stribeck'])**p['alpha'])
        return p['friction_base']+p['friction_stribeck']*stribeck

    def friction_torque(self, dq):
        return self.friction_budget(dq)*torch.tanh(dq/self.friction_velocity)+self.params['friction_viscous']*dq

    def compute(self, q_target, q, dq):
        motor = self.motor_torque(q_target,q,dq)
        # In the opt-in profile, voltage already enforces achievable current.
        # Keep raw overspeed braking visible even when it exceeds the cap;
        # the final net effort clamp is a separate simulation safety bound.
        self.motor_effort = motor if self.current_limited_stall else motor.clamp(-self.limit,self.limit)
        self.unclipped_effort = self.motor_effort-self.friction_torque(dq)
        self.applied_effort = self.unclipped_effort.clamp(-self.limit,self.limit)
        self.compute_count += 1
        return self.applied_effort
