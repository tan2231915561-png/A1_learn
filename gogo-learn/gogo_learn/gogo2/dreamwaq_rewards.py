"""DreamWaQ Table I kernels in SI units, with explicit notation conventions.

Vector squares mean sums. Power is sum_j |tau_j*qdot_j| (no cancellation).
Power distribution is population variance of signed joint powers, squared,
following the printed outer square. Orientation uses horizontal unit gravity;
full unit gravity norm would be a constant. Actions are physical target radians.
"""
import torch

PAPER_WEIGHTS = dict(track_lin_vel_xy_exp=1., track_ang_vel_z_exp=.5,
    lin_vel_z_l2=-2., ang_vel_xy_l2=-.05, flat_orientation_l2=-.2,
    dof_acc_l2=-2.5e-7, joint_power=-2e-5, base_height_l2=-1.,
    foot_clearance=-.01, action_rate_l2=-.01, target_second_difference=-.01,
    power_distribution=-1e-5)
# Engineering initial values, calibrated against the classical gait audit.
# SI units throughout; see docs/gogo2_dreamwaq_reward_audit_20261119.md.
ROBOT_WEIGHTS = dict(track_lin_vel_xy_exp=6., track_ang_vel_z_exp=3.,
    lin_vel_z_l2=-3., ang_vel_xy_l2=-.5, flat_orientation_l2=-2.,
    dof_acc_l2=-5e-7, joint_power=-.01, base_height_l2=-300.,
    foot_clearance=-1000., action_rate_l2=-10., target_second_difference=-5.,
    power_distribution=-.1)


def reward_terms(*, command, velocity, omega, gravity, acceleration, torque,
                 joint_velocity, height, foot_height, foot_speed, first, second,
                 linear_std=.15, yaw_std=.20, height_target=.10, clearance_target=.008):
    power = torque*joint_velocity
    return dict(
        track_lin_vel_xy_exp=torch.exp(-((command[:,:2]-velocity[:,:2])**2).sum(-1)/linear_std**2),
        track_ang_vel_z_exp=torch.exp(-(command[:,2]-omega[:,2])**2/yaw_std**2),
        lin_vel_z_l2=velocity[:,2].square(), ang_vel_xy_l2=omega[:,:2].square().sum(-1),
        flat_orientation_l2=gravity[:,:2].square().sum(-1),
        dof_acc_l2=acceleration.square().sum(-1), joint_power=power.abs().sum(-1),
        base_height_l2=(height-height_target).square(),
        foot_clearance=((foot_height-clearance_target).square()*foot_speed).sum(-1),
        action_rate_l2=first.square().sum(-1), target_second_difference=second.square().sum(-1),
        power_distribution=power.var(dim=-1,correction=0).square())


class AxisVelocityTracking:
    """Score each commanded axis against its own physical velocity scale."""

    def __init__(self, num_envs, device, scales, step_dt):
        self.scales = torch.tensor(scales, device=device)
        self.filtered_twist = torch.zeros(num_envs, 3, device=device)
        # Smooth stride-scale velocity oscillations during motion.
        self.filter_alpha = step_dt / (0.12 + step_dt)

    def reset(self, env_ids=None):
        self.filtered_twist[slice(None) if env_ids is None else env_ids] = 0.0

    def compute(self, command, velocity, omega):
        measured_twist = torch.cat((velocity[:, :2], omega[:, 2:3]), dim=-1)
        self.filtered_twist.lerp_(measured_twist, self.filter_alpha)
        active = (command.abs() / (0.15 * self.scales)).clamp(max=1.0)
        moving = active.amax(dim=-1, keepdim=True)
        # Fade the off-axis penalty to 15 percent with increasing command magnitude.
        axis_weight = 1.0 - 0.85 * moving * (1.0 - active)
        # At a full stop command, score current motion without filter lag.
        twist = torch.where(moving > 0.0, self.filtered_twist, measured_twist)
        normalized_error = (command - twist) / self.scales
        axis_score = 1.0 + axis_weight * torch.expm1(-normalized_error.square())
        return axis_score[:, :2].prod(dim=-1), axis_score[:, 2]


class TargetDifferences:
    """No /dt derivatives: differences of physical target angle, reset per env."""
    def __init__(self,num_envs,num_joints,device):
        self.previous=torch.zeros(num_envs,num_joints,device=device)
        self.older=torch.zeros_like(self.previous)
        self.count=torch.zeros(num_envs,device=device,dtype=torch.long)

    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        self.count[ids]=0; self.previous[ids]=0; self.older[ids]=0

    def compute(self,target):
        first=torch.where((self.count>=1)[:,None],target-self.previous,0.)
        second=torch.where((self.count>=2)[:,None],target-2*self.previous+self.older,0.)
        self.older.copy_(self.previous);self.previous.copy_(target)
        self.count.add_(1).clamp_(max=2)
        return first,second
