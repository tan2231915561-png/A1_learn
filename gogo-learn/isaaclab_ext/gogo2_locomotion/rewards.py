"""Gogo2 actuator-target smoothness rewards with manager-owned episode state."""
from isaaclab.managers import ManagerTermBase
from gogo_learn.gogo2.smoothness import TargetSecondDifference


class TargetSecondDifferencePenalty(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.history = TargetSecondDifference(env.num_envs, env.action_manager.total_action_dim, env.device,
                                              scale=cfg.params['normalization_scale'])

    def reset(self, env_ids=None):
        self.history.reset(env_ids)

    def __call__(self, env, action_name, normalization_scale):
        target = env.action_manager.get_term(action_name).processed_actions
        return self.history.compute(target)


class DreamWaQRewardTerm(ManagerTermBase):
    """All12 terms share one per-policy-step physical snapshot/history.

    Terrain queried directly below base and each spherical foot center, not a
    coarse nearest height-grid sample. Foot clearance uses sole height; foot
    speed uses world horizontal ground-relative center velocity. Acceleration
    uses Isaac Lab's physics-step finite difference, not /20ms target differences.
    """
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        if not hasattr(env,'_dreamwaq_rewards'):
            import torch
            from pxr import UsdGeom
            from gogo_learn.gogo2.asset_contract import FOOT_NAMES
            from gogo_learn.gogo2.dreamwaq_rewards import AxisVelocityTracking, TargetDifferences
            robot=env.scene['robot']
            ids=[robot.body_names.index(n) for n in FOOT_NAMES]
            radii=[]
            for name in FOOT_NAMES:
                prim=env.sim.stage.GetPrimAtPath('/World/envs/env_0/Robot/'+name+'/sf_collision_1')
                radii.append(float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()))
            env._dreamwaq_rewards=dict(step=None,history=TargetDifferences(env.num_envs,env.action_manager.total_action_dim,env.device),
                feet=ids,radii=torch.tensor(radii,device=env.device),inputs=None,raw=None,contract=None)
            scales = cfg.params.get("axis_tracking_scales")
            if scales is not None:
                env._dreamwaq_rewards["velocity_tracking"] = AxisVelocityTracking(
                    env.num_envs, env.device, scales, env.step_dt
                )

    def reset(self,env_ids=None):
        state=self._env._dreamwaq_rewards
        state['history'].reset(env_ids);state['step']=None
        if "velocity_tracking" in state:
            state["velocity_tracking"].reset(env_ids)
        if state.get('last_ground_hits') is not None:
            if env_ids is None:
                state['last_ground_hits']=None
            else:
                state['last_ground_hits'][env_ids]=float('nan')

    def __call__(self, env, term_name, linear_std=.15, yaw_std=.2, height_target=.1,
                 clearance_target=.008, axis_tracking_scales=None):
        import torch
        from isaaclab.utils.warp import raycast_mesh
        from gogo_learn.gogo2.dreamwaq_rewards import reward_terms
        s=env._dreamwaq_rewards
        contract = (linear_std, yaw_std, height_target, clearance_target, axis_tracking_scales)
        if s['step'] != env.common_step_counter:
            robot=env.scene['robot'];feet=s['feet']
            centers=robot.data.body_pos_w[:,feet]
            points=torch.cat((robot.data.root_pos_w[:,None],centers),dim=1).clone()
            starts=points.clone();starts[:,:,2]+=1.
            directions=torch.zeros_like(starts);directions[:,:,2]=-1.
            sensor=env.scene['height_scanner']
            hits=raycast_mesh(starts,directions,mesh=sensor.meshes[sensor.cfg.mesh_prim_paths[0]],max_dist=10.)[0]
            valid=torch.isfinite(hits).all(dim=-1)
            if not valid.all():
                # Reward is computed after termination detection but before reset.
                # Only a terminal state may reuse its own preceding ground sample.
                previous=s.get('last_ground_hits')
                if previous is None:
                    previous=torch.full_like(hits,float('nan'))
                terminal=getattr(env,'reset_buf',torch.zeros(len(hits),dtype=torch.bool,device=hits.device))
                allowed=valid | (terminal[:,None] & torch.isfinite(previous).all(dim=-1))
                if not allowed.all():
                    ids=(~allowed).any(dim=-1).nonzero().flatten()
                    raise RuntimeError(f'DreamWaQ non-terminal or initial ground miss: envs={ids.tolist()}, root={points[ids,0].tolist()}')
                hits=torch.where(valid[...,None],hits,previous)
                s['ground_miss_count']=s.get('ground_miss_count',0)+int((~valid).sum().item())
            s['last_ground_hits']=hits.clone()
            first,second=s['history'].compute(env.action_manager.get_term('joint_pos').processed_actions)
            x=dict(command=env.command_manager.get_command('base_velocity'),velocity=robot.data.root_lin_vel_b,
                omega=robot.data.root_ang_vel_b,gravity=robot.data.projected_gravity_b,
                acceleration=robot.data.joint_acc,torque=(robot.actuators['legs'].motor.motor_effort
                    if hasattr(robot.actuators['legs'],'motor') else robot.data.applied_torque),
                joint_velocity=robot.data.joint_vel,height=points[:,0,2]-hits[:,0,2],
                foot_height=centers[:,:,2]-hits[:,1:,2]-s['radii'],
                foot_speed=torch.linalg.vector_norm(robot.data.body_link_lin_vel_w[:,feet,:2],dim=-1),
                first=first,second=second)
            s['ground_hits']=hits
            x={name:value.clone() for name,value in x.items()}
            s['inputs']=x
            s['raw']=reward_terms(**x,linear_std=linear_std,yaw_std=yaw_std,height_target=height_target,clearance_target=clearance_target)
            if "velocity_tracking" in s:
                linear, yaw = s["velocity_tracking"].compute(x["command"], x["velocity"], x["omega"])
                s["raw"]["track_lin_vel_xy_exp"] = linear
                s["raw"]["track_ang_vel_z_exp"] = yaw
            s['step']=env.common_step_counter;s['contract']=contract
        if s['contract'] != contract:
            raise ValueError('All DreamWaQ terms must share the same physical reward parameters')
        return s['raw'][term_name]
