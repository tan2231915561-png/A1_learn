"""Load the actual gogo2 RL task and hold its default pose; never train a policy."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RSL = Path(os.environ.get('GOGO2_RSL_RL_PATH', 'D:/NVIDIA/dependencies/a1_pace_dreamwaq_remote_20260813/runtime/rsl_rl_3_0_1'))
if RSL.is_dir():
    sys.path.insert(0, str(RSL))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--terrain', choices=('flat', 'rough'), default='flat')
parser.add_argument('--steps', type=int, default=100, help='0 keeps the graphical preview open')
parser.add_argument('--num_envs', type=int, default=1)
parser.add_argument('--kp', type=float, default=5.0)
parser.add_argument('--kd', type=float, default=0.1)
parser.add_argument('--passive', action='store_true', help='Disable motor drives and automatic episode resets; retain mechanical limits')
parser.add_argument('--show-collisions', action='store_true', help='Show actual collision primitives in red')
parser.add_argument('--collision-only', action='store_true', help='Show collisions and hide CAD visual meshes')
parser.add_argument('--foot-radius-mm', type=float, default=None)
parser.add_argument('--foot-offset-mm', type=float, nargs=3, default=None, metavar=('X', 'Y', 'Z'))
parser.add_argument('--save-collision-edits', action='store_true', help='Persist requested foot edits in the editable USD layer')
parser.add_argument('--output', type=Path, default=ROOT / 'outputs/gogo2_load_check.json')
parser.add_argument('--run-id', default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.run_id = args.run_id or str(uuid.uuid4())
if args.steps < 0 or args.num_envs < 1 or (args.headless and args.steps == 0):
    parser.error('Use positive env count and finite positive steps for headless validation')
if args.foot_radius_mm is not None and (not math.isfinite(args.foot_radius_mm) or args.foot_radius_mm <= 0):
    parser.error('--foot-radius-mm must be finite and positive')
if args.foot_offset_mm is not None and not all(math.isfinite(v) for v in args.foot_offset_mm):
    parser.error('--foot-offset-mm must contain finite values')
if args.save_collision_edits and args.foot_radius_mm is None and args.foot_offset_mm is None:
    parser.error('--save-collision-edits requires a foot radius or offset edit')
if args.passive:
    args.kp = args.kd = 0.0
os.environ['GOGO2_KP'] = str(args.kp)
os.environ['GOGO2_KD'] = str(args.kd)
launcher = AppLauncher(args)
app = launcher.app


def main():
    import gymnasium as gym
    import torch
    import isaaclab_ext.gogo2_locomotion
    from isaaclab_tasks.utils import load_cfg_from_registry
    from gogo_learn.dreamwaq.model import DreamWaQActorCritic
    from gogo_learn.gogo2.asset_contract import FOOT_NAMES, JOINT_ORDER
    from isaaclab_ext.gogo2_locomotion.robot_cfg import MAX_TORQUE_NM
    from gogo_learn.gogo2.collisions import create_collision_layer, edit_foot_collisions, inspect_collisions, show_collision_geometry
    from pxr import Usd

    task = f'Gogo2-DreamWaQ-{args.terrain.title()}-v0'
    cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = 42
    editable_layer = Path(cfg.scene.robot.spawn.usd_path)
    if args.foot_radius_mm is not None or args.foot_offset_mm is not None:
        edit_directory = args.output.parent / 'collision_edits' / args.run_id
        edit_directory.mkdir(parents=True, exist_ok=True)
        if args.save_collision_edits:
            shutil.copy2(editable_layer, edit_directory / 'previous_gogo2_collisions.usda')
            collision_path = editable_layer
        else:
            collision_path = edit_directory / 'preview_collisions.usda'
            create_collision_layer(editable_layer, collision_path)
        collision_stage = Usd.Stage.Open(str(collision_path))
        edit_foot_collisions(collision_stage, radius_mm=args.foot_radius_mm, offset_mm=args.foot_offset_mm)
        collision_stage.GetRootLayer().Save()
        cfg.scene.robot.spawn.usd_path = str(collision_path)
    collision_audit = inspect_collisions(Usd.Stage.Open(str(cfg.scene.robot.spawn.usd_path)))
    if args.passive:
        from gogo_learn.gogo2.preview import configure_passive_preview
        configure_passive_preview(cfg)
    else:
        from gogo_learn.gogo2.preview import configure_preview
        configure_preview(cfg)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    runner_cfg = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
    contract = json.loads((ROOT / 'assets/gogo2/model_contract.json').read_text(encoding='utf-8'))
    source = ROOT / 'assets/gogo2' / contract['source_file']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == contract['source_sha256']
    env = gym.make(task, cfg=cfg)
    try:
        obs, _ = env.reset()
        robot = env.unwrapped.scene['robot']
        active_terminations = env.unwrapped.termination_manager.active_terms
        assert not active_terminations, f'Preview unexpectedly has automatic resets: {active_terminations}'
        collision_display = []
        if args.show_collisions or args.collision_only:
            from isaaclab.sim.utils.stage import get_current_stage
            stage = get_current_stage()
            for env_path in env.unwrapped.scene.env_prim_paths:
                receipt = show_collision_geometry(stage, f'{env_path}/Robot', only=args.collision_only)
                assert receipt['shown_colliders'] == 17
                collision_display.append(receipt)
        assert set(robot.joint_names) == set(JOINT_ORDER)
        ids, names = robot.find_bodies(list(FOOT_NAMES), preserve_order=True)
        assert names == list(FOOT_NAMES)
        assert obs['policy'].shape[-1] == 270
        assert obs['critic'].shape[-1] > 48
        maximum_forces = robot.root_physx_view.get_dof_max_forces()
        expected_force = 0.0 if args.passive else MAX_TORQUE_NM
        assert torch.allclose(maximum_forces, torch.full_like(maximum_forces, expected_force), atol=1e-6)
        actual_stiffness = robot.root_physx_view.get_dof_stiffnesses()
        actual_damping = robot.root_physx_view.get_dof_dampings()
        assert torch.allclose(actual_stiffness, torch.full_like(actual_stiffness, args.kp), atol=1e-6)
        assert torch.allclose(actual_damping, torch.full_like(actual_damping, args.kd), atol=1e-6)
        masses = robot.root_physx_view.get_masses()
        assert torch.allclose(masses.sum(-1), torch.full_like(masses.sum(-1), contract['total_mass_kg']), atol=1e-6)
        limits = robot.root_physx_view.get_dof_limits()
        for j, name in enumerate(robot.joint_names):
            expected = torch.tensor(contract['joint_limits_deg'][name], device=limits.device) * (torch.pi / 180)
            assert torch.allclose(limits[:, j], expected.expand_as(limits[:, j]), atol=1e-5), name
        assert torch.count_nonzero(robot.data.default_joint_pos) == 0
        term = env.unwrapped.action_manager.get_term('joint_pos')
        ordered_ids = [robot.joint_names.index(name) for name in JOINT_ORDER]
        for sign in (-1.0, 1.0):
            term.process_actions(torch.full((args.num_envs, 12), sign * 1000.0, device=env.unwrapped.device))
            targets = term.processed_actions
            actual = limits[:, ordered_ids].to(targets.device)
            assert torch.all(targets >= actual[:, :, 0]) and torch.all(targets <= actual[:, :, 1])
        term.process_actions(torch.zeros((args.num_envs, 12), device=env.unwrapped.device))
        feet = robot.data.body_pos_w[:, ids].clone()
        assert torch.all(feet[:, :, 2] < robot.data.root_pos_w[:, 2:3])
        assert torch.all(feet[:, :, 0].amax(-1) - feet[:, :, 0].amin(-1) > 0.1)
        assert torch.all(feet[:, :, 1].amax(-1) - feet[:, :, 1].amin(-1) > 0.05)
        policy_cfg = runner_cfg.policy.to_dict()
        policy_cfg.pop('class_name', None)
        policy = DreamWaQActorCritic(obs, runner_cfg.obs_groups, 12, **policy_cfg).to(env.unwrapped.device)
        with torch.no_grad():
            mean = policy.act_inference(obs)
            value = policy.evaluate(obs)
        assert mean.shape == (args.num_envs, 12) and torch.isfinite(mean).all() and torch.isfinite(value).all()
        action = torch.zeros((args.num_envs, 12), device=env.unwrapped.device)
        steps, terminations, truncations = 0, 0, 0
        reward_min, reward_max = float('inf'), -float('inf')
        max_abs_joint_velocity = 0.0
        max_abs_applied_torque = 0.0
        minimum_root_height = float('inf')
        initial_root_height = float(robot.data.root_pos_w[:, 2].min())
        mode = 'passive motors OFF; mechanical limits retained' if args.passive else 'default-pose PD motors ON'
        print(f'GOGO2 PREVIEW: {mode}; automatic resets OFF; no checkpoint and no policy training.', flush=True)
        started = time.monotonic()
        while app.is_running() and (args.steps == 0 or steps < args.steps):
            with torch.no_grad():
                obs, reward, terminated, truncated, _ = env.step(action)
            for tensor in list(obs.values()) + [reward, robot.data.joint_pos, robot.data.joint_vel, robot.data.root_state_w]:
                if not torch.isfinite(tensor).all():
                    raise RuntimeError(f'Nonfinite simulation data at control step {steps}')
            steps += 1
            terminations += int(terminated.sum())
            truncations += int(truncated.sum())
            reward_min = min(reward_min, float(reward.min()))
            reward_max = max(reward_max, float(reward.max()))
            max_abs_joint_velocity = max(max_abs_joint_velocity, float(robot.data.joint_vel.abs().max()))
            max_abs_applied_torque = max(max_abs_applied_torque, float(robot.data.applied_torque.abs().max()))
            if args.passive and max_abs_applied_torque > 1e-7:
                raise RuntimeError('Passive preview still has nonzero motor torque')
            minimum_root_height = min(minimum_root_height, float(robot.data.root_pos_w[:, 2].min()))
            if not args.headless:
                pause = steps * env.unwrapped.step_dt - (time.monotonic() - started)
                if pause > 0:
                    time.sleep(min(pause, 0.02))
        result = {
            'ok': steps > 0, 'run_id': args.run_id, 'task': task, 'steps': steps, 'num_envs': args.num_envs,
            'source_sha256': contract['source_sha256'], 'asset': str(cfg.scene.robot.spawn.usd_path),
            'runtime_code': str(Path(isaaclab_ext.gogo2_locomotion.__file__).resolve()),
            'editable_collision_layer': str(editable_layer), 'collision_edits_saved': args.save_collision_edits,
            'collision_inspection': collision_audit, 'collision_display': collision_display,
            'device': args.device, 'physics_dt': cfg.sim.dt, 'control_dt': env.unwrapped.step_dt,
            'joint_names': robot.joint_names, 'foot_names': names,
            'initial_foot_positions_w': feet.cpu().tolist(), 'joint_limits_rad': limits.cpu().tolist(),
            'total_mass_kg': masses.sum(-1).cpu().tolist(), 'actual_effort_limits_nm': maximum_forces.cpu().tolist(),
            'gains_provisional': True, 'kp': args.kp, 'kd': args.kd,
            'mode': 'passive' if args.passive else 'pose_hold',
            'automatic_resets_disabled': True, 'active_termination_terms': active_terminations,
            'actual_stiffness': actual_stiffness.cpu().tolist(), 'actual_damping': actual_damping.cpu().tolist(),
            'policy_obs_shape': list(obs['policy'].shape), 'critic_obs_shape': list(obs['critic'].shape),
            'network_forward_verified': True, 'optimizer_updates': 0,
            'joint_target_clipping_verified': True,
            'termination_count': terminations, 'truncation_count': truncations,
            'reward_range': [reward_min, reward_max], 'max_abs_joint_velocity_rad_s': max_abs_joint_velocity,
            'minimum_root_height_m': minimum_root_height,
            'initial_root_height_m': initial_root_height,
            'final_root_height_m': float(robot.data.root_pos_w[:, 2].min()),
            'final_joint_positions_deg': (robot.data.joint_pos * (180.0 / torch.pi)).cpu().tolist(),
            'max_abs_applied_torque_nm': max_abs_applied_torque,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    finally:
        env.close()


exit_code = 0
try:
    main()
except Exception:
    exit_code = 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'ok': False, 'run_id': args.run_id, 'error': traceback.format_exc()}, indent=2), encoding='utf-8')
    traceback.print_exc()
finally:
    app.close()
sys.exit(exit_code)
