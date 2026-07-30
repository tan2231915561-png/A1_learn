#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher  # noqa: E402


def _float_list(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


@dataclass(frozen=True)
class GateProfile:
    name: str
    max_abs_yaw: float | None
    max_abs_y: float | None
    max_abs_pitch: float | None
    max_abs_roll: float | None


def _gate_profiles(text: str) -> list[GateProfile]:
    profiles: list[GateProfile] = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        if item == "none":
            profiles.append(GateProfile("none", None, None, None, None))
            continue
        name, values = item.split(":", maxsplit=1)
        parts = _float_list(values)
        if len(parts) == 3:
            yaw, pitch, roll = parts
            y = None
        elif len(parts) == 4:
            yaw, y, pitch, roll = parts
        else:
            raise ValueError(f"gate profile {name!r} must have yaw,pitch,roll or yaw,y,pitch,roll")
        profiles.append(GateProfile(name, yaw, y, pitch, roll))
    return profiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan flat-walk approach plus stair finisher handoff settings.")
    parser.add_argument("--flat_checkpoint", required=True)
    parser.add_argument("--climb_checkpoint", required=True)
    parser.add_argument("--task", default="Gogo-A1-Stair-Climb-v0")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--episode_length_s", type=float, default=None)
    parser.add_argument("--switch_x_values", default="0.58,0.62,0.66,0.70,0.74")
    parser.add_argument("--flat_cmd_x_values", default="0.25")
    parser.add_argument("--approach_obs_mode", choices=("flat", "goal"), default="flat")
    parser.add_argument(
        "--gate_profiles",
        default="none;loose:0.45,0.45,0.35;medium:0.35,0.35,0.28;strict:0.25,0.25,0.20",
    )
    parser.add_argument("--climb_cmd_x", type=float, default=0.25)
    parser.add_argument("--min_switch_steps", type=int, default=8)
    AppLauncher.add_app_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402

import isaaclab_ext.a1_locomotion  # noqa: F401,E402
from isaaclab_ext.a1_locomotion import mdp as gogo_mdp  # noqa: E402
from isaaclab_ext.a1_locomotion.env_cfg import STAIR_FIRST_RISER_X, STAIR_STEP_HEIGHT_RANGE  # noqa: E402


def load_flat_actor(path: str, device: str, obs_dim: int = 47) -> nn.Sequential:
    state = torch.load(path, weights_only=False, map_location=device)["model_state_dict"]
    actor = nn.Sequential(
        nn.Linear(obs_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 12),
    ).to(device)
    actor_state = {key.removeprefix("actor."): value for key, value in state.items() if key.startswith("actor.")}
    actor.load_state_dict(actor_state)
    actor.eval()
    return actor


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.observations.critic.enable_corruption = False
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None
    env_cfg.events.reset_base.func = gogo_mdp.reset_stair_climb_root_state
    env_cfg.events.reset_base.params = {
        "first_riser_x": STAIR_FIRST_RISER_X,
        "step_height_range": STAIR_STEP_HEIGHT_RANGE,
        "approach_probability": 1.0,
        "approach_x_range": (-0.20, 0.18),
        "near_step_x_range": (0.58, 0.88),
        "y_range": (-0.05, 0.05),
        "yaw_range": (-0.08, 0.08),
        "base_height": 0.31,
        "step_base_clearance": 0.29,
        "velocity_range": {
            "x": (0.0, 0.05),
            "y": (-0.02, 0.02),
            "z": (-0.02, 0.02),
            "roll": (0.0, 0.0),
            "pitch": (-0.04, 0.04),
            "yaw": (-0.05, 0.05),
        },
        "joint_position_scale_range": (0.98, 1.02),
        "joint_velocity_range": (-0.05, 0.05),
    }
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.climb_cmd_x, args_cli.climb_cmd_x)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.log_dir = str(Path(args_cli.climb_checkpoint).resolve().parent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base_env = env.unwrapped
    device = base_env.device
    robot = base_env.scene["robot"]

    approach_obs_dim = 50 if args_cli.approach_obs_mode == "goal" else 47
    flat_actor = load_flat_actor(args_cli.flat_checkpoint, device, obs_dim=approach_obs_dim)
    climb_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    climb_runner.load(args_cli.climb_checkpoint)
    climb_policy = climb_runner.get_inference_policy(device=device)

    use_climb = torch.zeros(base_env.num_envs, dtype=torch.bool, device=device)
    switched_once = torch.zeros_like(use_climb)
    switch_step = torch.full((base_env.num_envs,), -1.0, dtype=torch.float32, device=device)
    flat_last_action = torch.zeros((base_env.num_envs, 12), dtype=torch.float32, device=device)

    def get_termination_term(name: str) -> torch.Tensor:
        try:
            return base_env.termination_manager.get_term(name)
        except (KeyError, ValueError):
            return torch.zeros(base_env.num_envs, dtype=torch.bool, device=device)

    def flat_policy_actions(flat_cmd_x: float) -> torch.Tensor:
        command = torch.zeros((base_env.num_envs, 3), dtype=torch.float32, device=device)
        command[:, 0] = flat_cmd_x
        phase = torch.remainder(base_env.episode_length_buf.to(torch.float32) * base_env.step_dt * 1.6, 1.0)
        angle = 2.0 * math.pi * phase
        gait_phase = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)
        obs = torch.cat(
            (
                robot.data.projected_gravity_b,
                robot.data.root_ang_vel_b,
                robot.data.joint_pos - robot.data.default_joint_pos,
                robot.data.joint_vel - robot.data.default_joint_vel,
                flat_last_action,
                command,
                gait_phase,
            ),
            dim=1,
        )
        if args_cli.approach_obs_mode == "goal":
            root_pos = robot.data.root_pos_w - base_env.scene.env_origins
            _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
            handoff_state = torch.stack(
                (
                    torch.clamp((current_switch_x - root_pos[:, 0]) / 1.0, min=-0.35, max=1.20),
                    torch.clamp(root_pos[:, 1] / 0.5, min=-1.0, max=1.0),
                    torch.clamp(yaw / 1.0, min=-1.0, max=1.0),
                ),
                dim=1,
            )
            obs = torch.cat((obs, handoff_state), dim=1)
        return flat_actor(obs)

    switch_x_values = _float_list(args_cli.switch_x_values)
    flat_cmd_x_values = _float_list(args_cli.flat_cmd_x_values)
    gate_profiles = _gate_profiles(args_cli.gate_profiles)
    print(
        "scan_header="
        "flat_cmd_x,switch_x,gate,completed,success_rate,fall_rate,bad_yaw_rate,"
        "trunk_contact_rate,timeout_rate,timeout_switched_rate,timeout_unswitched_rate,switch_rate,"
        "success_switch_rate,mean_switch_step"
    )

    current_switch_x = 0.70
    with torch.inference_mode():
        for flat_cmd_x in flat_cmd_x_values:
            for switch_x in switch_x_values:
                current_switch_x = switch_x
                for gate in gate_profiles:
                    use_climb.zero_()
                    switched_once.zero_()
                    switch_step.fill_(-1.0)
                    flat_last_action.zero_()
                    obs, _ = env.reset()

                    completed = 0
                    success_count = 0
                    fall_count = 0
                    bad_yaw_count = 0
                    trunk_contact_count = 0
                    timeout_count = 0
                    switched_done_count = 0
                    success_switched_count = 0
                    timeout_switched_count = 0
                    timeout_unswitched_count = 0
                    switch_step_sum = 0.0
                    switch_step_count = 0

                    for _ in range(args_cli.max_steps):
                        root_pos = robot.data.root_pos_w - base_env.scene.env_origins
                        switch_condition = (root_pos[:, 0] >= switch_x) & (
                            base_env.episode_length_buf >= args_cli.min_switch_steps
                        )
                        if gate.max_abs_yaw is not None:
                            _, _, yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)
                            yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
                            switch_condition &= torch.abs(yaw) <= gate.max_abs_yaw
                        if gate.max_abs_y is not None:
                            switch_condition &= torch.abs(root_pos[:, 1]) <= gate.max_abs_y
                        if gate.max_abs_pitch is not None:
                            switch_condition &= torch.abs(robot.data.projected_gravity_b[:, 0]) <= gate.max_abs_pitch
                        if gate.max_abs_roll is not None:
                            switch_condition &= torch.abs(robot.data.projected_gravity_b[:, 1]) <= gate.max_abs_roll

                        newly_switched = switch_condition & ~switched_once
                        if newly_switched.any():
                            step_values = base_env.episode_length_buf[newly_switched].to(torch.float32)
                            switch_step[newly_switched] = step_values
                            switch_step_sum += float(step_values.sum().cpu())
                            switch_step_count += int(newly_switched.sum().cpu())
                        use_climb |= switch_condition
                        switched_once |= newly_switched

                        flat_actions = flat_policy_actions(flat_cmd_x)
                        climb_actions = climb_policy(obs)
                        actions = torch.where(use_climb.unsqueeze(1), climb_actions, flat_actions)
                        flat_last_action = actions.detach()
                        obs, _, dones, _ = env.step(actions)

                        success = get_termination_term("success")
                        fall = get_termination_term("fall")
                        time_out = get_termination_term("time_out")
                        bad_yaw = get_termination_term("bad_yaw")
                        trunk_contact = get_termination_term("trunk_contact")

                        done_mask = dones.to(torch.bool)
                        done_count = int(done_mask.sum().cpu())
                        if done_count:
                            done_success = success[done_mask]
                            done_switched = switched_once[done_mask]
                            success_count += int(done_success.sum().cpu())
                            fall_count += int(fall[done_mask].sum().cpu())
                            bad_yaw_count += int(bad_yaw[done_mask].sum().cpu())
                            trunk_contact_count += int(trunk_contact[done_mask].sum().cpu())
                            timeout_count += int(time_out[done_mask].sum().cpu())
                            timeout_switched_count += int((time_out[done_mask] & done_switched).sum().cpu())
                            timeout_unswitched_count += int((time_out[done_mask] & ~done_switched).sum().cpu())
                            switched_done_count += int(done_switched.sum().cpu())
                            success_switched_count += int((done_success & done_switched).sum().cpu())
                            completed += done_count

                            use_climb[done_mask] = False
                            switched_once[done_mask] = False
                            switch_step[done_mask] = -1.0
                            flat_last_action[done_mask] = 0.0
                            if completed >= args_cli.episodes:
                                break

                    total = max(completed, 1)
                    success_rate = success_count / total
                    fall_rate = fall_count / total
                    bad_yaw_rate = bad_yaw_count / total
                    trunk_contact_rate = trunk_contact_count / total
                    timeout_rate = timeout_count / total
                    timeout_switched_rate = timeout_switched_count / total
                    timeout_unswitched_rate = timeout_unswitched_count / total
                    switch_rate = switched_done_count / total
                    success_switch_rate = success_switched_count / max(success_count, 1)
                    mean_switch_step = switch_step_sum / max(switch_step_count, 1)
                    print(
                        "scan_result="
                        f"{flat_cmd_x:.3f},{switch_x:.3f},{gate.name},{completed},"
                        f"{success_rate:.4f},{fall_rate:.4f},{bad_yaw_rate:.4f},"
                        f"{trunk_contact_rate:.4f},{timeout_rate:.4f},"
                        f"{timeout_switched_rate:.4f},{timeout_unswitched_rate:.4f},"
                        f"{switch_rate:.4f},{success_switch_rate:.4f},"
                        f"{mean_switch_step:.1f}",
                        flush=True,
                    )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
