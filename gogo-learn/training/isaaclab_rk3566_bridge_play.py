#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import socket
import struct
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play IsaacSim A1 using an RK3566 FP32 policy over TCP.")
parser.add_argument("--task", type=str, default="Gogo-A1-Flat-Student-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--policy_host", type=str, default="192.168.11.102")
parser.add_argument("--policy_port", type=int, default=9090)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--warmup_timeout", type=float, default=5.0)
parser.add_argument("--socket_timeout", type=float, default=0.1)
parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many env steps. Zero runs until closed.")
parser.add_argument(
    "--render_interval",
    type=int,
    default=None,
    help="Physics steps between GUI renders. Default keeps the task config; 1 renders every physics step.",
)
parser.add_argument("--fast_gui", action="store_true", help="Use high-refresh GUI settings for visual inspection.")
parser.add_argument(
    "--command",
    choices=("stand", "forward", "lateral_left", "lateral_right", "yaw"),
    default="stand",
    help="Fixed command used when running headless.",
)
parser.add_argument("--vx", type=float, default=None)
parser.add_argument("--vy", type=float, default=None)
parser.add_argument("--wz", type=float, default=None)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import isaaclab_ext.a1_locomotion  # noqa: F401


REQ_MAGIC = 0x474F4751
RESP_MAGIC = 0x474F4752
OBS_DIM = 47
ACTION_DIM = 12
REQ_STRUCT = struct.Struct("<II47f")
RESP_STRUCT = struct.Struct("<IIII12f")


def _fixed_command() -> tuple[float, float, float]:
    defaults = {
        "stand": (0.0, 0.0, 0.0),
        "forward": (0.65, 0.0, 0.0),
        "lateral_left": (0.0, 0.45, 0.0),
        "lateral_right": (0.0, -0.45, 0.0),
        "yaw": (0.0, 0.0, 0.55),
    }[args_cli.command]
    return (
        defaults[0] if args_cli.vx is None else args_cli.vx,
        defaults[1] if args_cli.vy is None else args_cli.vy,
        defaults[2] if args_cli.wz is None else args_cli.wz,
    )


class Rk3566PolicyClient:
    def __init__(self, host: str, port: int, timeout: float = 0.1):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.seq = 0
        self.last_inference_us = 0
        self.checksum = 0
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(timeout)

    def close(self):
        self.sock.close()

    def _recv_exact(self, size: int) -> bytes:
        chunks = []
        remaining = size
        while remaining > 0:
            chunk = self.sock.recv(remaining)
            if not chunk:
                raise ConnectionError("RK3566 policy server closed the socket")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_response(self, expected_seq: int) -> tuple[list[float], int, int]:
        deadline = time.monotonic() + self.timeout
        window = bytearray()
        while time.monotonic() < deadline:
            byte = self._recv_exact(1)
            window.extend(byte)
            if len(window) > 4:
                del window[0]
            if len(window) == 4 and struct.unpack("<I", window)[0] == RESP_MAGIC:
                body = self._recv_exact(RESP_STRUCT.size - 4)
                unpacked = RESP_STRUCT.unpack(bytes(window) + body)
                magic, seq, checksum, inference_us = unpacked[:4]
                if magic == RESP_MAGIC and seq == expected_seq:
                    return list(unpacked[4:]), checksum, inference_us
        raise TimeoutError(f"RK3566 policy response timeout on seq={expected_seq}")

    def infer(self, obs: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        obs_list = [float(value) for value in obs.detach().cpu().reshape(-1).tolist()]
        if len(obs_list) != OBS_DIM:
            raise ValueError(f"expected obs dim {OBS_DIM}, got {len(obs_list)}")

        seq = self.seq
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        packet = REQ_STRUCT.pack(REQ_MAGIC, seq, *obs_list)
        self.sock.sendall(packet)
        actions, checksum, inference_us = self._read_response(seq)
        self.checksum = checksum
        self.last_inference_us = inference_us
        return torch.tensor(actions, dtype=torch.float32, device=obs.device).unsqueeze(0), checksum, inference_us

    def probe(self, obs: torch.Tensor, timeout: float):
        old_timeout = self.timeout
        old_socket_timeout = self.sock.gettimeout()
        self.timeout = min(old_timeout, 0.25)
        self.sock.settimeout(self.timeout)
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                try:
                    return self.infer(obs)
                except (TimeoutError, socket.timeout):
                    time.sleep(0.05)
            raise TimeoutError("RK3566 policy server did not respond before warmup timeout")
        finally:
            self.timeout = old_timeout
            self.sock.settimeout(old_socket_timeout)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 1
    env_cfg.viewer.eye = (3.0, -3.0, 1.6)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.45)
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.asset_name = None
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.fast_gui:
        env_cfg.sim.render_interval = 1
        if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity"):
            env_cfg.commands.base_velocity.debug_vis = False
    if args_cli.render_interval is not None:
        env_cfg.sim.render_interval = max(1, args_cli.render_interval)

    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity"):
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    base_env = env.unwrapped
    command_term = base_env.command_manager.get_term("base_velocity")
    teleop = None

    if not args_cli.headless:
        teleop = Se2Keyboard(
            Se2KeyboardCfg(
                v_x_sensitivity=float(os.environ.get("GOGO_TELEOP_VX", "0.65")),
                v_y_sensitivity=float(os.environ.get("GOGO_TELEOP_VY", "0.45")),
                omega_z_sensitivity=float(os.environ.get("GOGO_TELEOP_WZ", "0.55")),
                sim_device=base_env.device,
            )
        )
        teleop.add_callback("ESCAPE", simulation_app.close)
    else:
        vx, vy, wz = _fixed_command()
        fixed_command = torch.tensor([vx, vy, wz], device=base_env.device).repeat(base_env.num_envs, 1)

    def apply_keyboard_command():
        if teleop is None:
            command = fixed_command
        else:
            command = teleop.advance().unsqueeze(0).repeat(base_env.num_envs, 1)
        command_term.vel_command_b[:] = command
        command_term.time_left[:] = 1.0e9
        command_term.is_heading_env[:] = False
        command_term.is_standing_env[:] = False
        return command

    env = RslRlVecEnvWrapper(env, clip_actions=None)
    apply_keyboard_command()
    obs = env.get_observations()

    client = Rk3566PolicyClient(args_cli.policy_host, args_cli.policy_port, timeout=args_cli.socket_timeout)
    try:
        _, checksum, inference_us = client.probe(obs["policy"][0], args_cli.warmup_timeout)
        print(
            f"[GOGO][RK3566] policy server connected host={args_cli.policy_host} port={args_cli.policy_port} "
            f"checksum=0x{checksum:08x} inference_us={inference_us}",
            flush=True,
        )
        if teleop is None:
            vx, vy, wz = _fixed_command()
            print(f"[GOGO] RK3566 headless closed-loop active command=({vx:.2f},{vy:.2f},{wz:.2f}).", flush=True)
        else:
            print(str(teleop), flush=True)
            print("[GOGO] RK3566 closed-loop active. Click viewport, use arrows, Z/X, L. ESC closes.", flush=True)

        timestep = 0
        dt = env.unwrapped.step_dt
        while simulation_app.is_running():
            start_time = time.time()
            with torch.inference_mode():
                apply_keyboard_command()
                actions, checksum, inference_us = client.infer(obs["policy"][0])
                obs, _, _, _ = env.step(actions)
                apply_keyboard_command()

            timestep += 1
            if args_cli.max_steps > 0 and timestep >= args_cli.max_steps:
                break
            if timestep % 120 == 0:
                command = command_term.vel_command_b[0].detach().cpu().tolist()
                velocity = base_env.scene["robot"].data.root_lin_vel_b[0, :2].detach().cpu().tolist()
                yaw_rate = float(base_env.scene["robot"].data.root_ang_vel_b[0, 2].detach().cpu().item())
                print(
                    f"[GOGO][RK3566] seq={client.seq} inf_us={inference_us} "
                    f"cmd=({command[0]:.2f},{command[1]:.2f},{command[2]:.2f}) "
                    f"vel=({velocity[0]:.2f},{velocity[1]:.2f},{yaw_rate:.2f})",
                    flush=True,
                )

            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        client.close()
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
