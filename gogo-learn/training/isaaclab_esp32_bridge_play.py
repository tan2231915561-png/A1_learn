#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import struct
import sys
import termios
import time
import tty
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

parser = argparse.ArgumentParser(description="Play IsaacSim A1 using an ESP32-S3 INT8 policy over serial.")
parser.add_argument("--task", type=str, default="Gogo-A1-Flat-Student-Play-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--serial_port", type=str, default="/dev/ttyACM0")
parser.add_argument("--baudrate", type=int, default=921600)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--warmup_timeout", type=float, default=5.0)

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


class Esp32PolicyClient:
    def __init__(self, port: str, baudrate: int, timeout: float = 0.1):
        self.port = port
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        tty.setraw(self.fd)
        attrs = termios.tcgetattr(self.fd)
        speed = self._termios_baud(baudrate)
        attrs[4] = speed
        attrs[5] = speed
        attrs[2] |= termios.CLOCAL | termios.CREAD
        attrs[2] &= ~(termios.PARENB | termios.CSTOPB | termios.CSIZE)
        attrs[2] |= termios.CS8
        attrs[0] = 0
        attrs[1] = 0
        attrs[3] = 0
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

        self.seq = 0
        self.timeout = timeout
        self.rx = bytearray()
        self.last_inference_us = 0
        self.checksum = 0

    @staticmethod
    def _termios_baud(baudrate: int) -> int:
        baud_name = f"B{baudrate}"
        if not hasattr(termios, baud_name):
            raise ValueError(f"unsupported baudrate for termios: {baudrate}")
        return getattr(termios, baud_name)

    def close(self):
        os.close(self.fd)

    def _read_available(self, deadline: float):
        while time.monotonic() < deadline:
            try:
                chunk = os.read(self.fd, 4096)
            except BlockingIOError:
                time.sleep(0.0005)
                continue
            if chunk:
                self.rx.extend(chunk)
                return
            time.sleep(0.0005)

    def _read_response(self, expected_seq: int) -> tuple[list[float], int, int]:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            self._read_available(deadline)
            while len(self.rx) >= 4:
                magic = struct.unpack_from("<I", self.rx, 0)[0]
                if magic == RESP_MAGIC:
                    break
                del self.rx[0]

            if len(self.rx) < RESP_STRUCT.size:
                continue

            packet = bytes(self.rx[: RESP_STRUCT.size])
            del self.rx[: RESP_STRUCT.size]
            unpacked = RESP_STRUCT.unpack(packet)
            magic, seq, checksum, inference_us = unpacked[:4]
            if magic != RESP_MAGIC or seq != expected_seq:
                continue
            return list(unpacked[4:]), checksum, inference_us
        raise TimeoutError(f"ESP32 policy response timeout on seq={expected_seq}")

    def infer(self, obs: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        obs_list = [float(value) for value in obs.detach().cpu().reshape(-1).tolist()]
        if len(obs_list) != OBS_DIM:
            raise ValueError(f"expected obs dim {OBS_DIM}, got {len(obs_list)}")

        seq = self.seq
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        packet = REQ_STRUCT.pack(REQ_MAGIC, seq, *obs_list)
        os.write(self.fd, packet)
        actions, checksum, inference_us = self._read_response(seq)
        self.checksum = checksum
        self.last_inference_us = inference_us
        return torch.tensor(actions, dtype=torch.float32, device=obs.device).unsqueeze(0), checksum, inference_us

    def probe(self, obs: torch.Tensor, timeout: float):
        old_timeout = self.timeout
        self.timeout = min(old_timeout, 0.25)
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                try:
                    return self.infer(obs)
                except TimeoutError:
                    termios.tcflush(self.fd, termios.TCIOFLUSH)
                    time.sleep(0.05)
            raise TimeoutError("ESP32 policy server did not respond before warmup timeout")
        finally:
            self.timeout = old_timeout


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 1
    env_cfg.viewer.eye = (3.0, -3.0, 1.6)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.45)
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.asset_name = "robot"
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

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
    teleop = Se2Keyboard(
        Se2KeyboardCfg(
            v_x_sensitivity=float(os.environ.get("GOGO_TELEOP_VX", "0.65")),
            v_y_sensitivity=float(os.environ.get("GOGO_TELEOP_VY", "0.45")),
            omega_z_sensitivity=float(os.environ.get("GOGO_TELEOP_WZ", "0.55")),
            sim_device=base_env.device,
        )
    )
    teleop.add_callback("ESCAPE", simulation_app.close)
    command_term = base_env.command_manager.get_term("base_velocity")

    def apply_keyboard_command():
        command = teleop.advance().unsqueeze(0).repeat(base_env.num_envs, 1)
        command_term.vel_command_b[:] = command
        command_term.time_left[:] = 1.0e9
        command_term.is_heading_env[:] = False
        command_term.is_standing_env[:] = False
        return command

    env = RslRlVecEnvWrapper(env, clip_actions=None)
    apply_keyboard_command()
    obs = env.get_observations()

    client = Esp32PolicyClient(args_cli.serial_port, args_cli.baudrate, timeout=0.1)
    try:
        _, checksum, inference_us = client.probe(obs["policy"][0], args_cli.warmup_timeout)
        print(
            f"[GOGO][ESP32] policy server connected port={args_cli.serial_port} "
            f"checksum=0x{checksum:08x} inference_us={inference_us}",
            flush=True,
        )
        print(str(teleop), flush=True)
        print("[GOGO] ESP32-S3 closed-loop active. Click viewport, use arrows, Z/X, L. ESC closes.", flush=True)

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
            if timestep % 120 == 0:
                command = command_term.vel_command_b[0].detach().cpu().tolist()
                velocity = base_env.scene["robot"].data.root_lin_vel_b[0, :2].detach().cpu().tolist()
                yaw_rate = float(base_env.scene["robot"].data.root_ang_vel_b[0, 2].detach().cpu().item())
                print(
                    f"[GOGO][ESP32] seq={client.seq} inf_us={inference_us} "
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
