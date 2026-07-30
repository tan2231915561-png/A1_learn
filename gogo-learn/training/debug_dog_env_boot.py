#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher


def main() -> int:
    parser = argparse.ArgumentParser(description="Debug Gogo dog IsaacLab environment boot stages.")
    parser.add_argument("--task", default="Gogo-Dog-Servo-Flat-Fast-Elegant-v1")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--disable_contact_sensor", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    print("[BOOT] launching app", flush=True)
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    env = None
    try:
        import gymnasium as gym
        from isaaclab_tasks.utils import parse_env_cfg

        import isaaclab_ext.a1_locomotion  # noqa: F401

        print("[BOOT] parsing env cfg", flush=True)
        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        if args.disable_contact_sensor:
            print("[BOOT] disabling contact_forces sensor in cfg", flush=True)
            env_cfg.scene.contact_forces = None
            env_cfg.scene.robot.spawn.activate_contact_sensors = False
            env_cfg.rewards.trot_phase_contact = None
            env_cfg.rewards.swing_foot_drag = None
            env_cfg.rewards.stance_foot_slip = None

        print("[BOOT] gym.make begin", flush=True)
        env = gym.make(args.task, cfg=env_cfg)
        print("[BOOT] gym.make done", flush=True)
        print(f"[BOOT] sensors={list(env.unwrapped.scene.sensors.keys())}", flush=True)
        print("[BOOT] reset begin", flush=True)
        env.reset()
        print("[BOOT] reset done", flush=True)
        print("[BOOT] close begin", flush=True)
        env.close()
        env = None
        print("[BOOT] close done", flush=True)
        return 0
    except BaseException as exc:
        print(f"[BOOT] caught {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        return 99
    finally:
        if env is not None:
            print("[BOOT] finally env.close", flush=True)
            env.close()
        print("[BOOT] closing app", flush=True)
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
