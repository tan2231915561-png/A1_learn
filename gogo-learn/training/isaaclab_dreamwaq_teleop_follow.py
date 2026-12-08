#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))
RSL_RL_SCRIPT_DIR = ISAACLAB / "scripts/reinforcement_learning/rsl_rl"

DEFAULT_TASK = "Gogo2-DreamWaQ-Flat-v0"
OPEN_TASK = "Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairs-Play-v0"
DEFAULT_EXPERIMENT = "gogo2_dreamwaq"
OPEN_EXPERIMENT = "dreamwaq_a1_paperlike"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher

import cli_args  # isort: skip
from gogo_learn.dreamwaq.command_input import HeldVelocityCommandController  # isort: skip
from gogo_learn.dreamwaq.terrain_presets import resolve_terrain_preset  # isort: skip
from gogo_learn.dreamwaq.windows_keyboard import WindowsForegroundKeyPoller  # isort: skip
from training.inference_heading import HeadingPDController  # isort: skip


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-dog DreamWaQ teleop play with a follow camera.")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument(
        "--control-mode", choices=("keyboard", "fixed"), default="keyboard",
        help="Hold movement keys to ramp velocity, or keep the configured initial command until stopped.",
    )
    parser.add_argument("--initial-command-x", type=float, default=0.0)
    parser.add_argument("--initial-command-y", type=float, default=0.0)
    parser.add_argument("--initial-command-yaw", type=float, default=0.0)
    parser.add_argument("--x-step", type=float, default=0.05)
    parser.add_argument("--y-step", type=float, default=0.05)
    parser.add_argument("--yaw-step", type=float, default=0.10)
    parser.add_argument("--min-x", type=float, default=-0.25)
    parser.add_argument("--max-x", type=float, default=0.75)
    parser.add_argument("--max-y", type=float, default=0.35)
    parser.add_argument("--max-yaw", type=float, default=0.80)
    parser.add_argument("--yaw-control", choices=("heading", "direct"), default="heading")
    parser.add_argument("--heading-kp", type=float, default=1.0)
    parser.add_argument("--heading-kd", type=float, default=0.2)
    parser.add_argument("--terrain-rows", type=int, default=5)
    parser.add_argument("--terrain-cols", type=int, default=5)
    parser.add_argument(
        "--terrain-preset",
        choices=("mixed", "flat", "stairs", "rough", "boxes", "low", "mid", "high"),
        default="flat",
        help="Named terrain selection for GUI inference.",
    )
    parser.add_argument("--terrain-difficulty-min", type=float, default=None)
    parser.add_argument("--terrain-difficulty-max", type=float, default=None)
    parser.add_argument("--terrain-types", default=None, help="Comma-separated terrain sub-types to keep.")
    parser.add_argument("--randomized-dynamics", action="store_true", help="Keep reset/startup dynamics randomization.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real-time", action="store_true", default=True)
    parser.add_argument("--no-real-time", dest="real_time", action="store_false")
    parser.add_argument("--steps", type=int, default=0, help="0 means run until ESC/window close.")
    parser.add_argument("--camera-distance", type=float, default=2.4)
    parser.add_argument("--camera-height", type=float, default=0.75)
    parser.add_argument("--camera-target-height", type=float, default=0.25)
    parser.add_argument("--camera-focal-length", type=float, default=10.0)
    cli_args.add_rsl_rl_args(parser)
    parser.set_defaults(checkpoint="latest")
    AppLauncher.add_app_launcher_args(parser)
    return parser


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("initial_command_x", "initial_command_y", "initial_command_yaw",
                 "min_x", "max_x", "max_y", "max_yaw", "x_step", "y_step", "yaw_step",
                 "heading_kp", "heading_kd"):
        if not math.isfinite(getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} must be finite")
    if args.min_x > 0 or args.max_x < 0 or args.max_y < 0 or args.max_yaw < 0:
        parser.error("Command limits must include zero")
    if args.heading_kp < 0 or args.heading_kd < 0:
        parser.error("Heading gains must be nonnegative")
    for name, lower, upper in (("initial_command_x", args.min_x, args.max_x),
                               ("initial_command_y", -args.max_y, args.max_y),
                               ("initial_command_yaw", -args.max_yaw, args.max_yaw)):
        if not lower <= getattr(args, name) <= upper:
            parser.error(f"--{name.replace('_', '-')} must be between {lower} and {upper}")
    difficulty = (args.terrain_difficulty_min, args.terrain_difficulty_max)
    if any(value is not None for value in difficulty):
        if any(value is None for value in difficulty):
            parser.error("--terrain-difficulty-min and --terrain-difficulty-max must be set together")
        if args.terrain_preset == "flat":
            parser.error("Terrain difficulty options require a terrain preset other than flat")
        if not all(math.isfinite(value) for value in difficulty) or not 0 <= difficulty[0] <= difficulty[1] <= 1:
            parser.error("Terrain difficulty must satisfy 0 <= min <= max <= 1 with finite values")
    return args


args_cli = parse_cli_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb  # noqa: E402
import gymnasium as gym  # noqa: E402
import omni  # noqa: E402
import torch  # noqa: E402
from pxr import Gf, Sdf  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.sim.utils.stage import get_current_stage  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import isaaclab_ext.a1_locomotion  # noqa: E402,F401
import isaaclab_ext.gogo2_locomotion  # noqa: E402,F401


class GuiRslRlVecEnvWrapper(RslRlVecEnvWrapper):
    """RSL-RL adapter without the redundant constructor reset that can stall GUI rendering."""

    def __init__(self, env, clip_actions: float | None = None):
        self.env = env
        self.clip_actions = clip_actions
        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length
        self.num_actions = self.unwrapped.action_manager.total_action_dim
        self._modify_action_space()


class IncrementalVelocityKeyboard:
    def __init__(self, device: torch.device | str, *, reference_caps: tuple[float, float, float] | None = None):
        self.reset_requested = False
        self.quit_requested = False
        self.toggle_camera_requested = False
        self.heading_reanchor_requested = False
        self._held_keys: set[str] = set()
        self._command_controller = HeldVelocityCommandController(
            control_mode=args_cli.control_mode,
            initial=(
                args_cli.initial_command_x,
                args_cli.initial_command_y,
                args_cli.initial_command_yaw,
            ),
            x_step=args_cli.x_step,
            y_step=args_cli.y_step,
            yaw_step=args_cli.yaw_step,
            min_x=args_cli.min_x,
            max_x=args_cli.max_x,
            max_y=args_cli.max_y,
            max_yaw=args_cli.max_yaw,
            reference_caps=reference_caps,
        )
        self.command = torch.tensor(
            self._command_controller.as_tuple(), dtype=torch.float32, device=device,
        )
        self._sub_keyboard = None
        self._input = None
        self._keyboard = None
        self._windows_poller = None
        if os.name == "nt":
            self._windows_poller = WindowsForegroundKeyPoller()
            print("[INFO] DreamWaQ keyboard backend: Windows foreground polling", flush=True)
        else:
            try:
                self._input = carb.input.acquire_input_interface()
                self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
                self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_keyboard_event)
            except Exception as exc:
                print(f"[WARN] Keyboard control unavailable: {exc}", flush=True)
        self._print_controls()

    def __del__(self):
        if self._sub_keyboard is not None and self._input is not None and self._keyboard is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub_keyboard)

    def _print_controls(self) -> None:
        if args_cli.control_mode == "fixed":
            movement_controls = (
                "  Fixed velocity: keep the initial command until stopped\n"
                "  W/A/S/D, arrows, Q/E are ignored\n"
            )
        else:
            movement_controls = (
                "  Hold W / Up  ramp forward speed; hold S / Down for reverse\n"
                "  Hold A / Left turn left; hold D / Right for turn right\n"
                "  Release movement keys to stop; heading mode holds the last turn target\n"
                "  Hold Q / E   strafe left / right\n"
            )
        print(
            f"\n[DreamWaQ {args_cli.control_mode} controls]\n"
            f"{movement_controls}"
            "  Space        stop\n"
            "  R            reset robot and stop\n"
            "  C            toggle follow camera\n"
            "  Esc          quit\n",
            flush=True,
        )

    def _on_keyboard_event(self, event) -> bool:
        key = str(event.input.name).upper()
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self._held_keys.add(key)
            self._apply_key(key)
        elif event.type == getattr(carb.input.KeyboardEventType, "KEY_RELEASE", None):
            self._held_keys.discard(key)
        return True

    def poll(self) -> None:
        if self._windows_poller is None:
            return
        for key in self._windows_poller.poll():
            self._apply_key(key)

    def held_keys(self) -> set[str]:
        if self._windows_poller is not None:
            return self._windows_poller.held_keys()
        return set(self._held_keys)

    def update_from_held(self) -> None:
        values = self._command_controller.update(self.held_keys())
        self.command.copy_(torch.tensor(values, dtype=self.command.dtype, device=self.command.device))

    def _apply_key(self, key: str) -> None:
        if key == "SPACE":
            self._command_controller.reset()
            self.command.zero_()
            self.heading_reanchor_requested = True
        elif key == "R":
            self._command_controller.reset()
            self.command.zero_()
            self.reset_requested = True
            self.heading_reanchor_requested = True
        elif key == "C":
            self.toggle_camera_requested = True
        elif key == "ESCAPE":
            self.quit_requested = True


class FollowCamera:
    def __init__(self, robot):
        self.robot = robot
        self.enabled = not bool(args_cli.headless)
        self.viewport = None
        self.camera_path = "/World/GogoDreamWaQFollowCamera"
        self.perspective_path = "/OmniverseKit_Persp"
        self.local_offset = torch.tensor(
            [-args_cli.camera_distance, 0.0, args_cli.camera_height],
            dtype=torch.float32,
            device=robot.device,
        )
        self._camera_state_cls = None
        if not self.enabled:
            return
        try:
            from omni.kit.viewport.utility import get_viewport_from_window_name
            from omni.kit.viewport.utility.camera_state import ViewportCameraState
        except ModuleNotFoundError as exc:
            self.enabled = False
            print(f"[WARN] Follow camera unavailable: {exc}", flush=True)
            return
        self._camera_state_cls = ViewportCameraState
        self.viewport = get_viewport_from_window_name("Viewport")
        stage = get_current_stage()
        camera_prim = stage.DefinePrim(self.camera_path, "Camera")
        camera_prim.GetAttribute("focalLength").Set(float(args_cli.camera_focal_length))
        coi_prop = camera_prim.GetProperty("omni:kit:centerOfInterest")
        if not coi_prop or not coi_prop.IsValid():
            camera_prim.CreateAttribute(
                "omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d, True, Sdf.VariabilityUniform
            ).Set(Gf.Vec3d(0.0, 0.0, -10.0))
        if self.viewport is not None:
            self.viewport.set_active_camera(self.camera_path)

    def toggle(self) -> None:
        self.enabled = not self.enabled
        if self.viewport is not None:
            self.viewport.set_active_camera(self.camera_path if self.enabled else self.perspective_path)
        print(f"[DreamWaQ] follow_camera={'on' if self.enabled else 'off'}", flush=True)

    def update(self) -> None:
        if not self.enabled or self.viewport is None:
            return
        base_pos = self.robot.data.root_pos_w[0]
        base_quat = self.robot.data.root_quat_w[0]
        camera_pos = quat_apply(base_quat, self.local_offset) + base_pos
        target_pos = base_pos.clone()
        target_pos[2] += float(args_cli.camera_target_height)
        camera_state = self._camera_state_cls(self.camera_path, self.viewport)
        camera_state.set_position_world(
            Gf.Vec3d(camera_pos[0].item(), camera_pos[1].item(), camera_pos[2].item()),
            True,
        )
        camera_state.set_target_world(
            Gf.Vec3d(target_pos[0].item(), target_pos[1].item(), target_pos[2].item()),
            True,
        )


def latest_checkpoint(log_root: Path) -> Path:
    checkpoints = sorted(log_root.glob("**/model_*.pt"), key=lambda path: path.stat().st_mtime)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {log_root}")
    return checkpoints[-1]


def resolve_checkpoint(value: str | None) -> Path:
    if value in (None, "", "latest"):
        return latest_checkpoint(REPO_ROOT / "logs" / "rsl_rl" / DEFAULT_EXPERIMENT)
    if value == "latest-open":
        return latest_checkpoint(ISAACLAB / "logs" / "rsl_rl" / OPEN_EXPERIMENT)
    checkpoint = Path(value).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = (Path.cwd() / checkpoint).resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    return checkpoint


def resolve_task(value: str | None, checkpoint: Path) -> str:
    if args_cli.task != DEFAULT_TASK:
        return args_cli.task
    if value == "latest-open" or f"/{OPEN_EXPERIMENT}/" in checkpoint.as_posix():
        return OPEN_TASK
    checkpoint_text = checkpoint.as_posix()
    if "gogo_a1_pace_dreamwaq_amp_continuation_v0" in checkpoint_text:
        return "Gogo-A1-PACE-DreamWaQ-AMP-Play-v0"
    if "gogo_a1_pace_dreamwaq_amp_v0" in checkpoint_text:
        return "Gogo-A1-PACE-DreamWaQ-AMP-Reference-Play-v0"
        return "Gogo-A1-PACE-DreamWaQ-AMP-Play-v0"
    return args_cli.task


def configure_env_cfg(env_cfg) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.env_spacing = 2.5
    env_cfg.episode_length_s = 1_000_000.0
    env_cfg.seed = args_cli.seed
    env_cfg.wait_for_textures = False
    env_cfg.num_rerenders_on_reset = 0
    env_cfg.terminations.base_contact = None
    if getattr(env_cfg.events, "reset_base", None) is not None:
        env_cfg.events.reset_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        env_cfg.events.reset_base.params["velocity_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
    if getattr(env_cfg.events, "reset_robot_joints", None) is not None:
        env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)

    # GUI inference does not consume rewards. Removing them avoids training-only
    # height/contact reward work in the render loop while preserving observations.
    for reward_name in list(vars(env_cfg.rewards)):
        if not reward_name.startswith("_"):
            setattr(env_cfg.rewards, reward_name, None)

    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity"):
        base_velocity = env_cfg.commands.base_velocity
        # Native command markers follow the robot: green target XY velocity,
        # blue measured XY velocity, with the same length scale for comparison.
        base_velocity.debug_vis = True
        base_velocity.goal_vel_visualizer_cfg.markers["arrow"].scale = (0.25, 0.10, 0.10)
        base_velocity.current_vel_visualizer_cfg.markers["arrow"].scale = (0.25, 0.10, 0.10)
        base_velocity.heading_command = False
        base_velocity.rel_heading_envs = 0.0
        base_velocity.rel_standing_envs = 0.0
        base_velocity.resampling_time_range = (1.0e9, 1.0e9)
        base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    terrain_generator = getattr(env_cfg.scene.terrain, "terrain_generator", None)
    terrain_preset = resolve_terrain_preset(args_cli.terrain_preset)
    if terrain_preset.flat:
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        terrain_generator = None
    elif terrain_generator is None:
        raise ValueError(f"Terrain preset {args_cli.terrain_preset!r} requires a terrain generator")
    else:
        env_cfg.scene.terrain.terrain_type = "generator"
        terrain_generator.num_rows = args_cli.terrain_rows
        terrain_generator.num_cols = args_cli.terrain_cols
        terrain_generator.curriculum = False
        if args_cli.terrain_difficulty_min is not None or args_cli.terrain_difficulty_max is not None:
            if args_cli.terrain_difficulty_min is None or args_cli.terrain_difficulty_max is None:
                raise ValueError("--terrain-difficulty-min and --terrain-difficulty-max must be set together")
            difficulty_range = (args_cli.terrain_difficulty_min, args_cli.terrain_difficulty_max)
        else:
            difficulty_range = terrain_preset.difficulty_range
        if difficulty_range is not None:
            terrain_generator.difficulty_range = difficulty_range
        from gogo_learn.dreamwaq.terrain_presets import preset_terrain_types

        preset_types = preset_terrain_types(args_cli.terrain_preset, terrain_generator.sub_terrains)
        if args_cli.task.startswith("Gogo2-") and args_cli.terrain_preset == "rough":
            # gogo2 has its own small rough terrain, without the A1 slope siblings.
            preset_types = ("random_rough",)
        requested_names = args_cli.terrain_types or (",".join(preset_types) if preset_types else None)
        if requested_names:
            requested = [name.strip() for name in requested_names.split(",") if name.strip()]
            missing = [name for name in requested if name not in terrain_generator.sub_terrains]
            if missing:
                raise ValueError(f"Unknown terrain types: {missing}")
            terrain_generator.sub_terrains = {name: terrain_generator.sub_terrains[name] for name in requested}
    if hasattr(env_cfg.scene.terrain, "max_init_terrain_level"):
        env_cfg.scene.terrain.max_init_terrain_level = None
    if hasattr(env_cfg, "curriculum") and hasattr(env_cfg.curriculum, "terrain_levels"):
        env_cfg.curriculum.terrain_levels = None

    if args_cli.randomized_dynamics:
        return
    events_cfg = getattr(env_cfg, "events", None)
    if events_cfg is None:
        return
    if getattr(events_cfg, "actuator_gains", None) is not None:
        events_cfg.actuator_gains = None
    if getattr(events_cfg, "base_com", None) is not None:
        events_cfg.base_com = None
    if getattr(events_cfg, "add_base_mass", None) is not None:
        events_cfg.add_base_mass.params["mass_distribution_params"] = (0.0, 0.0)
    if getattr(events_cfg, "physics_material", None) is not None:
        events_cfg.physics_material.params["static_friction_range"] = (1.0, 1.0)
        events_cfg.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        events_cfg.physics_material.params["restitution_range"] = (0.0, 0.0)


def reset_env(env) -> torch.Tensor | dict:
    reset_out = env.reset()
    if isinstance(reset_out, tuple):
        return reset_out[0]
    return reset_out


def reset_gui_env_without_render(env) -> torch.Tensor | dict:
    """Reset simulation state without the GUI texture/rerender wait used by Gym reset."""
    base_env = env.unwrapped
    env_ids = torch.arange(base_env.num_envs, dtype=torch.int64, device=base_env.device)
    base_env._reset_idx(env_ids)
    base_env.scene.write_data_to_sim()
    base_env.sim.forward()
    base_env.obs_buf = base_env.observation_manager.compute(update_history=True)
    return env.get_observations()


def heading_policy_command(command: torch.Tensor, robot, controller, dt: float, *, stop: bool = False) -> torch.Tensor:
    """Convert requested turn rate to one bounded heading-feedback command per control tick."""
    result = command.clone()
    if stop:
        result.zero_()
    if controller is not None:
        result[2] = controller.update(
            float(robot.data.heading_w[0].item()),
            float(robot.data.root_ang_vel_w[0, 2].item()),
            float(result[2].item()), dt, stop=stop,
        )
    return result


def heading_policy_observations(env, command: torch.Tensor):
    """Refresh only the latest command frame; leave native history advancement to env.step."""
    obs = env.get_observations()
    manager = env.unwrapped.observation_manager
    names = manager.active_terms.get("policy", [])
    if "velocity_commands" not in names:
        return obs
    dims = manager.group_obs_term_dim["policy"]
    index = names.index("velocity_commands")
    end = sum(math.prod(dim) for dim in dims[:index + 1])
    if obs["policy"].ndim != 2 or math.prod(dims[index]) < 3:
        raise ValueError("Heading inference requires flattened policy command observations")
    term_cfg = env.unwrapped.cfg.observations.policy.velocity_commands
    value = command.to(device=obs["policy"].device, dtype=obs["policy"].dtype).clone()
    if term_cfg.clip is not None:
        value.clamp_(*term_cfg.clip)
    if term_cfg.scale is not None:
        value *= torch.as_tensor(term_cfg.scale, dtype=value.dtype, device=value.device)
    obs["policy"] = obs["policy"].clone()
    obs["policy"][:, end - 3:end] = value
    return obs


def force_command(command_term, command: torch.Tensor) -> None:
    command_value = command.to(dtype=command_term.vel_command_b.dtype).unsqueeze(0).repeat(command_term.num_envs, 1)
    command_term.vel_command_b[:, :3] = command_value
    command_term.time_left[:] = 1.0e9
    if hasattr(command_term, "is_heading_env"):
        command_term.is_heading_env[:] = False
    if hasattr(command_term, "is_standing_env"):
        command_term.is_standing_env[:] = False


def main() -> None:
    if args_cli.num_envs != 1:
        print(f"[WARN] num_envs={args_cli.num_envs}; use --num_envs 1 for one bound dog.", flush=True)

    checkpoint = resolve_checkpoint(args_cli.checkpoint)
    task = resolve_task(args_cli.checkpoint, checkpoint)
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs)
    configure_env_cfg(env_cfg)
    agent_cfg = cli_args.parse_rsl_rl_cfg(task, args_cli)
    reference_caps = None
    if agent_cfg.class_name in {"DreamWaQOnPolicyRunner", "DreamWaQAMPOnPolicyRunner"}:
        from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history

        loaded_dreamwaq = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        apply_checkpoint_history(loaded_dreamwaq, checkpoint, env_cfg, agent_cfg.policy)
        info = loaded_dreamwaq.get("infos")
        if (
            task.startswith("Gogo2-")
            and isinstance(info, dict)
            and info.get("reference_sha256")
            and info.get("phase_observation_dims") == 0
        ):
            from gogo_learn.gogo2.supervised_dreamwaq import REFERENCE_CAPS

            reference_caps = REFERENCE_CAPS

    print(f"[INFO] DreamWaQ task: {task}", flush=True)
    env = gym.make(task, cfg=env_cfg)
    print("[INFO] DreamWaQ environment created; wrapping for RSL-RL", flush=True)
    env = GuiRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    print("[INFO] DreamWaQ environment wrapped; creating policy", flush=True)
    if agent_cfg.class_name in {"DreamWaQOnPolicyRunner", "DreamWaQAMPOnPolicyRunner"}:
        from gogo_learn.dreamwaq.model import DreamWaQActorCritic

        policy_cfg = agent_cfg.policy.to_dict()
        policy_cfg.pop("class_name", None)
        policy_nn = DreamWaQActorCritic(
            env.get_observations(),
            agent_cfg.obs_groups,
            env.num_actions,
            **policy_cfg,
        ).to(env.unwrapped.device)
        print(f"[INFO] Loading DreamWaQ checkpoint: {checkpoint}", flush=True)
        state_dict = loaded_dreamwaq.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("DreamWaQ checkpoint has no model_state_dict")
        policy_nn.load_state_dict(state_dict, strict=True)
        policy_nn.eval()
        policy = policy_nn.act_inference
        print("[INFO] DreamWaQ combined policy checkpoint loaded", flush=True)
    elif agent_cfg.class_name == "AMPMLPOnPolicyRunner":
        from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPOnPolicyRunner

        print("[INFO] AMP-MLP environment wrapped; creating AMP-MLP policy runner", flush=True)
        runner = AMPMLPOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        print("[INFO] AMP-MLP policy runner created", flush=True)
        print(f"[INFO] Loading AMP-MLP checkpoint: {checkpoint}", flush=True)
        runner.load(str(checkpoint), load_optimizer=False)
        print("[INFO] AMP-MLP checkpoint loaded", flush=True)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        policy_nn = runner.alg.policy
    else:
        print("[INFO] DreamWaQ environment wrapped; creating policy runner", flush=True)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        print("[INFO] DreamWaQ policy runner created", flush=True)
        print(f"[INFO] Loading DreamWaQ checkpoint: {checkpoint}", flush=True)
        # 推理不需要训练 optimizer、专家 manifest 或 AMP 判别器状态。
        runner.load(str(checkpoint), load_optimizer=False)
        print("[INFO] DreamWaQ checkpoint loaded", flush=True)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        policy_nn = runner.alg.policy

    base_env = env.unwrapped
    base_env.cfg.sim.render_interval = 1_000_000_000
    robot = base_env.scene["robot"]
    command_term = base_env.command_manager.get_term("base_velocity")
    print("[INFO] Velocity arrows: GREEN = target, BLUE = actual; length shows XY speed.", flush=True)
    keyboard = IncrementalVelocityKeyboard(base_env.device, reference_caps=reference_caps)
    camera = FollowCamera(robot)
    print("[INFO] DreamWaQ GUI follow camera initialized", flush=True)
    base_env.sim.play()
    obs = reset_env(env)
    camera.update()
    base_env.sim.render()
    print("[INFO] DreamWaQ GUI environment state initialized", flush=True)
    heading_controller = None
    if args_cli.yaw_control == "heading":
        heading_controller = HeadingPDController(
            kp=args_cli.heading_kp, kd=args_cli.heading_kd, max_yaw=args_cli.max_yaw,
        )
        heading_controller.reset(float(robot.data.heading_w[0].item()))
    print(
        f"[INFO] Yaw control: {args_cli.yaw_control}; heading P={args_cli.heading_kp} D={args_cli.heading_kd}; "
        "A/D turn, Q/E strafe; releasing turn holds heading in heading mode.", flush=True,
    )
    force_command(command_term, keyboard.command)
    timestep = 0
    last_print = 0.0
    dt = base_env.step_dt

    while not keyboard.quit_requested:
        step_start = time.time()
        keyboard.poll()
        keyboard.update_from_held()
        if timestep == 0:
            print("[INFO] DreamWaQ GUI first loop entered", flush=True)
        if keyboard.reset_requested:
            obs = reset_env(env)
            keyboard.reset_requested = False
        if keyboard.toggle_camera_requested:
            camera.toggle()
            keyboard.toggle_camera_requested = False

        stop_requested = keyboard.heading_reanchor_requested or "SPACE" in keyboard.held_keys()
        policy_command = heading_policy_command(
            keyboard.command, robot, heading_controller, dt, stop=stop_requested,
        )
        keyboard.heading_reanchor_requested = False
        force_command(command_term, policy_command)
        if heading_controller is not None and not hasattr(command_term, "effective_command"):
            obs = heading_policy_observations(env, policy_command)
        else:
            obs = env.get_observations()
        if timestep == 0:
            print("[INFO] DreamWaQ GUI first observation ready", flush=True)
        with torch.inference_mode():
            actions = policy(obs)
        if timestep == 0:
            print("[INFO] DreamWaQ GUI first policy action ready", flush=True)
        try:
            obs, _, dones, _ = env.step(actions)
        except BaseException as exc:
            print(f"[ERROR] DreamWaQ GUI step failed: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            raise
        camera.update()
        # Rendering must leave physics at the state returned by env.step().
        base_env.sim.render()
        if timestep == 0:
            print("GOGO_GUI_READY", flush=True)
        if heading_controller is not None and bool(dones.any()):
            heading_controller.reset(float(robot.data.heading_w[0].item()))
            policy_command.zero_()
        # Reapply without advancing the heading target a second time this tick.
        force_command(command_term, policy_command)
        if hasattr(policy_nn, "reset"):
            policy_nn.reset(dones)
        timestep += 1
        now = time.time()
        if now - last_print >= 1.0:
            cmd = policy_command.detach().cpu().tolist()
            print(
                f"GOGO_GUI_HEARTBEAT step={timestep} command="
                f"{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}",
                flush=True,
            )
            last_print = now
        if args_cli.steps and timestep >= args_cli.steps:
            break
        sleep_time = dt - (time.time() - step_start)
        if args_cli.real_time and sleep_time > 0.0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
