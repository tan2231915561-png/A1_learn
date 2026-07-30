#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gogo_learn.position_controller import GaitParameters, MotionCommand, OpenLoopPositionController


PRESET_COMMANDS = {
    "stand": MotionCommand(0.0, 0.0, 0.0),
    "forward": MotionCommand(0.12, 0.0, 0.0),
    "backward": MotionCommand(-0.10, 0.0, 0.0),
    "left": MotionCommand(0.0, 0.10, 0.0),
    "right": MotionCommand(0.0, -0.10, 0.0),
    "yaw_left": MotionCommand(0.0, 0.0, 0.70),
    "yaw_right": MotionCommand(0.0, 0.0, -0.70),
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the custom dog MJCF with the pure position controller."
    )
    parser.add_argument("--model", default="assets/dog/dog.xml", help="MJCF model path.")
    parser.add_argument("--config", default="configs/a1_interface.toml", help="Robot interface TOML.")
    parser.add_argument("--command", choices=tuple(PRESET_COMMANDS), default="forward")
    parser.add_argument("--vx", type=float, default=None, help="Override forward velocity command in m/s.")
    parser.add_argument("--vy", type=float, default=None, help="Override left velocity command in m/s.")
    parser.add_argument("--yaw_rate", type=float, default=None, help="Override yaw-rate command in rad/s.")
    parser.add_argument("--duration", type=float, default=8.0, help="Simulation duration in seconds.")
    parser.add_argument("--control_dt", type=float, default=0.01, help="Position target update period in seconds.")
    parser.add_argument("--record_dt", type=float, default=0.01, help="CSV recording period in seconds.")
    parser.add_argument("--base_height", type=float, default=0.138, help="Initial floating-base height in meters.")
    parser.add_argument("--rate_limit", type=float, default=2.5, help="Target rate limit in rad/s. Use 0 to disable.")
    parser.add_argument("--headless", action="store_true", help="Run without the MuJoCo viewer.")
    parser.add_argument("--realtime", action="store_true", help="Sleep to approximately match wall-clock time.")
    parser.add_argument("--print_interval", type=float, default=0.5, help="Seconds between status lines.")
    parser.add_argument("--log", type=Path, default=None, help="CSV log path. Defaults to teleop_logs/*.csv.")
    parser.add_argument("--no_log", action="store_true", help="Disable CSV logging.")
    parser.add_argument("--vx_step", type=float, default=0.01, help="Keyboard increment for vx.")
    parser.add_argument("--vy_step", type=float, default=0.01, help="Keyboard increment for vy.")
    parser.add_argument("--yaw_step", type=float, default=0.05, help="Keyboard increment for yaw rate.")
    parser.add_argument("--max_vx", type=float, default=0.14, help="Maximum absolute teleop/controller vx.")
    parser.add_argument("--max_vy", type=float, default=0.10, help="Maximum absolute teleop/controller vy.")
    parser.add_argument("--max_yaw_rate", type=float, default=0.80, help="Maximum absolute teleop/controller yaw rate.")
    parser.add_argument("--max_step_x", type=float, default=0.026, help="Maximum generated foot stride in x.")
    parser.add_argument("--max_step_y", type=float, default=0.018, help="Maximum generated foot stride in y.")
    parser.add_argument("--min_swing_height", type=float, default=0.010, help="Minimum swing foot lift in meters.")
    parser.add_argument("--max_swing_height", type=float, default=0.022, help="Maximum swing foot lift in meters.")
    parser.add_argument("--stride_scale", type=float, default=0.70, help="Scale generated foot stride.")
    parser.add_argument("--servo_kp", type=float, default=6.0, help="Runtime position actuator kp.")
    parser.add_argument("--joint_damping", type=float, default=0.055, help="Runtime hinge joint damping.")
    parser.add_argument("--joint_frictionloss", type=float, default=0.012, help="Runtime hinge joint Coulomb friction.")
    parser.add_argument("--joint_armature", type=float, default=0.00008, help="Runtime hinge joint armature.")
    parser.add_argument("--no_scene", action="store_true", help="Do not add the default floor and lights.")
    parser.add_argument("--fixed_camera", action="store_true", help="Do not keep the viewer camera pointed at the robot.")
    parser.add_argument("--camera_distance", type=float, default=0.85, help="Viewer camera distance.")
    parser.add_argument("--camera_azimuth", type=float, default=135.0, help="Viewer camera azimuth in degrees.")
    parser.add_argument("--camera_elevation", type=float, default=-22.0, help="Viewer camera elevation in degrees.")
    return parser


def _resolve_command(args: argparse.Namespace) -> MotionCommand:
    preset = PRESET_COMMANDS[args.command]
    return MotionCommand(
        vx=preset.vx if args.vx is None else args.vx,
        vy=preset.vy if args.vy is None else args.vy,
        yaw_rate=preset.yaw_rate if args.yaw_rate is None else args.yaw_rate,
    )


def _import_mujoco():
    try:
        import mujoco
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Python package 'mujoco' is required for this playback script. "
            "The controller itself does not require MuJoCo."
        ) from exc
    return mujoco


def _load_model(mujoco, path: Path, args: argparse.Namespace):
    add_scene = not args.no_scene
    root = ET.parse(path).getroot()
    _tune_servo_xml(root, args)
    if not add_scene:
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    asset = root.find("asset")
    if asset is not None and asset.find("./material[@name='mujoco_ground_mat']") is None:
        ET.SubElement(asset, "material", name="mujoco_ground_mat", rgba="0.64 0.68 0.62 1")

    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    if worldbody.find("./geom[@name='mujoco_ground']") is None:
        ET.SubElement(
            worldbody,
            "geom",
            name="mujoco_ground",
            type="plane",
            pos="0 0 0",
            size="4 4 0.03",
            material="mujoco_ground_mat",
            friction="1.2 0.02 0.001",
            condim="3",
        )

    if worldbody.find("./light[@name='mujoco_key_light']") is None:
        ET.SubElement(
            worldbody,
            "light",
            name="mujoco_key_light",
            pos="0 -1.8 2.2",
            dir="0 0.7 -1",
            diffuse="0.9 0.9 0.85",
            ambient="0.35 0.35 0.35",
            specular="0.25 0.25 0.25",
        )
    if worldbody.find("./light[@name='mujoco_fill_light']") is None:
        ET.SubElement(
            worldbody,
            "light",
            name="mujoco_fill_light",
            pos="-1.2 1.0 1.4",
            dir="0.6 -0.4 -1",
            diffuse="0.45 0.50 0.55",
            ambient="0.20 0.20 0.22",
            specular="0.10 0.10 0.10",
        )

    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _tune_servo_xml(root: ET.Element, args: argparse.Namespace) -> None:
    default = root.find("default")
    if default is None:
        default = ET.SubElement(root, "default")
    default_joint = default.find("joint")
    if default_joint is None:
        default_joint = ET.SubElement(default, "joint")
    default_joint.set("damping", f"{args.joint_damping:g}")
    default_joint.set("frictionloss", f"{args.joint_frictionloss:g}")
    default_joint.set("armature", f"{args.joint_armature:g}")

    for joint in root.findall(".//joint"):
        if joint.attrib.get("type", "hinge") == "hinge":
            joint.set("damping", f"{args.joint_damping:g}")
            joint.set("frictionloss", f"{args.joint_frictionloss:g}")
            joint.set("armature", f"{args.joint_armature:g}")

    actuator_root = root.find("actuator")
    if actuator_root is not None:
        for actuator in actuator_root.findall("position"):
            actuator.set("kp", f"{args.servo_kp:g}")


class TeleopState:
    def __init__(self, initial_command: MotionCommand, args: argparse.Namespace):
        self.command = initial_command
        self.args = args
        self.reset_requested = False
        self.stop_requested = False

    def key_callback(self, keycode: int) -> None:
        try:
            import glfw
        except ModuleNotFoundError:
            glfw = None

        key = chr(keycode).lower() if 0 <= keycode <= 255 else ""
        if glfw is not None:
            if keycode == glfw.KEY_ESCAPE:
                self.stop_requested = True
                return
            if keycode == glfw.KEY_UP:
                key = "w"
            elif keycode == glfw.KEY_DOWN:
                key = "s"
            elif keycode == glfw.KEY_LEFT:
                key = "a"
            elif keycode == glfw.KEY_RIGHT:
                key = "d"

        vx = self.command.vx
        vy = self.command.vy
        yaw_rate = self.command.yaw_rate
        if key == "w":
            vx += self.args.vx_step
        elif key == "s":
            vx -= self.args.vx_step
        elif key == "a":
            vy += self.args.vy_step
        elif key == "d":
            vy -= self.args.vy_step
        elif key == "q":
            yaw_rate += self.args.yaw_step
        elif key == "e":
            yaw_rate -= self.args.yaw_step
        elif key == "x":
            vx = 0.0
            vy = 0.0
            yaw_rate = 0.0
        elif key == "r":
            self.reset_requested = True
            return
        else:
            return

        self.command = MotionCommand(
            vx=max(-self.args.max_vx, min(self.args.max_vx, vx)),
            vy=max(-self.args.max_vy, min(self.args.max_vy, vy)),
            yaw_rate=max(-self.args.max_yaw_rate, min(self.args.max_yaw_rate, yaw_rate)),
        )
        print(
            f"[TELEOP] command=({self.command.vx:+.3f}, {self.command.vy:+.3f}, {self.command.yaw_rate:+.3f})",
            flush=True,
        )

    @staticmethod
    def controls_text() -> str:
        return (
            "Controls: W/S or Up/Down = forward/back, A/D or Left/Right = left/right, "
            "Q/E = yaw left/right, X = zero command, R = reset pose, ESC = quit."
        )


class CsvRecorder:
    def __init__(
        self,
        path: Path,
        joint_names: tuple[str, ...],
        joint_qpos_addresses: dict[str, int],
        joint_qvel_addresses: dict[str, int],
        actuator_indices: dict[str, int],
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.joint_names = joint_names
        self.joint_qpos_addresses = joint_qpos_addresses
        self.joint_qvel_addresses = joint_qvel_addresses
        self.actuator_indices = actuator_indices
        header = [
            "time_s",
            "phase",
            "cmd_vx_m_s",
            "cmd_vy_m_s",
            "cmd_yaw_rate_rad_s",
            "root_x_m",
            "root_y_m",
            "root_z_m",
        ]
        for joint_name in joint_names:
            header.extend(
                [
                    f"{joint_name}_target_rad",
                    f"{joint_name}_pos_rad",
                    f"{joint_name}_vel_rad_s",
                    f"{joint_name}_qfrc_actuator_nm",
                    f"{joint_name}_actuator_force_nm",
                ]
            )
        self.writer.writerow(header)

    def write(self, data, phase: float, command: MotionCommand, targets: tuple[float, ...]) -> None:
        row: list[float] = [
            float(data.time),
            float(phase),
            float(command.vx),
            float(command.vy),
            float(command.yaw_rate),
            float(data.qpos[0]),
            float(data.qpos[1]),
            float(data.qpos[2]),
        ]
        for joint_name, target in zip(self.joint_names, targets):
            qpos_addr = self.joint_qpos_addresses[joint_name]
            qvel_addr = self.joint_qvel_addresses[joint_name]
            actuator_id = self.actuator_indices[joint_name]
            row.extend(
                [
                    float(target),
                    float(data.qpos[qpos_addr]),
                    float(data.qvel[qvel_addr]),
                    float(data.qfrc_actuator[qvel_addr]),
                    float(data.actuator_force[actuator_id]),
                ]
            )
        self.writer.writerow(row)

    def close(self) -> None:
        self.file.flush()
        self.file.close()


def _actuator_indices_by_joint(mujoco, model, joint_names: tuple[str, ...]) -> dict[str, int]:
    indices: dict[str, int] = {}
    for joint_name in joint_names:
        actuator_name = f"{joint_name}_pos"
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
        if actuator_id >= 0:
            indices[joint_name] = actuator_id
            continue

        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise RuntimeError(f"joint {joint_name!r} is not present in the MJCF model")
        for candidate in range(model.nu):
            if int(model.actuator_trnid[candidate, 0]) == joint_id:
                indices[joint_name] = candidate
                break
        if joint_name not in indices:
            raise RuntimeError(f"joint {joint_name!r} has no position actuator in the MJCF model")
    return indices


def _joint_qpos_addresses_by_joint(mujoco, model, joint_names: tuple[str, ...]) -> dict[str, int]:
    addresses: dict[str, int] = {}
    for joint_name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise RuntimeError(f"joint {joint_name!r} is not present in the MJCF model")
        addresses[joint_name] = int(model.jnt_qposadr[joint_id])
    return addresses


def _joint_qvel_addresses_by_joint(mujoco, model, joint_names: tuple[str, ...]) -> dict[str, int]:
    addresses: dict[str, int] = {}
    for joint_name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise RuntimeError(f"joint {joint_name!r} is not present in the MJCF model")
        addresses[joint_name] = int(model.jnt_dofadr[joint_id])
    return addresses


def _set_initial_pose(mujoco, model, data, controller: OpenLoopPositionController, base_height: float) -> None:
    free_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_freejoint")
    if free_joint_id >= 0:
        qpos_addr = int(model.jnt_qposadr[free_joint_id])
        data.qpos[qpos_addr : qpos_addr + 7] = (0.0, 0.0, base_height, 1.0, 0.0, 0.0, 0.0)

    for joint_name, target in zip(controller.joint_names, controller.nominal_targets):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise RuntimeError(f"joint {joint_name!r} is not present in the MJCF model")
        qpos_addr = int(model.jnt_qposadr[joint_id])
        data.qpos[qpos_addr] = target
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _configure_visuals(model) -> None:
    try:
        model.vis.headlight.active = 1
        model.vis.headlight.ambient[:] = (0.35, 0.35, 0.35)
        model.vis.headlight.diffuse[:] = (0.80, 0.80, 0.78)
        model.vis.headlight.specular[:] = (0.25, 0.25, 0.25)
        model.vis.rgba.haze[:] = (0.85, 0.90, 1.00, 1.0)
    except Exception:
        return


def _configure_viewer_camera(viewer, data, args: argparse.Namespace) -> None:
    viewer.cam.distance = args.camera_distance
    viewer.cam.azimuth = args.camera_azimuth
    viewer.cam.elevation = args.camera_elevation
    viewer.cam.lookat[:] = (float(data.qpos[0]), float(data.qpos[1]), max(float(data.qpos[2]), 0.08))


def _gait_parameters_from_args(args: argparse.Namespace) -> GaitParameters:
    return GaitParameters(
        max_step_x=args.max_step_x,
        max_step_y=args.max_step_y,
        min_swing_height=args.min_swing_height,
        max_swing_height=args.max_swing_height,
        max_vx=args.max_vx,
        max_vy=args.max_vy,
        max_yaw_rate=args.max_yaw_rate,
        stride_scale=args.stride_scale,
    )


def _apply_targets(data, actuator_indices: dict[str, int], joint_names: tuple[str, ...], targets: tuple[float, ...]) -> None:
    for joint_name, target in zip(joint_names, targets):
        data.ctrl[actuator_indices[joint_name]] = target


def _run_loop(mujoco, model, data, controller, teleop, actuator_indices, args, recorder=None, viewer=None) -> None:
    physics_dt = float(model.opt.timestep)
    control_steps = max(1, round(args.control_dt / physics_dt))
    print_steps = max(1, round(args.print_interval / physics_dt))
    record_steps = max(1, round(args.record_dt / physics_dt))
    total_steps = max(1, round(args.duration / physics_dt))
    wall_start = time.monotonic()
    next_targets = controller.nominal_targets

    for step in range(total_steps):
        if teleop.stop_requested:
            break
        if viewer is not None and not viewer.is_running():
            break
        if teleop.reset_requested:
            _set_initial_pose(mujoco, model, data, controller, args.base_height)
            controller.reset()
            next_targets = controller.nominal_targets
            _apply_targets(data, actuator_indices, controller.joint_names, next_targets)
            teleop.reset_requested = False
            print("[TELEOP] pose reset", flush=True)
        if step % control_steps == 0:
            next_targets = controller.advance(physics_dt * control_steps, teleop.command)
            _apply_targets(data, actuator_indices, controller.joint_names, next_targets)

        mujoco.mj_step(model, data)
        if viewer is not None:
            if not args.fixed_camera:
                _configure_viewer_camera(viewer, data, args)
            viewer.sync()

        if recorder is not None and step % record_steps == 0:
            recorder.write(data, controller.phase, teleop.command, next_targets)

        if step % print_steps == 0:
            print(
                f"t={data.time:6.3f}s phase={controller.phase:.3f} "
                f"x={data.qpos[0]:+.3f} y={data.qpos[1]:+.3f} z={data.qpos[2]:+.3f} "
                f"cmd=({teleop.command.vx:+.2f},{teleop.command.vy:+.2f},{teleop.command.yaw_rate:+.2f})",
                flush=True,
            )

        if args.realtime:
            target_wall = wall_start + data.time
            sleep_s = target_wall - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)


def main() -> int:
    args = _build_parser().parse_args()
    mujoco = _import_mujoco()
    model = _load_model(mujoco, Path(args.model), args)
    _configure_visuals(model)
    data = mujoco.MjData(model)
    controller = OpenLoopPositionController.from_config(
        args.config,
        gait=_gait_parameters_from_args(args),
        rate_limit_rad_per_s=None if args.rate_limit <= 0.0 else args.rate_limit,
    )
    command = _resolve_command(args)
    teleop = TeleopState(command, args)
    actuator_indices = _actuator_indices_by_joint(mujoco, model, controller.joint_names)
    qpos_addresses = _joint_qpos_addresses_by_joint(mujoco, model, controller.joint_names)
    qvel_addresses = _joint_qvel_addresses_by_joint(mujoco, model, controller.joint_names)
    _set_initial_pose(mujoco, model, data, controller, args.base_height)
    _apply_targets(data, actuator_indices, controller.joint_names, controller.nominal_targets)

    recorder = None
    if not args.no_log:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        log_path = args.log or (REPO_ROOT / "teleop_logs" / f"mujoco_position_controller_{timestamp}.csv")
        recorder = CsvRecorder(log_path, controller.joint_names, qpos_addresses, qvel_addresses, actuator_indices)

    print(f"command=({command.vx:+.3f}, {command.vy:+.3f}, {command.yaw_rate:+.3f})")
    print(f"joint_order={controller.joint_names}")
    print(f"actuator_indices={actuator_indices}")
    print(TeleopState.controls_text())
    if recorder is not None:
        print(f"log={recorder.path}")

    try:
        if args.headless:
            _run_loop(mujoco, model, data, controller, teleop, actuator_indices, args, recorder=recorder)
            return 0

        try:
            import mujoco.viewer
        except ModuleNotFoundError as exc:
            raise RuntimeError("mujoco.viewer is unavailable; rerun with --headless.") from exc

        with mujoco.viewer.launch_passive(model, data, key_callback=teleop.key_callback) as viewer:
            _configure_viewer_camera(viewer, data, args)
            _run_loop(mujoco, model, data, controller, teleop, actuator_indices, args, recorder=recorder, viewer=viewer)
        return 0
    finally:
        if recorder is not None:
            recorder.close()
            print(f"log_saved={recorder.path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
