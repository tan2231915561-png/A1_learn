#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Inspect the dog MJCF joints with per-joint sliders.")
parser.add_argument("--direct-joint-write", action="store_true", help="Teleport joints to slider values instead of using actuators.")
parser.add_argument("--free-base", action="store_true", help="Do not fix the base while inspecting joints.")
parser.add_argument("--base-height", type=float, default=0.30, help="Base height in meters for fixed-base inspection.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.assets.articulation import ArticulationCfg

try:
    import omni.ui as ui
except ModuleNotFoundError as exc:  # pragma: no cover - requires Isaac Sim runtime
    raise RuntimeError("This script must be launched through Isaac Sim / IsaacLab.") from exc

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab_ext.a1_locomotion.env_cfg import (  # noqa: E402
    DOG_DEFAULT_JOINT_POS,
    DOG_JOINT_ORDER,
    DOG_MJCF_PATH,
    DOG_SERVO_ARMATURE,
    DOG_SERVO_DAMPING,
    DOG_SERVO_DYNAMIC_FRICTION,
    DOG_SERVO_FRICTION,
    DOG_SERVO_STIFFNESS,
    DOG_SERVO_TORQUE_LIMIT_NM,
    DOG_SERVO_VELOCITY_LIMIT_RAD_S,
    DOG_SERVO_VISCOUS_FRICTION,
)


def _build_robot_cfg() -> ArticulationCfg:
    actuators = {}
    if not args_cli.direct_joint_write:
        actuators["servos"] = ImplicitActuatorCfg(
            joint_names_expr=DOG_JOINT_ORDER,
            effort_limit_sim=DOG_SERVO_TORQUE_LIMIT_NM,
            velocity_limit_sim=DOG_SERVO_VELOCITY_LIMIT_RAD_S,
            stiffness=DOG_SERVO_STIFFNESS,
            damping=DOG_SERVO_DAMPING,
            armature=DOG_SERVO_ARMATURE,
            friction=DOG_SERVO_FRICTION,
            dynamic_friction=DOG_SERVO_DYNAMIC_FRICTION,
            viscous_friction=DOG_SERVO_VISCOUS_FRICTION,
        )

    return ArticulationCfg(
        articulation_root_prim_path="/base/base",
        spawn=sim_utils.MjcfFileCfg(
            asset_path=str(DOG_MJCF_PATH),
            fix_base=not args_cli.free_base,
            import_sites=True,
            self_collision=False,
            make_instanceable=False,
            force_usd_conversion=True,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=not args_cli.free_base,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=50.0,
                max_angular_velocity=50.0,
                max_depenetration_velocity=0.35,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, args_cli.base_height),
            joint_pos=DOG_DEFAULT_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=1.0,
        actuators=actuators,
    )


class JointControlWindow:
    def __init__(self, robot: Articulation):
        self.robot = robot
        self.targets = robot.data.default_joint_pos[0].clone()
        self.models: dict[str, ui.AbstractValueModel] = {}
        self.actual_labels: dict[str, ui.Label] = {}
        self.delta_labels: dict[str, ui.Label] = {}
        self.mode_label: ui.Label | None = None
        self.window = ui.Window("Dog Joint Inspector", width=520, height=760, visible=True)
        self._build()

    def _target_limits(self, joint_name: str, default_value: float) -> tuple[float, float]:
        if "hip_abduction" in joint_name:
            return default_value - 0.75, default_value + 0.75
        if "hip_pitch" in joint_name:
            return default_value - 1.10, default_value + 1.10
        return default_value - 1.35, default_value + 1.35

    def _set_target(self, joint_index: int, model: ui.AbstractValueModel) -> None:
        self.targets[joint_index] = float(model.as_float)

    def _set_all_to_default(self) -> None:
        self.targets = self.robot.data.default_joint_pos[0].clone()
        for joint_index, joint_name in enumerate(self.robot.joint_names):
            model = self.models.get(joint_name)
            if model is not None:
                model.set_value(float(self.targets[joint_index].item()))

    def _zero_all(self) -> None:
        self.targets.zero_()
        for model in self.models.values():
            model.set_value(0.0)

    def _build(self) -> None:
        with self.window.frame:
            with ui.VStack(spacing=4):
                mode = "DIRECT JOINT WRITE" if args_cli.direct_joint_write else "SERVO TARGET"
                self.mode_label = ui.Label(f"Mode: {mode}", height=24)
                with ui.HStack(height=28):
                    ui.Button("Default Pose", clicked_fn=self._set_all_to_default)
                    ui.Button("Zero Pose", clicked_fn=self._zero_all)
                ui.Label("target sliders are radians; actual/delta update from simulation", height=22)
                with ui.ScrollingFrame():
                    with ui.VStack(spacing=3):
                        for joint_index, joint_name in enumerate(self.robot.joint_names):
                            default_value = float(self.robot.data.default_joint_pos[0, joint_index].item())
                            low, high = self._target_limits(joint_name, default_value)
                            with ui.CollapsableFrame(joint_name, collapsed=False, height=0):
                                with ui.VStack(spacing=2):
                                    with ui.HStack(height=24):
                                        ui.Label("target", width=58)
                                        field_model = ui.FloatField(width=70).model
                                        field_model.set_value(default_value)
                                        ui.FloatSlider(
                                            min=low,
                                            max=high,
                                            step=0.005,
                                            model=field_model,
                                            width=ui.Fraction(1),
                                        )
                                    field_model.add_value_changed_fn(
                                        lambda model, idx=joint_index: self._set_target(idx, model)
                                    )
                                    self.models[joint_name] = field_model
                                    with ui.HStack(height=22):
                                        self.actual_labels[joint_name] = ui.Label("actual: --", width=190)
                                        self.delta_labels[joint_name] = ui.Label("delta: --", width=190)

    def apply(self) -> None:
        target = self.targets.unsqueeze(0)
        if args_cli.direct_joint_write:
            velocity = torch.zeros_like(target)
            self.robot.write_joint_state_to_sim(target, velocity)
        else:
            self.robot.set_joint_position_target(target)

    def update_labels(self) -> None:
        actual = self.robot.data.joint_pos[0]
        delta = self.targets - actual
        for joint_index, joint_name in enumerate(self.robot.joint_names):
            actual_value = float(actual[joint_index].item())
            delta_value = float(delta[joint_index].item())
            self.actual_labels[joint_name].text = f"actual: {actual_value:+.3f}"
            self.delta_labels[joint_name].text = f"delta: {delta_value:+.3f}"


def design_scene() -> Articulation:
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=2200.0, color=(0.78, 0.78, 0.74))
    light_cfg.func("/World/Light", light_cfg)
    sim_utils.create_prim("/World/Origin", "Xform", translation=(0.0, 0.0, 0.0))
    return Articulation(_build_robot_cfg().replace(prim_path="/World/Origin/Robot"))


def reset_robot(robot: Articulation) -> None:
    root_state = robot.data.default_root_state.clone()
    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(torch.zeros_like(root_state[:, 7:]))
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel))
    robot.set_joint_position_target(robot.data.default_joint_pos.clone())
    robot.reset()


def main() -> None:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device))
    sim.set_camera_view(eye=[0.75, -0.95, 0.55], target=[0.0, 0.0, 0.08])
    robot = design_scene()
    sim.reset()
    reset_robot(robot)
    inspector = JointControlWindow(robot)
    print("[INFO] Dog joint inspector is running.")
    print(f"[INFO] Mode: {'direct joint write' if args_cli.direct_joint_write else 'servo target'}")
    print(f"[INFO] Imported joint order: {robot.joint_names}")
    while simulation_app.is_running():
        inspector.apply()
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())
        inspector.update_labels()


if __name__ == "__main__":
    main()
    simulation_app.close()
