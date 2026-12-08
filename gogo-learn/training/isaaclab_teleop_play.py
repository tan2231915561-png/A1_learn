#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = Path(os.environ.get("ISAACLAB_PATH", "/home/cb/IsaacLab"))
PLAY_SCRIPT = ISAACLAB / "scripts/reinforcement_learning/rsl_rl/play.py"
RSL_RL_SCRIPT_DIR = PLAY_SCRIPT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

GOGO_DISTURBANCE_SOURCE = r'''

class GogoDisturbancePanel:
    def __init__(self, base_env):
        self.base_env = base_env
        self.robot = base_env.scene["robot"]
        self.device = self.robot.device
        self.body_ids, self.body_names = self._resolve_body_ids()
        self.env_ids = torch.arange(self.robot.num_instances, dtype=torch.int32, device=self.device)
        self._active_until = 0.0
        self._active = False
        self._force_w = torch.zeros(1, 1, 3, device=self.device)
        self._torque_w = torch.zeros(1, 1, 3, device=self.device)
        self._status_next_time = 0.0
        self.ui = None
        self.window = None
        self.status_label = None
        self.force_model = None
        self.torque_model = None
        self.duration_model = None
        self._build_ui()
        if self.window is not None:
            print(
                f"[GOGO][DISTURB] GUI ready on body '{self.body_names[0]}'. "
                "Forces are applied in world frame.",
                flush=True,
            )

    def _resolve_body_ids(self):
        requested = os.environ.get("GOGO_DISTURBANCE_BODY", "trunk")
        for name in (requested, "trunk", "base"):
            try:
                body_ids, body_names = self.robot.find_bodies(name, preserve_order=True)
            except Exception:
                body_ids, body_names = [], []
            if body_ids:
                return body_ids[:1], body_names[:1]
        fallback_name = self.robot.body_names[0] if getattr(self.robot, "body_names", None) else "body_0"
        return [0], [fallback_name]

    def _build_ui(self):
        try:
            import omni.ui as ui
        except Exception as exc:
            print(f"[GOGO][DISTURB] omni.ui unavailable, disturbance GUI disabled: {exc}", flush=True)
            return

        self.ui = ui
        default_force = float(os.environ.get("GOGO_DISTURBANCE_FORCE_N", "80.0"))
        default_torque = float(os.environ.get("GOGO_DISTURBANCE_TORQUE_NM", "8.0"))
        default_duration = float(os.environ.get("GOGO_DISTURBANCE_DURATION", "0.15"))

        self.window = ui.Window("GOGO Disturbance", width=320, height=330, visible=True)
        with self.window.frame:
            with ui.VStack(spacing=6):
                ui.Label(f"Body: {self.body_names[0]}", height=20)
                self.force_model = self._float_field("Force N", default_force)
                self.torque_model = self._float_field("Torque Nm", default_torque)
                self.duration_model = self._float_field("Duration s", default_duration)
                ui.Spacer(height=4)
                ui.Label("World force", height=18)
                with ui.HStack(height=28, spacing=4):
                    ui.Button("+X", clicked_fn=lambda: self.kick((1.0, 0.0, 0.0)))
                    ui.Button("-X", clicked_fn=lambda: self.kick((-1.0, 0.0, 0.0)))
                    ui.Button("+Y", clicked_fn=lambda: self.kick((0.0, 1.0, 0.0)))
                    ui.Button("-Y", clicked_fn=lambda: self.kick((0.0, -1.0, 0.0)))
                with ui.HStack(height=28, spacing=4):
                    ui.Button("+Z", clicked_fn=lambda: self.kick((0.0, 0.0, 1.0)))
                    ui.Button("-Z", clicked_fn=lambda: self.kick((0.0, 0.0, -1.0)))
                    ui.Button("Clear", clicked_fn=self.clear)
                ui.Spacer(height=4)
                ui.Label("World torque", height=18)
                with ui.HStack(height=28, spacing=4):
                    ui.Button("Roll+", clicked_fn=lambda: self.kick((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
                    ui.Button("Roll-", clicked_fn=lambda: self.kick((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)))
                    ui.Button("Pitch+", clicked_fn=lambda: self.kick((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
                    ui.Button("Pitch-", clicked_fn=lambda: self.kick((0.0, 0.0, 0.0), (0.0, -1.0, 0.0)))
                with ui.HStack(height=28, spacing=4):
                    ui.Button("Yaw+", clicked_fn=lambda: self.kick((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
                    ui.Button("Yaw-", clicked_fn=lambda: self.kick((0.0, 0.0, 0.0), (0.0, 0.0, -1.0)))
                ui.Spacer(height=4)
                self.status_label = ui.Label("Idle", height=20)

    def _float_field(self, label, value):
        with self.ui.HStack(height=24, spacing=4):
            self.ui.Label(label, width=92)
            model = self.ui.FloatField(width=90).model
            model.set_value(float(value))
            return model

    def _model_float(self, model, fallback):
        try:
            return float(model.as_float)
        except Exception:
            return float(fallback)

    def _set_status(self, text):
        if self.status_label is not None:
            self.status_label.text = text

    def kick(self, force_dir, torque_dir=(0.0, 0.0, 0.0)):
        force_mag = max(0.0, self._model_float(self.force_model, 80.0))
        torque_mag = max(0.0, self._model_float(self.torque_model, 8.0))
        duration = max(0.0, self._model_float(self.duration_model, 0.15))
        self._force_w = (
            torch.tensor(force_dir, dtype=torch.float32, device=self.device).view(1, 1, 3) * force_mag
        )
        self._torque_w = (
            torch.tensor(torque_dir, dtype=torch.float32, device=self.device).view(1, 1, 3) * torque_mag
        )
        self._active_until = time.monotonic() + duration
        self._active = True
        self._apply()
        self._set_status(f"Active {duration:.2f}s")

    def _apply(self):
        forces = self._force_w.repeat(self.robot.num_instances, len(self.body_ids), 1)
        torques = self._torque_w.repeat(self.robot.num_instances, len(self.body_ids), 1)
        self.robot.permanent_wrench_composer.set_forces_and_torques(
            forces=forces,
            torques=torques,
            body_ids=self.body_ids,
            env_ids=self.env_ids,
            is_global=True,
        )

    def update(self):
        if not self._active:
            return
        remaining = self._active_until - time.monotonic()
        if remaining <= 0.0:
            self.clear()
            return
        self._apply()
        now = time.monotonic()
        if now >= self._status_next_time:
            self._set_status(f"Active {remaining:.2f}s")
            self._status_next_time = now + 0.05

    def clear(self):
        self._active = False
        self._active_until = 0.0
        self.robot.permanent_wrench_composer.reset()
        self._set_status("Idle")

    def close(self):
        self.clear()
        if self.window is not None:
            self.window.visible = False
            self.window = None
'''

GOGO_INT8_POLICY_SOURCE = r'''

class GogoInt8Policy:
    def __init__(self, policy_nn):
        self.policy_nn = policy_nn
        self.obs_groups = policy_nn.obs_groups["policy"]
        self.normalizer = policy_nn.actor_obs_normalizer
        self.layers = []
        self.clip_actions = os.environ.get("GOGO_INT8_CLIP_ACTIONS", "1") != "0"
        self.compare = os.environ.get("GOGO_INT8_COMPARE", "1") != "0"
        self.log_interval = int(os.environ.get("GOGO_INT8_LOG_INTERVAL", "120"))
        self.calls = 0
        self.device = next(policy_nn.actor.parameters()).device

        for module in policy_nn.actor:
            if isinstance(module, torch.nn.Linear):
                weight = module.weight.detach().to(torch.float32).contiguous()
                bias = module.bias.detach().to(torch.float32).contiguous()
                qweight, wscale = self._quantize_weight_per_row(weight)
                self.layers.append(
                    {
                        "qweight": qweight.to(torch.int32).cpu(),
                        "wscale": wscale.cpu(),
                        "bias": bias.cpu(),
                    }
                )

        if len(self.layers) != 4:
            raise RuntimeError(f"expected 4 actor Linear layers, got {len(self.layers)}")

        obs_dim = self.layers[0]["qweight"].shape[1]
        action_dim = self.layers[-1]["qweight"].shape[0]
        print(
            f"[GOGO][INT8] ESP32-style policy active: obs={obs_dim}, actions={action_dim}, "
            f"clip_actions={self.clip_actions}"
        )

    @staticmethod
    def _quantize_weight_per_row(weight):
        max_abs = weight.abs().amax(dim=1)
        scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
        quantized = torch.round(weight / scales[:, None]).clamp(-127, 127).to(torch.int8)
        return quantized, scales.to(torch.float32)

    @staticmethod
    def _dynamic_quantize(vector):
        max_abs = vector.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
        quantized = torch.round(vector / scale).clamp(-127, 127).to(torch.int8)
        return quantized, scale.squeeze(-1).to(torch.float32)

    def _actor_obs(self, obs):
        return torch.cat([obs[group] for group in self.obs_groups], dim=-1)

    def _run_int8(self, obs):
        x = obs.detach().cpu()
        for index, layer in enumerate(self.layers):
            qx, x_scale = self._dynamic_quantize(x)
            acc = qx.to(torch.int32) @ layer["qweight"].t()
            y = acc.to(torch.float32) * x_scale[:, None] * layer["wscale"][None, :] + layer["bias"]
            if index < len(self.layers) - 1:
                y = torch.relu(y)
            x = y
        return x.to(self.device)

    def __call__(self, obs):
        actor_obs = self.normalizer(self._actor_obs(obs))
        int8_actions = self._run_int8(actor_obs)
        actions = torch.clamp(int8_actions, -1.0, 1.0) if self.clip_actions else int8_actions

        self.calls += 1
        if self.compare and self.log_interval > 0 and self.calls % self.log_interval == 0:
            fp32_actions = self.policy_nn.actor(actor_obs)
            diff = (fp32_actions - int8_actions).abs()
            int8_clip_frac = (int8_actions.abs() > 1.0).to(torch.float32).mean().item()
            fp32_clip_frac = (fp32_actions.abs() > 1.0).to(torch.float32).mean().item()
            print(
                "[GOGO][INT8] "
                f"diff_mean={diff.mean().item():.5f} diff_max={diff.max().item():.5f} "
                f"fp32_abs_max={fp32_actions.abs().max().item():.3f} "
                f"int8_abs_max={int8_actions.abs().max().item():.3f} "
                f"fp32_gt1={fp32_clip_frac:.2f} int8_gt1={int8_clip_frac:.2f}"
            )

        return actions
'''


if __name__ == "__main__":
    source = PLAY_SCRIPT.read_text(encoding="utf-8")
    source = source.replace(
        "# PLACEHOLDER: Extension template (do not remove this comment)",
        "import isaaclab_ext.a1_locomotion  # noqa: F401\n"
        "from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg\n"
        "from training.isaaclab_train import _gogo_install_a1_motor_latency_model, _gogo_verify_a1_motor_runtime, _is_gogo_a1_motor_task\n"
        f"{GOGO_DISTURBANCE_SOURCE}\n"
        f"{GOGO_INT8_POLICY_SOURCE}\n"
        "# PLACEHOLDER: Extension template (do not remove this comment)",
        1,
    )
    source = source.replace(
        "    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs\n",
        "    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 1\n"
        "    env_cfg.viewer.eye = (3.0, -3.0, 1.6)\n"
        "    env_cfg.viewer.lookat = (0.0, 0.0, 0.45)\n"
        "    env_cfg.viewer.origin_type = \"asset_root\"\n"
        "    env_cfg.viewer.env_index = 0\n"
        "    env_cfg.viewer.asset_name = \"robot\"\n",
        1,
    )
    source = source.replace(
        "    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device\n",
        "    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device\n"
        "    if \"GOGO_EPISODE_LENGTH_S\" in os.environ and hasattr(env_cfg, \"episode_length_s\"):\n"
        "        env_cfg.episode_length_s = float(os.environ[\"GOGO_EPISODE_LENGTH_S\"])\n"
        "        print(f\"[GOGO] episode_length_s={env_cfg.episode_length_s}\")\n"
        "    if os.environ.get(\"GOGO_DISABLE_FALL_RESETS\", \"0\") == \"1\" and hasattr(env_cfg, \"terminations\"):\n"
        "        disabled_termination_names = []\n"
        "        for termination_name in (\n"
        "            \"base_contact\",\n"
        "            \"base_pose_fall\",\n"
        "            \"fall\",\n"
        "            \"trunk_contact\",\n"
        "            \"bad_yaw\",\n"
        "            \"overshoot\",\n"
        "            \"low_base_at_riser\",\n"
        "        ):\n"
        "            if hasattr(env_cfg.terminations, termination_name) and getattr(env_cfg.terminations, termination_name) is not None:\n"
        "                setattr(env_cfg.terminations, termination_name, None)\n"
        "                disabled_termination_names.append(termination_name)\n"
        "        print(f\"[GOGO] Disabled play reset terminations: {disabled_termination_names}. Timeout remains enabled.\")\n"
        "    if hasattr(env_cfg, \"commands\") and hasattr(env_cfg.commands, \"base_velocity\"):\n"
        "        env_cfg.commands.base_velocity.heading_command = False\n"
        "        env_cfg.commands.base_velocity.rel_heading_envs = 0.0\n"
        "        env_cfg.commands.base_velocity.rel_standing_envs = 0.0\n"
        "        env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)\n"
        "        env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)\n"
        "        env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)\n"
        "        env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)\n",
        1,
    )
    source = source.replace(
        "    # wrap around environment for rsl-rl\n"
        "    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)\n",
        "    if _is_gogo_a1_motor_task(args_cli.task):\n"
        "        if str(args_cli.task or \"\").startswith(\"Gogo-A1-PACE\"):\n"
        "            os.environ.setdefault(\"GOGO_A1_MAX_COMMAND_DELAY_MS\", os.environ.get(\"A1_PACE_COMMAND_DELAY_MS\", \"7.0\"))\n"
        "            os.environ.setdefault(\"GOGO_A1_MAX_SENSOR_DELAY_MS\", os.environ.get(\"A1_PACE_SENSOR_DELAY_MS\", \"0.0\"))\n"
        "        _gogo_verify_a1_motor_runtime(env, args_cli.task)\n"
        "        _gogo_install_a1_motor_latency_model(env)\n"
        "\n"
        "    # bind keyboard teleoperation before the RSL-RL wrapper resets the environment.\n"
        "    base_env = env.unwrapped\n"
        "    teleop = Se2Keyboard(\n"
        "        Se2KeyboardCfg(\n"
        "            v_x_sensitivity=float(os.environ.get(\"GOGO_TELEOP_VX\", \"1.90\")),\n"
        "            v_y_sensitivity=float(os.environ.get(\"GOGO_TELEOP_VY\", \"0.75\")),\n"
        "            omega_z_sensitivity=float(os.environ.get(\"GOGO_TELEOP_WZ\", \"1.10\")),\n"
        "            sim_device=base_env.device,\n"
        "        )\n"
        "    )\n"
        "    teleop.add_callback(\"ESCAPE\", simulation_app.close)\n"
        "    command_term = base_env.command_manager.get_term(\"base_velocity\")\n"
        "    vx_forward_limit = abs(float(os.environ.get(\"GOGO_TELEOP_VX_FORWARD\", os.environ.get(\"GOGO_TELEOP_VX\", \"1.90\"))))\n"
        "    vx_backward_limit = abs(float(os.environ.get(\"GOGO_TELEOP_VX_BACKWARD\", os.environ.get(\"GOGO_TELEOP_VX\", \"1.90\"))))\n"
        "    vy_limit = abs(float(os.environ.get(\"GOGO_TELEOP_VY_LIMIT\", os.environ.get(\"GOGO_TELEOP_VY\", \"0.75\"))))\n"
        "    wz_limit = abs(float(os.environ.get(\"GOGO_TELEOP_WZ_LIMIT\", os.environ.get(\"GOGO_TELEOP_WZ\", \"1.10\"))))\n"
        "    decel_ramp_s = max(0.0, float(os.environ.get(\"GOGO_TELEOP_DECEL_RAMP_S\", os.environ.get(\"GOGO_TELEOP_ZERO_RAMP_S\", \"1.2\"))))\n"
        "    command_output = torch.zeros(\n"
        "        base_env.num_envs,\n"
        "        3,\n"
        "        dtype=command_term.vel_command_b.dtype,\n"
        "        device=command_term.vel_command_b.device,\n"
        "    )\n"
        "    command_axis_limits = torch.tensor(\n"
        "        [max(vx_forward_limit, vx_backward_limit), vy_limit, wz_limit],\n"
        "        dtype=command_term.vel_command_b.dtype,\n"
        "        device=command_term.vel_command_b.device,\n"
        "    ).unsqueeze(0)\n"
        "    command_update_t = time.monotonic()\n"
        "    command_term.time_left[:] = 1.0e9\n"
        "    command_term.is_heading_env[:] = False\n"
        "    command_term.is_standing_env[:] = False\n"
        "    print(str(teleop))\n"
        "    print(f\"[GOGO] Command limits: vx=-{vx_backward_limit:.2f}..{vx_forward_limit:.2f} m/s, vy=+/-{vy_limit:.2f} m/s, wz=+/-{wz_limit:.2f} rad/s\")\n"
        "    print(f\"[GOGO] Deceleration ramp: {decel_ramp_s:.2f}s\")\n"
        "    print(\"[GOGO] Click the Isaac Sim viewport, then use Arrow Up/Down/Left/Right, Z/X, L. ESC closes.\")\n"
        "    disturbance_panel = None\n"
        "    if not getattr(args_cli, \"headless\", False) and os.environ.get(\"GOGO_DISTURBANCE_GUI\", \"1\") != \"0\":\n"
        "        disturbance_panel = GogoDisturbancePanel(base_env)\n"
        "\n"
        "    # wrap around environment for rsl-rl\n"
        "    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)\n",
        1,
    )
    source = source.replace(
        "    # reset environment\n"
        "    obs = env.get_observations()\n"
        "    timestep = 0\n",
        "    def apply_keyboard_command():\n"
        "        nonlocal command_update_t\n"
        "        raw_command = teleop.advance().unsqueeze(0).repeat(base_env.num_envs, 1).clone()\n"
        "        raw_command[:, 0].clamp_(min=-vx_backward_limit, max=vx_forward_limit)\n"
        "        raw_command[:, 1].clamp_(min=-vy_limit, max=vy_limit)\n"
        "        raw_command[:, 2].clamp_(min=-wz_limit, max=wz_limit)\n"
        "        if decel_ramp_s <= 0.0:\n"
        "            command_output[:] = raw_command\n"
        "        else:\n"
        "            now = time.monotonic()\n"
        "            dt = min(max(now - command_update_t, 0.0), 0.10)\n"
        "            command_update_t = now\n"
        "            same_direction = raw_command * command_output >= 0.0\n"
        "            target_abs = torch.abs(raw_command)\n"
        "            output_abs = torch.abs(command_output)\n"
        "            slowing_or_reversing = (~same_direction) | (target_abs < output_abs)\n"
        "            max_delta = command_axis_limits * (dt / decel_ramp_s)\n"
        "            delta_raw = raw_command - command_output\n"
        "            delta = torch.minimum(torch.maximum(delta_raw, -max_delta), max_delta)\n"
        "            limited_command = command_output + delta\n"
        "            close_to_target = torch.abs(limited_command - raw_command) <= 1.0e-5\n"
        "            limited_command = torch.where(close_to_target, raw_command, limited_command)\n"
        "            command_output[:] = torch.where(slowing_or_reversing, limited_command, raw_command)\n"
        "        command_term.vel_command_b[:] = command_output\n"
        "        command_term.time_left[:] = 1.0e9\n"
        "        command_term.is_heading_env[:] = False\n"
        "        command_term.is_standing_env[:] = False\n"
        "        return command_output\n"
        "\n"
        "    # reset environment\n"
        "    apply_keyboard_command()\n"
        "    obs = env.get_observations()\n"
        "    timestep = 0\n",
        1,
    )
    source = source.replace(
        "    # export policy to onnx/jit\n",
        "    if os.environ.get(\"GOGO_INT8_POLICY\", \"0\") == \"1\":\n"
        "        policy = GogoInt8Policy(policy_nn)\n"
        "\n"
        "    # export policy to onnx/jit\n",
        1,
    )
    source = source.replace(
        "            # agent stepping\n"
        "            actions = policy(obs)\n"
        "            # env stepping\n"
        "            obs, _, dones, _ = env.step(actions)\n",
        "            # agent stepping\n"
        "            apply_keyboard_command()\n"
        "            if disturbance_panel is not None:\n"
        "                disturbance_panel.update()\n"
        "            actions = policy(obs)\n"
        "            # env stepping\n"
        "            obs, _, dones, _ = env.step(actions)\n"
        "            apply_keyboard_command()\n"
        "            if disturbance_panel is not None:\n"
        "                disturbance_panel.update()\n",
        1,
    )
    source = source.replace(
        "    # close the simulator\n"
        "    env.close()\n",
        "    # close the simulator\n"
        "    if 'disturbance_panel' in locals() and disturbance_panel is not None:\n"
        "        disturbance_panel.close()\n"
        "    env.close()\n",
        1,
    )
    globals_dict = {"__name__": "__main__", "__file__": str(PLAY_SCRIPT), "__package__": None}
    exec(compile(source, str(PLAY_SCRIPT), "exec"), globals_dict)
