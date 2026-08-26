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


if __name__ == "__main__":
    source = PLAY_SCRIPT.read_text(encoding="utf-8")
    source = source.replace(
        "# PLACEHOLDER: Extension template (do not remove this comment)",
        "import isaaclab_ext.a1_locomotion  # noqa: F401\n"
        "from gogo_learn.joint_recording import JointTorqueVelocityCsvRecorder, default_joint_record_path, parse_env_id_list\n"
        "from training.isaaclab_train import _gogo_install_a1_motor_latency_model, _gogo_verify_a1_motor_runtime, _is_gogo_a1_motor_task, _is_manifest_pace_dreamwaq_task\n"
        "# PLACEHOLDER: Extension template (do not remove this comment)",
        1,
    )
    source = source.replace(
        "    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=\"rgb_array\" if args_cli.video else None)\n",
        "    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=\"rgb_array\" if args_cli.video else None)\n"
        "    if _is_gogo_a1_motor_task(args_cli.task):\n"
        "        if _is_manifest_pace_dreamwaq_task(args_cli.task):\n"
        "            os.environ[\"GOGO_A1_LATENCY_MODEL\"] = \"0\"\n"
        "        elif str(args_cli.task or \"\").startswith(\"Gogo-A1-PACE\"):\n"
        "            os.environ.setdefault(\"GOGO_A1_MAX_COMMAND_DELAY_MS\", os.environ.get(\"A1_PACE_COMMAND_DELAY_MS\", \"7.0\"))\n"
        "            os.environ.setdefault(\"GOGO_A1_MAX_SENSOR_DELAY_MS\", os.environ.get(\"A1_PACE_SENSOR_DELAY_MS\", \"0.0\"))\n"
        "        _gogo_verify_a1_motor_runtime(env, args_cli.task)\n"
        "        _gogo_install_a1_motor_latency_model(env)\n",
        1,
    )
    source = source.replace(
        "    if version.parse(installed_version) >= version.parse(\"4.0.0\"):\n",
        "    if False and version.parse(installed_version) >= version.parse(\"4.0.0\"):\n",
        1,
    )
    source = source.replace(
        "    # export policy to onnx/jit\n"
        "    export_model_dir = os.path.join(os.path.dirname(resume_path), \"exported\")\n"
        "    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename=\"policy.pt\")\n"
        "    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename=\"policy.onnx\")\n",
        "    # export policy to onnx/jit\n"
        "    if not int(os.environ.get(\"GOGO_SKIP_EXPORT\", \"0\")):\n"
        "        export_model_dir = os.path.join(os.path.dirname(resume_path), \"exported\")\n"
        "        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename=\"policy.pt\")\n"
        "        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename=\"policy.onnx\")\n",
        1,
    )
    source = source.replace(
        "    # simulate environment\n"
        "    while simulation_app.is_running():",
        "    fixed_command = None\n"
        "    command_tensor = None\n"
        "    if os.environ.get(\"GOGO_PLAY_COMMAND_X\") is not None:\n"
        "        command_tensor = env.unwrapped.command_manager.get_command(\"base_velocity\")\n"
        "        fixed_command = torch.tensor(\n"
        "            [\n"
        "                float(os.environ.get(\"GOGO_PLAY_COMMAND_X\", \"0.35\")),\n"
        "                float(os.environ.get(\"GOGO_PLAY_COMMAND_Y\", \"0.0\")),\n"
        "                float(os.environ.get(\"GOGO_PLAY_COMMAND_YAW\", \"0.0\")),\n"
        "            ],\n"
        "            dtype=command_tensor.dtype,\n"
        "            device=command_tensor.device,\n"
        "        )\n"
        "        command_tensor[:, :3] = fixed_command\n"
        "\n"
        "    joint_recorder = None\n"
        "    record_joint_output = os.environ.get(\"GOGO_JOINT_RECORD_OUTPUT\")\n"
        "    record_joints = os.environ.get(\"GOGO_RECORD_JOINTS\", \"0\") == \"1\" or bool(record_joint_output)\n"
        "    if record_joints:\n"
        "        record_robot = env.unwrapped.scene[\"robot\"]\n"
        "        requested_joint_names = [\n"
        "            name.strip() for name in os.environ.get(\"GOGO_JOINT_RECORD_NAMES\", \"\").split(\",\") if name.strip()\n"
        "        ]\n"
        "        if requested_joint_names:\n"
        "            joint_ids, joint_names = record_robot.find_joints(requested_joint_names, preserve_order=True)\n"
        "        else:\n"
        "            try:\n"
        "                from isaaclab_ext.a1_locomotion.env_cfg import DOG_JOINT_ORDER\n"
        "\n"
        "                joint_ids, joint_names = record_robot.find_joints(DOG_JOINT_ORDER, preserve_order=True)\n"
        "            except Exception:\n"
        "                joint_names = list(record_robot.joint_names)\n"
        "                joint_ids = list(range(len(joint_names)))\n"
        "        if len(joint_ids) != 12:\n"
        "            raise RuntimeError(f\"expected 12 joints for telemetry recording, got {len(joint_ids)}: {joint_names}\")\n"
        "        record_env_ids = parse_env_id_list(os.environ.get(\"GOGO_JOINT_RECORD_ENVS\", \"first\"), env.unwrapped.num_envs)\n"
        "        joint_recorder = JointTorqueVelocityCsvRecorder(\n"
        f"            record_joint_output or default_joint_record_path(\"isaaclab_play_joint_telemetry\", root={str(REPO_ROOT / 'teleop_logs')!r}),\n"
        "            joint_ids=joint_ids,\n"
        "            joint_names=joint_names,\n"
        "            env_ids=record_env_ids,\n"
        "            record_every=int(os.environ.get(\"GOGO_JOINT_RECORD_EVERY\", \"1\")),\n"
        "            include_computed_torque=os.environ.get(\"GOGO_JOINT_RECORD_COMPUTED_TORQUE\", \"1\") != \"0\",\n"
        "        )\n"
        "        print(\n"
        "            f\"[GOGO] recording joint telemetry output={joint_recorder.path} env_ids={record_env_ids} \"\n"
        "            f\"record_every={joint_recorder.record_every}\",\n"
        "            flush=True,\n"
        "        )\n"
        "\n"
        "    # simulate environment\n"
        "    max_steps = int(os.environ.get(\"GOGO_PLAY_STEPS\", \"0\"))\n"
        "    while simulation_app.is_running():",
        1,
    )
    source = source.replace(
        "            # agent stepping\n"
        "            actions = policy(obs)\n"
        "            # env stepping\n"
        "            obs, _, dones, _ = env.step(actions)\n",
        "            if fixed_command is not None:\n"
        "                command_tensor[:, :3] = fixed_command\n"
        "                obs = env.get_observations()\n"
        "            # agent stepping\n"
        "            actions = policy(obs)\n"
        "            # env stepping\n"
        "            obs, _, dones, _ = env.step(actions)\n"
        "            if fixed_command is not None:\n"
        "                command_tensor[:, :3] = fixed_command\n"
        "            if joint_recorder is not None:\n"
        "                joint_recorder.record(timestep, env.unwrapped.scene[\"robot\"], time_s=(timestep + 1) * dt)\n",
        1,
    )
    source = source.replace(
        "    # close the simulator\n"
        "    env.close()\n",
        "    # close the simulator\n"
        "    if joint_recorder is not None:\n"
        "        joint_recorder.close()\n"
        "    env.close()\n",
        1,
    )
    source = source.replace(
        "        if args_cli.video:\n"
        "            timestep += 1\n"
        "            # Exit the play loop after recording one video\n"
        "            if timestep == args_cli.video_length:\n"
        "                break\n",
        "        timestep += 1\n"
        "        if max_steps and timestep >= max_steps:\n"
        "            break\n"
        "        if args_cli.video:\n"
        "            # Exit the play loop after recording one video\n"
        "            if timestep == args_cli.video_length:\n"
        "                break\n",
        1,
    )
    globals_dict = {"__name__": "__main__", "__file__": str(PLAY_SCRIPT), "__package__": None}
    exec(compile(source, str(PLAY_SCRIPT), "exec"), globals_dict)
