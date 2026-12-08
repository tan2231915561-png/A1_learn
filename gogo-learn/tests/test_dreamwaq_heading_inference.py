"""Exercise heading inference CLI and its real command conversion without Isaac startup."""
import argparse
import ast
import contextlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "training/isaaclab_dreamwaq_teleop_follow.py"


def load_helpers(*names):
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == set(names), "heading inference entry helpers are missing"
    scope = {
        "argparse": argparse, "math": math, "torch": torch, "DEFAULT_TASK": "test",
        "cli_args": SimpleNamespace(add_rsl_rl_args=lambda parser: None),
        "AppLauncher": SimpleNamespace(add_app_launcher_args=lambda parser: None),
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SCRIPT), "exec"), scope)
    return scope


def parse(*args):
    return load_helpers("build_parser", "parse_cli_args")["parse_cli_args"](list(args))


def test_heading_defaults_and_explicit_direct_mode():
    args = parse()
    assert (args.yaw_control, args.heading_kp, args.heading_kd) == ("heading", 1.0, 0.2)
    args = parse("--yaw-control", "direct", "--heading-kp", "2", "--heading-kd", "0")
    assert (args.yaw_control, args.heading_kp, args.heading_kd) == ("direct", 2.0, 0.0)


@pytest.mark.parametrize("option,value", [
    ("--heading-kp", "nan"), ("--heading-kd", "inf"),
    ("--heading-kp", "-0.1"), ("--heading-kd", "-0.1"),
    ("--yaw-control", "unknown"),
])
def test_invalid_heading_settings_are_rejected(option, value):
    with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as exc:
        parse(option + "=" + value)
    assert exc.value.code == 2


def test_policy_command_uses_feedback_without_changing_keyboard_request():
    convert = load_helpers("heading_policy_command")["heading_policy_command"]
    from training.inference_heading import HeadingPDController

    controller = HeadingPDController(kp=1.0, kd=0.2, max_yaw=0.6)
    controller.reset(0.5)
    robot = SimpleNamespace(data=SimpleNamespace(
        heading_w=torch.tensor([0.2]), root_ang_vel_w=torch.tensor([[0.0, 0.0, 0.3]])))
    request = torch.tensor([0.4, -0.1, 0.0])
    result = convert(request, robot, controller, 0.02)
    assert result.tolist() == pytest.approx([0.4, -0.1, 0.24])
    assert request.tolist() == pytest.approx([0.4, -0.1, 0.0])
    stopped = convert(request, robot, controller, 0.02, stop=True)
    assert stopped.tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert controller.target_heading == pytest.approx(0.2)


def test_explicit_direct_mode_preserves_command():
    convert = load_helpers("heading_policy_command")["heading_policy_command"]
    request = torch.tensor([0.4, -0.1, -0.3])
    result = convert(request, None, None, 0.02)
    torch.testing.assert_close(result, request)
    assert result.data_ptr() != request.data_ptr()


def test_latest_heading_command_reaches_current_policy_frame_without_advancing_history():
    read = load_helpers("heading_policy_observations")["heading_policy_observations"]
    history = torch.arange(288, dtype=torch.float32).reshape(1, -1)
    original = history.clone()
    cfg = SimpleNamespace(clip=(-1.0, 1.0), scale=(2.0, 2.0, 0.25))
    manager = SimpleNamespace(
        active_terms={"policy": ["ang", "gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"]},
        group_obs_term_dim={"policy": [(18,), (18,), (18,), (72,), (72,), (72,)]},
    )
    base_env = SimpleNamespace(observation_manager=manager,
                               cfg=SimpleNamespace(observations=SimpleNamespace(
                                   policy=SimpleNamespace(velocity_commands=cfg))))
    calls = []
    def observations():
        calls.append("read")
        return {"policy": history, "other": torch.ones(1, 2)}
    env = SimpleNamespace(unwrapped=base_env, get_observations=observations)
    result = read(env, torch.tensor([1.2, -0.1, 0.4]))
    assert calls == ["read"]
    torch.testing.assert_close(history, original)
    torch.testing.assert_close(result["policy"][:, 51:54], torch.tensor([[2.0, -0.2, 0.1]]))
    torch.testing.assert_close(result["policy"][:, :51], original[:, :51])
    torch.testing.assert_close(result["policy"][:, 54:], original[:, 54:])


@pytest.mark.skipif(os.name != "nt", reason="Windows inference launcher")
def test_launcher_reaches_python_with_heading_gains_and_all_existing_options():
    launcher = ROOT / "training/start_dreamwaq_flat_wasd.ps1"
    with tempfile.TemporaryDirectory(prefix="heading inference ") as folder:
        Path(folder, "model_9.pt").touch()
        Path(folder, "model_100.pt").touch()
        for extra, expected in [([], ("heading", "1", "0.2")),
                                (["-YawControl", "direct", "-HeadingKp", "2", "-HeadingKd", "0"],
                                 ("direct", "2", "0"))]:
            process = subprocess.run([
                "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher),
                "-Checkpoint", folder, "-ControlMode", "keyboard", "-TerrainPreset", "stairs",
                "-TerrainDifficultyMin", "0.7", "-TerrainDifficultyMax", "1", "-MaxYaw", "0.6",
                "-DryRun", *extra,
            ], capture_output=True, text=True)
            assert process.returncode == 0, process.stderr
            result = json.loads(process.stdout)
            assert Path(result["Checkpoint"]).name == "model_100.pt"
            args = result["Arguments"]
            actual = tuple(args[args.index(name) + 1] for name in
                           ("--yaw-control", "--heading-kp", "--heading-kd"))
            assert actual == expected
            assert args[args.index("--device") + 1] == "cpu"
            assert args[args.index("--initial-command-x") + 1] == "0"
            assert args[args.index("--terrain-preset") + 1] == "stairs"
            assert args[args.index("--terrain-difficulty-min") + 1] == "0.7"
