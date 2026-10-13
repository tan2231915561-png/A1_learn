from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "training" / "isaaclab_dreamwaq_teleop_follow.py"
RUNTIME_CONTROL = Path(__file__).resolve().parents[1] / "runtime_control.ps1"
REPO_ROOT = Path(__file__).resolve().parents[2]
LATEST_LAUNCHER = REPO_ROOT / "run_latest_dreamwaq_gui.cmd"
START_LAUNCHER = REPO_ROOT / "start_dreamwaq_gui.cmd"
MODEL_LAUNCHER = REPO_ROOT / "run_windows_dreamwaq_model_inference_gui.cmd"


class DreamWaQGuiLauncherTest(unittest.TestCase):
    def test_main_uses_gui_wrapper_without_constructor_reset(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")

        self.assertIn(
            "env = GuiRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)",
            source,
        )
        self.assertNotIn(
            "env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)",
            source,
        )
        self.assertIn(
            "base_env.sim.play()\n    obs = reset_env(env)\n    camera.update()\n    simulation_app.update()",
            source,
        )
        self.assertNotIn("obs = reset_gui_env_without_render(env)", source)

    def test_gui_loop_is_not_blocked_by_unreliable_isaac_app_state(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")

        self.assertIn(
            "while not keyboard.quit_requested:",
            source,
        )
        self.assertNotIn("while simulation_app.is_running()", source)
        self.assertNotIn("while not simulation_app.is_exiting()", source)
        self.assertIn("base_env.cfg.sim.render_interval = 1_000_000_000", source)
        self.assertIn(
            "base_env.sim.play()\n    obs = reset_env(env)\n    camera.update()\n    simulation_app.update()",
            source,
        )
        self.assertIn("simulation_app.update()", source)
        self.assertIn("keyboard.poll()", source)
        self.assertIn("WindowsForegroundKeyPoller", source)

    def test_runtime_gui_uses_requested_task_and_command_limits(self) -> None:
        source = RUNTIME_CONTROL.read_text(encoding="utf-8")

        self.assertIn("$GuiScript, '--task', $Task, '--num_envs', '1'", source)
        self.assertIn("'--max-x', \"$MaxX\", '--max-y', \"$MaxY\", '--max-yaw', \"$MaxYaw\"", source)
        self.assertIn("'--min-x', \"$MinX\"", source)
        self.assertIn("'--camera-distance', '1.4'", source)
        self.assertIn("'--camera-focal-length', '16.0'", source)
        self.assertIn("Wait-ForMarker $process $stdout 'GOGO_GUI_READY' $GuiStartupTimeoutSeconds", source)

    def test_gui_uses_follow_camera_and_machine_readable_heartbeat(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")

        self.assertIn("camera = FollowCamera(robot)", source)
        self.assertNotIn("camera = None", source)
        self.assertIn("camera.update()\n    simulation_app.update()", source)
        self.assertIn('f"GOGO_GUI_HEARTBEAT step={timestep} command="', source)

    def test_direct_gui_defaults_to_reference_play_and_reference_checkpoint_root(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")

        self.assertIn('"Gogo-A1-PACE-DreamWaQ-Reference-Play-v0"', source)
        self.assertIn('"gogo_a1_pace_dreamwaq_reference_v0"', source)
        self.assertIn("latest_checkpoint", source)
        self.assertIn('"gogo_a1_pace_dreamwaq_reference_v0"', (Path(__file__).resolve().parents[1] / "model_inference_gui.py").read_text(encoding="utf-8"))

        model_launcher = MODEL_LAUNCHER.read_text(encoding="utf-8")
        self.assertNotRegex(model_launcher, r"model_\d+\.pt")
        self.assertNotIn("flat_start_online_rms", model_launcher.lower())

    def test_gui_disables_training_terminations_and_random_reset_state(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")

        self.assertIn("env_cfg.terminations.base_contact = None", source)
        self.assertIn('reset_base.params["pose_range"]', source)
        self.assertIn('reset_base.params["velocity_range"]', source)
        self.assertIn('reset_robot_joints.params["position_range"] = (1.0, 1.0)', source)
        self.assertIn('reset_robot_joints.params["velocity_range"] = (0.0, 0.0)', source)

    def test_latest_launcher_uses_one_minimal_profile_without_hardcoded_model(self) -> None:
        latest_source = LATEST_LAUNCHER.read_text(encoding="utf-8")
        start_source = START_LAUNCHER.read_text(encoding="utf-8")

        self.assertIn("Gogo-A1-PACE-DreamWaQ-Reference-Play-v0", latest_source)
        self.assertIn('latest-reference', latest_source)
        self.assertNotIn("model_498.pt", latest_source)
        self.assertNotRegex(latest_source, r"model_\d+\.pt")
        self.assertIn("run_latest_dreamwaq_gui.cmd", start_source)

    def test_runtime_requires_checkpoint_heartbeats_and_real_window(self) -> None:
        source = RUNTIME_CONTROL.read_text(encoding="utf-8")

        self.assertIn("function Resolve-LatestMinimalCheckpoint", source)
        self.assertIn("^model_(\\d+)\\.pt$", source)
        self.assertIn("function Wait-ForHeartbeatAdvance", source)
        self.assertIn("function Wait-ForIsaacWindow", source)
        self.assertIn("function Stop-ProcessTree", source)
        self.assertIn("GOGO_GUI_HEARTBEAT step=", source)
        self.assertIn("verified=$true", source)
        self.assertIn("catch {\n        Stop-ProcessTree $process.Id", source)

    def test_runtime_training_save_interval_can_be_overridden(self) -> None:
        source = RUNTIME_CONTROL.read_text(encoding="utf-8")

        self.assertIn("[int]$SaveInterval = 0", source)
        self.assertIn("if ($SaveInterval -gt 0)", source)
        self.assertIn('$env:GOGO_SAVE_INTERVAL = if ($SaveInterval -gt 0)', source)

    def test_runtime_gui_forwards_terrain_selection_and_initializes_runtime(self) -> None:
        source = RUNTIME_CONTROL.read_text(encoding="utf-8")

        self.assertIn("[string]$TerrainTypes = ''", source)
        self.assertIn("[double]$TerrainDifficultyMin", source)
        self.assertIn("[double]$TerrainDifficultyMax", source)
        self.assertIn("[int]$TerrainRows = 5", source)
        self.assertIn("[int]$TerrainCols = 5", source)
        self.assertIn("'--terrain-types', $TerrainTypes", source)
        self.assertIn("'--terrain-difficulty-min', \"$TerrainDifficultyMin\"", source)
        self.assertIn("'--terrain-difficulty-max', \"$TerrainDifficultyMax\"", source)
        self.assertIn("'--terrain-rows', \"$TerrainRows\"", source)
        self.assertIn("'--terrain-cols', \"$TerrainCols\"", source)
        self.assertIn("$env:ISAACLAB_PATH = 'D:\\NVIDIA\\IsaacLab'", source)
        self.assertIn("$env:PYTHONPATH =", source)


if __name__ == "__main__":
    unittest.main()
