from __future__ import annotations

from contextlib import redirect_stderr
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from gogo_learn.dreamwaq.mpc_amp_replay import ReplayMotion, load_replay_motion
from gogo_learn.dreamwaq.mpc_amp_mujoco import (
    RecordedState,
    apply_recorded_state,
    build_mujoco_binding,
    interpolate_motion_state,
    load_motion_catalog,
    localize_root_position,
    quaternion_slerp_xyzw,
    resolve_manifest_path,
    rotate_vector_xyzw,
    select_motion_entries,
    xyzw_to_wxyz,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
APPROVED_DATASET = REPO_ROOT / "data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343"
APPROVED_MODEL = Path(
    r"D:\A1_DreamWaq\My_unitree_go2_gym\third_party\mujoco_mpc\build\_deps\menagerie-src\unitree_a1\scene.xml"
)
PLAYER = REPO_ROOT / "training/play_a1_mpc_amp_mujoco.py"
JOINT_NAMES = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)


def _write_catalog(root: Path, *, names: list[str] | None = None) -> Path:
    names = names or ["prefix__walk_a", "prefix__turn_a", "prefix__walk_b"]
    motions = []
    for index, name in enumerate(names, start=1):
        style = "walk" if "walk" in name else "turn"
        output = f"{name}.npz"
        motions.append(
            {
                "name": name,
                "style": style,
                "output": output,
                "frames": index + 1,
                "duration_s": index * 0.5,
            }
        )
    manifest = {
        "schema": "gogo_a1_pace_amp/v3",
        "fps": 50.0,
        "amp_state_dim": 31,
        "amp_transition_dim": 62,
        "joint_order": list(JOINT_NAMES),
        "motions": motions,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _synthetic_motion() -> ReplayMotion:
    times = np.array([0.0, 0.02], dtype=np.float64)
    return ReplayMotion(
        name="synthetic",
        style="test",
        fps=50.0,
        amp_state=np.zeros((2, 31), dtype=np.float64),
        amp_transition=np.zeros((1, 62), dtype=np.float64),
        time_s=times,
        joint_pos=np.array([[0.0] * 12, [1.0] * 12], dtype=np.float64),
        joint_vel=np.array([[0.0] * 12, [2.0] * 12], dtype=np.float64),
        root_pos=np.array([[10.0, 20.0, 0.30], [12.0, 24.0, 0.50]], dtype=np.float64),
        root_quat_xyzw=np.array(
            [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]],
            dtype=np.float64,
        ),
        base_lin_vel=np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=np.float64),
        base_ang_vel=np.array([[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]], dtype=np.float64),
        base_height=np.array([0.30, 0.50], dtype=np.float64),
        foot_pos_body=np.zeros((2, 4, 3), dtype=np.float64),
        foot_vel_body=np.zeros((2, 4, 3), dtype=np.float64),
        foot_contact=np.zeros((2, 4), dtype=bool),
        command_b=np.zeros((2, 3), dtype=np.float64),
        torque=np.zeros((2, 12), dtype=np.float64),
        gait_name=np.asarray(["test", "test"]),
    )


class CatalogSelectionTest(unittest.TestCase):
    def test_resolve_manifest_accepts_directory_and_manifest_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_catalog(root)
            self.assertEqual(resolve_manifest_path(root), manifest.resolve())
            self.assertEqual(resolve_manifest_path(manifest), manifest.resolve())

    def test_catalog_preserves_manifest_order_and_one_based_indices(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = _write_catalog(Path(directory))
            catalog = load_motion_catalog(manifest)

        self.assertEqual([entry.index for entry in catalog], [1, 2, 3])
        self.assertEqual(
            [entry.name for entry in catalog],
            ["prefix__walk_a", "prefix__turn_a", "prefix__walk_b"],
        )
        self.assertEqual(catalog[0].frames, 2)
        self.assertAlmostEqual(catalog[2].duration_s, 1.5)

    def test_catalog_rejects_wrong_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_catalog(root)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["schema"] = "wrong/v1"
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema"):
                load_motion_catalog(manifest)

    def test_catalog_rejects_malformed_integer_metadata_with_field_context(self) -> None:
        cases = [
            ("amp_state_dim", None),
            ("amp_transition_dim", "62"),
            ("num_sequences", 3.0),
            ("num_sequences", 4),
        ]
        for field, value in cases:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as directory:
                manifest = _write_catalog(Path(directory))
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                payload[field] = value
                manifest.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field):
                    load_motion_catalog(manifest)

    def test_catalog_reports_required_fields_with_manifest_context(self) -> None:
        for field in ("fps", "joint_order"):
            with self.subTest(scope="manifest", field=field), tempfile.TemporaryDirectory() as directory:
                manifest = _write_catalog(Path(directory))
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                payload.pop(field)
                manifest.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field) as error:
                    load_motion_catalog(manifest)
                self.assertIn(str(manifest.resolve()), str(error.exception))

        for field in ("name", "style", "output", "frames", "duration_s"):
            with self.subTest(scope="record", field=field), tempfile.TemporaryDirectory() as directory:
                manifest = _write_catalog(Path(directory))
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                payload["motions"][0].pop(field)
                manifest.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field) as error:
                    load_motion_catalog(manifest)
                self.assertIn(str(manifest.resolve()), str(error.exception))

    def test_catalog_rejects_invalid_manifest_and_record_numeric_types(self) -> None:
        cases = [
            ("manifest", "fps", "50"),
            ("manifest", "fps", True),
            ("manifest", "fps", 0.0),
            ("record", "frames", 338.5),
            ("record", "frames", "338"),
            ("record", "frames", True),
            ("record", "duration_s", "6.88"),
            ("record", "duration_s", True),
        ]
        for scope, field, value in cases:
            with self.subTest(scope=scope, field=field, value=value), tempfile.TemporaryDirectory() as directory:
                manifest = _write_catalog(Path(directory))
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                if scope == "manifest":
                    payload[field] = value
                else:
                    payload["motions"][0][field] = value
                manifest.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field):
                    load_motion_catalog(manifest)

    def test_temporary_manifest_and_npz_load_through_existing_replay_loader(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_catalog(root)
            frame_count = 2
            arrays = {
                "amp_state": np.zeros((frame_count, 31), dtype=np.float32),
                "amp_transition": np.zeros((frame_count - 1, 62), dtype=np.float32),
                "time_s": np.array([0.0, 0.02], dtype=np.float32),
                "joint_pos": np.zeros((frame_count, 12), dtype=np.float32),
                "joint_vel": np.zeros((frame_count, 12), dtype=np.float32),
                "root_pos": np.zeros((frame_count, 3), dtype=np.float32),
                "root_quat_xyzw": np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (frame_count, 1)),
                "base_lin_vel": np.zeros((frame_count, 3), dtype=np.float32),
                "base_ang_vel": np.zeros((frame_count, 3), dtype=np.float32),
                "base_height": np.full(frame_count, 0.3, dtype=np.float32),
                "foot_pos_body": np.zeros((frame_count, 4, 3), dtype=np.float32),
                "foot_vel_body": np.zeros((frame_count, 4, 3), dtype=np.float32),
                "foot_contact": np.zeros((frame_count, 4), dtype=bool),
                "command_b": np.zeros((frame_count, 3), dtype=np.float32),
                "torque": np.zeros((frame_count, 12), dtype=np.float32),
                "gait_name": np.asarray(["test", "test"]),
            }
            np.savez_compressed(root / "prefix__walk_a.npz", **arrays)
            motion = load_replay_motion(manifest, sequence="prefix__walk_a")

        self.assertEqual(motion.joint_pos.shape, (2, 12))
        self.assertEqual(motion.gait_name.tolist(), ["test", "test"])

    def test_approved_all_selector_preserves_all_manifest_entries(self) -> None:
        catalog = load_motion_catalog(APPROVED_DATASET)
        selected = select_motion_entries(catalog, play_all=True)
        self.assertEqual(len(catalog), 10)
        self.assertEqual([entry.index for entry in selected], list(range(1, 11)))
        self.assertEqual([entry.name for entry in selected], [entry.name for entry in catalog])

    def test_selectors_preserve_order_and_exact_names_take_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = load_motion_catalog(_write_catalog(Path(directory)))

        self.assertEqual(select_motion_entries(catalog)[0].name, "prefix__walk_a")
        self.assertEqual(select_motion_entries(catalog, index=2)[0].name, "prefix__turn_a")
        self.assertEqual(select_motion_entries(catalog, sequence="prefix__walk_a")[0].name, "prefix__walk_a")
        self.assertEqual(select_motion_entries(catalog, sequence="turn_a")[0].name, "prefix__turn_a")
        self.assertEqual(
            [entry.name for entry in select_motion_entries(catalog, style="walk")],
            ["prefix__walk_a", "prefix__walk_b"],
        )
        self.assertEqual(
            [entry.name for entry in select_motion_entries(catalog, play_all=True)],
            [entry.name for entry in catalog],
        )

    def test_selector_errors_list_candidates_and_validate_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = load_motion_catalog(_write_catalog(Path(directory)))

        with self.assertRaisesRegex(ValueError, "between 1 and 3"):
            select_motion_entries(catalog, index=0)
        with self.assertRaisesRegex(ValueError, "between 1 and 3"):
            select_motion_entries(catalog, index=4)
        with self.assertRaisesRegex(ValueError, "ambiguous") as ambiguous:
            select_motion_entries(catalog, sequence="walk")
        self.assertIn("prefix__walk_a", str(ambiguous.exception))
        with self.assertRaisesRegex(ValueError, "not found") as missing:
            select_motion_entries(catalog, sequence="missing")
        self.assertIn("prefix__walk_a", str(missing.exception))
        with self.assertRaisesRegex(ValueError, "unknown style"):
            select_motion_entries(catalog, style="missing")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            select_motion_entries(catalog, index=1, style="walk")

    def test_index_selector_requires_an_integer_type(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            catalog = load_motion_catalog(_write_catalog(Path(directory)))

        for invalid in (True, 1.0, "1", np.float64(1.0)):
            with self.subTest(index=invalid), self.assertRaisesRegex(
                TypeError, "index must be an integer"
            ):
                select_motion_entries(catalog, index=invalid)
        self.assertEqual(select_motion_entries(catalog, index=1)[0], catalog[0])
        self.assertEqual(select_motion_entries(catalog, index=np.int64(2))[0], catalog[1])


class TransformAndInterpolationTest(unittest.TestCase):
    def test_xyzw_to_wxyz_normalizes_and_rejects_invalid_quaternions(self) -> None:
        np.testing.assert_allclose(xyzw_to_wxyz(np.array([0.0, 0.0, 0.0, 2.0])), [1.0, 0.0, 0.0, 0.0])
        huge = xyzw_to_wxyz(np.array([1.0e308, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(huge, [0.0, 1.0, 0.0, 0.0])
        self.assertTrue(np.isfinite(huge).all())
        self.assertAlmostEqual(float(np.linalg.norm(huge)), 1.0)
        with self.assertRaises(ValueError):
            xyzw_to_wxyz(np.zeros(4))
        with self.assertRaises(ValueError):
            xyzw_to_wxyz(np.array([0.0, 0.0, 0.0, np.nan]))

    def test_slerp_uses_shortest_arc_and_returns_normalized_quaternion(self) -> None:
        first = np.array([0.0, 0.0, 0.0, 1.0])
        second = -np.array([0.0, 0.0, np.sin(0.1), np.cos(0.1)])
        result = quaternion_slerp_xyzw(first, second, 0.5)
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=12)
        np.testing.assert_allclose(result, [0.0, 0.0, np.sin(0.05), np.cos(0.05)], atol=1.0e-12)
        with self.assertRaises(ValueError):
            quaternion_slerp_xyzw(first, second, 1.1)

    def test_rotate_vector_and_localize_root_position(self) -> None:
        yaw_90 = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
        np.testing.assert_allclose(rotate_vector_xyzw(yaw_90, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1.0e-12)
        np.testing.assert_allclose(
            localize_root_position(np.array([3.0, 4.0, 0.3]), np.array([2.5, 3.5, 0.1])),
            [0.5, 0.5, 0.3],
        )

    def test_interpolate_motion_state_blends_fields_and_origin_modes(self) -> None:
        motion = _synthetic_motion()
        local = interpolate_motion_state(motion, 0, 1, 0.5, origin="local")
        recorded = interpolate_motion_state(motion, 0, 1, 0.5, origin="recorded")

        self.assertIsInstance(local, RecordedState)
        self.assertAlmostEqual(local.time_s, 0.01)
        np.testing.assert_allclose(local.root_pos, [1.0, 2.0, 0.4])
        np.testing.assert_allclose(recorded.root_pos, [11.0, 22.0, 0.4])
        np.testing.assert_allclose(local.base_lin_vel_body, [2.0, 3.0, 4.0])
        np.testing.assert_allclose(local.base_ang_vel_body, [0.2, 0.3, 0.4])
        np.testing.assert_allclose(local.joint_pos, [0.5] * 12)
        np.testing.assert_allclose(local.joint_vel, [1.0] * 12)
        np.testing.assert_allclose(local.root_quat_xyzw, [0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)], atol=1.0e-12)
        with self.assertRaises(ValueError):
            interpolate_motion_state(motion, 0, 1, 0.5, origin="bad")
        with self.assertRaises(IndexError):
            interpolate_motion_state(motion, 0, 2, 0.5, origin="local")

    def test_interpolation_indices_require_exact_integer_types(self) -> None:
        motion = _synthetic_motion()
        for invalid in (0.9, 1.0, np.float64(1.0)):
            with self.subTest(position="lower", value=invalid), self.assertRaises(TypeError):
                interpolate_motion_state(motion, invalid, 1, 0.5, origin="local")
            with self.subTest(position="upper", value=invalid), self.assertRaises(TypeError):
                interpolate_motion_state(motion, 0, invalid, 0.5, origin="local")

        state = interpolate_motion_state(
            motion,
            np.int64(0),
            np.int64(1),
            0.5,
            origin="local",
        )
        self.assertAlmostEqual(state.time_s, 0.01)


class RealMujocoReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import mujoco
        except ImportError:
            cls.mujoco = None
            return
        if not APPROVED_MODEL.is_file():
            cls.mujoco = None
            return
        cls.mujoco = mujoco

    def test_real_menagerie_a1_binding_and_state_write(self) -> None:
        if self.mujoco is None:
            self.skipTest("MuJoCo or the checked local A1 model is unavailable")

        motion = load_replay_motion(
            APPROVED_DATASET / "manifest.json", sequence="a1_mpc_backward_000"
        )
        model = self.mujoco.MjModel.from_xml_path(str(APPROVED_MODEL))
        data = self.mujoco.MjData(model)
        binding = build_mujoco_binding(self.mujoco, model, JOINT_NAMES)
        state = interpolate_motion_state(motion, 0, 0, 0.0, origin="local")

        apply_recorded_state(self.mujoco, model, data, binding, state)

        np.testing.assert_allclose(data.qpos[binding.root_qpos_address : binding.root_qpos_address + 3], state.root_pos)
        np.testing.assert_allclose(
            data.qpos[binding.root_qpos_address + 3 : binding.root_qpos_address + 7],
            xyzw_to_wxyz(state.root_quat_xyzw),
        )
        np.testing.assert_allclose(
            data.qvel[binding.root_dof_address : binding.root_dof_address + 3],
            rotate_vector_xyzw(state.root_quat_xyzw, state.base_lin_vel_body),
        )
        np.testing.assert_allclose(data.qpos[binding.joint_qpos_addresses], state.joint_pos)
        np.testing.assert_allclose(data.qvel[binding.joint_dof_addresses], state.joint_vel)
        self.assertAlmostEqual(float(data.time), state.time_s)
        self.assertTrue(np.isfinite(data.qpos).all())
        self.assertTrue(np.isfinite(data.qvel).all())

    def test_real_menagerie_free_joint_velocity_frames(self) -> None:
        if self.mujoco is None:
            self.skipTest("MuJoCo or the checked local A1 model is unavailable")

        motion = load_replay_motion(
            APPROVED_DATASET / "manifest.json", sequence="a1_mpc_backward_000"
        )
        model = self.mujoco.MjModel.from_xml_path(str(APPROVED_MODEL))
        data = self.mujoco.MjData(model)
        binding = build_mujoco_binding(self.mujoco, model, JOINT_NAMES)
        yaw_90 = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
        body_linear = np.array([1.0, 2.0, 3.0])
        body_angular = np.array([0.4, -0.5, 0.6])
        state = replace(
            interpolate_motion_state(motion, 0, 0, 0.0, origin="local"),
            root_quat_xyzw=yaw_90,
            base_lin_vel_body=body_linear,
            base_ang_vel_body=body_angular,
        )

        apply_recorded_state(self.mujoco, model, data, binding, state)

        root_dof = binding.root_dof_address
        np.testing.assert_allclose(
            data.qvel[root_dof : root_dof + 3],
            rotate_vector_xyzw(yaw_90, body_linear),
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            data.qvel[root_dof + 3 : root_dof + 6],
            body_angular,
            atol=1.0e-12,
        )
        free_joint_id = int(
            np.flatnonzero(model.jnt_type == int(self.mujoco.mjtJoint.mjJNT_FREE))[0]
        )
        root_body_id = int(model.jnt_bodyid[free_joint_id])
        local_velocity = np.zeros(6, dtype=np.float64)
        global_velocity = np.zeros(6, dtype=np.float64)
        self.mujoco.mj_objectVelocity(
            model,
            data,
            self.mujoco.mjtObj.mjOBJ_BODY,
            root_body_id,
            local_velocity,
            1,
        )
        self.mujoco.mj_objectVelocity(
            model,
            data,
            self.mujoco.mjtObj.mjOBJ_BODY,
            root_body_id,
            global_velocity,
            0,
        )
        expected_global_angular = rotate_vector_xyzw(yaw_90, body_angular)
        np.testing.assert_allclose(global_velocity[:3], expected_global_angular, atol=1.0e-12)
        np.testing.assert_allclose(
            data.ximat[root_body_id].reshape(3, 3) @ local_velocity[:3],
            global_velocity[:3],
            atol=1.0e-12,
        )

    def test_binding_rejects_duplicates_and_missing_joints(self) -> None:
        if self.mujoco is None:
            self.skipTest("MuJoCo or the checked local A1 model is unavailable")
        model = self.mujoco.MjModel.from_xml_path(str(APPROVED_MODEL))
        with self.assertRaisesRegex(ValueError, "unique"):
            build_mujoco_binding(self.mujoco, model, [JOINT_NAMES[0], JOINT_NAMES[0]])
        with self.assertRaisesRegex(ValueError, "missing"):
            build_mujoco_binding(self.mujoco, model, ["missing_joint"])


class PlayerCliTest(unittest.TestCase):
    def _run_player(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(PLAYER), *args],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_list_prints_catalog_without_model(self) -> None:
        if not PLAYER.is_file():
            self.fail(f"missing player: {PLAYER}")
        with tempfile.TemporaryDirectory() as directory:
            blocker = Path(directory) / "mujoco.py"
            blocker.write_text("raise RuntimeError('mujoco imported during --list')\n", encoding="utf-8")
            environment = os.environ.copy()
            environment["PYTHONPATH"] = os.pathsep.join(
                [str(blocker.parent), environment.get("PYTHONPATH", "")]
            ).rstrip(os.pathsep)
            result = subprocess.run(
                [sys.executable, str(PLAYER), "--dataset", str(APPROVED_DATASET), "--list"],
                text=True,
                capture_output=True,
                check=False,
                env=environment,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1", result.stdout)
        self.assertIn("10", result.stdout)
        self.assertIn("a1_mpc_forward_000", result.stdout)
        self.assertNotIn("mujoco", result.stderr.lower())

    def test_malformed_manifest_is_argparse_error_without_traceback(self) -> None:
        for mode in (("--list",), ("--index", "1")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                manifest = _write_catalog(Path(directory))
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                payload["amp_state_dim"] = None
                manifest.write_text(json.dumps(payload), encoding="utf-8")
                result = self._run_player("--dataset", str(manifest), *mode)

                self.assertEqual(result.returncode, 2)
                self.assertIn("amp_state_dim", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_missing_fps_is_argparse_error_in_list_and_playback_modes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            payload = json.loads(
                (APPROVED_DATASET / "manifest.json").read_text(encoding="utf-8")
            )
            payload.pop("fps")
            for record in payload["motions"]:
                record["output"] = str(APPROVED_DATASET / record["output"])
            manifest.write_text(json.dumps(payload), encoding="utf-8")

            modes = [
                ("--list",),
                ("--model", "unused.xml", "--index", "1", "--headless", "--no-realtime"),
            ]
            for mode in modes:
                with self.subTest(mode=mode):
                    result = self._run_player("--dataset", str(manifest), *mode)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("fps", result.stderr)
                    self.assertIn(str(manifest.resolve()), result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_list_rejects_explicit_selectors_and_playback_options(self) -> None:
        conflicts = [
            ("--index", "1"),
            ("--sequence", "transition_forward_to_backward"),
            ("--style", "stand"),
            ("--all",),
            ("--model", str(APPROVED_MODEL)),
            ("--speed", "1.0"),
            ("--pause-between", "1.0"),
            ("--repeat", "1"),
            ("--loop",),
            ("--substeps", "1"),
            ("--origin", "local"),
            ("--start-frame", "0"),
            ("--headless",),
            ("--max-frames", "1"),
            ("--no-realtime",),
        ]
        for conflict in conflicts:
            with self.subTest(conflict=conflict):
                result = self._run_player(
                    "--dataset",
                    str(APPROVED_DATASET),
                    "--list",
                    *conflict,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("--list", result.stderr)
                self.assertIn(conflict[0], result.stderr)

    def test_list_help_rejects_explicit_selector_or_playback_option(self) -> None:
        conflicts = [
            ("--help", "--index", "1"),
            ("-h", "--speed", "0"),
        ]
        for conflict in conflicts:
            with self.subTest(conflict=conflict):
                result = self._run_player("--list", *conflict)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--list", result.stderr)
                self.assertIn(conflict[1], result.stderr)

    def test_list_help_without_conflicts_returns_zero(self) -> None:
        result = self._run_player("--list", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage:", result.stdout.lower())

    def test_start_frame_validation_happens_before_viewer_launch(self) -> None:
        if not APPROVED_MODEL.is_file():
            self.skipTest("checked local A1 model is unavailable")
        try:
            import mujoco.viewer
        except ImportError:
            self.skipTest("MuJoCo viewer is unavailable")
        from training import play_a1_mpc_amp_mujoco as player

        with mock.patch.object(mujoco.viewer, "launch_passive") as launch_passive:
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    player.main(
                        [
                            "--dataset",
                            str(APPROVED_DATASET),
                            "--model",
                            str(APPROVED_MODEL),
                            "--index",
                            "1",
                            "--start-frame",
                            "280",
                        ]
                    )

        self.assertEqual(error.exception.code, 2)
        launch_passive.assert_not_called()

    def test_all_selected_motions_load_before_viewer_launch(self) -> None:
        if not APPROVED_MODEL.is_file():
            self.skipTest("checked local A1 model is unavailable")
        try:
            import mujoco.viewer
        except ImportError:
            self.skipTest("MuJoCo viewer is unavailable")
        from training import play_a1_mpc_amp_mujoco as player

        catalog = load_motion_catalog(APPROVED_DATASET)
        first_motion = load_replay_motion(
            APPROVED_DATASET / "manifest.json", sequence=catalog[0].name
        )
        second_motion = load_replay_motion(
            APPROVED_DATASET / "manifest.json", sequence=catalog[1].name
        )
        invalid_joint_pos = second_motion.joint_pos.copy()
        invalid_joint_pos[0, 0] = np.nan
        invalid_second_motion = replace(second_motion, joint_pos=invalid_joint_pos)
        with (
            mock.patch.object(
                player,
                "_load_motion",
                side_effect=[first_motion, invalid_second_motion],
            ) as load_motion,
            mock.patch.object(mujoco.viewer, "launch_passive") as launch_passive,
        ):
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    player.main(
                        [
                            "--dataset",
                            str(APPROVED_DATASET),
                            "--model",
                            str(APPROVED_MODEL),
                            "--all",
                            "--no-realtime",
                        ]
                    )

        self.assertEqual(error.exception.code, 2)
        self.assertGreaterEqual(load_motion.call_count, 2)
        launch_passive.assert_not_called()

    def test_headless_all_stops_at_max_frames(self) -> None:
        if not APPROVED_MODEL.is_file():
            self.skipTest("checked local A1 model is unavailable")
        try:
            import mujoco  # noqa: F401
        except ImportError:
            self.skipTest("MuJoCo Python package is unavailable")
        result = self._run_player(
            "--dataset",
            str(APPROVED_DATASET),
            "--model",
            str(APPROVED_MODEL),
            "--all",
            "--headless",
            "--max-frames",
            "8",
            "--no-realtime",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GOGO_A1_MPC_AMP_MUJOCO_DONE displayed_frames=8", result.stdout)

    def test_index_headless_replays_bounded_frames(self) -> None:
        if not APPROVED_MODEL.is_file():
            self.skipTest("checked local A1 model is unavailable")
        try:
            import mujoco  # noqa: F401
        except ImportError:
            self.skipTest("MuJoCo Python package is unavailable")
        result = self._run_player(
            "--dataset",
            str(APPROVED_DATASET),
            "--model",
            str(APPROVED_MODEL),
            "--index",
            "1",
            "--headless",
            "--max-frames",
            "10",
            "--no-realtime",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GOGO_A1_MPC_AMP_MUJOCO_DONE displayed_frames=10", result.stdout)

    def test_cli_rejects_invalid_numeric_values_and_loop_repeat_conflict(self) -> None:
        cases = [
            (("--speed", "0"), "speed"),
            (("--pause-between", "-1"), "pause-between"),
            (("--repeat", "0"), "repeat"),
            (("--substeps", "0"), "substeps"),
            (("--max-frames", "0"), "max-frames"),
            (("--loop", "--repeat", "2"), "loop"),
        ]
        for arguments, message in cases:
            with self.subTest(arguments=arguments):
                result = self._run_player("--dataset", str(APPROVED_DATASET), *arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr.lower())

    def test_cli_rejects_multiple_selectors_and_multi_motion_start_frame(self) -> None:
        result = self._run_player(
            "--dataset",
            str(APPROVED_DATASET),
            "--index",
            "1",
            "--style",
            "stand",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not allowed", result.stderr.lower())

        result = self._run_player(
            "--dataset",
            str(APPROVED_DATASET),
            "--all",
            "--start-frame",
            "1",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("start-frame", result.stderr.lower())


if __name__ == "__main__":
    unittest.main()
