"""CPU checks using installed PACE/IsaacLab source, without simulator imports.

Only ActuatorBase initialization is bypassed. The parent compute, clipping,
reset, and delay-buffer classes are executed unmodified, as is the adapter
module. Override ISAACLAB_PATH or PACE_ACTUATOR_SOURCE for other installations.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_SOURCE = REPO_ROOT / "isaaclab_ext/a1_locomotion/pace_torque_reporting.py"
LAB_SOURCE = Path(os.environ.get("ISAACLAB_PATH", "D:/NVIDIA/IsaacLab")) / "source/isaaclab/isaaclab"
PACE_SOURCE = Path(os.environ.get(
    "PACE_ACTUATOR_SOURCE",
    "D:/NVIDIA/dependencies/a1_pace_dreamwaq_remote_20260813/snapshot/"
    "pace-sim2real/source/pace_sim2real/pace_sim2real/utils/pace_actuator.py",
))


def _load_parent_namespace():
    namespace = {
        "__name__": __name__, "torch": torch, "Sequence": Sequence,
        "dataclass": dataclass, "ActuatorBase": object,
    }
    sources = (
        (LAB_SOURCE / "utils/types.py", ("ArticulationActions",)),
        (LAB_SOURCE / "utils/buffers/circular_buffer.py", ("CircularBuffer",)),
        (LAB_SOURCE / "utils/buffers/delay_buffer.py", ("DelayBuffer",)),
        (LAB_SOURCE / "actuators/actuator_pd.py", ("IdealPDActuator", "DCMotor")),
        (PACE_SOURCE, ("PaceDCMotor",)),
    )
    for path, names in sources:
        if not path.is_file():
            raise unittest.SkipTest(f"Installed actuator source unavailable: {path}")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        definitions = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
        if {node.name for node in definitions} != set(names):
            raise AssertionError(f"Missing installed classes {names} in {path}")
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        module = ast.fix_missing_locations(ast.Module(body=[future, *definitions], type_ignores=[]))
        exec(compile(module, str(path), "exec"), namespace)
    return namespace


def _load_adapter(parent):
    # Replace only import routing; the injected parent is the actual source class.
    packages = {}
    for name in ("pace_sim2real", "pace_sim2real.utils", "pace_sim2real.utils.pace_actuator"):
        packages[name] = ModuleType(name)
        packages[name].__path__ = []
    packages["pace_sim2real.utils.pace_actuator"].PaceDCMotor = parent
    namespace = {"__name__": "pace_torque_reporting_under_test"}
    with patch.dict(sys.modules, packages):
        exec(compile(ADAPTER_SOURCE.read_text(encoding="utf-8"), str(ADAPTER_SOURCE), "exec"), namespace)
    return namespace["ReportedPaceDCMotor"]


class PaceTorqueReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = _load_parent_namespace()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, previous_threads)

    def _adapter_class(self):
        self.assertTrue(ADAPTER_SOURCE.is_file(), "ReportedPaceDCMotor adapter has not been implemented")
        return _load_adapter(self.source["PaceDCMotor"])

    def _motor(self, motor_class, delays):
        motor = object.__new__(motor_class)
        shape = (len(delays), 12)
        motor._num_envs = len(delays)
        motor._device = "cpu"
        motor.stiffness = torch.full(shape, 25.0)
        motor.damping = torch.full(shape, 2.0)
        motor.encoder_bias = torch.zeros(shape)
        motor.effort_limit = torch.full(shape, 33.5)
        motor.velocity_limit = torch.full(shape, 21.0)
        motor._saturation_effort = 33.5
        motor._vel_at_effort_lim = motor.velocity_limit * (1.0 + motor.effort_limit / motor._saturation_effort)
        motor._joint_vel = torch.zeros(shape)
        motor._zeros_effort = torch.zeros(shape)
        motor.computed_effort = torch.zeros(shape)
        motor.applied_effort = torch.zeros(shape)
        motor.torques_delay_buffer = self.source["DelayBuffer"](max(delays) + 1, len(delays), "cpu")
        motor.update_time_lags(torch.tensor(delays, dtype=torch.int))
        return motor

    def _action(self, positions, velocities=None, efforts=None):
        return self.source["ArticulationActions"](
            joint_positions=positions.clone(),
            joint_velocities=torch.zeros_like(positions) if velocities is None else velocities.clone(),
            joint_efforts=torch.zeros_like(positions) if efforts is None else efforts.clone(),
            joint_indices=list(range(positions.shape[1])),
        )

    def assertBitwiseEqual(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.device, expected.device)
        self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)))

    def _ramp(self, motor):
        for step in range(10):
            output = motor.compute(
                self._action(torch.full((1, 12), 0.4)),
                torch.full((1, 12), step * 0.02), torch.ones(1, 12),
            )
        return output

    def test_official_reporting_mismatch_is_reproduced(self):
        motor = self._motor(self.source["PaceDCMotor"], [3])
        output = self._ramp(motor)
        self.assertAlmostEqual(motor.applied_effort[0, 0].item(), 3.5, places=5)
        self.assertAlmostEqual(output.joint_efforts[0, 0].item(), 5.0, places=5)
        self.assertFalse(torch.equal(motor.applied_effort, output.joint_efforts))

    def test_zero_delay_reports_sent_effort(self):
        parent = self._motor(self.source["PaceDCMotor"], [0])
        motor = self._motor(self._adapter_class(), [0])
        expected = self._ramp(parent)
        output = self._ramp(motor)
        self.assertIs(motor.applied_effort, output.joint_efforts)
        self.assertBitwiseEqual(output.joint_efforts, expected.joint_efforts)
        self.assertBitwiseEqual(motor.applied_effort, motor.computed_effort)

    def test_nonzero_delay_reports_sent_effort_and_keeps_current_diagnostics(self):
        parent = self._motor(self.source["PaceDCMotor"], [3])
        motor = self._motor(self._adapter_class(), [3])
        expected = self._ramp(parent)
        output = self._ramp(motor)
        self.assertIs(motor.applied_effort, output.joint_efforts)
        self.assertBitwiseEqual(output.joint_efforts, expected.joint_efforts)
        self.assertBitwiseEqual(motor.computed_effort, parent.computed_effort)
        self.assertAlmostEqual(motor.computed_effort[0, 0].item(), 3.5, places=5)
        self.assertAlmostEqual(motor.applied_effort[0, 0].item(), 5.0, places=5)
        self.assertFalse(torch.equal(motor.computed_effort, motor.applied_effort))

    def test_mixed_delays_bias_and_saturation_preserve_all_physical_outputs(self):
        delays = [0, 1, 3]
        parent = self._motor(self.source["PaceDCMotor"], delays)
        motor = self._motor(self._adapter_class(), delays)
        bias = torch.linspace(-0.15, 0.15, 36).reshape(3, 12)
        parent.update_encoder_bias(bias.clone())
        motor.update_encoder_bias(bias.clone())
        generator = torch.Generator().manual_seed(20261010)
        history = []
        saw_saturation = False
        for step in range(24):
            with self.subTest(step=step):
                positions, velocities, efforts, joint_pos, joint_vel = [
                    torch.randn(3, 12, generator=generator) * scale for scale in (2.0, 3.0, 5.0, 1.0, 25.0)
                ]
                before_pos, before_vel = joint_pos.clone(), joint_vel.clone()
                action = self._action(positions, velocities, efforts)
                indices = action.joint_indices
                expected = parent.compute(self._action(positions, velocities, efforts), joint_pos, joint_vel)
                history.append(parent.applied_effort.clone())
                output = motor.compute(action, joint_pos, joint_vel)
                self.assertIs(output, action)
                self.assertIs(output.joint_indices, indices)
                self.assertEqual(output.joint_indices, expected.joint_indices)
                self.assertIs(output.joint_positions, expected.joint_positions)
                self.assertIs(output.joint_velocities, expected.joint_velocities)
                self.assertIs(motor.applied_effort, output.joint_efforts)
                self.assertBitwiseEqual(output.joint_efforts, expected.joint_efforts)
                self.assertBitwiseEqual(motor.computed_effort, parent.computed_effort)
                self.assertBitwiseEqual(joint_pos, before_pos)
                self.assertBitwiseEqual(joint_vel, before_vel)
                for env_id, delay in enumerate(delays):
                    self.assertBitwiseEqual(output.joint_efforts[env_id], history[max(0, step - delay)][env_id])
                saw_saturation |= not torch.equal(parent.computed_effort, parent.applied_effort)
        self.assertTrue(saw_saturation, "Inputs must exercise the actual DC motor clipping")

    def test_constructor_and_reset_are_inherited_unchanged(self):
        adapter = self._adapter_class()
        parent = self.source["PaceDCMotor"]
        self.assertEqual(adapter.__bases__, (parent,))
        self.assertIs(adapter.__init__, parent.__init__)
        self.assertIs(adapter.reset, parent.reset)

    def test_partial_reset_clears_only_selected_environments(self):
        delays = [3, 1, 2]
        parent = self._motor(self.source["PaceDCMotor"], delays)
        motor = self._motor(self._adapter_class(), delays)
        history = []
        for step in range(12):
            if step == 6:
                ring = motor.torques_delay_buffer._circular_buffer
                before_history = ring.buffer.clone()
                before_pointer = ring._pointer
                before_pushes = ring._num_pushes.clone()
                before_computed = motor.computed_effort.clone()
                before_applied = motor.applied_effort.clone()
                env_ids = torch.tensor([0, 2])
                parent.reset(env_ids)
                motor.reset(env_ids)
                self.assertEqual(ring._pointer, before_pointer)
                self.assertBitwiseEqual(ring.buffer[1], before_history[1])
                self.assertBitwiseEqual(ring._num_pushes[1:2], before_pushes[1:2])
                self.assertEqual(torch.count_nonzero(ring.buffer[env_ids]).item(), 0)
                self.assertEqual(torch.count_nonzero(ring._num_pushes[env_ids]).item(), 0)
                self.assertBitwiseEqual(motor.computed_effort, before_computed)
                self.assertBitwiseEqual(motor.applied_effort, before_applied)
                self.assertBitwiseEqual(motor.torques_delay_buffer.time_lags, torch.tensor(delays, dtype=torch.int))
                self.assertBitwiseEqual(ring.buffer, parent.torques_delay_buffer._circular_buffer.buffer)
            efforts = torch.full((3, 12), float(step + 1)) + torch.arange(3).reshape(3, 1)
            zeros = torch.zeros_like(efforts)
            expected = parent.compute(self._action(zeros, efforts=efforts), zeros, zeros)
            output = motor.compute(self._action(zeros, efforts=efforts), zeros, zeros)
            history.append(parent.applied_effort.clone())
            self.assertIs(motor.applied_effort, output.joint_efforts)
            self.assertBitwiseEqual(output.joint_efforts, expected.joint_efforts)
            self.assertBitwiseEqual(motor.computed_effort, parent.computed_effort)
            for env_id, delay in enumerate(delays):
                oldest = 6 if step >= 6 and env_id in (0, 2) else 0
                self.assertBitwiseEqual(output.joint_efforts[env_id], history[max(oldest, step - delay)][env_id])

    def test_reset_before_first_compute_preserves_parent_cold_start(self):
        parent = self._motor(self.source["PaceDCMotor"], [0, 3])
        motor = self._motor(self._adapter_class(), [0, 3])
        parent.reset(torch.tensor([1]))
        motor.reset(torch.tensor([1]))
        positions = torch.full((2, 12), 0.4)
        zeros = torch.zeros_like(positions)
        expected = parent.compute(self._action(positions), zeros, zeros)
        output = motor.compute(self._action(positions), zeros, zeros)
        self.assertIs(motor.applied_effort, output.joint_efforts)
        self.assertBitwiseEqual(output.joint_efforts, expected.joint_efforts)
        self.assertBitwiseEqual(motor.computed_effort, parent.computed_effort)


if __name__ == "__main__":
    unittest.main()
