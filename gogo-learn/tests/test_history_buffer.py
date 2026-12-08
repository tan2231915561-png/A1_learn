from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from tests.test_training_diagnostics import ScalarReads


def installed_buffers():
    root = Path(os.environ.get('ISAACLAB_PATH', 'D:/NVIDIA/IsaacLab')) / 'source/isaaclab/isaaclab/utils/buffers'
    namespace = {'__name__': 'installed_history_buffers_under_test', 'torch': torch}
    for filename, name in (('circular_buffer.py', 'CircularBuffer'), ('delay_buffer.py', 'DelayBuffer')):
        tree = ast.parse((root / filename).read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        module = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
        exec(compile(module, str(root / filename), 'exec'), namespace)
    return namespace['CircularBuffer'], namespace['DelayBuffer']


class HistoryBufferTest(unittest.TestCase):
    def setUp(self):
        from gogo_learn import dreamwaq
        spec = importlib.util.find_spec(dreamwaq.__name__ + '.history_buffer')
        self.assertIsNotNone(spec, 'history buffer implementation is missing')
        self.module = importlib.import_module(dreamwaq.__name__ + '.history_buffer')
        self.circular, self.delay = installed_buffers()

    def assert_bits_equal(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype, b.dtype)
        self.assertTrue(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

    def test_append_and_capacity_have_no_host_scalar_reads(self):
        b = self.module.upgrade_circular_buffer(self.circular(6, 16, 'cpu'))
        with ScalarReads() as reads:
            for _ in range(10):
                b.append(torch.ones(16, 12))
                self.assertEqual(b.max_length, 6)
                _ = b.buffer
        self.assertEqual(reads.count, 0)

    def test_all_history_values_and_lags_match_installed_source(self):
        torch.manual_seed(317)
        for shape in ((7,), (7, 12), (7, 2, 3)):
            for dtype in (torch.float32, torch.float64, torch.int64):
                a = self.circular(5, 7, 'cpu')
                b = self.module.upgrade_circular_buffer(self.circular(5, 7, 'cpu'))
                for step in range(23):
                    # Installed reset() indexes [:, batch, :], so scalar-per-
                    # environment histories support append/retrieval only.
                    if len(shape) > 1 and step in (2, 7, 9, 17):
                        ids = {2: [0, 2, 4], 7: [], 9: None, 17: slice(None)}[step]
                        a.reset(ids); b.reset(ids)
                    data = torch.randint(-9, 9, shape).to(dtype)
                    a.append(data); b.append(data)
                    self.assert_bits_equal(a.buffer, b.buffer)
                    self.assert_bits_equal(a.current_length, b.current_length)
                    keys = torch.tensor([0, 1, 2, 3, 4, 8, 21])
                    self.assert_bits_equal(a[keys], b[keys])
                    self.assertEqual(a._pointer, b._pointer)

    def test_migration_preserves_live_state_and_reset_checks(self):
        a = self.circular(3, 4, 'cpu')
        for step in range(8): a.append(torch.full((4, 2), float(step)))
        old_storage = a._buffer
        b = self.module.upgrade_circular_buffer(a)
        self.assertIs(b._buffer, old_storage)
        self.assertEqual(b._pointer, a._pointer)
        self.assertIs(b, self.module.upgrade_circular_buffer(b))
        b.reset([1])
        with self.assertRaisesRegex(RuntimeError, 'empty circular buffer'): _ = b[torch.zeros(4, dtype=torch.long)]
        with self.assertRaisesRegex(ValueError, 'batch size'): b.append(torch.zeros(3, 2))
        b.append(torch.tensor([[float('nan'), -0.], [float('inf'), -1.], [2., 3.], [4., 5.]]))
        self.assertTrue(torch.isnan(b.buffer[0, -1, 0]))

    def test_delay_buffer_compute_and_lag_changes_are_identical(self):
        torch.manual_seed(811)
        a = self.delay(7, 12, 'cpu'); b = self.delay(7, 12, 'cpu')
        b._circular_buffer = self.module.upgrade_circular_buffer(b._circular_buffer)
        for step in range(31):
            if step in (0, 7, 21):
                lag = torch.randint(0, 8, (12,), dtype=torch.int)
                a.set_time_lag(lag); b.set_time_lag(lag)
                ids = [1, 2, 5] if step == 7 else None
                a.reset(ids); b.reset(ids)
            x = torch.randn(12, 12)
            self.assert_bits_equal(a.compute(x), b.compute(x))

    def test_mixed_dtype_append_preserves_unselected_history_and_reset(self):
        a = self.circular(3, 2, 'cpu')
        b = self.module.upgrade_circular_buffer(self.circular(3, 2, 'cpu'))
        for value in (torch.tensor([[16777217], [16777219]], dtype=torch.int64),
                      torch.tensor([[1.5], [2.5]], dtype=torch.float32)):
            a.append(value); b.append(value)
            self.assert_bits_equal(a.buffer, b.buffer)
        a.reset([1]); b.reset([1])
        value = torch.ones(2, 1, dtype=torch.float32)
        a.append(value); b.append(value)
        self.assert_bits_equal(a.buffer, b.buffer)

    def test_installation_only_replaces_history_and_delay_buffers(self):
        history = self.circular(5, 4, 'cpu')
        delay = self.delay(3, 4, 'cpu')
        unrelated = object()
        actuator = SimpleNamespace(torques_delay_buffer=delay, unrelated=unrelated)
        env = SimpleNamespace(
            observation_manager=SimpleNamespace(_group_obs_term_history_buffer={'history': {'joint': history}}),
            scene=SimpleNamespace(articulations={'robot': SimpleNamespace(actuators={'motor': actuator})}))
        result = self.module.install_fast_history_buffers(env)
        self.assertEqual(result, {'observation': 1, 'actuator_delay': 1})
        self.assertIs(actuator.unrelated, unrelated)
        self.assertEqual(type(history), self.circular)
        self.assertNotEqual(type(delay._circular_buffer), self.circular)
        self.assertEqual(self.module.install_fast_history_buffers(env), {'observation': 0, 'actuator_delay': 0})

    def test_real_pace_motor_outputs_match_after_delay_upgrade(self):
        from tests.test_pace_torque_reporting import PaceTorqueReportingTests, _load_parent_namespace
        source = _load_parent_namespace()
        helper = PaceTorqueReportingTests()
        helper.source = source
        motor_type = source['PaceDCMotor']
        a = helper._motor(motor_type, [0, 1, 3, 5])
        b = helper._motor(motor_type, [0, 1, 3, 5])
        b.torques_delay_buffer._circular_buffer = self.module.upgrade_circular_buffer(
            b.torques_delay_buffer._circular_buffer)
        torch.manual_seed(217)
        for step in range(29):
            if step in (4, 13):
                a.reset([1, 3]); b.reset([1, 3])
            if step == 9:
                a.update_time_lags(torch.tensor([4, 3, 1, 0], dtype=torch.int))
                b.update_time_lags(torch.tensor([4, 3, 1, 0], dtype=torch.int))
            q, dq, target = (torch.randn(4, 12) for _ in range(3))
            out_a = a.compute(helper._action(target), q, dq)
            out_b = b.compute(helper._action(target), q, dq)
            self.assert_bits_equal(out_a.joint_efforts, out_b.joint_efforts)
            self.assert_bits_equal(a.computed_effort, b.computed_effort)
            self.assert_bits_equal(a.applied_effort, b.applied_effort)


if __name__ == '__main__': unittest.main()
