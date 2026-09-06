from __future__ import annotations

import unittest

import torch

from gogo_learn.dreamwaq.amp_contract import pack_amp_state, pack_amp_transition


class AmpReferenceContractTest(unittest.TestCase):
    def test_pack_amp_state_uses_the_31d_isaacgym_order(self) -> None:
        values = torch.arange(31, dtype=torch.float32).reshape(1, 31)
        state = pack_amp_state(
            values[:, 0:12],
            values[:, 12:15],
            values[:, 15:18],
            values[:, 18:30],
            values[:, 30:31],
        )

        self.assertEqual(state.shape, (1, 31))
        self.assertTrue(torch.equal(state, values))

    def test_pack_amp_state_rejects_wrong_component_width(self) -> None:
        valid = torch.zeros(2, 31)
        components = [
            (valid[:, :11], valid[:, 12:15], valid[:, 15:18], valid[:, 18:30], valid[:, 30:31]),
            (valid[:, :12], valid[:, 12:14], valid[:, 15:18], valid[:, 18:30], valid[:, 30:31]),
            (valid[:, :12], valid[:, 12:15], valid[:, 15:17], valid[:, 18:30], valid[:, 30:31]),
            (valid[:, :12], valid[:, 12:15], valid[:, 15:18], valid[:, 18:29], valid[:, 30:31]),
            (valid[:, :12], valid[:, 12:15], valid[:, 15:18], valid[:, 18:30], torch.zeros(2, 2)),
        ]
        for component_set in components:
            with self.subTest(component_set=component_set):
                with self.assertRaises(ValueError):
                    pack_amp_state(*component_set)

    def test_pack_amp_state_rejects_nonfinite_values(self) -> None:
        values = torch.zeros(1, 31)
        values[0, 7] = float("nan")

        with self.assertRaisesRegex(ValueError, "finite"):
            pack_amp_state(
                values[:, :12],
                values[:, 12:15],
                values[:, 15:18],
                values[:, 18:30],
                values[:, 30:31],
            )

    def test_pack_amp_transition_concatenates_two_31d_states(self) -> None:
        state = torch.zeros(4, 31)
        next_state = torch.ones(4, 31)

        transition = pack_amp_transition(state, next_state)

        self.assertEqual(transition.shape, (4, 62))
        self.assertTrue(torch.equal(transition[:, :31], state))
        self.assertTrue(torch.equal(transition[:, 31:], next_state))

    def test_pack_amp_state_and_transition_preserve_empty_batch_shape(self) -> None:
        empty = torch.empty(0, 31)
        state = pack_amp_state(
            empty[:, :12],
            empty[:, 12:15],
            empty[:, 15:18],
            empty[:, 18:30],
            empty[:, 30:31],
        )

        self.assertEqual(state.shape, (0, 31))
        self.assertEqual(pack_amp_transition(state, state).shape, (0, 62))

    def test_pack_amp_transition_rejects_mismatched_or_nonfinite_states(self) -> None:
        with self.assertRaises(ValueError):
            pack_amp_transition(torch.zeros(2, 31), torch.zeros(3, 31))
        with self.assertRaises(ValueError):
            pack_amp_transition(torch.zeros(2, 30), torch.zeros(2, 30))
        invalid = torch.zeros(2, 31)
        invalid[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            pack_amp_transition(invalid, torch.zeros(2, 31))


if __name__ == "__main__":
    unittest.main()
