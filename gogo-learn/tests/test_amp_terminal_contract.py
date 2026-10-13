from __future__ import annotations

import unittest

import torch

from gogo_learn.dreamwaq.amp_contract import replace_terminal_next_state


class AmpTerminalContractTest(unittest.TestCase):
    def test_done_rows_use_pre_reset_terminal_state(self) -> None:
        next_state = torch.full((3, 31), 10.0)
        terminal_state = torch.full((3, 31), 20.0)
        done = torch.tensor([False, True, False])

        result = replace_terminal_next_state(next_state, terminal_state, done)

        self.assertTrue(torch.equal(result[0], next_state[0]))
        self.assertTrue(torch.equal(result[1], terminal_state[1]))
        self.assertTrue(torch.equal(result[2], next_state[2]))

    def test_terminal_state_requires_matching_finite_shapes(self) -> None:
        with self.assertRaises(ValueError):
            replace_terminal_next_state(torch.zeros(2, 31), torch.zeros(3, 31), torch.ones(2, dtype=torch.bool))
        with self.assertRaises(ValueError):
            replace_terminal_next_state(torch.zeros(2, 30), torch.zeros(2, 30), torch.ones(2, dtype=torch.bool))
        invalid = torch.zeros(2, 31)
        invalid[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            replace_terminal_next_state(torch.zeros(2, 31), invalid, torch.ones(2, dtype=torch.bool))

    def test_non_done_rows_are_not_overwritten(self) -> None:
        next_state = torch.arange(62, dtype=torch.float32).reshape(2, 31)
        terminal_state = torch.full((2, 31), -1.0)
        done = torch.tensor([False, False])

        result = replace_terminal_next_state(next_state, terminal_state, done)

        self.assertTrue(torch.equal(result, next_state))


if __name__ == "__main__":
    unittest.main()
