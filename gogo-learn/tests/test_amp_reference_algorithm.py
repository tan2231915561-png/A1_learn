from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

from gogo_learn.dreamwaq.amp_contract import AMP_STATE_DIM
from gogo_learn.dreamwaq.amp_rsl_rl import DreamWaQAMPPPO
from gogo_learn.dreamwaq.amp_style import AMPDiscriminator, AMPStateNormalizer


class _ExpertStub:
    def sample_random(self, batch_size: int):
        return torch.zeros(batch_size, AMP_STATE_DIM), torch.ones(batch_size, AMP_STATE_DIM)


class AmpReferenceAlgorithmTest(unittest.TestCase):
    def test_terminal_correction_replaces_only_done_rows(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        algorithm._amp_current_state = torch.zeros(3, AMP_STATE_DIM)
        obs = TensorDict({"amp_state": torch.full((3, AMP_STATE_DIM), 10.0)}, batch_size=[3])
        extras = {
            "amp_terminal_state": torch.full((3, AMP_STATE_DIM), 20.0),
            "amp_terminal_mask": torch.tensor([False, True, True]),
        }

        result = algorithm._terminal_corrected_next_state(obs, torch.tensor([0, 1, 0]), extras)

        self.assertTrue(torch.equal(result[0], torch.full((AMP_STATE_DIM,), 10.0)))
        self.assertTrue(torch.equal(result[1], torch.full((AMP_STATE_DIM,), 20.0)))
        self.assertTrue(torch.equal(result[2], torch.full((AMP_STATE_DIM,), 10.0)))

    def test_terminal_correction_rejects_missing_done_buffer(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        algorithm._amp_current_state = torch.zeros(1, AMP_STATE_DIM)
        obs = TensorDict({"amp_state": torch.zeros(1, AMP_STATE_DIM)}, batch_size=[1])

        with self.assertRaisesRegex(RuntimeError, "terminal"):
            algorithm._terminal_corrected_next_state(obs, torch.tensor([True]), {})

    def test_amp_training_loss_only_creates_discriminator_gradients(self) -> None:
        algorithm = DreamWaQAMPPPO.__new__(DreamWaQAMPPPO)
        algorithm.amp_dataset = _ExpertStub()
        algorithm.amp_normalizer = AMPStateNormalizer(torch.zeros(AMP_STATE_DIM), torch.ones(AMP_STATE_DIM))
        algorithm.amp_discriminator = AMPDiscriminator(state_dim=AMP_STATE_DIM, hidden_dims=(16, 8))
        algorithm.amp_instance_noise_std = 0.0
        algorithm.amp_gradient_penalty_coef = 1.0
        policy_state = torch.randn(8, AMP_STATE_DIM, requires_grad=True)
        policy_next = torch.randn(8, AMP_STATE_DIM, requires_grad=True)

        loss, metrics = algorithm._amp_training_loss(policy_state, policy_next)
        loss.backward()

        self.assertTrue(metrics["amp_discriminator"] > 0.0)
        self.assertIsNone(policy_state.grad)
        self.assertIsNone(policy_next.grad)
        self.assertTrue(any(parameter.grad is not None for parameter in algorithm.amp_discriminator.parameters()))


if __name__ == "__main__":
    unittest.main()
