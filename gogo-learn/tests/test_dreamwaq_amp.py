from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from gogo_learn.dreamwaq.amp_style import (
    AMPDiscriminator,
    AMPExpertDataset,
    AMPReplayBuffer,
    _motion_state,
    discriminator_step,
)
from gogo_learn.dreamwaq.amp_rsl_rl import amp_weight_schedule, gaussian_kl_divergence


DATASET = Path(__file__).resolve().parents[1] / "data/amp/a1_pace_mpc_v1/manifest.json"


class DreamWaQAMPStyleTest(unittest.TestCase):
    def test_expert_dataset_has_reference_31d_state_and_all_omnidirectional_styles(self) -> None:
        dataset = AMPExpertDataset(DATASET, device="cpu")

        self.assertEqual(dataset.state_dim, 31)
        self.assertEqual(set(dataset.style_names), {
            "stand", "forward_slow", "forward_medium", "forward_fast", "backward",
            "lateral_left", "lateral_right", "turn_left", "turn_right", "mixed_left", "mixed_right",
        })

    def test_expert_sampling_matches_requested_style_ids(self) -> None:
        dataset = AMPExpertDataset(DATASET, device="cpu")
        styles = torch.tensor([1, 2, 4, 6, 8, 11], dtype=torch.long)

        state, next_state = dataset.sample_matching(styles)

        self.assertEqual(state.shape, (6, 31))
        self.assertEqual(next_state.shape, (6, 31))
        self.assertTrue(torch.isfinite(state).all())
        self.assertTrue(torch.isfinite(next_state).all())

    def test_motion_state_uses_the_reference_isaacgym_field_order(self) -> None:
        with np.load(DATASET.parent / "forward_slow.npz") as data:
            state = _motion_state(data)

            self.assertEqual(state.shape[1], 31)
            np.testing.assert_allclose(state[0, :12], data["joint_pos"][0])
            np.testing.assert_allclose(state[0, 12:15], data["base_lin_vel"][0])
            np.testing.assert_allclose(state[0, 15:18], data["base_ang_vel"][0])
            np.testing.assert_allclose(state[0, 18:30], data["joint_vel"][0])
            np.testing.assert_allclose(state[0, 30], data["root_height"][0])

    def test_discriminator_backward_does_not_touch_policy_parameters(self) -> None:
        dataset = AMPExpertDataset(DATASET, device="cpu")
        discriminator = AMPDiscriminator(state_dim=31, hidden_dims=(32, 16))
        optimizer = torch.optim.Adam(discriminator.parameters(), lr=1.0e-4)
        policy = torch.nn.Linear(31, 12)
        state, next_state = dataset.sample_matching(torch.tensor([2, 3, 4, 8], dtype=torch.long))

        metrics = discriminator_step(
            discriminator,
            optimizer,
            dataset.normalizer,
            policy_state=state + 0.2,
            policy_next_state=next_state + 0.2,
            style_ids=torch.tensor([2, 3, 4, 8], dtype=torch.long),
            expert_dataset=dataset,
            gradient_penalty_coef=1.0,
        )

        self.assertTrue(all(parameter.grad is None for parameter in policy.parameters()))
        self.assertGreater(metrics["disc_loss"], 0.0)
        self.assertGreaterEqual(metrics["disc_accuracy_policy"], 0.0)
        self.assertLessEqual(metrics["disc_accuracy_policy"], 1.0)

    def test_style_reward_is_detached_from_discriminator(self) -> None:
        discriminator = AMPDiscriminator(state_dim=31, hidden_dims=(16, 8))
        state = torch.randn(5, 31, requires_grad=True)
        next_state = torch.randn(5, 31, requires_grad=True)

        reward = discriminator.reward(state, next_state)

        self.assertFalse(reward.requires_grad)
        self.assertEqual(reward.shape, (5,))
        self.assertTrue(torch.isfinite(reward).all())

    def test_replay_buffer_round_trip_preserves_transitions(self) -> None:
        replay = AMPReplayBuffer(capacity=8, state_dim=31, device="cpu")
        replay.insert(torch.ones(4, 31), torch.full((4, 31), 2.0), torch.tensor([1, 2, 3, 4]))
        state = replay.state_dict()
        restored = AMPReplayBuffer(capacity=8, state_dim=31, device="cpu")
        restored.load_state_dict(state)

        self.assertEqual(len(restored), 4)
        sample, next_sample, styles = restored.sample(4)
        self.assertTrue(torch.equal(sample, torch.ones(4, 31)))
        self.assertTrue(torch.equal(next_sample, torch.full((4, 31), 2.0)))
        self.assertEqual(set(styles.tolist()), {1, 2, 3, 4})

    def test_replay_buffer_vectorized_ring_overwrites_oldest_rows(self) -> None:
        replay = AMPReplayBuffer(capacity=4, state_dim=31, device="cpu")
        replay.insert(
            torch.arange(6, dtype=torch.float32).unsqueeze(-1).expand(6, 31),
            torch.ones(6, 31),
            torch.arange(6),
        )

        self.assertEqual(len(replay), 4)
        self.assertEqual(replay.position, 0)
        self.assertEqual(set(replay.styles.tolist()), {2, 3, 4, 5})

    def test_replay_buffer_rejects_nonfinite_transitions(self) -> None:
        replay = AMPReplayBuffer(capacity=4, state_dim=31, device="cpu")
        state = torch.zeros(1, 31)
        state[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            replay.insert(state, torch.zeros(1, 31), torch.zeros(1, dtype=torch.long))

    def test_replay_buffer_clear_resets_ring_cursor(self) -> None:
        replay = AMPReplayBuffer(capacity=4, state_dim=31, device="cpu")
        replay.insert(torch.ones(2, 31), torch.ones(2, 31), torch.zeros(2, dtype=torch.long))
        replay.clear()
        self.assertEqual(len(replay), 0)
        self.assertEqual(replay.position, 0)

    def test_replay_buffer_rejects_invalid_checkpoint_cursor(self) -> None:
        replay = AMPReplayBuffer(capacity=4, state_dim=31, device="cpu")
        with self.assertRaisesRegex(ValueError, "cursor"):
            replay.load_state_dict(
                {
                    "capacity": 4,
                    "state_dim": 31,
                    "size": 5,
                    "position": 0,
                    "states": torch.zeros(5, 31),
                    "next_states": torch.zeros(5, 31),
                    "styles": torch.zeros(5, dtype=torch.long),
                }
            )

    def test_discriminator_checkpoint_round_trip(self) -> None:
        discriminator = AMPDiscriminator(state_dim=31, hidden_dims=(16, 8))
        optimizer = torch.optim.Adam(discriminator.parameters(), lr=1.0e-4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "amp.pt"
            torch.save({"model": discriminator.state_dict(), "optimizer": optimizer.state_dict()}, path)
            loaded = torch.load(path, weights_only=False)
        restored = AMPDiscriminator(state_dim=31, hidden_dims=(16, 8))
        restored.load_state_dict(loaded["model"])

        for source, target in zip(discriminator.parameters(), restored.parameters(), strict=True):
            self.assertTrue(torch.equal(source, target))

    def test_amp_weight_schedule_is_a_compatibility_alias_for_fixed_reference_coef(self) -> None:
        self.assertEqual(amp_weight_schedule(0, maximum=0.5), 0.5)
        self.assertEqual(amp_weight_schedule(1000, maximum=0.5), 0.5)

    def test_anchor_kl_does_not_backpropagate_to_anchor_distribution(self) -> None:
        current_mean = torch.randn(4, 12, requires_grad=True)
        current_std = torch.full((4, 12), 0.4, requires_grad=True)
        anchor_mean = torch.randn(4, 12, requires_grad=True)
        anchor_std = torch.full((4, 12), 0.3, requires_grad=True)

        loss = gaussian_kl_divergence(
            current_mean,
            current_std,
            anchor_mean.detach(),
            anchor_std.detach(),
        ).mean()
        loss.backward()

        self.assertIsNotNone(current_mean.grad)
        self.assertIsNotNone(current_std.grad)
        self.assertIsNone(anchor_mean.grad)
        self.assertIsNone(anchor_std.grad)


if __name__ == "__main__":
    unittest.main()
