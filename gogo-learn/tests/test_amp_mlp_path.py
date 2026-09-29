from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
from tensordict import TensorDict


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data/amp/a1_pace_mpc_v3_actual_merged_state_transitions_20260912/manifest.json"


def test_amp_mlp_module_exports_isolated_algorithm_and_runner():
    from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPPPO, AMPMLPOnPolicyRunner

    assert AMPMLPPPO.__name__ == "AMPMLPPPO"
    assert AMPMLPOnPolicyRunner.__name__ == "AMPMLPOnPolicyRunner"


def _make_amp_algorithm(num_envs: int = 4, num_steps: int = 2):
    from rsl_rl.modules import ActorCritic
    from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPPPO

    obs = TensorDict(
        {
            "policy": torch.randn(num_envs, 225),
            "critic": torch.randn(num_envs, 235),
            "amp_state": torch.randn(num_envs, 31),
        },
        batch_size=[num_envs],
    )
    policy = ActorCritic(
        obs,
        {"policy": ["policy"], "critic": ["critic"]},
        12,
        actor_hidden_dims=[16, 8],
        critic_hidden_dims=[16, 8],
        init_noise_std=0.5,
    )
    algorithm = AMPMLPPPO(
        policy,
        device="cpu",
        num_learning_epochs=1,
        num_mini_batches=1,
        learning_rate=1.0e-3,
        amp_manifest_path=str(MANIFEST),
        amp_discriminator_hidden_dims=[16, 8],
        amp_replay_buffer_size=32,
        amp_batch_size=4,
    )
    algorithm.init_storage("rl", num_envs, num_steps, obs, [12])
    return algorithm, obs


def test_amp_mlp_synthetic_update_changes_discriminator_and_logs_finite_metrics():
    algorithm, obs = _make_amp_algorithm()
    before = [parameter.detach().clone() for parameter in algorithm.amp_discriminator.parameters()]
    for _ in range(2):
        algorithm.act(obs)
        next_obs = TensorDict(
            {
                "policy": torch.randn(4, 225),
                "critic": torch.randn(4, 235),
                "amp_state": torch.randn(4, 31),
            },
            batch_size=[4],
        )
        algorithm.process_env_step(next_obs, torch.ones(4), torch.zeros(4), {})
        obs = next_obs
    algorithm.compute_returns(obs)
    metrics = algorithm.update()
    after = list(algorithm.amp_discriminator.parameters())

    assert algorithm.amp_update_count == 1
    assert len(algorithm.amp_replay) == 8
    assert any(not torch.equal(old, new.detach()) for old, new in zip(before, after))
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert "amp_discriminator_policy_accuracy" in metrics
    assert "amp_discriminator_expert_accuracy" in metrics


def test_amp_mlp_checkpoint_state_restores_amp_components():
    algorithm, obs = _make_amp_algorithm()
    algorithm.act(obs)
    algorithm.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
    state = algorithm.amp_state_dict()

    restored, _ = _make_amp_algorithm()
    restored.load_amp_state_dict(state)
    assert len(restored.amp_replay) == len(algorithm.amp_replay)
    assert restored.amp_update_count == algorithm.amp_update_count
    assert torch.equal(restored.amp_normalizer.mean, algorithm.amp_normalizer.mean)
    assert all(
        torch.equal(left, right)
        for left, right in zip(restored.amp_discriminator.parameters(), algorithm.amp_discriminator.parameters())
    )


def test_amp_mlp_lerp_uses_ten_percent_task_and_ninety_percent_amp():
    algorithm, obs = _make_amp_algorithm()
    algorithm.amp_reward_mode = "lerp"
    algorithm.amp_task_reward_lerp = 0.1
    algorithm.act(obs)
    with patch.object(algorithm.amp_discriminator, "reward", return_value=torch.full((4,), 2.0)):
        algorithm.process_env_step(obs, torch.full((4,), 3.0), torch.zeros(4), {})
    assert torch.allclose(algorithm.storage.rewards[0, :, 0], torch.full((4,), 2.1))


def test_new_flat_task_registration_is_additive():
    registration = (REPO_ROOT / "isaaclab_ext/a1_locomotion/__init__.py").read_text(encoding="utf-8")
    assert 'id="Gogo-A1-PACE-DreamWaQ-AMP-Flat-v0"' in registration
    assert 'id="Gogo-A1-PACE-AMP-MLP-Flat-v0"' in registration
    assert 'class_name == \\"AMPMLPOnPolicyRunner\\"' in (
        REPO_ROOT / "training/isaaclab_train.py"
    ).read_text(encoding="utf-8")
