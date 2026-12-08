from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from gogo_learn.dreamwaq.model import DreamWaQActorCritic


def make_policy(width=235, sampled=False):
    obs = TensorDict({"policy": torch.randn(4, 270), "critic": torch.randn(4, width),
                      "cenet_target": torch.randn(4, 45)}, batch_size=[4])
    policy = DreamWaQActorCritic(
        obs, {"policy": ["policy"], "critic": ["critic"]}, 12,
        history_includes_current=True, actor_hidden_dims=[32], critic_hidden_dims=[32],
        actor_obs_normalization=True, critic_obs_normalization=True,
        velocity_target_normalization=True, reconstruction_target_group="cenet_target",
        actor_cenet_mode="sample" if sampled else "deterministic",
        cenet_sample_velocity=sampled, detach_cenet_for_actor=True,
    )
    return policy, obs


def test_migration_keeps_actor_and_value_with_added_inputs():
    from gogo_learn.dreamwaq.privileged_checkpoint import migrate_privileged_checkpoint
    torch.manual_seed(17)
    old, obs = make_policy()
    old.update_normalization(obs)
    source = {"model_state_dict": old.state_dict(), "iter": 38500,
              "optimizer_state_dict": {"old": True}, "cenet_optimizer_state_dict": {"old": True},
              "amp_discriminator_state_dict": {"weight": torch.ones(2)},
              "dreamwaq_observation_contract": {"history_length": 5, "history_includes_current": True,
                  "current_obs_dim": 45, "reconstruction_target_group": "cenet_target"}}
    saved = deepcopy(source)
    for sampled in (False, True):
        converted = migrate_privileged_checkpoint(source, sample_encoding=sampled)
        new, _ = make_policy(261, sampled)
        new.load_state_dict(converted["model_state_dict"], strict=True)
        new_obs = obs.clone()
        new_obs["critic"] = torch.cat((obs["critic"], torch.randn(4, 26)), dim=1)
        with torch.no_grad():
            torch.testing.assert_close(new.act_inference(new_obs), old.act_inference(obs))
            torch.testing.assert_close(new.evaluate(new_obs), old.evaluate(obs))
        assert converted["requires_optimizer_reset"] is True
        assert "optimizer_state_dict" not in converted
        assert "cenet_optimizer_state_dict" not in converted
        assert converted["iter"] == 38500
        torch.testing.assert_close(converted["amp_discriminator_state_dict"]["weight"], torch.ones(2))
    for key, value in source["model_state_dict"].items():
        torch.testing.assert_close(value, saved["model_state_dict"][key])


def test_migration_rejects_unknown_critic_width():
    import pytest
    from gogo_learn.dreamwaq.privileged_checkpoint import migrate_privileged_checkpoint
    policy, _ = make_policy(236)
    with pytest.raises(ValueError, match="235|261"):
        migrate_privileged_checkpoint({"model_state_dict": policy.state_dict()}, sample_encoding=True)


def test_checkpoint_restores_sampling_contract_for_inference():
    from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history
    env = SimpleNamespace(observations=SimpleNamespace(policy=SimpleNamespace(history_length=6)))
    cfg = SimpleNamespace(current_obs_dim=45, reconstruction_target_group="cenet_target",
                          cenet_sample_velocity=False, actor_cenet_mode="deterministic")
    saved = {"dreamwaq_observation_contract": {"history_length": 5, "history_includes_current": True,
             "current_obs_dim": 45, "reconstruction_target_group": "cenet_target",
             "cenet_sample_velocity": True, "actor_cenet_mode": "sample"}}
    apply_checkpoint_history(saved, "model.pt", env, cfg)
    assert cfg.cenet_sample_velocity is True
    assert cfg.actor_cenet_mode == "sample"


def test_migrated_checkpoint_rejects_optimizer_resume_and_save_keeps_contract(tmp_path):
    import pytest
    from gogo_learn.dreamwaq.runner import DreamWaQOnPolicyRunner
    from gogo_learn.dreamwaq.privileged_checkpoint import PRIVILEGED_CRITIC_CONTRACT
    policy, _ = make_policy(261, sampled=True)
    runner = DreamWaQOnPolicyRunner.__new__(DreamWaQOnPolicyRunner)
    runner.alg = SimpleNamespace(policy=policy, optimizer=torch.optim.Adam(policy.parameters()))
    runner.env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace(
        privileged_critic_contract=PRIVILEGED_CRITIC_CONTRACT)))
    runner.current_learning_iteration = 38500
    runner.logger_type = "tensorboard"
    runner.disable_logs = True
    path = tmp_path / "model.pt"
    runner.save(str(path))
    saved = torch.load(path, weights_only=False)
    assert saved["privileged_critic_contract"] == PRIVILEGED_CRITIC_CONTRACT
    assert saved["dreamwaq_observation_contract"]["cenet_sample_velocity"] is True
    saved["requires_optimizer_reset"] = True
    torch.save(saved, path)
    with pytest.raises(ValueError, match="load_optimizer=False"):
        runner.load(str(path), load_optimizer=True)


def test_sampled_rollout_reuses_code_for_ppo_likelihood():
    from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO
    policy, obs = make_policy(261, sampled=True)
    # Hold normalization fixed as well as weights when comparing likelihoods.
    policy.actor_history_normalizer.eval()
    alg = DreamWaQPPO(policy, device="cpu", adaboot=False, num_learning_epochs=1, num_mini_batches=1)
    alg.init_storage("rl", 4, 1, obs, [12])
    with torch.no_grad():
        alg.act(obs)
        before = alg.transition.actions_log_prob.clone()
        alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
    batch = next(alg.storage.mini_batch_generator(1, 1))
    replay_obs, _, replay_actions = batch[:3]
    assert "_cenet_actor_code" in replay_obs
    policy.act(replay_obs)
    torch.testing.assert_close(policy.get_actions_log_prob(replay_actions), batch[6].squeeze(-1))
    assert policy._last_actor_input["velocity"].shape == (4, 3)
    assert torch.isfinite(before).all()
    with torch.no_grad():
        first = policy.compute_action_mean(obs)
        second = policy.compute_action_mean(obs)
        assert not torch.equal(first, second)
        torch.testing.assert_close(policy.act_inference(obs), policy.act_inference(obs))


def test_legacy_migration_restores_original_five_frame_contract():
    from training.migrate_privileged_checkpoint import _restore_source_history_contract
    source = {"iter": 20097}
    cfg = {"history_length": 5, "history_includes_current": False, "current_obs_dim": 45}
    _restore_source_history_contract(source, cfg)
    assert source["dreamwaq_observation_contract"] == {
        **cfg, "reconstruction_target_group": None,
    }
    # Embedded metadata must win over a different task's default configuration.
    _restore_source_history_contract(source, {**cfg, "history_includes_current": True})
    assert source["dreamwaq_observation_contract"]["history_includes_current"] is False
