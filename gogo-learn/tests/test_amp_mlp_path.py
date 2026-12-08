from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data/amp/a1_pace_mpc_actual_complete_ramps_20261008_015343/manifest.json"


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


def test_amp_mlp_update_rejects_nonfinite_rollout_with_tensor_report():
    algorithm, obs = _make_amp_algorithm()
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
    algorithm.storage.returns[0, 0, 0] = float("inf")

    from gogo_learn.amp_mlp.numerical_diagnostics import NumericalAnomalyError

    with pytest.raises(NumericalAnomalyError) as caught:
        algorithm.update()
    assert caught.value.event["label"] == "update/rollout_returns"
    assert caught.value.event["classification"] == "nonfinite_tensor"


def test_amp_mlp_collects_per_environment_runtime_diagnostics():
    algorithm, obs = _make_amp_algorithm()
    algorithm._amp_diagnostic_collector.raise_on_anomaly = False
    algorithm.act(obs)
    next_obs = TensorDict(
        {
            "policy": torch.randn(4, 225),
            "critic": torch.randn(4, 235),
            "amp_state": torch.randn(4, 31),
        },
        batch_size=[4],
    )
    next_obs["policy"][2, 0] = 100.0
    extras = {
        "log": {
            "Episode_Reward/action_rate_l2": torch.tensor([-0.1, -0.2, -123.0, -0.3]),
        }
    }
    algorithm.process_env_step(next_obs, torch.ones(4), torch.zeros(4), extras)

    snapshot = algorithm.runtime_diagnostic_snapshot()

    assert snapshot["environment_observations/policy"]["env_count"] == 4
    assert snapshot["environment_observations/policy"]["top_abs_envs"][0]["env_index"] == 2
    assert snapshot["reward_terms/Episode_Reward/action_rate_l2"]["abs_max"] == 123.0
    assert snapshot["environment_rewards"]["finite"] is True
    assert "amp_reward" in snapshot
    assert "final_reward" in snapshot


def test_amp_mlp_runtime_diagnostics_record_nonfinite_environment_index():
    algorithm, obs = _make_amp_algorithm()
    algorithm.act(obs)
    next_obs = TensorDict(
        {
            "policy": torch.randn(4, 225),
            "critic": torch.randn(4, 235),
            "amp_state": torch.randn(4, 31),
        },
        batch_size=[4],
    )
    next_obs["amp_state"][3, 7] = float("inf")

    with pytest.raises(FloatingPointError):
        algorithm.process_env_step(next_obs, torch.ones(4), torch.zeros(4), {})

    snapshot = algorithm.runtime_diagnostic_snapshot()
    assert snapshot["environment_observations/amp_state"]["nonfinite_count"] == 1
    assert snapshot["environment_observations/amp_state"]["bad_env_indices"] == [3]


def test_amp_mlp_runner_writes_structured_failure_report(tmp_path):
    import json

    from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPOnPolicyRunner

    runner = object.__new__(AMPMLPOnPolicyRunner)
    runner.log_dir = str(tmp_path)
    runner.current_learning_iteration = 1418
    runner.alg = type("Algorithm", (), {"learning_rate": 2.0e-4})()
    runner._amp_last_failure_context = {
        "update_batch": 7,
        "value_function": {"finite": False, "bad_count": 1},
    }

    report_path = runner._write_failure_report(FloatingPointError("value loss is non-finite"))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["iteration"] == 1418
    assert report["learning_rate"] == 2.0e-4
    assert report["exception_type"] == "FloatingPointError"
    assert "value loss is non-finite" in report["traceback"]
    assert report["context"]["update_batch"] == 7
    assert "diagnostics" in report


def test_amp_mlp_runner_classifies_action_feedback_root_cause():
    from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPOnPolicyRunner

    diagnosis = AMPMLPOnPolicyRunner._infer_root_cause(
        {
            "label": "mlp/actor/action_sample",
            "classification": "threshold_exceeded",
            "summary": {"abs_max": 32.86},
        },
        {
            "observation_terms/policy/actions": {"abs_max": 26.61},
            "mlp/actor/action_sample": {"abs_max": 32.86},
            "observation_terms/policy/joint_vel": {"abs_max": 19.98},
            "observation_terms/policy/base_ang_vel": {"abs_max": 8.35},
            "ppo/value_loss": {"abs_max": 3.15e18},
            "update/returns": {"abs_max": 1.0e9},
        },
    )

    assert diagnosis["category"] == "raw_action_feedback_amplification"
    assert diagnosis["confidence"] == "high"
    assert diagnosis["evidence"]["action_observation"]["abs_max"] == 26.61


def test_amp_mlp_runner_writes_diagnostics_jsonl_and_tensorboard_scalars(tmp_path):
    from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPOnPolicyRunner

    class Writer:
        def __init__(self):
            self.scalars = []

        def add_scalar(self, tag, value, step):
            self.scalars.append((tag, value, step))

        def flush(self):
            pass

    runner = object.__new__(AMPMLPOnPolicyRunner)
    runner.log_dir = str(tmp_path)
    runner.disable_logs = False
    runner.writer = Writer()
    runner.alg = type(
        "Algorithm",
        (),
        {
            "runtime_diagnostic_snapshot": lambda self: {
                "policy_action": {"abs_max": 2.0, "bad_env_indices": [3]}
            },
            "runtime_diagnostic_scalars": lambda self: {"policy_action/abs_max": 2.0},
        },
    )()

    runner._write_diagnostic_snapshot(17)

    lines = (tmp_path / "diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert '"iteration": 17' in lines[0]
    assert '"abs_max": 2.0' in lines[0]
    assert runner.writer.scalars == [("Diagnostics/policy_action/abs_max", 2.0, 17)]


def test_amp_mlp_runner_writes_anomaly_json_and_action_trace(tmp_path):
    import json

    from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPOnPolicyRunner
    from gogo_learn.amp_mlp.numerical_diagnostics import NumericalAnomalyError

    event = {
        "label": "mlp/actor/action_mean",
        "classification": "threshold_exceeded",
        "summary": {"abs_max": 100.0, "bad_env_indices": [2]},
        "offending_env_index": 2,
        "offending_env_id": 17,
        "offending_values": [100.0, 0.0],
        "metadata": {"iteration": 1432, "rollout_step": 11},
    }

    class Writer:
        def add_scalar(self, *_args):
            pass

        def flush(self):
            pass

    class Algorithm:
        learning_rate = 1.0e-4

        def runtime_diagnostic_snapshot(self):
            return {
                "policy_action": {"abs_max": 5.0},
                "policy_action_delta": {"abs_max": 7.0},
                "mlp/actor/action_sample": {"abs_max": 5.0},
            }

        def runtime_diagnostic_scalars(self):
            return {
                "policy_action/abs_max": 5.0,
                "policy_action_delta/abs_max": 7.0,
            }

        def runtime_anomaly_snapshot(self):
            return {"first_anomaly": event, "ring_buffer": [event]}

    runner = object.__new__(AMPMLPOnPolicyRunner)
    runner.log_dir = str(tmp_path)
    runner.disable_logs = False
    runner.writer = Writer()
    runner.current_learning_iteration = 1432
    runner.alg = Algorithm()
    runner._amp_last_failure_context = {"update_batch": 3}

    runner._write_diagnostic_snapshot(1432)
    report_path = runner._write_failure_report(NumericalAnomalyError(event))

    action_lines = (tmp_path / "action_trace.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(action_lines) == 2
    assert '"policy_action"' in action_lines[0]

    anomaly = json.loads((tmp_path / "anomaly.json").read_text(encoding="utf-8"))
    assert anomaly["classification"] == "threshold_exceeded"
    assert anomaly["label"] == "mlp/actor/action_mean"
    assert anomaly["offending_env_id"] == 17

    failure = json.loads(report_path.read_text(encoding="utf-8"))
    assert failure["anomaly_path"] == str(tmp_path / "anomaly.json")
    assert failure["anomaly"]["first_anomaly"]["label"] == "mlp/actor/action_mean"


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


def test_amp_mlp_records_named_forward_loss_gradient_and_optimizer_diagnostics():
    algorithm, obs = _make_amp_algorithm()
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
    algorithm.update()

    snapshot = algorithm.runtime_diagnostic_snapshot()
    assert "mlp/actor/action_mean" in snapshot
    assert "mlp/actor/action_std" in snapshot
    assert "mlp/actor/action_log_prob" in snapshot
    assert "mlp/critic/value" in snapshot
    assert "ppo/ratio" in snapshot
    assert "ppo/value_loss" in snapshot
    assert "ppo/combined_loss" in snapshot
    assert any(key.startswith("parameters/actor/") for key in snapshot)
    assert any(key.startswith("gradients/actor/") for key in snapshot)
    assert "optimizer/learning_rate" in snapshot


def test_amp_mlp_stops_before_optimizer_step_when_policy_input_exceeds_threshold():
    from gogo_learn.amp_mlp.numerical_diagnostics import NumericalAnomalyError

    algorithm, obs = _make_amp_algorithm()
    algorithm._amp_diagnostic_collector.thresholds["environment_observations/policy"] = 8.0
    algorithm.act(obs)
    next_obs = TensorDict(
        {
            "policy": torch.randn(4, 225),
            "critic": torch.randn(4, 235),
            "amp_state": torch.randn(4, 31),
        },
        batch_size=[4],
    )
    next_obs["policy"][2, 17] = 100.0

    with pytest.raises(NumericalAnomalyError) as caught:
        algorithm.process_env_step(next_obs, torch.ones(4), torch.zeros(4), {})

    assert caught.value.event["classification"] == "threshold_exceeded"
    assert caught.value.event["label"] == "environment_observations/policy"
    assert caught.value.event["offending_env_index"] == 2


def test_amp_mlp_environment_step_trace_separates_raw_and_processed_actions():
    from types import SimpleNamespace

    algorithm, _ = _make_amp_algorithm()
    class Term:
        processed_actions = torch.full((4, 12), 0.25)

    class ActionManager:
        action = torch.full((4, 12), 2.0)
        processed_actions = torch.full((4, 12), 0.5)
        active_terms = ["joint_pos"]

        def get_term(self, name):
            assert name == "joint_pos"
            return Term()

    env = SimpleNamespace(unwrapped=SimpleNamespace(action_manager=ActionManager()))
    obs = TensorDict(
        {
            "policy": torch.zeros(4, 225),
            "critic": torch.zeros(4, 235),
            "amp_state": torch.zeros(4, 31),
        },
        batch_size=[4],
    )
    algorithm.record_environment_step_trace(
        env,
        torch.full((4, 12), 1.5),
        obs,
        torch.zeros(4),
        torch.zeros(4),
        {},
    )

    snapshot = algorithm.runtime_diagnostic_snapshot()
    assert snapshot["environment_step/raw_action"]["max"] == 1.5
    assert snapshot["environment_step/action_manager_action"]["max"] == 2.0
    assert snapshot["environment_step/processed_action"]["max"] == 0.5
    assert snapshot["environment_extras/processed_action/joint_pos"]["max"] == 0.25


def test_amp_mlp_environment_trace_splits_observation_terms():
    from types import SimpleNamespace

    algorithm, _ = _make_amp_algorithm()
    algorithm._amp_diagnostic_collector.raise_on_anomaly = False
    obs = TensorDict(
        {
            "policy": torch.tensor([[1.0, 2.0, 100.0, 4.0, 5.0]]).repeat(4, 1),
            "critic": torch.tensor([[6.0, 7.0, 8.0, 900.0]]).repeat(4, 1),
            "amp_state": torch.zeros(4, 31),
        },
        batch_size=[4],
    )
    manager = SimpleNamespace(
        _obs_buffer={
            "policy": obs["policy"],
            "critic": obs["critic"],
            "amp_state": obs["amp_state"],
        },
        _group_obs_term_names={
            "policy": ["base_ang_vel", "projected_gravity"],
            "critic": ["base_lin_vel", "height_scan"],
            "amp_state": ["state"],
        },
        _group_obs_term_dim={
            "policy": [(2,), (3,)],
            "critic": [(3,), (1,)],
            "amp_state": [(31,)],
        },
        _group_obs_concatenate={"policy": True, "critic": True, "amp_state": True},
        _group_obs_concatenate_dim={"policy": 1, "critic": 1, "amp_state": 1},
    )
    env = SimpleNamespace(unwrapped=SimpleNamespace(observation_manager=manager))

    algorithm.record_environment_step_trace(
        env,
        torch.zeros(4, 12),
        obs,
        torch.zeros(4),
        torch.zeros(4),
        {},
    )

    snapshot = algorithm.runtime_diagnostic_snapshot()
    assert snapshot["observation_terms/policy/base_ang_vel"]["abs_max"] == 2.0
    assert snapshot["observation_terms/policy/projected_gravity"]["abs_max"] == 100.0
    assert snapshot["observation_terms/critic/height_scan"]["abs_max"] == 900.0


def test_amp_mlp_can_disable_all_amp_updates_and_keep_task_reward():
    from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPPPO

    with patch.dict("os.environ", {"GOGO_DISABLE_AMP": "1"}, clear=False):
        algorithm, obs = _make_amp_algorithm()

    assert algorithm.amp_enabled is False
    algorithm.act(obs)
    algorithm.process_env_step(obs, torch.full((4,), 3.0), torch.zeros(4), {})
    assert torch.allclose(algorithm.storage.rewards[0, :, 0], torch.full((4,), 3.0))
    assert len(algorithm.amp_replay) == 0


def test_reference_base_height_l1_uses_finite_terrain_mean():
    if __import__("importlib.util").util.find_spec("omni") is None:
        pytest.skip("requires the Isaac Sim omni runtime")
    from types import SimpleNamespace

    from isaaclab_ext.a1_locomotion.mdp import reference_base_height_l1
    from isaaclab.managers import SceneEntityCfg

    env = SimpleNamespace(
        scene={
            "robot": SimpleNamespace(
                data=SimpleNamespace(root_pos_w=torch.tensor([[0.0, 0.0, 0.45], [0.0, 0.0, 0.50]]))
            ),
            "height_scanner": SimpleNamespace(
                data=SimpleNamespace(
                    ray_hits_w=torch.tensor(
                        [
                            [[0.0, 0.0, 0.00], [0.0, 0.0, 0.10], [0.0, 0.0, float("inf")]],
                            [[0.0, 0.0, float("inf")], [0.0, 0.0, float("inf")], [0.0, 0.0, float("inf")]],
                        ]
                    )
                )
            ),
        }
    )

    result = reference_base_height_l1(
        env,
        target_height=0.35,
        asset_cfg=SceneEntityCfg("robot"),
        sensor_cfg=SceneEntityCfg("height_scanner"),
    )

    assert torch.allclose(result, torch.tensor([0.05, 0.15]).square())


def test_new_flat_task_registration_is_additive():
    registration = (REPO_ROOT / "isaaclab_ext/a1_locomotion/__init__.py").read_text(encoding="utf-8")
    assert 'id="Gogo-A1-PACE-DreamWaQ-AMP-Flat-v0"' in registration
    assert 'id="Gogo-A1-PACE-AMP-MLP-Flat-v0"' in registration
    assert 'class_name == \\"AMPMLPOnPolicyRunner\\"' in (
        REPO_ROOT / "training/isaaclab_train.py"
    ).read_text(encoding="utf-8")
