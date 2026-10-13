from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class AmpDeploymentContractTest(unittest.TestCase):
    def test_gui_directly_loads_combined_dreamwaq_policy(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_dreamwaq_teleop_follow.py").read_text(encoding="utf-8")
        self.assertIn(
            'agent_cfg.class_name in {"DreamWaQOnPolicyRunner", "DreamWaQAMPOnPolicyRunner"}',
            source,
        )
        self.assertIn("DreamWaQActorCritic(", source)
        self.assertIn('loaded_dreamwaq.get("model_state_dict")', source)
        self.assertIn("policy_nn.load_state_dict(state_dict, strict=True)", source)
        self.assertIn("policy = policy_nn.act_inference", source)

    def test_gui_keeps_generic_runner_fallback_without_loading_optimizer(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_dreamwaq_teleop_follow.py").read_text(encoding="utf-8")
        self.assertIn("runner.load(str(checkpoint), load_optimizer=False)", source)

    def test_gui_has_a_dedicated_runner_for_amp_mlp_checkpoints(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_dreamwaq_teleop_follow.py").read_text(encoding="utf-8")
        self.assertIn('agent_cfg.class_name == "AMPMLPOnPolicyRunner"', source)
        self.assertIn("from gogo_learn.amp_mlp.amp_rsl_rl import AMPMLPOnPolicyRunner", source)
        self.assertIn("runner = AMPMLPOnPolicyRunner(", source)

    def test_amp_style_probe_has_opt_in_discriminator_overrides(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_train.py").read_text(encoding="utf-8")
        self.assertIn("GOGO_AMP_DISCRIMINATOR_HIDDEN_DIMS", source)
        self.assertIn("GOGO_AMP_INSTANCE_NOISE_STD", source)

    def test_amp_task_reward_lerp_has_opt_in_override(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_train.py").read_text(encoding="utf-8")
        self.assertIn("GOGO_AMP_TASK_REWARD_LERP", source)
        self.assertIn("amp_task_reward_lerp", source)

    def test_explicit_resume_path_enters_checkpoint_loading_branch(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_train.py").read_text(encoding="utf-8")
        self.assertIn('GOGO_RESUME_PATH', source)
        self.assertIn('or os.environ.get(\\"GOGO_RESUME_PATH\\")', source)

    def test_amp_loader_can_reset_discriminator_for_architecture_probe(self) -> None:
        source = (REPO_ROOT / "gogo_learn/dreamwaq/amp_rsl_rl.py").read_text(encoding="utf-8")
        self.assertIn("GOGO_AMP_RESET_DISCRIMINATOR", source)
        self.assertIn("reset_discriminator", source)

    def test_flat_expert_reset_contract_recomputes_height_and_checks_support(self) -> None:
        from gogo_learn.dreamwaq.amp_reset import (
            ExpertResetFrame,
            check_flat_foot_support,
            recenter_flat_root_position,
            recompute_flat_root_height,
            validate_expert_reset_frame,
        )
        import numpy as np

        frame = ExpertResetFrame(
            joint_pos=np.zeros(12),
            joint_vel=np.zeros(12),
            root_pos=np.array([0.0, 0.0, 0.32]),
            root_quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            base_lin_vel=np.zeros(3),
            base_ang_vel=np.zeros(3),
            foot_pos_body=np.array(
                [[0.2, 0.1, -0.29], [0.2, -0.1, -0.29], [-0.2, 0.1, -0.29], [-0.2, -0.1, -0.29]]
            ),
            foot_contact=np.array([True, True, False, False]),
        )
        checked = validate_expert_reset_frame(frame)
        adapted = recompute_flat_root_height(checked.root_pos, terrain_height=0.0)
        self.assertAlmostEqual(float(adapted[2]), 0.32, places=6)
        self.assertTrue(check_flat_foot_support(adapted, checked.foot_pos_body, checked.foot_contact))
        centered = recenter_flat_root_position(np.array([7.0, -3.0, 0.32]))
        self.assertEqual(centered[:2].tolist(), [0.0, 0.0])
        self.assertAlmostEqual(float(centered[2]), 0.32, places=6)

    def test_flat_amp_task_enables_expert_initialization_only_on_flat_training(self) -> None:
        env_source = (REPO_ROOT / "isaaclab_ext/a1_locomotion/envs.py").read_text(encoding="utf-8")
        cfg_source = (REPO_ROOT / "isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py").read_text(encoding="utf-8")
        self.assertIn("_apply_flat_expert_reset", env_source)
        self.assertIn("check_flat_foot_support", env_source)
        self.assertIn("self.amp_expert_state_initialization = True", cfg_source)
        self.assertIn("self.amp_expert_state_initialization = False", cfg_source)

    def test_expert_reset_probability_selector_supports_reference_mix(self) -> None:
        import torch

        from gogo_learn.dreamwaq.amp_reset import sample_expert_reset_env_ids

        env_ids = torch.arange(1000, dtype=torch.long)
        self.assertEqual(sample_expert_reset_env_ids(env_ids, 0.0).numel(), 0)
        self.assertEqual(sample_expert_reset_env_ids(env_ids, 1.0).tolist(), env_ids.tolist())
        generator = torch.Generator(device="cpu").manual_seed(42)
        selected = sample_expert_reset_env_ids(env_ids, 0.85, generator=generator)
        self.assertGreaterEqual(selected.numel(), 800)
        self.assertLessEqual(selected.numel(), 900)

    def test_reference_parity_enables_eighty_five_percent_expert_reset(self) -> None:
        cfg_source = (REPO_ROOT / "isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py").read_text(encoding="utf-8")
        self.assertIn("self.amp_expert_state_initialization = True", cfg_source)
        self.assertIn("self.amp_expert_state_initialization_prob = 0.85", cfg_source)

    def test_continuation_amp_starts_with_amp_dominant_reward_mix(self) -> None:
        source = (REPO_ROOT / "isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py").read_text(encoding="utf-8")
        self.assertIn("amp_task_reward_lerp=0.1", source)
        self.assertIn("self.algorithm.amp_task_reward_lerp = 0.1", source)

    def test_evaluator_loads_policy_without_training_optimizer_or_amp_data(self) -> None:
        source = (REPO_ROOT / "training/evaluate_dreamwaq_locomotion.py").read_text(encoding="utf-8")
        self.assertIn("runner.load(args.checkpoint, load_optimizer=False)", source)

    def test_amp_play_registration_uses_plain_dreamwaq_runner(self) -> None:
        registration = (REPO_ROOT / "isaaclab_ext/a1_locomotion/__init__.py").read_text(encoding="utf-8")
        amp_play_block = registration.split('id="Gogo-A1-PACE-DreamWaQ-AMP-Play-v0"', 1)[1].split("gym.register(", 1)[0]
        self.assertIn("GogoA1PaceDreamWaQAMPContinuationPlayRunnerCfg", amp_play_block)

    def test_generic_play_launcher_supports_custom_dreamwaq_runners(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_play.py").read_text(encoding="utf-8")
        self.assertIn('agent_cfg.class_name in {\\"DreamWaQOnPolicyRunner\\", \\"DreamWaQAMPOnPolicyRunner\\"}', source)
        self.assertIn('DreamWaQActorCritic', source)
        self.assertIn('runner.load(resume_path, load_optimizer=False)', source)

    def test_gui_auto_selects_amp_play_for_amp_checkpoint_paths(self) -> None:
        source = (REPO_ROOT / "training/isaaclab_dreamwaq_teleop_follow.py").read_text(encoding="utf-8")
        self.assertIn("gogo_a1_pace_dreamwaq_amp_continuation_v0", source)
        self.assertIn("gogo_a1_pace_dreamwaq_amp_v0", source)
        self.assertIn("Gogo-A1-PACE-DreamWaQ-AMP-Play-v0", source)
        self.assertIn("Gogo-A1-PACE-DreamWaQ-AMP-Reference-Play-v0", source)

    def test_runtime_latest_resolves_amp_experiment_for_amp_tasks(self) -> None:
        source = (REPO_ROOT / "runtime_control.ps1").read_text(encoding="utf-8")
        self.assertIn("$AmpExperimentRoot", source)
        self.assertIn("Resolve-LatestAmpCheckpoint", source)
        self.assertIn("if ($Task -match 'AMP')", source)

    def test_explicit_checkpoint_is_not_overridden_by_task_default(self) -> None:
        source = (REPO_ROOT / "runtime_control.ps1").read_text(encoding="utf-8")
        resolver = source.split("function Resolve-RequestedCheckpoint", 1)[1].split("function Get-ProcessTree", 1)[0]
        self.assertGreater(resolver.rfind("return [IO.Path]::GetFullPath($Requested)"), resolver.rfind("if ($Task -match 'AMP')"))

    def test_amp_gui_launcher_is_repository_relative(self) -> None:
        source = (REPO_ROOT.parent / "run_latest_dreamwaq_amp_gui.cmd").read_text(encoding="utf-8")
        self.assertIn("Gogo-A1-PACE-DreamWaQ-AMP-Play-v0", source)
        self.assertIn("latest-amp", source)
        self.assertNotIn("C:\\Users\\", source)



    def test_amp_reward_does_not_implicit_multiply_dt(self) -> None:
        from gogo_learn.dreamwaq.amp_style import amp_reward_from_logits
        import torch
        logits = torch.tensor([1.0, 0.0, -1.0])
        result = amp_reward_from_logits(logits, amp_reward_coef=2.0)
        self.assertTrue(torch.allclose(result, torch.tensor([2.0, 1.5, 0.0])))

    def test_amp_dataset_sample_matching_by_style_id(self) -> None:
        from gogo_learn.dreamwaq.amp_style import AMPExpertDataset, STYLE_TO_ID
        import tempfile, json, numpy as np, torch
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state = np.random.randn(10, 31).astype(np.float32)
            np.savez(tmp_path / "motion.npz", amp_state=state)
            sid = STYLE_TO_ID["forward_slow"]
            manifest = {"schema": "gogo_a1_pace_amp/v2", "amp_state_dim": 31, "styles": {"forward_slow": ["motion.npz"]}}
            (tmp_path / "manifest.json").write_text(json.dumps(manifest))
            dataset = AMPExpertDataset(str(tmp_path / "manifest.json"), device="cpu")
            style_ids = torch.full((8,), sid, dtype=torch.long)
            s, s_next = dataset.sample_matching(style_ids)
            self.assertEqual(s.shape, (8, 31))
            self.assertTrue(torch.isfinite(s).all())

    def test_amp_feature_ablation_works_for_31d(self) -> None:
        from gogo_learn.dreamwaq.amp_rsl_rl import apply_amp_feature_ablation
        import torch
        state = torch.ones(2, 31)
        ablated = apply_amp_feature_ablation(state, "no_base_lin_vel")
        self.assertTrue(torch.all(ablated[:, 12:15] == 0.0))
        self.assertTrue(torch.all(ablated[:, :12] == 1.0))
    def test_expert_reset_maps_diagonal_lateral_commands_to_mixed_styles(self) -> None:
        source = (REPO_ROOT / "isaaclab_ext/a1_locomotion/mdp.py").read_text(encoding="utf-8")
        self.assertIn("torch.abs(y) >= 0.08", source)

if __name__ == "__main__":
    unittest.main()


