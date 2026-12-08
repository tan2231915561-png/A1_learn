"""Small real-simulator acceptance test; no long training run or GUI."""
import os
from pathlib import Path

import pytest
import torch

os.environ.setdefault("A1_PACE_REPOSITORY_ROOT", str(Path(
    r"D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\snapshot\pace-sim2real")))
os.environ.setdefault("A1_PACE_FIT_MANIFEST", str(Path(os.environ["A1_PACE_REPOSITORY_ROOT"]) /
    "logs/pace/a1/26_08_13_14-55-03/a1_pace_fit_manifest.posthoc.json"))

from tests.pace_test_app import simulation_app  # noqa: E402,F401


def test_real_terrain_privileged_observations_and_ppo_update():
    # IsaacSim cannot reliably reconstruct two scenes in one process. Choose
    # one stage per pytest process rather than parametrizing scene creation.
    stage = os.environ.get("GOGO_PRIVILEGED_SMOKE_STAGE", "sampled")
    assert stage in {"critic_only", "sampled"}
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg
    import isaaclab_ext.a1_locomotion  # noqa: F401
    from isaaclab_ext.a1_locomotion.privileged_critic_env_cfg import PrivilegedRunnerCfg, SampledPrivilegedRunnerCfg
    from gogo_learn.dreamwaq.model import DreamWaQActorCritic
    from gogo_learn.dreamwaq.rsl_rl import DreamWaQPPO
    from training.isaaclab_train import _gogo_restore_migrated_checkpoint_contract, _gogo_verify_a1_motor_runtime

    root = Path(__file__).resolve().parents[1]
    checkpoint = Path(os.environ.get("GOGO_PRIVILEGED_SMOKE_CHECKPOINT",
        str(root / "outputs/migrations/2026-10-16_critic261" / stage / "model_38500.pt")))
    if not checkpoint.exists():
        pytest.skip("requires the explicit model_38500 migration artifacts")
    task = "Gogo-A1-PACE-DreamWaQ-AMP-Terrain-Privileged-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=4)
    cfg.scene.terrain.terrain_generator.num_rows = 4
    cfg.scene.terrain.terrain_generator.num_cols = 7
    cfg.scene.terrain.max_init_terrain_level = 1
    agent = SampledPrivilegedRunnerCfg() if stage == "sampled" else PrivilegedRunnerCfg()
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    _gogo_restore_migrated_checkpoint_contract(cfg, agent, checkpoint)
    env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
    try:
        _gogo_verify_a1_motor_runtime(env, task)
        obs = env.get_observations()
        assert obs["policy"].shape == (4, 270)
        assert obs["critic"].shape == (4, 261)
        assert obs["amp_state"].shape == (4, 31)
        assert obs["cenet_target"].shape == (4, 45)
        assert not cfg.amp_expert_state_initialization
        assert "dreamwaq_foot_clearance" in env.unwrapped.reward_manager.active_terms
        from pxr import PhysxSchema, Usd
        # Asset prim_path is a regex, not a literal USD path. Inspect the actual
        # first environment, including instance proxies inside the robot asset.
        robot_prim = env.unwrapped.sim.stage.GetPrimAtPath(env.unwrapped.scene.env_prim_paths[0])
        live_self_collision = [PhysxSchema.PhysxArticulationAPI(prim).GetEnabledSelfCollisionsAttr().Get()
                              for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies())
                              if prim.HasAPI(PhysxSchema.PhysxArticulationAPI)]
        assert live_self_collision and all(live_self_collision)
        command = env.unwrapped.command_manager.get_term("base_velocity")
        rough = command._labels() != command.terrain_names.index("flat")
        if rough.any():
            assert (command.time_left[rough] > cfg.episode_length_s - env.unwrapped.step_dt).all()
        assert torch.isfinite(obs["critic"]).all()
        robot = env.unwrapped.scene["robot"]
        actual_materials = robot.root_physx_view.get_material_properties().to(env.device)
        torch.testing.assert_close(obs["critic"][:, 235], actual_materials[..., 0].mean(dim=1))
        torch.testing.assert_close(obs["critic"][:, 236], actual_materials[..., 2].mean(dim=1))
        gains = obs["critic"][:, 237:]
        assert gains.min() >= 0.899 and gains.max() <= 1.101
        assert (gains - 1.0).abs().max() > 0.001
        for actuator in robot.actuators.values():
            ids = actuator.joint_indices
            torch.testing.assert_close(obs["critic"][:, 237:249][:, ids],
                actuator.stiffness / robot.data.default_joint_stiffness[:, ids])
            torch.testing.assert_close(obs["critic"][:, 249:261][:, ids],
                actuator.damping / robot.data.default_joint_damping[:, ids])
        policy_cfg = agent.policy.to_dict()
        policy_cfg.pop("class_name")
        policy = DreamWaQActorCritic(obs, agent.obs_groups, 12, **policy_cfg).to(env.device)
        policy.load_state_dict(saved["model_state_dict"], strict=True)
        alg = DreamWaQPPO(policy, device=env.device, adaboot=False,
                         num_learning_epochs=1, num_mini_batches=1)
        alg.init_storage("rl", 4, 8, obs, [12])
        critic_before = policy.critic.net[0].weight.detach().clone()
        for _ in range(8):
            with torch.no_grad():
                actions = alg.act(obs)
                assert torch.isfinite(actions).all()
                obs, rewards, dones, extras = env.step(actions)
                assert all(torch.isfinite(value).all() for value in obs.values())
                alg.process_env_step(obs, rewards, dones, extras)
        with torch.no_grad():
            alg.compute_returns(obs)
        losses = alg.update()
        assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
        assert not torch.equal(policy.critic.net[0].weight, critic_before)
        assert not torch.equal(policy.critic.net[0].weight[:, 235:], critic_before[:, 235:])
        assert all(torch.isfinite(value).all() for value in policy.state_dict().values())
        print("PRIVILEGED_RUNTIME", stage, {"critic": list(obs["critic"].shape),
              "gains_range": [float(gains.min()), float(gains.max())], "losses": losses})
    finally:
        env.close()
