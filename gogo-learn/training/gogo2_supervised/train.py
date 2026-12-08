"""Fit and validate an Actor with the existing phase-free GoGoBot observations."""

import argparse
import hashlib
import json
from recovery_data import collect_recovery
from focus_data import collect_focus
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--origin", type=Path, required=True)
parser.add_argument("--train-epochs", type=int, default=40)
parser.add_argument("--seed", type=int, default=8137)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.train_epochs < 1:
    parser.error("--train-epochs must be positive")
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    import torch
    from tensordict import TensorDict
    from torch.utils.tensorboard import SummaryWriter
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from gogo_learn.dreamwaq.runner import DreamWaQOnPolicyRunner
    from gogo_learn.gogo2.supervised_dreamwaq import (
        SUPERVISED_TASK, load_reference,
    )
    from isaaclab_ext.gogo2_locomotion.env_cfg import Gogo2SupervisedFlatEnvCfg, Gogo2SupervisedRunnerCfg

    total_updates = 0
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    cfg = Gogo2SupervisedFlatEnvCfg()
    cfg.seed = args.seed
    cfg.episode_length_s = 40.0
    cfg.sim.device = args.device

    cfg.scene.num_envs = 192
    cmd = cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.resampling_time_range = (1000.0, 1000.0)
    cfg.events.physics_material.params.update(static_friction_range=(0.8, 0.8),
                                              dynamic_friction_range=(0.6, 0.6), restitution_range=(0.0, 0.0))
    assert not cfg.observations.policy.enable_corruption
    for event in ("push_robot", "add_base_mass", "base_com", "base_external_force_torque"):
        assert getattr(cfg.events, event) is None
    agent = Gogo2SupervisedRunnerCfg()
    agent.device = args.device
    env = RslRlVecEnvWrapper(gym.make(SUPERVISED_TASK, cfg=cfg), clip_actions=agent.clip_actions)
    try:
        runner = DreamWaQOnPolicyRunner(env, agent.to_dict(), log_dir=str(args.output), device=args.device)
        algorithm = runner.alg
        policy = algorithm.policy
        history_key = policy.history_obs_group
        origin = args.origin
        checkpoint = torch.load(origin, map_location="cpu", weights_only=True)
        policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if policy.actor_conditioning_group is not None or "gait_command" in env.get_observations():
            raise RuntimeError("Phase-free observation contract violated")
        reference = load_reference(args.reference, args.device)
        reference_hash = hashlib.sha256(args.reference.read_bytes()).hexdigest()
        print(f"PHASE_FREE_READY task={SUPERVISED_TASK} device={args.device} envs={env.num_envs} "
              f"frames={policy.source_history_length} frame_dim={policy.current_obs_dim} "
              f"actor_conditioning_group={policy.actor_conditioning_group} origin={origin} reference_sha256={reference_hash}",
              flush=True)
        with SummaryWriter(str(args.output), flush_secs=4) as writer:
            train, train_counts = collect_recovery(env, policy, reference, 1600, args.seed, "perturbed")
            print(f"PHASE_FREE_TRAIN collection={train_counts}", flush=True)
            valid, valid_counts = collect_recovery(env, policy, reference, 800, args.seed + 919, "validation")
            print(f"PHASE_FREE_VALID collection={valid_counts}", flush=True)
            policy.eval()
            focus, focus_counts = collect_focus(env, policy, reference, 1200, args.seed + 31, True)
            print(f"PHASE_FREE_FOCUS collection={focus_counts}", flush=True)
            focus_valid, focus_valid_counts = collect_focus(env, policy, reference, 400, args.seed + 2011, False)
            optimizer = torch.optim.Adam([
                {"params": policy.actor.actor_core.parameters(), "lr": 8e-5},
                {"params": policy.cenet.parameters(), "lr": algorithm.cenet_learning_rate * 0.25},
            ])
            scale = float(env.unwrapped.action_manager.get_term("joint_pos")._scale) * (180.0 / torch.pi)

            def observation(values, index):
                return TensorDict({history_key: values[index]}, batch_size=[len(index)])

            @torch.no_grad()
            def validation_rmse(data):
                numerator = torch.zeros((), device=args.device)
                for index in torch.arange(len(data["action"]), device=args.device).split(2048):
                    prediction = policy.act_inference(observation(data["obs"], index))
                    numerator += (prediction - data["action"][index]).square().sum()
                return float((numerator / data["action"].numel()).sqrt()) * scale

            info = {
                "stage": "supervised", "actor_conditioning_group": None, "phase_observation_dims": 0,
                "reference_sha256": reference_hash, "transitions": len(train["action"]),
                "validation_transitions": len(valid["action"]), "command_counts": train_counts,
                "validation_command_counts": valid_counts, "train_seed": args.seed, "validation_seed": args.seed + 919,
                "actor_lr": 8e-5, "cenet_lr": algorithm.cenet_learning_rate * 0.25,
                "focused_training": focus_counts, "focused_validation": focus_valid_counts,
                "broad_rows_per_batch": 1331, "focused_rows_per_batch": 717,
                "training_steps_per_env": 1600, "validation_steps_per_env": 800, "batch_size": 2048, "origin": str(origin),
            }
            baseline = validation_rmse(valid)
            focus_baseline = validation_rmse(focus_valid)
            writer.add_scalar("Validation/target_rmse_deg", baseline, 0)
            writer.add_scalar("Validation/start_target_rmse_deg", focus_baseline, 0)
            writer.flush()
            epochs = args.train_epochs
            measurements = []
            fit_rng = torch.Generator(device=args.device).manual_seed(args.seed + 200000)
            n_broad, n_focus = info["broad_rows_per_batch"], info["focused_rows_per_batch"]
            num_batches = len(train["action"]) // n_broad
            if num_batches * n_focus > len(focus["action"]):
                raise RuntimeError("Too few focus rollouts for one full epoch")
            policy.train()
            for epoch in range(1, epochs + 1):
                torch.manual_seed(args.seed + 300000 + epoch)
                broad_ids = torch.randperm(len(train["action"]), device=args.device, generator=fit_rng)
                focus_ids = torch.randperm(len(focus["action"]), device=args.device, generator=fit_rng)
                losses = torch.zeros(2, device=args.device)
                for batch_index in range(num_batches):
                    broad_idx = broad_ids[batch_index * n_broad:(batch_index + 1) * n_broad]
                    focus_idx = focus_ids[batch_index * n_focus:(batch_index + 1) * n_focus]

                    def batch(key):
                        return torch.cat((train[key][broad_idx], focus[key][focus_idx]))

                    current, next_state = batch("obs"), batch("next_obs")
                    obs = TensorDict({history_key: current}, batch_size=[len(current)])
                    next_obs = TensorDict({history_key: next_state}, batch_size=[len(next_state)])
                    prediction = policy.act_inference(obs)
                    actor_loss = torch.nn.functional.mse_loss(prediction, batch("action"))
                    parts = policy.cenet_loss(obs, batch("velocity"), next_obs=next_obs,
                                             beta=algorithm.cenet_kl_beta)
                    cenet_loss = (algorithm.cenet_estimation_coef * parts["estimation"]
                                  + algorithm.cenet_reconstruction_coef * parts["reconstruction"]
                                  + algorithm.cenet_kl_beta * parts["kl"])
                    optimizer.zero_grad(set_to_none=True)
                    (actor_loss + cenet_loss).backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    total_updates += 1
                    losses += torch.stack((actor_loss.detach(), cenet_loss.detach()))
                actor_mse, cenet_value = (losses / num_batches).tolist()
                writer.add_scalar("Supervised/actor_mse", actor_mse, epoch)
                writer.add_scalar("Supervised/cenet_loss", cenet_value, epoch)
                if epoch in (1, epochs) or epoch % 10 == 0:
                    rmse = validation_rmse(valid)
                    start_rmse = validation_rmse(focus_valid)
                    writer.add_scalar("Validation/target_rmse_deg", rmse, epoch)
                    writer.add_scalar("Validation/start_target_rmse_deg", start_rmse, epoch)
                    measurements.append({"epoch": epoch, "actor_mse": actor_mse, "val_rmse_deg": rmse, "start_rmse_deg": start_rmse})
                    print(f"PHASE_FREE_EPOCH {epoch}/{epochs} actor_mse={actor_mse:.7f} val_rmse_deg={rmse:.4f} start_rmse_deg={start_rmse:.4f}",
                          flush=True)
                if epoch in (5, 10, 20, 30, 40, epochs):
                    checkpoint = args.output / f"model_{epoch}.pt"
                    temporary = checkpoint.with_suffix(".tmp")
                    runner.save(str(temporary), infos={**info, "epochs": epoch})
                    temporary.replace(checkpoint)
                    writer.flush()
                    print(f"PHASE_FREE_SAVED {checkpoint}", flush=True)
            report = {**info, "epochs": epochs, "initial_val_rmse_deg": baseline, "measurements": measurements, "initial_start_val_rmse_deg": focus_baseline}
            report["optimizer_updates"] = total_updates
            (args.output / "fit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"PHASE_FREE_TRAIN_COMPLETE epochs={epochs}", flush=True)
    finally:
        env.close()


try:
    main()
finally:
    app.close()
