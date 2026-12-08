"""Fit DreamWaQ on physical GoGoBot rollouts from a six-direction reference."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from tensordict import TensorDict

from .asset_contract import JOINT_ORDER
from .continuous_reference import GaitReference
from .gait_clock import REFERENCE_FREQUENCY_HZ

REFERENCE_CAPS = (0.12, 0.048, 0.50)
BASE_HEIGHT_M = 0.10
ROBOT_RESET_HEIGHT_M = 0.11
SUPERVISED_TASK = "Gogo2-DreamWaQ-Supervised-Flat-v0"
PHASE_TASK = "Gogo2-DreamWaQ-Supervised-Phase-Flat-v0"
ZERO_PHASE_TASK = "Gogo2-DreamWaQ-Supervised-ZeroPhase-Flat-v0"
SUPERVISED_TASKS = (SUPERVISED_TASK, PHASE_TASK, ZERO_PHASE_TASK)


def load_reference(path: Path, device: str) -> GaitReference:
    reference = GaitReference(path, device=device)
    if reference.format_version != 2 or tuple(reference.joint_order) != tuple(JOINT_ORDER):
        raise ValueError("Expected the GoGoBot v2 reference in runtime joint order")
    if not torch.allclose(reference.caps, reference.caps.new_tensor(REFERENCE_CAPS)):
        raise ValueError(f"Expected GoGoBot command caps {REFERENCE_CAPS}")
    if reference.frequency_range != REFERENCE_FREQUENCY_HZ:
        raise ValueError("Reference cadence differs from the GoGoBot runtime clock")
    return reference


def targets_to_actions(target: torch.Tensor, offset, scale) -> torch.Tensor:
    return (target - offset) / scale


@torch.no_grad()
def collect_teacher_transitions(env, policy, reference: GaitReference, steps: int):
    robot_env = env.unwrapped
    term = robot_env.action_manager.get_term("joint_pos")
    if tuple(term._joint_names) != tuple(reference.joint_order):
        raise ValueError("Reference joint order differs from the Isaac Lab action term")
    clip = term._clip[0]
    if ((reference.q_min < clip[:, 0]) | (reference.q_max > clip[:, 1])).any():
        raise ValueError("Reference joint range exceeds the GoGoBot action limits")
    if env.clip_actions is not None:
        endpoints = torch.stack([reference.q_min, reference.q_max])
        scale = term._scale[0] if isinstance(term._scale, torch.Tensor) else term._scale
        offset = term._offset[0] if isinstance(term._offset, torch.Tensor) else term._offset
        if (targets_to_actions(endpoints, offset, scale).abs() > env.clip_actions).any():
            raise ValueError("Reference exceeds the runner action clip")

    history_key = policy.history_obs_group
    obs, _ = env.reset()
    phase = torch.zeros(env.num_envs, device=robot_env.device)
    command_term = robot_env.command_manager.get_term("base_velocity")
    caps = reference.caps
    examples = {key: [] for key in ("obs", "next_obs", "velocity", "action", "done", "family")}
    conditioning_group = getattr(policy, "actor_conditioning_group", None)
    if conditioning_group is not None:
        examples["conditioning"] = []
    for _ in range(steps):
        command = command_term.command
        normalized = command / caps
        active = normalized != 0
        axis = normalized.abs().argmax(dim=-1)
        signed = normalized.gather(1, axis[:, None]).squeeze(1)
        family = torch.where(active.any(dim=-1), 1 + 2 * axis + (signed < 0).long(), 0)
        examples["family"].append(family)
        if conditioning_group is None:
            phase.masked_fill_(family == 0, 0.0)
            sample_phase = phase
        else:
            sample_phase = command_term.phase
            examples["conditioning"].append(obs[conditioning_group].clone())
        sample = reference.sample(command, sample_phase)
        action = targets_to_actions(sample["q"], term._offset, term._scale)
        examples["obs"].append(obs[history_key].clone())
        examples["velocity"].append(policy.get_critic_velocity_target(obs).clone())
        next_obs, _, done, _ = env.step(action)
        examples["next_obs"].append(next_obs[history_key].clone())
        examples["action"].append(action)
        examples["done"].append(done.to(torch.bool))
        if conditioning_group is None:
            phase.add_(sample["frequency"] * robot_env.step_dt).remainder_(1.0)
            phase.masked_fill_(done.to(torch.bool), 0.0)
        obs = next_obs

    batch = {key: torch.cat(values).to(reference.device) for key, values in examples.items()}
    valid = ~batch.pop("done")
    families = batch.pop("family")
    for value in batch.values():
        valid &= torch.isfinite(value).flatten(1).all(dim=1)
    command_counts = torch.bincount(families[valid], minlength=7)
    if (command_counts == 0).any():
        raise RuntimeError(f"Insufficient six-direction data. Command counts {command_counts.tolist()}")
    return {key: value[valid] for key, value in batch.items()}, command_counts.tolist()


def fit_supervised(runner, examples, epochs: int) -> list[tuple[float, float]]:
    algorithm = runner.alg
    policy = algorithm.policy
    policy.train()
    optimizer = torch.optim.Adam(
        [
            {"params": policy.actor.actor_core.parameters(), "lr": 3e-4},
            {"params": policy.cenet.parameters(), "lr": algorithm.cenet_learning_rate},
        ]
    )
    size = len(examples["action"])
    history_key = policy.history_obs_group
    conditioning_group = getattr(policy, "actor_conditioning_group", None)
    metrics = []
    for epoch in range(epochs):
        losses = torch.zeros(2, device=examples["action"].device)
        for index in torch.randperm(size, device=losses.device).split(1024):
            obs = TensorDict({history_key: examples["obs"][index]}, batch_size=[len(index)])
            next_obs = TensorDict({history_key: examples["next_obs"][index]}, batch_size=[len(index)])
            if conditioning_group is not None:
                obs[conditioning_group] = examples["conditioning"][index]
            action = policy.act_inference(obs)
            actor_loss = torch.nn.functional.mse_loss(action, examples["action"][index])
            cenet_losses = policy.cenet_loss(obs, examples["velocity"][index],
                                            next_obs=next_obs, beta=algorithm.cenet_kl_beta)
            cenet_loss = (algorithm.cenet_estimation_coef * cenet_losses["estimation"]
                          + algorithm.cenet_reconstruction_coef * cenet_losses["reconstruction"]
                          + cenet_losses["kl"] * algorithm.cenet_kl_beta)
            loss = actor_loss + cenet_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss in DreamWaQ supervised training")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses += torch.stack((actor_loss.detach(), cenet_loss.detach())) * len(index)
        actor_mse, cenet_loss_value = (losses / size).tolist()
        metrics.append((actor_mse, cenet_loss_value))
        print(f"[supervised] epoch {epoch + 1}/{epochs} actor_mse={actor_mse:.6f} cenet_loss={cenet_loss_value:.6f}",
              flush=True)
    return metrics


def pretrain_dreamwaq(runner, path: str, steps: int, epochs: int) -> None:
    from torch.utils.tensorboard import SummaryWriter

    if steps < 1 or epochs < 1:
        raise ValueError("Supervised steps and epochs must be positive")
    reference_path = Path(path)
    reference = load_reference(reference_path, str(runner.device))
    examples, counts = collect_teacher_transitions(runner.env, runner.alg.policy, reference, steps)
    print(f"[supervised] {len(examples['action'])} transitions, stand and signed-axis counts {counts}", flush=True)
    metrics = fit_supervised(runner, examples, epochs)
    with SummaryWriter(log_dir=runner.log_dir) as writer:
        for epoch, (actor_loss, cenet_loss) in enumerate(metrics, start=1):
            writer.add_scalar("Supervised/actor_mse", actor_loss, epoch)
            writer.add_scalar("Supervised/cenet_loss", cenet_loss, epoch)
    checkpoint = Path(runner.log_dir) / "supervised.pt"
    runner.save(str(checkpoint), infos={
        "stage": "supervised",
        "actor_conditioning_group": getattr(runner.alg.policy, "actor_conditioning_group", None),
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "transitions": len(examples["action"]),
        "command_counts": counts,
    })
    runner.env.reset()
    runner.schedule_critic_warmup()
    print(f"[supervised] Saved {checkpoint}", flush=True)
