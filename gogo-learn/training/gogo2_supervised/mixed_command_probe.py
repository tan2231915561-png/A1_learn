"""Measure combined velocity commands using the saved supervised policies."""

import argparse
import itertools
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--origin", type=Path, required=True)
parser.add_argument("--epochs", type=int, nargs="+", default=[10, 20, 40])
parser.add_argument("--unequal", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def run():
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history
    from gogo_learn.dreamwaq.model import DreamWaQActorCritic
    from gogo_learn.gogo2.supervised_dreamwaq import SUPERVISED_TASK, load_reference, targets_to_actions
    from isaaclab_ext.gogo2_locomotion.env_cfg import Gogo2SupervisedFlatEnvCfg, Gogo2SupervisedRunnerCfg

    device = args.device
    output = args.output
    reference = load_reference(args.reference, device)
    previous = args.origin
    paths = [previous, *[output / f"model_{epoch}.pt" for epoch in args.epochs]]
    names = ["table", "baseline", *[path.stem for path in paths[1:]]]
    levels = (.45, .75, .95)
    families = ((0, 1), (0, 2), (1, 2), (0, 1, 2))
    cases = [(level, axes, signs) for level in levels for axes in families
             for signs in itertools.product((1, -1), repeat=len(axes))]
    repeats = 2
    lanes = len(cases) * repeats
    cfg = Gogo2SupervisedFlatEnvCfg()
    cfg.seed = 2027
    cfg.episode_length_s = 20.0
    cfg.scene.num_envs = len(names) * lanes
    cfg.scene.env_spacing = 1.5
    cfg.sim.device = device
    sampler = cfg.commands.base_velocity
    sampler.ranges.lin_vel_x = sampler.ranges.lin_vel_y = sampler.ranges.ang_vel_z = (0., 0.)
    sampler.resampling_time_range = (1000., 1000.)
    cfg.events.physics_material.params.update(static_friction_range=(.8, .8),
                                              dynamic_friction_range=(.6, .6),
                                              restitution_range=(0., 0.))
    agent = Gogo2SupervisedRunnerCfg()
    snapshots = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    for snapshot, path in zip(snapshots, paths):
        apply_checkpoint_history(snapshot, path, cfg, agent.policy)
    env = RslRlVecEnvWrapper(gym.make(SUPERVISED_TASK, cfg=cfg), clip_actions=agent.clip_actions)
    try:
        obs, _ = env.reset()
        base = env.unwrapped
        term = base.command_manager.get_term("base_velocity")
        joint = base.action_manager.get_term("joint_pos")
        robot = base.scene["robot"]
        policy_cfg = agent.policy.to_dict()
        policy_cfg.pop("class_name")
        actors = []
        for snapshot in snapshots:
            actor = DreamWaQActorCritic(obs[:lanes], agent.obs_groups, env.num_actions, **policy_cfg)
            actor.to(device).eval()
            actor.load_state_dict(snapshot["model_state_dict"], strict=True)
            actors.append(actor)

        target = torch.zeros(len(cases), 3, device=device)
        first = torch.zeros_like(target)
        for row, (level, axes, signs) in enumerate(cases):
            if args.unequal:
                weights = [.34, .66] if len(axes) == 2 else [.20, .30, .50]
                position = sum(sign < 0 for sign in signs) + levels.index(level)
                position %= len(weights)
                weights = weights[position:] + weights[:position]
            else:
                weights = [1.0 / len(axes)] * len(axes)
            for axis, sign, weight in zip(axes, signs, weights):
                target[row, axis] = level * sign * weight
            first[row, axes[0]] = target[row, axes[0]]
        target = target * reference.caps
        first = first * reference.caps
        mixed = target.repeat_interleave(repeats, 0).repeat(len(names), 1)
        single = first.repeat_interleave(repeats, 0).repeat(len(names), 1)
        stopped = torch.zeros_like(mixed)
        phase = torch.zeros(lanes, device=device)
        scale, offset = joint._scale, joint._offset
        if isinstance(scale, torch.Tensor) and scale.ndim > 1:
            scale = scale[:lanes]
        if isinstance(offset, torch.Tensor) and offset.ndim > 1:
            offset = offset[:lanes]
        steady, tilt, stop, released = [], [], [], []
        resets = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        dt = base.step_dt
        with torch.inference_mode():
            for step in range(round((14 if args.unequal else 12) / dt)):
                time = step * dt
                current = term.command[:lanes]
                phase.masked_fill_(current.eq(0).all(1), 0.)
                sample = reference.sample(current, phase)
                action = [targets_to_actions(sample["q"], offset, scale)]
                for group, actor in enumerate(actors, 1):
                    action.append(actor.act_inference(obs[group * lanes:(group + 1) * lanes]))
                if 3. <= time < 10.:
                    request = mixed
                elif 1. <= time < 3. or (args.unequal and 10. <= time < 12.):
                    request = single
                else:
                    request = stopped
                term.vel_command_b.copy_(request)
                term.is_standing_env.zero_()
                obs, _, done, _ = env.step(torch.cat(action))
                phase.add_(sample["frequency"] * dt).remainder_(1.)
                phase.masked_fill_(done[:lanes].bool(), 0.)
                resets += done.long()
                if 6. <= time < 10.:
                    steady.append(torch.cat((robot.data.root_lin_vel_b[:, :2], robot.data.root_ang_vel_b[:, 2:3]), dim=1))
                    tilt.append(torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1., 1.))))
                if args.unequal and 11. <= time < 12.:
                    released.append(torch.cat((robot.data.root_lin_vel_b[:, :2],
                                               robot.data.root_ang_vel_b[:, 2:3]), dim=1))
                if time >= (13. if args.unequal else 11.):
                    stop.append(robot.data.root_lin_vel_b[:, :2].norm(dim=1))

        measured = torch.stack(steady).mean(0).reshape(len(names), len(cases), repeats, 3)
        tilt = torch.stack(tilt).reshape(-1, len(names), len(cases), repeats)
        stop = torch.stack(stop).reshape(-1, len(names), len(cases), repeats)
        resets = resets.reshape(len(names), len(cases), repeats)
        after_release = (torch.stack(released).mean(0).reshape(len(names), len(cases), repeats, 3)
                         if released else None)
        report = {}
        for group, name in enumerate(names):
            data = measured[group]
            mask = target.ne(0)
            numerator = (data - target[:, None]).abs()
            error = (numerator / torch.where(mask, target.abs(), 1.)[:, None]).masked_fill(~mask[:, None], 0.)
            all_correct = ((data.mean(1) * target > 0) | ~mask).all(1)
            rows = []
            for family in families:
                ids = [i for i, case in enumerate(cases) if case[1] == family]
                rows.append({"axes": ["vx", "vy", "yaw"][family[0]] + "+" + "+".join(
                    ["vx", "vy", "yaw"][axis] for axis in family[1:]),
                    "mean_relative_error_pct": float(error[ids].sum() / (len(ids) * repeats * len(family)) * 100),
                    "correct_sign_all_axes": int(all_correct[ids].sum()), "cases": len(ids)})
            example_idx = cases.index((.75, (0, 2), (1, 1)))
            report[name] = {
                "mean_relative_error_pct": float(error.sum() / (mask.sum() * repeats) * 100),
                "correct_sign_all_axes": int(all_correct.sum()),
                "cases": len(cases), "resets": int(resets[group].sum()),
                "tilt_p95_deg": float(torch.quantile(tilt[:, group].flatten(), .95)),
                "stop_xy_m_s": float(stop[:, group].mean()), "families": rows,
                "example_target": target[example_idx].tolist(),
                "example_measured": data[example_idx].mean(0).tolist(),
            }
            if after_release is not None:
                released_axes = mask & first.eq(0)
                remaining = after_release[group] / reference.caps
                report[name]["dropped_axis_residual_pct_of_cap"] = float(
                    remaining.abs().masked_select(released_axes[:, None].expand_as(remaining)).mean() * 100
                )
            print("MIXED_RESULT", name, json.dumps(report[name]), flush=True)
        suffix = "unequal" if args.unequal else "equal"
        (output / f"mixed_command_{suffix}.json").write_text(json.dumps({
            "levels_as_fraction_of_combined_budget": levels, "repeats": repeats, "measured_window_s": [6, 10],
            "schedule": ("stand 0–1, single 1–3, mixed 3–10, single 10–12, stop 12–14"
                         if args.unequal else "stand 0–1, single 1–3, mixed 3–10, stop 10–12"),
            "checkpoints": dict(zip(names[1:], map(str, paths))), "results": report,
        }, indent=2), encoding="utf-8")
    finally:
        env.close()


try:
    run()
finally:
    app.close()
