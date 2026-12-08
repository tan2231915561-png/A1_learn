"""Compare saved phase-free Actors and direct table playback in closed loop."""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--origin", type=Path, required=True)
parser.add_argument("--jump", action="store_true")
parser.add_argument("--epochs", type=int, nargs="+", default=[10, 20, 40])
parser.add_argument("--seed", type=int, default=2027)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main():
    import gymnasium as gym
    from recovery_data import next_command
    import numpy as np
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from gogo_learn.dreamwaq.checkpoint import apply_checkpoint_history
    from gogo_learn.dreamwaq.model import DreamWaQActorCritic
    from gogo_learn.gogo2.supervised_dreamwaq import SUPERVISED_TASK, load_reference, targets_to_actions
    from isaaclab_ext.gogo2_locomotion.env_cfg import Gogo2SupervisedFlatEnvCfg, Gogo2SupervisedRunnerCfg

    output = args.output
    reference = load_reference(args.reference, args.device)
    origin = args.origin
    checkpoints = [origin] + [output / f"model_{epoch}.pt" for epoch in args.epochs]
    labels = ["table", "baseline", *[p.stem for p in checkpoints[1:]]]
    repeats = 2
    fractions = (.05, .10, .15, .22, .35, .50, .75, 1.00)
    cases = [(axis, fraction, sign) for axis in range(3) for fraction in fractions for sign in (1, -1)]
    group_size = len(cases) * repeats
    cfg = Gogo2SupervisedFlatEnvCfg()
    cfg.seed = args.seed
    cfg.episode_length_s = 30.0
    cfg.sim.device = args.device
    cfg.scene.num_envs = group_size * (1 + len(checkpoints))
    cfg.scene.env_spacing = 1.5
    sampler = cfg.commands.base_velocity
    sampler.ranges.lin_vel_x = sampler.ranges.lin_vel_y = sampler.ranges.ang_vel_z = (0.0, 0.0)
    sampler.resampling_time_range = (1000.0, 1000.0)
    cfg.events.physics_material.params.update(static_friction_range=(.8, .8),
                                              dynamic_friction_range=(.6, .6),
                                              restitution_range=(0., 0.))
    agent = Gogo2SupervisedRunnerCfg()
    loaded = [torch.load(path, map_location="cpu", weights_only=True) for path in checkpoints]
    for path, snapshot in zip(checkpoints, loaded):
        apply_checkpoint_history(snapshot, path, cfg, agent.policy)
    env = RslRlVecEnvWrapper(gym.make(SUPERVISED_TASK, cfg=cfg), clip_actions=agent.clip_actions)
    try:
        obs, _ = env.reset()
        base = env.unwrapped
        robot = base.scene["robot"]
        command = base.command_manager.get_term("base_velocity")
        action_term = base.action_manager.get_term("joint_pos")
        policy_cfg = agent.policy.to_dict()
        policy_cfg.pop("class_name")
        models = []
        for snapshot in loaded:
            model = DreamWaQActorCritic(obs[:group_size], agent.obs_groups, env.num_actions, **policy_cfg)
            model.to(args.device).eval()
            model.load_state_dict(snapshot["model_state_dict"], strict=True)
            models.append(model)

        targets = torch.zeros(len(cases), 3, device=args.device)
        for row, (axis, fraction, sign) in enumerate(cases):
            targets[row, axis] = reference.caps[axis] * fraction * sign
        template = targets.repeat_interleave(repeats, 0).repeat(1 + len(models), 1)
        phase = torch.zeros(group_size, device=args.device)
        scale = action_term._scale
        if isinstance(scale, torch.Tensor) and scale.ndim > 1:
            scale = scale[:group_size]
        offset = action_term._offset
        if isinstance(offset, torch.Tensor) and offset.ndim > 1:
            offset = offset[:group_size]

        dt = base.step_dt
        times = np.arange(round(19.0 / dt)) * dt
        velocity, gravity, resets, support = [], [], [], []
        sensor = base.scene["contact_forces"]
        feet, _ = sensor.find_bodies(["FL_foot", "RR_foot", "FR_foot", "RL_foot"], preserve_order=True)
        with torch.inference_mode():
            for time_s in times:
                # Actions use observations from the same physics step for both methods.
                current = command.command[:group_size].clone()
                phase.masked_fill_(current.eq(0).all(dim=1), 0.0)
                sample = reference.sample(current, phase)
                actions = [targets_to_actions(sample["q"], offset, scale)]
                for group, model in enumerate(models, start=1):
                    section = slice(group * group_size, (group + 1) * group_size)
                    actions.append(model.act_inference(obs[section]))
                sign = 0.0 if time_s < 1.0 or time_s >= 17.0 else (1.0 if time_s < 9.0 else -1.0)
                request = template * sign
                demand = request if args.jump else next_command(command.command, request, reference.caps, dt)
                command.vel_command_b.copy_(demand)
                command.is_standing_env.zero_()
                obs, _, done, _ = env.step(torch.cat(actions))
                phase.add_(sample["frequency"] * dt).remainder_(1.0)
                phase.masked_fill_(done[:group_size].bool(), 0.0)
                velocity.append(torch.cat((robot.data.root_lin_vel_b[:, :2], robot.data.root_ang_vel_b), dim=1))
                gravity.append(robot.data.projected_gravity_b[:, 2].clone())
                resets.append(done.bool().clone())
                contacts = sensor.data.net_forces_w_history[:, :, feet].norm(dim=-1).amax(dim=1) > .5
                diag_a = contacts[:, :2].all(dim=1) & ~contacts[:, 2:].any(dim=1)
                diag_b = contacts[:, 2:].all(dim=1) & ~contacts[:, :2].any(dim=1)
                support.append(diag_a.to(torch.int8) - diag_b.to(torch.int8))

        shape = (len(times), 1 + len(models), len(cases), repeats)
        velocity = torch.stack(velocity).cpu().numpy().reshape(*shape, 5)
        tilt = torch.rad2deg(torch.acos((-torch.stack(gravity)).clamp(-1., 1.))).cpu().numpy().reshape(shape)
        resets = torch.stack(resets).cpu().numpy().reshape(shape)
        support = torch.stack(support).cpu().numpy().reshape(shape)
        stop = times >= 18.0
        report = {}
        axis_names = ("vx", "vy", "yaw")
        moving_windows = ((times >= 5.0) & (times < 9.0), (times >= 13.0) & (times < 17.0))
        for group, label in enumerate(labels):
            measurements = {}
            for row, (axis, fraction, sign) in enumerate(cases):
                for direction, window in zip((sign, -sign), moving_windows):
                    key = (axis, fraction, direction)
                    column = (0, 1, 4)[axis]
                    measurements.setdefault(key, []).append(velocity[window, group, row, :, column])
            directions = []
            for (axis, fraction, sign), series in sorted(measurements.items()):
                target = float(reference.caps[axis]) * fraction * sign
                data = np.concatenate(series, axis=1)
                mean = float(data.mean())
                directions.append({
                    "axis": axis_names[axis], "fraction": fraction, "target": target, "measured": mean,
                    "signed_ratio": mean / target, "mean_speed_error_pct": abs(mean - target) / abs(target) * 100.0,
                })
            forward_index = cases.index((0, .50, 1))
            forward = velocity[:, group, forward_index, :, 0].mean(axis=1)

            def response_delay(start, sign):
                candidates = np.flatnonzero((times >= start) & (times < start + 4.0))
                for step in candidates[:-9]:
                    if (sign * forward[step:step + 10] > .012).all():
                        return float(times[step] - start)
                return None

            half_speed = [row for row in directions if row["fraction"] == .50]
            by_level = {}
            for level in fractions:
                items = [row for row in directions if row["fraction"] == level]
                by_level[str(level)] = {
                    "mean_error_pct": float(np.mean([row["mean_speed_error_pct"] for row in items])),
                    "worst_error_pct": float(max(row["mean_speed_error_pct"] for row in items)),
                    "within_30pct": sum(row["mean_speed_error_pct"] <= 30 for row in items),
                }
            moving = np.logical_or(*moving_windows)
            report[label] = {
                "correct_directions": sum(row["signed_ratio"] > 0 for row in directions),
                "directions": len(directions),
                "mean_speed_error_pct": float(np.mean([row["mean_speed_error_pct"] for row in directions])),
                "half_speed_error_pct": float(np.mean([row["mean_speed_error_pct"] for row in half_speed])),
                "moving_tilt_p95_deg": float(np.percentile(tilt[moving, group], 95)),
                "moving_roll_pitch_rate_rms_rad_s": float(np.sqrt(np.mean(np.square(velocity[moving, group, :, :, 2:4]).sum(-1)))),
                "forward_006_start_delay_s": response_delay(1.0, 1.0),
                "forward_006_reverse_delay_s": response_delay(9.0, -1.0),
                "half_diagonal_support_pct": float(np.mean(support[moving, group][:, [i for i, c in enumerate(cases) if c[1] == .50]] != 0) * 100),
                "half_diagonal_ratio": float(np.mean(support[moving, group][:, [i for i, c in enumerate(cases) if c[1] == .50]] > 0) /
                                             max(.001, np.mean(support[moving, group][:, [i for i, c in enumerate(cases) if c[1] == .50]] < 0))),
                "stop_xy_m_s": float(np.linalg.norm(velocity[stop, group, :, :, :2], axis=-1).mean()),
                "stop_yaw_rad_s": float(np.abs(velocity[stop, group, :, :, 4]).mean()),
                "resets": int(resets[:, group].sum()),
                "speed_levels": by_level,
                "fixed_commands": directions,
            }
        kind = "jump" if args.jump else "ramp"
        epochs = "_".join(str(epoch) for epoch in args.epochs)
        report_name = f"closed_loop_{kind}_{epochs}"
        (output / (report_name + ".json")).write_text(json.dumps({"dt_s": dt, "repeats": repeats, "eval_seed": args.seed,
                                                            "epochs": args.epochs, "mode": kind, "models": report},
                                                            indent=2), encoding="utf-8")
        np.savez_compressed(output / (report_name + ".npz"), time_s=times, velocity=velocity, tilt_deg=tilt,
                            resets=resets, support=support, models=list(report), cases=np.array(cases))
        for name, metrics in report.items():
            summary = {key: value for key, value in metrics.items() if key != "fixed_commands"}
            print(f"PHASE_FREE_CLOSED_LOOP {name} {json.dumps(summary)}", flush=True)
    finally:
        env.close()


try:
    main()
finally:
    app.close()
