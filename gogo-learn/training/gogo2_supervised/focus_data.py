"""Collect signed single-axis starts, stops and recovery for the continuation."""
import torch

from recovery_data import next_command
from gogo_learn.gogo2.supervised_dreamwaq import targets_to_actions


SPEED_EDGES = (.05, .125, .20, .30, .40, .55, .70, .85, 1.0)
BAND_SLOTS = (0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 7)


def focus_requests(lanes, cycle, caps, rng):
    directions = (lanes + cycle) % 6
    bands = lanes.new_tensor(BAND_SLOTS)[(lanes // 6 + cycle * 7) % len(BAND_SLOTS)]
    edges = caps.new_tensor(SPEED_EDGES)
    variation = torch.rand(len(lanes), generator=rng, device=caps.device)
    fraction = torch.lerp(edges[bands], edges[bands + 1], variation)
    fraction = torch.where((bands == 7) & (lanes % 4 == 0), 1.0, fraction)
    axis = directions // 2
    sign = 1 - 2 * (directions % 2)
    command = caps.new_zeros((len(lanes), 3))
    command.scatter_(1, axis[:, None], (caps[axis] * fraction * sign)[:, None])
    return directions, command, bands


@torch.no_grad()
def collect_focus(env, policy, reference, steps, seed, use_student):
    env.seed(seed)
    base = env.unwrapped
    robot = base.scene["robot"]
    command_term = base.command_manager.get_term("base_velocity")
    joint_term = base.action_manager.get_term("joint_pos")
    lanes = torch.arange(env.num_envs, device=reference.device)
    rng = torch.Generator(device=reference.device).manual_seed(seed)
    caps = reference.caps
    phase = caps.new_zeros(len(lanes))
    average_progress = phase.clone()
    restart_stall = phase.bool()
    raw_batches = {name: [] for name in ("obs", "next_obs", "action", "velocity")}
    flags = {name: [] for name in ("valid", "start", "restart", "student", "stall", "motion", "bucket", "reset")}
    obs, _ = env.reset()
    period = 200
    for step in range(steps):
        time = step % period
        cycle = step // period
        if time == 0:
            directions, target, bands = focus_requests(lanes, cycle, caps, rng)
            student_lanes = ((lanes // 6 + cycle) % 3 == 0) & use_student
            smooth_lanes = ((lanes // 6 + cycle) % 2 == 0)
        command = command_term.command.clone()
        motion = command.ne(0).any(1)
        phase.masked_fill_(~motion, 0.0)
        same_axis_progress = torch.cat((robot.data.root_lin_vel_b[:, :2],
                                        robot.data.root_ang_vel_b[:, 2:3]), dim=1)
        velocity_along_axis = (same_axis_progress * target.sign()).sum(1)
        average_progress.lerp_(velocity_along_axis, 0.075)
        if time in (20, 140):
            average_progress.zero_()
            restart_stall.zero_()
        if time in (59, 179):
            restart_stall = student_lanes & motion & (average_progress < target.abs().sum(1) * 0.15)
            phase.masked_fill_(restart_stall, 0.0)

        sample = reference.sample(command, phase)
        target_action = targets_to_actions(sample["q"], joint_term._offset, joint_term._scale)
        demand = target if (20 <= time < 112 or 140 <= time < 192) else torch.zeros_like(target)
        scheduled = torch.where(smooth_lanes[:, None],
                                next_command(command, demand, caps, base.step_dt), demand)
        command_term.vel_command_b.copy_(scheduled)
        command_term.is_standing_env.zero_()
        takeover = (student_lanes & motion) if (22 <= time < 59 or 142 <= time < 179) else torch.zeros_like(motion)
        if use_student and (22 <= time < 59 or 142 <= time < 179):
            predicted = policy.act_inference(obs)
            action = torch.where(takeover[:, None], predicted, target_action)
        else:
            action = target_action

        state = obs[policy.history_obs_group].clone()
        velocity = policy.get_critic_velocity_target(obs).clone()
        upright = robot.data.projected_gravity_b[:, 2] < -.94
        next_obs, _, done, _ = env.step(action)
        raw_batches["obs"].append(state)
        raw_batches["next_obs"].append(next_obs[policy.history_obs_group].clone())
        raw_batches["action"].append(target_action)
        raw_batches["velocity"].append(velocity)
        flags["valid"].append(~done.bool() & upright)
        flags["start"].append(motion & (21 <= time < 70))
        flags["restart"].append(motion & (141 <= time < 187))
        flags["student"].append(takeover)
        flags["stall"].append(motion & restart_stall & (59 <= time < 70 or 179 <= time < 188))
        flags["motion"].append(motion)
        flags["bucket"].append(bands * 6 + directions)
        flags["reset"].append(done)
        phase.add_(sample["frequency"] * base.step_dt).remainder_(1.0)
        phase.masked_fill_(done.bool(), 0.0)
        obs = next_obs

    batch = {key: torch.cat(values) for key, values in raw_batches.items()}
    stats = {key: torch.cat(values) for key, values in flags.items()}
    valid = stats["valid"]
    for value in batch.values():
        valid &= torch.isfinite(value).all(dim=1)
    start_buckets = torch.bincount(stats["bucket"][valid & stats["start"]], minlength=48).reshape(8, 6)
    if not start_buckets.all():
        raise RuntimeError(f"Missing focus start direction and speed: {start_buckets.tolist()}")
    summary = {name + "_rows": int((stats[name] & valid).sum())
               for name in ("start", "restart", "student", "stall", "motion")}
    summary.update(rows=int(valid.sum()), resets=int(stats["reset"].sum()), seed=seed,
                   start_rows_by_target_speed_and_direction=start_buckets.tolist())
    return {key: value[valid] for key, value in batch.items()}, summary
