"""Collect supervised targets while GoGoBot recovers from action deviations."""

import torch

from gogo_learn.gogo2.supervised_dreamwaq import targets_to_actions


def next_command(current, requested, caps, dt):
    distance = ((requested - current) / caps).abs().sum(dim=-1, keepdim=True)
    max_change = dt / 0.25
    return current + (requested - current) * (max_change / distance.clamp_min(max_change))


def recovery_action(target, error, mask, student, clip):
    perturbed = target + error if student is None else student
    return torch.where(mask[:, None], perturbed, target).clamp(-clip, clip)


def mixed_targets(family_mask, weights, signs, amplitude, caps):
    """Generate nonzero axis targets within the table's normalized L1 range."""
    shares = weights * family_mask
    shares = shares / shares.sum(dim=1, keepdim=True)
    return shares * signs * amplitude[:, None] * caps


@torch.no_grad()
def collect_recovery(env, policy, reference, steps, seed, mode):
    torch.manual_seed(seed)
    env.seed(seed)
    base = env.unwrapped
    robot = base.scene["robot"]
    command_term = base.command_manager.get_term("base_velocity")
    joint_term = base.action_manager.get_term("joint_pos")
    device = reference.device
    count = env.num_envs
    dt = base.step_dt
    clip = env.clip_actions
    student_collection = mode == "student"
    obs, _ = env.reset()
    phase = torch.zeros(count, device=device)
    lanes = torch.arange(count, device=device)
    command_rng = torch.Generator(device=device).manual_seed(seed)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 100000)
    schedule_length = 400
    schedule_offset = torch.randint(0, schedule_length, (count,), device=device, generator=command_rng)
    schedule_offset = torch.where(lanes % 5 == 0, 0, schedule_offset)
    requested = torch.zeros_like(command_term.command)
    counters = torch.zeros(7, device=device, dtype=torch.long)
    mixed_lane = lanes % 2 == 1
    family_axes = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], device=device, dtype=torch.bool)
    family_mask = family_axes[(lanes // 2) % 4]
    combination = torch.zeros_like(requested)
    leading_axis = torch.zeros_like(requested)
    noise = torch.zeros(count, env.num_actions, device=device)
    noise_std = noise.new_tensor([0., .025, .06, .11])[(lanes // 8) % 4, None]
    limits = noise.new_tensor([.05, .125, .20, .30, .40, .55, .70, .85, 1.0])
    focus = lanes % 8
    data = {key: [] for key in ("obs", "next_obs", "velocity", "action", "command")}
    valid_rows = []
    for step in range(steps):
        command = command_term.command.clone()
        in_motion = command.ne(0).any(1)
        phase.masked_fill_(~in_motion, 0.0)
        sample = reference.sample(command, phase)
        target = targets_to_actions(sample["q"], joint_term._offset, joint_term._scale)

        clock = (step + schedule_offset) % schedule_length
        cycle = (step + schedule_offset) // schedule_length
        band = (focus + 3 * cycle) % 8
        new_axis = torch.randint(3, (count,), device=device, generator=command_rng)
        offset = torch.rand(count, device=device, generator=command_rng)
        amplitude = torch.lerp(limits[band], limits[band + 1], offset)
        amplitude = torch.where(lanes % 8 >= 6, .22 + offset * .63, amplitude)
        amplitude = torch.where((band == 7) & (lanes % 3 == 0), 1.0, amplitude)
        sign = torch.where(torch.rand(count, device=device, generator=command_rng) < .5, -1., 1.)
        desired = torch.zeros_like(requested)
        desired.scatter_(1, new_axis[:, None], (reference.caps[new_axis] * amplitude * sign)[:, None])
        start = clock == 15
        reverse = (clock == 175) & in_motion
        stop = (clock == 335) & in_motion
        weights = torch.rand(count, 3, device=device, generator=command_rng) * .85 + .15
        signs = torch.where(torch.rand(count, 3, device=device, generator=command_rng) < .5, -1., 1.)
        mix_amplitude = .28 + offset * .70
        next_combination = mixed_targets(family_mask, weights, signs, mix_amplitude, reference.caps)
        lead = (weights * family_mask).argmax(dim=1, keepdim=True)
        next_leading = torch.zeros_like(requested).scatter_(1, lead, next_combination.gather(1, lead))
        combination = torch.where(start[:, None], next_combination, combination)
        leading_axis = torch.where(start[:, None], next_leading, leading_axis)

        start_with_mix = (lanes + cycle) % 3 == 0
        mix_start = torch.where(start_with_mix[:, None], combination, leading_axis)
        start_command = torch.where(mixed_lane[:, None], mix_start, desired)
        requested = torch.where(start[:, None], start_command, requested)
        requested = torch.where(reverse[:, None], -requested, requested)
        add_axis = mixed_lane & (clock == 65) & in_motion & ~start_with_mix
        drop_axis = mixed_lane & (clock == 280) & in_motion
        requested = torch.where(add_axis[:, None], combination, requested)
        requested = torch.where(drop_axis[:, None], -leading_axis, requested)
        counters[5] += add_axis.sum()
        counters[6] += drop_axis.sum()
        requested = torch.where((clock == 335)[:, None], 0., requested)
        counters[0] += start.sum()
        counters[1] += stop.sum()
        counters[2] += reverse.sum()
        command_term.vel_command_b.copy_(requested)
        command_term.is_standing_env.zero_()
        action = target
        if student_collection:
            # Keep the disturbances short enough for the original table to regain the gait.
            student_period = (step + schedule_offset) % 61
            student_steps = torch.where(lanes % 3 == 0, 0, (lanes % 3) * 3 + 1)
            use_student = (student_period < student_steps) & in_motion & (clock > 28)
            counters[4] += use_student.sum()
            predicted = policy.act_inference(obs)
            action = recovery_action(target, noise, use_student, predicted, clip)
        elif mode == "perturbed":
            # Correlated errors perturb the physical rollout and the previous-action observation.
            innovation = torch.randn(noise.shape, device=device, generator=noise_rng) * .6
            noise.mul_(.8).add_(innovation)
            speed = (command / reference.caps).abs().sum(1, keepdim=True)
            noise_scale = (speed / 0.40).clamp(0.30, 1.0)
            action = recovery_action(target, noise * noise_std * noise_scale, noise_std[:, 0] > 0, None, clip)

        state = obs[policy.history_obs_group].clone()
        velocity = policy.get_critic_velocity_target(obs).clone()
        observed_tilt = robot.data.projected_gravity_b[:, 2].clone()
        next_obs, _, done, _ = env.step(action)
        data["obs"].append(state)
        data["velocity"].append(velocity)
        data["action"].append(target)
        data["command"].append(command)
        data["next_obs"].append(next_obs[policy.history_obs_group].clone())
        done = done.bool()
        valid_rows.append(~done & observed_tilt.lt(-.94))
        counters[3] += done.sum()
        phase.add_(sample["frequency"] * dt).remainder_(1.)
        phase.masked_fill_(done, 0.)
        obs = next_obs

    valid = torch.cat(valid_rows)
    batch = {key: torch.cat(values) for key, values in data.items()}
    for value in batch.values():
        valid &= torch.isfinite(value).all(dim=1)
    starts, stops, reversals, resets, student_steps, added_axis, dropped_axis = counters.tolist()
    info = {"rows": int(valid.sum()), "steps": steps, "seed": seed, "start_commands": starts,
            "stop_commands": stops, "reverse_commands": reversals, "resets": resets,
            "student_control_steps": student_steps, "single_to_mixed": added_axis, "mixed_to_single": dropped_axis}
    batch = {key: value[valid] for key, value in batch.items()}
    normalized = batch.pop("command") / reference.caps
    strength, axis = normalized.abs().max(1)
    direction = 2 * axis + (normalized.gather(1, axis[:, None])[:, 0] < 0).long()
    speed_band = torch.bucketize(strength, limits[1:-1].contiguous())
    mask = normalized.ne(0)
    num_axes = mask.sum(dim=1)
    active = num_axes == 1
    counts = torch.bincount((6 * speed_band + direction)[active], minlength=48).reshape(8, 6)
    if not counts.all():
        raise RuntimeError(f"Missing signed axis in a speed range: {counts.tolist()}")
    family_masks = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], device=device, dtype=torch.bool)
    mixed_counts = (mask[:, None] == family_masks).all(dim=-1).sum(dim=0)
    if not mixed_counts.all():
        raise RuntimeError(f"Missing mixed command family: {mixed_counts.tolist()}")
    command_limit = normalized.abs().sum(1).amax()
    if float(command_limit) > 1.00001:
        raise RuntimeError(f"Command exceeds gait table budget: {float(command_limit):.5f}")
    info.update(mixed_rows=dict(zip(("vx+vy", "vx+yaw", "vy+yaw", "vx+vy+yaw"), mixed_counts.tolist())),
                max_normalized_command=float(command_limit))
    info.update(speed_range_edges=limits.tolist(), direction_order=["+vx", "-vx", "+vy", "-vy", "+yaw", "-yaw"],
                motion_rows_by_speed_and_direction=counts.tolist(), standing_rows=int((num_axes == 0).sum()))
    return batch, info
