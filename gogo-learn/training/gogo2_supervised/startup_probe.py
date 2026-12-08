"""Compare saved phase-free Actors and direct table playback in closed loop."""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--origin", type=Path, required=True)
parser.add_argument("--epochs", type=int, nargs="+", default=[10, 20, 40])
parser.add_argument("--seed", type=int, default=2027)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main():
    import gymnasium as gym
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
    fractions = (.05, .10, .15, .22, .35, .50, .75, 1.0)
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
    cfg.events.physics_material.params.update(static_friction_range=(1., 1.),
                                              dynamic_friction_range=(1., 1.),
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

        axis_list = torch.tensor([case[0] for case in cases], device=args.device)
        fraction_list = torch.tensor([case[1] for case in cases], device=args.device)
        sign_list = torch.tensor([case[2] for case in cases], device=args.device)
        targets = torch.zeros((len(cases), 3), device=args.device)
        targets.scatter_(1, axis_list[:, None], (reference.caps[axis_list] * fraction_list * sign_list)[:, None])
        targets = targets.repeat_interleave(repeats, 0).repeat(1 + len(models), 1)
        start_step = torch.tensor([35, 50], device=args.device).repeat(len(targets) // repeats)
        phase = torch.zeros(group_size, device=args.device)
        increment = targets.new_tensor([.05, .05, .10])
        scale = action_term._scale
        offset = action_term._offset
        if isinstance(scale, torch.Tensor) and scale.ndim > 1:
            scale = scale[:group_size]
        if isinstance(offset, torch.Tensor) and offset.ndim > 1:
            offset = offset[:group_size]
        vr, gravity, resets = [], [], []
        dt = base.step_dt
        with torch.inference_mode():
            for tick in range(575):
                old_command = command.command[:group_size]
                phase.masked_fill_(old_command.eq(0).all(1), 0.0)
                sample = reference.sample(old_command, phase)
                actions = [targets_to_actions(sample["q"], offset, scale)]
                for group, model in enumerate(models, start=1):
                    section = slice(group * group_size, (group + 1) * group_size)
                    actions.append(model.act_inference(obs[section]))
                first = tick - start_step + 1
                restart = first - 280
                held_steps = torch.where((restart > 0) & (restart <= 220), restart, first)
                held_steps = torch.where((held_steps > 0) & (held_steps <= 220), held_steps, 0)
                demand = torch.minimum(targets.abs(), increment * held_steps[:, None]).copysign(targets)
                command.vel_command_b.copy_(demand)
                command.is_standing_env.zero_()
                obs, _, done, _ = env.step(torch.cat(actions))
                phase.add_(sample["frequency"] * dt).remainder_(1.0)
                phase.masked_fill_(done[:group_size].bool(), 0.0)
                vr.append(torch.cat((robot.data.root_lin_vel_b[:, :2], robot.data.root_ang_vel_b[:, 2:3]), dim=1))
                gravity.append(robot.data.projected_gravity_b[:, 2].clone())
                resets.append(done.clone())
        series = torch.stack(vr).cpu().numpy().reshape(-1, len(labels), len(cases), repeats, 3)
        tilt = torch.rad2deg(torch.acos((-torch.stack(gravity)).clamp(-1, 1))).cpu().numpy()
        tilt = tilt.reshape(-1, len(labels), group_size)
        resets = torch.stack(resets).cpu().numpy().reshape(-1, len(labels), group_size)
        caps = reference.caps.tolist()
        aggregate = {}
        for group, label in enumerate(labels):
            details = []
            for case, (axis, fraction, sign) in enumerate(cases):
                target = fraction * sign * caps[axis]
                for repeat, start in enumerate((35, 50)):
                    for kind, onset in enumerate((start, start + 280)):
                        data = series[onset:onset + 215, group, case, repeat, axis]
                        signed = data / target
                        early = float(signed[50:110].mean())
                        late = float(signed[150:210].mean())
                        hit = np.nonzero(np.convolve(signed, np.ones(15) / 15, mode="valid") >= .5)[0]
                        details.append(dict(axis=("vx", "vy", "yaw")[axis], fraction=fraction, target=target,
                                            repeat=repeat, restart=bool(kind), sustained=(early >= .5 and late >= .5),
                                            early_signed_ratio=early, late_signed_ratio=late,
                                            late_error_pct=100 * abs(late - 1),
                                            first_response_s=float(hit[0] * dt) if len(hit) else None))
            def summary(rows):
                return dict(sustained=sum(x["sustained"] for x in rows), cases=len(rows),
                            error_pct=float(np.mean([x["late_error_pct"] for x in rows])))
            aggregate[label] = {
                "all": summary(details),
                "first": summary([x for x in details if not x["restart"]]),
                "restart": summary([x for x in details if x["restart"]]),
                "low_5_to_15_pct": summary([x for x in details if x["fraction"] <= .15]),
                "from_22_pct": summary([x for x in details if x["fraction"] >= .22]),
                "forward_at_full": summary([x for x in details if x["axis"] == "vx" and x["target"] > 0 and x["fraction"] == 1.0]),
                "reverse_at_full": summary([x for x in details if x["axis"] == "vx" and x["target"] < 0 and x["fraction"] == 1.0]),
                "tilt_p95_deg": float(np.percentile(tilt[:, group], 95)),
                "resets": int(resets[:, group].sum()),
                "details": details,
            }
            print("STARTUP_RESULT", label, json.dumps({k: v for k, v in aggregate[label].items() if k != "details"}), flush=True)
        (output / "closed_loop_startup.json").write_text(
            json.dumps({"friction": [1.0, 1.0], "initial_stand_s": [.7, 1.0], "hold_s": 4.4, "stand_before_restart_s": 1.2,
                        "response": "mean signed speed >= 50% of demand in both 1.0-2.2 s and 3.0-4.2 s windows",
                        "models": aggregate}, indent=2), encoding="utf-8")
    finally:
        env.close()


try:
    main()
finally:
    app.close()
