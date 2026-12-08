from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path

import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import math as math_utils

from gogo_learn.dreamwaq.amp_contract import pack_amp_state
from gogo_learn.dreamwaq.amp_reset import (
    ExpertResetFrame,
    adapt_flat_orientation,
    check_flat_foot_support,
    recenter_flat_root_position,
    recompute_flat_root_height,
    sample_expert_reset_env_ids,
    validate_expert_reset_frame,
)


class DreamWaQPositiveRewardEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv with DreamWaQ/legged_gym-style non-negative step rewards."""

    def step(self, action: torch.Tensor):
        obs, rewards, terminated, truncated, extras = super().step(action)
        rewards.clamp_(min=0.0)
        return obs, rewards, terminated, truncated, extras


class DreamWaQAMPEnv(ManagerBasedRLEnv):
    """为 AMP 提供参考 IsaacGym 的 31 维状态和终止前状态。

    IsaacLab 在 `step()` 内部会先计算终止，再调用 `_reset_idx()`，最后才
    计算并返回下一帧观测。因此这里在 `_reset_idx()` 进入父类之前缓存状态，
    避免判别器把 reset 后的初始姿态当作终止帧。
    """

    AMP_STATE_DIM = 31
    AMP_JOINT_ORDER = (
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    )

    def __init__(self, *args, **kwargs):
        # 父类初始化期间尚未建立 AMP 缓冲区，也不应捕获初始化回调。
        self._amp_capture_terminal = False
        super().__init__(*args, **kwargs)
        if os.environ.get("GOGO_FAST_HISTORY_BUFFERS", "0") == "1":
            from gogo_learn.dreamwaq.history_buffer import install_fast_history_buffers

            counts = install_fast_history_buffers(self)
            print(f"[DreamWaQ] Fast history buffers installed: {counts}")
        self.amp_enabled = bool(getattr(self.cfg, "amp_enabled", True))
        self._amp_terminal_state = torch.zeros(self.num_envs, self.AMP_STATE_DIM, device=self.device, dtype=torch.float32)
        self._amp_terminal_mask = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._amp_joint_ids, resolved_names = self.scene["robot"].find_joints(
            list(self.AMP_JOINT_ORDER), preserve_order=True
        )
        if tuple(resolved_names) != self.AMP_JOINT_ORDER:
            raise RuntimeError(
                "AMP joint order does not match the reference contract: "
                f"expected {self.AMP_JOINT_ORDER}, got {tuple(resolved_names)}"
            )
        self._amp_expert_reset_enabled = self.amp_enabled and bool(getattr(self.cfg, "amp_expert_state_initialization", False))
        self._amp_expert_reset_probability = float(
            getattr(self.cfg, "amp_expert_state_initialization_prob", 1.0)
        )
        if not 0.0 <= self._amp_expert_reset_probability <= 1.0:
            raise ValueError(
                "amp_expert_state_initialization_prob must be in [0, 1], "
                f"got {self._amp_expert_reset_probability}"
            )
        self._amp_expert_reset_count = 0
        self._amp_generic_reset_count = 0
        self._amp_expert_reset_fallback_count = 0
        self._amp_flat_reset_count = 0
        self._amp_nonflat_reset_count = 0
        self._amp_expert_reset_frames: dict[int, list[dict[str, torch.Tensor]]] | None = None
        if self._amp_expert_reset_enabled:
            manifest = str(getattr(self.cfg, "amp_expert_manifest_path", ""))
            self._amp_expert_reset_frames = self._load_flat_expert_reset_frames(manifest)
            total = sum(len(v) for v in self._amp_expert_reset_frames.values())
            print(
                "[INFO] AMP flat expert state init: "
                f"{total} valid frames across {len(self._amp_expert_reset_frames)} styles, "
                f"probability={self._amp_expert_reset_probability:.3f}",
                flush=True,
            )

    def _load_flat_expert_reset_frames(self, manifest_path: str) -> dict[int, list[dict[str, torch.Tensor]]]:
        if not manifest_path:
            raise ValueError("flat AMP expert init requires amp_expert_manifest_path")
        from gogo_learn.dreamwaq.amp_style import STYLE_TO_ID, _expert_frame_mask, _motion_state
        manifest_file = Path(manifest_path).expanduser().resolve()
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        frames_by_style: dict[int, list[dict[str, torch.Tensor]]] = {}
        for style_name, style_id in STYLE_TO_ID.items():
            if style_id == 0 or style_name not in manifest.get("styles", {}):
                continue
            for filename in manifest["styles"][style_name]:
                data = np.load(manifest_file.parent / filename)
                required = ("joint_pos","joint_vel","root_pos","root_quat_xyzw","base_lin_vel","base_ang_vel","foot_pos_body","foot_contact")
                if any(k not in data for k in required):
                    continue
                valid_frames = _expert_frame_mask(_motion_state(data))
                for i in range(int(data["joint_pos"].shape[0])):
                    if not valid_frames[i]:
                        continue
                    frame = ExpertResetFrame(
                        joint_pos=data["joint_pos"][i], joint_vel=data["joint_vel"][i],
                        root_pos=data["root_pos"][i], root_quat_xyzw=data["root_quat_xyzw"][i],
                        base_lin_vel=data["base_lin_vel"][i], base_ang_vel=data["base_ang_vel"][i],
                        foot_pos_body=data["foot_pos_body"][i].reshape(4, 3), foot_contact=data["foot_contact"][i],
                    )
                    try:
                        frame = validate_expert_reset_frame(frame, min_support_feet=0)
                    except ValueError:
                        continue
                    rp = recenter_flat_root_position(frame.root_pos)
                    rp = recompute_flat_root_height(rp, terrain_height=0.0)
                    rq = adapt_flat_orientation(frame.root_quat_xyzw)
                    frames_by_style.setdefault(style_id, []).append({
                        "joint_pos": torch.as_tensor(frame.joint_pos, dtype=torch.float32, device=self.device),
                        "joint_vel": torch.as_tensor(frame.joint_vel, dtype=torch.float32, device=self.device),
                        "root_pos": torch.as_tensor(rp, dtype=torch.float32, device=self.device),
                        "root_quat_xyzw": torch.as_tensor(rq, dtype=torch.float32, device=self.device),
                        "base_lin_vel": torch.as_tensor(frame.base_lin_vel, dtype=torch.float32, device=self.device),
                        "base_ang_vel": torch.as_tensor(frame.base_ang_vel, dtype=torch.float32, device=self.device),
                    })
        if not frames_by_style:
            raise ValueError("AMP expert manifest has no valid flat reset frames")
        return frames_by_style

    def _apply_flat_expert_reset(self, env_ids: torch.Tensor) -> None:
        if not self._amp_expert_reset_enabled or self._amp_expert_reset_frames is None or env_ids.numel() == 0:
            return
        from isaaclab_ext.a1_locomotion.mdp import amp_flat_terrain_mask

        flat_env_ids = env_ids[amp_flat_terrain_mask(self)[env_ids]]
        self._amp_flat_reset_count += int(flat_env_ids.numel())
        self._amp_nonflat_reset_count += int(env_ids.numel() - flat_env_ids.numel())
        expert_env_ids = sample_expert_reset_env_ids(flat_env_ids, self._amp_expert_reset_probability)
        self._amp_generic_reset_count += int(env_ids.numel() - expert_env_ids.numel())
        if expert_env_ids.numel() == 0:
            return
        try:
            command = self.command_manager.get_command("base_velocity")
        except (KeyError, AttributeError) as exc:
            raise RuntimeError("AMP expert reset requires a base_velocity command") from exc
        fallback_frames = [frame for pool in self._amp_expert_reset_frames.values() for frame in pool]
        if not fallback_frames:
            raise ValueError("AMP expert reset has no valid expert frames")
        from isaaclab_ext.a1_locomotion.mdp import amp_style_ids_from_commands
        all_style_ids = amp_style_ids_from_commands(command.detach())
        style_ids = all_style_ids[expert_env_ids]
        robot = self.scene["robot"]
        for sid in torch.unique(style_ids).tolist():
            sid = int(sid)
            mask = style_ids == sid
            env_subset = expert_env_ids[mask]
            frame_pool = self._amp_expert_reset_frames.get(sid)
            used_fallback = not frame_pool
            if used_fallback:
                frame_pool = fallback_frames
            n = env_subset.numel()
            sample_ids = torch.randint(len(frame_pool), (n,), device=self.device)
            jp = torch.stack([frame_pool[i]["joint_pos"] for i in sample_ids.tolist()])
            jv = torch.stack([frame_pool[i]["joint_vel"] for i in sample_ids.tolist()])
            rp = torch.stack([frame_pool[i]["root_pos"] for i in sample_ids.tolist()])
            rq = torch.stack([frame_pool[i]["root_quat_xyzw"] for i in sample_ids.tolist()])
            rp = rp.clone()
            rp[:, :2] += self.scene.env_origins[env_subset, :2]
            rp[:, 2] += self.scene.env_origins[env_subset, 2]
            blv = torch.stack([frame_pool[i]["base_lin_vel"] for i in sample_ids.tolist()])
            bav = torch.stack([frame_pool[i]["base_ang_vel"] for i in sample_ids.tolist()])
            quat_wxyz = torch.cat((rq[:, 3:4], rq[:, :3]), dim=-1)
            rvw = torch.cat((blv, bav), dim=-1)
            rvw[:, :3] = math_utils.quat_apply(quat_wxyz, rvw[:, :3])
            rvw[:, 3:] = math_utils.quat_apply(quat_wxyz, rvw[:, 3:])
            robot.write_root_pose_to_sim(torch.cat((rp, quat_wxyz), dim=-1), env_ids=env_subset)
            robot.write_root_velocity_to_sim(rvw, env_ids=env_subset)
            robot.write_joint_state_to_sim(jp, jv, joint_ids=self._amp_joint_ids, env_ids=env_subset)
            # Restore control targets without computing actuators or advancing their delay buffers.
            robot.set_joint_position_target(jp, joint_ids=self._amp_joint_ids, env_ids=env_subset)
            robot.set_joint_velocity_target(torch.zeros_like(jv), joint_ids=self._amp_joint_ids, env_ids=env_subset)
            robot.set_joint_effort_target(torch.zeros_like(jp), joint_ids=self._amp_joint_ids, env_ids=env_subset)
            self._amp_expert_reset_count += n
            if used_fallback:
                self._amp_expert_reset_fallback_count += n

    def _base_height_relative(self) -> torch.Tensor:
        """Use the observation term's height estimator before automatic reset."""
        from isaaclab_ext.a1_locomotion.mdp import amp_base_height

        params = self.cfg.observations.amp_state.base_height.params
        return amp_base_height(self, **params).squeeze(-1)

    def get_amp_observations(self) -> torch.Tensor:
        """返回参考顺序的 `dof_pos + v + w + dof_vel + base_height`。"""
        robot = self.scene["robot"]
        return pack_amp_state(
            robot.data.joint_pos[:, self._amp_joint_ids],
            robot.data.root_lin_vel_b,
            robot.data.root_ang_vel_b,
            robot.data.joint_vel[:, self._amp_joint_ids],
            self._base_height_relative().unsqueeze(-1),
        )

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor):
        env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if self._amp_capture_terminal and env_ids_tensor.numel() > 0:
            self._amp_terminal_state[env_ids_tensor] = self.get_amp_observations()[env_ids_tensor]
            self._amp_terminal_mask[env_ids_tensor] = True
        super()._reset_idx(env_ids)
        self._apply_flat_expert_reset(env_ids_tensor)
        if self._amp_expert_reset_enabled and env_ids_tensor.numel() > 0:
            # State setters already update PhysX. A scene write would also tick every actuator.
            self.sim.forward()

    def step(self, action: torch.Tensor):
        # IsaacLab retains extras between resets; episode reports must be consumed once.
        if "log" in self.extras:
            self.extras["log"] = {
                name: value for name, value in self.extras["log"].items()
                if not name.startswith(("Metrics/base_velocity/terrain/", "Posture/"))
            }
        if not getattr(self, "amp_enabled", True):
            return super().step(action)
        self._amp_terminal_mask.zero_()
        self._amp_capture_terminal = True
        try:
            obs, rewards, terminated, truncated, extras = super().step(action)
        finally:
            self._amp_capture_terminal = False

        # 复制字典，避免父类下一步复用 extras 时改写本次 transition。
        extras = dict(extras)
        extras["amp_terminal_state"] = self._amp_terminal_state.clone()
        extras["amp_terminal_mask"] = self._amp_terminal_mask.clone()
        if getattr(self.cfg, 'terrain_posture_enabled', False):
            from gogo_learn.dreamwaq.terrain_posture import posture_diagnostics
            extras['log'] = dict(extras.get('log', {}))
            extras['log'].update(posture_diagnostics(self))
        if self._amp_expert_reset_enabled:
            total_resets = self._amp_expert_reset_count + self._amp_generic_reset_count
            reset_log = dict(extras.get("log", {}))
            reset_log.update({
                "Metrics/AMP/expert_reset_fraction": self._amp_expert_reset_count / max(total_resets, 1),
                "Metrics/AMP/expert_reset_count": float(self._amp_expert_reset_count),
                "Metrics/AMP/generic_reset_count": float(self._amp_generic_reset_count),
                "Metrics/AMP/expert_reset_fallback_count": float(self._amp_expert_reset_fallback_count),
                "Metrics/AMP/expert_reset_flat_fraction": self._amp_expert_reset_count / max(self._amp_flat_reset_count, 1),
                "Metrics/AMP/flat_reset_count": float(self._amp_flat_reset_count),
                "Metrics/AMP/nonflat_generic_reset_count": float(self._amp_nonflat_reset_count),
            })
            extras["log"] = reset_log
        return obs, rewards, terminated, truncated, extras





