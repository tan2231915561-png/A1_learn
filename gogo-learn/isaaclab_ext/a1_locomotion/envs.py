from __future__ import annotations

from collections.abc import Sequence
import json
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
        self._amp_expert_reset_enabled = bool(getattr(self.cfg, "amp_expert_state_initialization", False))
        self._amp_expert_reset_frames: dict[str, torch.Tensor] | None = None
        if self._amp_expert_reset_enabled:
            manifest = str(getattr(self.cfg, "amp_expert_manifest_path", ""))
            self._amp_expert_reset_frames = self._load_flat_expert_reset_frames(manifest)
            print(
                "[INFO] AMP flat expert state initialization enabled: "
                f"valid_frames={self._amp_expert_reset_frames['joint_pos'].shape[0]}",
                flush=True,
            )

    def _load_flat_expert_reset_frames(self, manifest_path: str) -> dict[str, torch.Tensor]:
        if not manifest_path:
            raise ValueError("flat AMP expert initialization requires amp_expert_manifest_path")
        manifest_file = Path(manifest_path).expanduser().resolve()
        if not manifest_file.is_file():
            raise FileNotFoundError(f"AMP expert manifest does not exist: {manifest_file}")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        frames: list[ExpertResetFrame] = []
        for style_files in manifest.get("styles", {}).values():
            for filename in style_files:
                data = np.load(manifest_file.parent / filename)
                required = (
                    "joint_pos", "joint_vel", "root_pos", "root_quat_xyzw",
                    "base_lin_vel", "base_ang_vel", "foot_pos_body", "foot_contact",
                )
                missing = [name for name in required if name not in data]
                if missing:
                    raise ValueError(f"AMP expert file {filename} is missing {missing}")
                for index in range(int(data["joint_pos"].shape[0])):
                    frame = ExpertResetFrame(
                        joint_pos=data["joint_pos"][index],
                        joint_vel=data["joint_vel"][index],
                        root_pos=data["root_pos"][index],
                        root_quat_xyzw=data["root_quat_xyzw"][index],
                        base_lin_vel=data["base_lin_vel"][index],
                        base_ang_vel=data["base_ang_vel"][index],
                        foot_pos_body=data["foot_pos_body"][index],
                        foot_contact=data["foot_contact"][index],
                    )
                    try:
                        frame = validate_expert_reset_frame(frame)
                    except ValueError:
                        continue
                    root_pos = recenter_flat_root_position(frame.root_pos)
                    root_pos = recompute_flat_root_height(root_pos, terrain_height=0.0)
                    if not check_flat_foot_support(root_pos, frame.foot_pos_body, frame.foot_contact):
                        continue
                    frames.append(
                        ExpertResetFrame(
                            joint_pos=frame.joint_pos,
                            joint_vel=frame.joint_vel,
                            root_pos=root_pos,
                            root_quat_xyzw=adapt_flat_orientation(frame.root_quat_xyzw),
                            base_lin_vel=frame.base_lin_vel,
                            base_ang_vel=frame.base_ang_vel,
                            foot_pos_body=frame.foot_pos_body,
                            foot_contact=frame.foot_contact,
                        )
                    )
        if not frames:
            raise ValueError("AMP expert manifest has no valid flat reset frames")
        return {
            "joint_pos": torch.as_tensor(np.stack([frame.joint_pos for frame in frames]), dtype=torch.float32, device=self.device),
            "joint_vel": torch.as_tensor(np.stack([frame.joint_vel for frame in frames]), dtype=torch.float32, device=self.device),
            "root_pos": torch.as_tensor(np.stack([frame.root_pos for frame in frames]), dtype=torch.float32, device=self.device),
            "root_quat_xyzw": torch.as_tensor(np.stack([frame.root_quat_xyzw for frame in frames]), dtype=torch.float32, device=self.device),
            "base_lin_vel": torch.as_tensor(np.stack([frame.base_lin_vel for frame in frames]), dtype=torch.float32, device=self.device),
            "base_ang_vel": torch.as_tensor(np.stack([frame.base_ang_vel for frame in frames]), dtype=torch.float32, device=self.device),
        }

    def _apply_flat_expert_reset(self, env_ids: torch.Tensor) -> None:
        if not self._amp_expert_reset_enabled or self._amp_expert_reset_frames is None or env_ids.numel() == 0:
            return
        frames = self._amp_expert_reset_frames
        sample_ids = torch.randint(frames["joint_pos"].shape[0], (env_ids.numel(),), device=self.device)
        robot = self.scene["robot"]
        joint_pos = frames["joint_pos"][sample_ids]
        joint_vel = frames["joint_vel"][sample_ids]
        root_pos = frames["root_pos"][sample_ids].clone()
        root_pos[:, :2] += self.scene.env_origins[env_ids, :2]
        root_pos[:, 2] += self.scene.env_origins[env_ids, 2]
        quat_xyzw = frames["root_quat_xyzw"][sample_ids]
        root_quat_wxyz = torch.cat((quat_xyzw[:, 3:4], quat_xyzw[:, :3]), dim=-1)
        root_vel_body = torch.cat((frames["base_lin_vel"][sample_ids], frames["base_ang_vel"][sample_ids]), dim=-1)
        root_vel_world = root_vel_body.clone()
        root_vel_world[:, :3] = math_utils.quat_apply(root_quat_wxyz, root_vel_body[:, :3])
        root_vel_world[:, 3:] = math_utils.quat_apply(root_quat_wxyz, root_vel_body[:, 3:])
        robot.write_root_pose_to_sim(torch.cat((root_pos, root_quat_wxyz), dim=-1), env_ids=env_ids)
        robot.write_root_velocity_to_sim(root_vel_world, env_ids=env_ids)
        robot.write_joint_state_to_sim(joint_pos, joint_vel, joint_ids=self._amp_joint_ids, env_ids=env_ids)

    def _base_height_relative(self) -> torch.Tensor:
        """计算 root z 与局部地形高度均值之差，并清理无效射线。"""
        robot = self.scene["robot"]
        root_z = robot.data.root_pos_w[:, 2]
        try:
            scanner = self.scene["height_scanner"]
        except KeyError:
            scanner = None
        if scanner is None or getattr(scanner.data, "ray_hits_w", None) is None:
            return root_z

        ray_z = scanner.data.ray_hits_w[..., 2]
        # 射线未命中时 IsaacLab 会返回 inf；不能把它传播到 AMP 或 PPO。
        finite = torch.isfinite(ray_z)
        safe_z = torch.where(finite, ray_z, torch.zeros_like(ray_z))
        count = finite.sum(dim=-1).clamp(min=1)
        terrain_z = safe_z.sum(dim=-1) / count
        return root_z - terrain_z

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
            self.scene.write_data_to_sim()
            self.sim.forward()

    def step(self, action: torch.Tensor):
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
        return obs, rewards, terminated, truncated, extras
