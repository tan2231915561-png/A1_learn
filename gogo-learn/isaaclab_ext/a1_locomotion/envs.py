from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs import ManagerBasedRLEnv

from gogo_learn.dreamwaq.amp_contract import pack_amp_state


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
