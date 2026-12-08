"""Sampler for the supplied six-direction continuous reference."""
import json
from pathlib import Path

import numpy as np
import torch


class GaitReference:
    """Device-resident reference sampler. Phase is measured in cycles, not radians."""

    def __init__(self, path, device="cpu"):
        self.path = Path(path).resolve()
        with np.load(self.path, allow_pickle=False) as data:
            self._set_data({key: data[key] for key in data.files}, device)

    def _set_data(self, data, device):
        self.device = torch.device(device)
        self.metadata = json.loads(str(data["metadata"]))
        self.joint_order = self.metadata["joint_order"]
        for key in ("caps", "stand_q", "stand_feet", "q_table", "feet_table", "q_min", "q_max"):
            setattr(self, key, torch.as_tensor(np.asarray(data[key]), dtype=torch.float32, device=self.device))
        self.level_count = self.q_table.shape[1]
        self.phase_count = self.q_table.shape[2]
        self.frequency_range = tuple(self.metadata.get("frequency_range_hz", (1.1, 2.4)))
        self.format_version = self.metadata.get("format_version", 1)

    def _lookup(self, table, rays, low, high, radial_weight, phase):
        # Catmull-Rom is C1 and periodic. Command interpolation remains convex;
        # phase overshoot is checked against joint/rate bounds by the builder.
        location = torch.remainder(phase, 1.0) * self.phase_count
        knot = torch.floor(location).long()
        t = location - knot
        t2, t3 = t*t, t*t*t
        coefficients = torch.stack((-.5*t+t2-.5*t3, 1-2.5*t2+1.5*t3,
                                    .5*t+2*t2-1.5*t3, -.5*t2+.5*t3), -1)
        phase_ids = torch.remainder(knot[:, None] + torch.arange(-1, 3, device=self.device), self.phase_count)
        # N x 3 rays x 4 phase neighbours x value shape.
        trailing = (1,) * (table.ndim - 3)
        values = []
        for level in (low, high):
            block = table[rays[:, :, None], level[:, None, None], phase_ids[:, None, :]]
            values.append((block * coefficients.reshape(-1, 1, 4, *trailing)).sum(2))
        w = radial_weight.reshape(-1, 1, *trailing)
        return values[0] + w * (values[1] - values[0])

    def sample(self, command, phase):
        command = torch.as_tensor(command, dtype=torch.float32, device=self.device)
        phase = torch.as_tensor(phase, dtype=torch.float32, device=self.device).reshape(-1)
        if command.ndim != 2 or command.shape[1] != 3 or command.shape[0] != phase.shape[0]:
            raise ValueError("Expected command[N,3] and phase[N] in cycles")
        normalized = command / self.caps
        budget = normalized.abs().sum(-1)
        normalized = normalized / budget.clamp_min(1.0)[:, None]
        effective = normalized * self.caps
        speed = normalized.abs().sum(-1).clamp(0, 1)
        if self.format_version >= 2:
            # Divide by the actual positive speed even arbitrarily near zero.
            # An epsilon floor made barycentric weights sum below one and
            # collapsed absolute foot positions towards the trunk origin.
            denominator = torch.where(speed > 0, speed, torch.ones_like(speed))
            angular = normalized.abs() / denominator[:, None]
        else:
            angular = normalized.abs() / speed.clamp_min(1e-12)[:, None]
        rays = 2 * torch.arange(3, device=self.device)[None, :] + (normalized < 0).long()
        radial = speed * (self.level_count - 1)
        low = radial.floor().long().clamp(max=self.level_count-2)
        high = low + 1
        radial_weight = radial - low
        f_min, f_max = self.frequency_range
        base_frequency = f_min + (f_max-f_min)*speed
        if self.format_version >= 2:
            # Horizontal stride is proportional to g(s)=s/f(s). Interpolating
            # in this coordinate preserves mean stance speed at every command,
            # including commands arbitrarily close to zero between table nodes.
            low_speed = low / (self.level_count-1)
            high_speed = high / (self.level_count-1)
            g_low = low_speed / (f_min+(f_max-f_min)*low_speed)
            g_high = high_speed / (f_min+(f_max-f_min)*high_speed)
            radial_weight = ((speed/base_frequency-g_low)/(g_high-g_low)).clamp(0, 1)
        q_rays = self._lookup(self.q_table, rays, low, high, radial_weight, phase)
        feet_rays = self._lookup(self.feet_table, rays, low, high, radial_weight, phase)
        if self.format_version >= 2:
            q = self.stand_q + ((q_rays-self.stand_q)*angular[..., None]).sum(1)
            feet = self.stand_feet + ((feet_rays-self.stand_feet)*angular[..., None, None]).sum(1)
        else:
            q = (q_rays * angular[..., None]).sum(1)
            feet = (feet_rays * angular[..., None, None]).sum(1)
        if self.format_version < 2:
            # Preserve earlier artifacts exactly. New artifacts use the radial
            # standing node alone; a second amplitude/frequency blend suppressed
            # low-speed stance motion twice and did not represent the command.
            blend = (speed / .15).clamp(0, 1)
            blend = blend*blend*(3-2*blend)
            q = self.stand_q + blend[:, None] * (q-self.stand_q)
            feet = self.stand_feet + blend[:, None, None] * (feet-self.stand_feet)
            frequency = blend * base_frequency
        else:
            frequency = base_frequency
        # The zero radial node fixes q and feet for every phase. Positive speed
        # approaches that stand continuously; only cadence has an explicit zero
        # branch, which is harmless when excursion is exactly zero.
        moving = speed > 0
        q = torch.where(moving[:, None], q, self.stand_q)
        feet = torch.where(moving[:, None, None], feet, self.stand_feet)
        frequency = torch.where(moving, frequency, torch.zeros_like(frequency))
        leg_phase = 2*torch.pi*(phase[:, None] + torch.tensor([0., .5, .5, 0.], device=self.device))
        lift = (feet[..., 2] - self.stand_feet[:, 2]).clamp_min(0)
        swing = (torch.sin(leg_phase) > 0) & moving[:, None]
        return {"q": q, "feet": feet, "lift": lift, "swing": swing,
                "frequency": frequency, "effective_command": effective}
