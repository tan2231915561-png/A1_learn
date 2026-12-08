"""Terminate on sustained contact using the contact sensor's existing timer."""

from __future__ import annotations

import math

import torch


def sustained_base_contact(env, threshold: float, duration_s: float, sensor_cfg) -> torch.Tensor:
    """Check continuous selected-body contact; detachment/reset clears the sensor timer.

    The sensor must track contact duration at the same force threshold as this
    termination. Force history is deliberately unused: an old impact must not
    extend a body's current contact episode.
    """
    if not math.isfinite(duration_s) or duration_s < 0.0:
        raise ValueError("Contact duration must be finite and non-negative")
    sensor = env.scene.sensors[sensor_cfg.name]
    if not sensor.cfg.track_air_time:
        raise ValueError("Sustained contact termination requires track_air_time=True")
    if not math.isfinite(threshold) or threshold < 0.0 or sensor.cfg.force_threshold != threshold:
        raise ValueError("Contact sensor force_threshold must match the termination threshold")
    contact_time = sensor.data.current_contact_time
    if contact_time is None:
        raise ValueError("Contact sensor has no current_contact_time buffer")
    return torch.any(contact_time[:, sensor_cfg.body_ids] > duration_s, dim=1)
