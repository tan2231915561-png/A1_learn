"""Read-only training diagnostics with bounded CPU/CUDA synchronization."""
from __future__ import annotations

import math
import os
from collections import defaultdict

import torch


def fast_diagnostics_enabled() -> bool:
    return os.environ.get("GOGO_FAST_TRAINING_DIAGNOSTICS", "1") == "1"


def tensors_are_finite(tensors) -> bool:
    """One host scalar read per device on the healthy path; no tensors are changed."""
    flags = defaultdict(list)
    for value in tensors:
        flags[value.device].append(torch.isfinite(value).all())
    return all(bool(torch.stack(values).all()) for values in flags.values())


def aggregate_episode_metrics(episode_infos) -> dict[str, float]:
    """Average actual entries, retaining asynchronous keys without zero padding.

    Python/CPU numbers stay on CPU. CUDA tensors are reduced on their source
    device and all resulting means are copied together, once per device.
    """
    grouped = defaultdict(list)
    for info in episode_infos:
        for key, value in info.items():
            grouped[key].append(value)
    result = {}
    counts = {}
    pending = defaultdict(list)
    for key, entries in grouped.items():
        tensors = defaultdict(list)
        count = 0
        cpu_sum = 0.0
        for value in entries:
            if torch.is_tensor(value):
                count += value.numel()
                if value.numel():
                    tensors[value.device].append(value.detach().reshape(-1))
            else:
                # RSL's original scalar conversion uses float32.
                cpu_sum += float(torch.tensor(float(value), dtype=torch.float32))
                count += 1
        if not count:
            continue
        result[key] = cpu_sum
        counts[key] = count
        for device, values in tensors.items():
            joined = torch.cat(values)
            subtotal = joined.to(dtype=torch.promote_types(joined.dtype, torch.float32)).sum()
            if device.type == "cpu":
                result[key] += float(subtotal)
            else:
                pending[device].append((key, subtotal))
    for entries in pending.values():
        values = torch.stack([value for _, value in entries]).cpu().tolist()
        for (key, _), value in zip(entries, values):
            result[key] += value
    return {key: value / counts[key] for key, value in result.items()}


def terrain_family_labels(terrain):
    """Cache only static column mapping; restored/reassigned types remain live."""
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    names = tuple(getattr(generator, "sub_terrains", {}))
    if not names or getattr(terrain, "terrain_types", None) is None:
        return names, None
    proportions = tuple(float(generator.sub_terrains[name].proportion) for name in names)
    columns = max(int(generator.num_cols), 1)
    device = terrain.terrain_levels.device
    signature = (names, proportions, columns, device)
    cached = getattr(terrain, "_gogo_diagnostic_column_cache", None)
    if cached is None or cached[0] != signature:
        # Match the original float32 boundaries, including its +0.001 offset.
        weights = torch.tensor(proportions, dtype=torch.float32)
        cumulative = torch.cumsum(weights / weights.sum().clamp_min(torch.finfo(weights.dtype).eps), dim=0)
        positions = torch.arange(columns, dtype=torch.float32) / columns + .001
        mapping = torch.searchsorted(cumulative, positions, right=True).clamp(max=len(names) - 1).to(device)
        cached = (signature, mapping)
        terrain._gogo_diagnostic_column_cache = cached
    labels = cached[1][terrain.terrain_types.to(device=device, dtype=torch.long).clamp(0, columns - 1)]
    return names, labels


def complex_terrain_mean(terrain):
    levels = terrain.terrain_levels.float()
    fallback = levels.mean()
    names, labels = terrain_family_labels(terrain)
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if labels is None or "flat" not in names or math.fsum(float(generator.sub_terrains[n].proportion) for n in names) <= 0:
        return fallback
    mask = labels != names.index("flat")
    count = mask.sum()
    mean = (levels * mask).sum() / count.clamp_min(1)
    return torch.where(count > 0, mean, fallback)


def terrain_level_metrics(terrain) -> dict[str, float]:
    """Vectorized reset-time statistics with one bulk CPU transfer."""
    names, labels = terrain_family_labels(terrain)
    if labels is None:
        return {}
    levels = terrain.terrain_levels
    level_count = max(int(getattr(getattr(terrain, "terrain_origins", None), "shape", (1,))[0]), 1)
    family_count = len(names)
    counts = torch.zeros(family_count, device=levels.device, dtype=torch.float32)
    counts.scatter_add_(0, labels, torch.ones_like(levels, dtype=torch.float32))
    sums = torch.zeros_like(counts)
    sums.scatter_add_(0, labels, levels.float())
    histogram = torch.zeros(family_count * level_count, device=levels.device, dtype=torch.float32)
    valid = (levels >= 0) & (levels < level_count)
    # Zero invalid entries rather than a dynamic-size CUDA masked selection.
    indices = labels * level_count + levels.clamp(0, level_count - 1).long()
    histogram.scatter_add_(0, indices, valid.float())
    denominator = counts.clamp_min(1)
    values = torch.cat((
        (sums / denominator)[:, None],
        (counts / max(levels.numel(), 1))[:, None],
        histogram.reshape(family_count, level_count) / denominator[:, None],
    ), dim=1).cpu().tolist()
    result = {}
    for name, row in zip(names, values):
        result[name + "/mean_level"] = row[0]
        result[name + "/env_fraction"] = row[1]
        result.update((f"{name}/level_{level}_fraction", value) for level, value in enumerate(row[2:]))
    return result
