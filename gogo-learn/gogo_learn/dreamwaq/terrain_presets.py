"""Named terrain choices shared by the DreamWaQ GUI and teleop CLI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TerrainPreset:
    name: str
    label: str
    flat: bool = False
    terrain_types: tuple[str, ...] | None = None
    difficulty_range: tuple[float, float] | None = None


TERRAIN_PRESETS = {
    "mixed": TerrainPreset("mixed", "Mixed terrain"),
    "flat": TerrainPreset("flat", "Flat plane", flat=True),
    "stairs": TerrainPreset(
        "stairs", "Stairs", terrain_types=("pyramid_stairs", "pyramid_stairs_inv")
    ),
    "rough": TerrainPreset(
        "rough", "Rough and slopes",
        terrain_types=("random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv"),
    ),
    "boxes": TerrainPreset("boxes", "Boxes", terrain_types=("boxes",)),
    "low": TerrainPreset("low", "Low difficulty", difficulty_range=(0.0, 0.3)),
    "mid": TerrainPreset("mid", "Medium difficulty", difficulty_range=(0.3, 0.7)),
    "high": TerrainPreset("high", "High difficulty", difficulty_range=(0.7, 1.0)),
}

TERRAIN_PRESET_LABELS = {preset.label: name for name, preset in TERRAIN_PRESETS.items()}


def resolve_terrain_preset(name: str) -> TerrainPreset:
    key = str(name).strip().lower()
    try:
        return TERRAIN_PRESETS[key]
    except KeyError as exc:
        choices = ", ".join(TERRAIN_PRESETS)
        raise ValueError(f"Unknown terrain preset {name!r}; choose from {choices}") from exc


def preset_terrain_types(name: str, available_types) -> tuple[str, ...] | None:
    """Include a task's variable tread siblings when choosing the stairs preset."""
    requested = resolve_terrain_preset(name).terrain_types
    if requested is None:
        return None
    available = set(available_types)
    result = []
    for family in requested:
        result.append(family)
        if family in ("pyramid_stairs", "pyramid_stairs_inv") and family + "_variable" in available:
            result.append(family + "_variable")
    return tuple(result)


__all__ = ["TERRAIN_PRESETS", "TERRAIN_PRESET_LABELS", "TerrainPreset", "resolve_terrain_preset", "preset_terrain_types"]
