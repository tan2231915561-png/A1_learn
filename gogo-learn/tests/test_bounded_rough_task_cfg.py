"""The rough fix must reach train and play without importing recovery behavior."""
import importlib
import os
from unittest.mock import patch

from tests.pace_test_app import simulation_app  # noqa: F401
import gymnasium as gym
import isaaclab_ext.a1_locomotion  # noqa: F401
from isaaclab_ext.a1_locomotion.curriculum_rough_terrain import (
    HfCurriculumRoughTerrainCfg,
    curriculum_rough_terrain,
)
from isaaclab_ext.a1_locomotion.pace_dreamwaq_amp_env_cfg import (
    GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg,
    GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg,
)
import pytest


@pytest.mark.parametrize("task,parent", [
    ("Gogo-A1-PACE-DreamWaQ-AMP-Terrain-BoundedRough-v0",
     GogoA1PaceDreamWaQAMPTerrainCurriculumEnvCfg),
    ("Gogo-A1-PACE-DreamWaQ-AMP-BoundedRough-Play-v0",
     GogoA1PaceDreamWaQAMPContinuationPlayEnvCfg),
])
def test_bounded_rough_task_changes_only_rough(task, parent):
    assert task in gym.registry, "Bounded rough task must be registered"
    module, name = gym.spec(task).kwargs["env_cfg_entry_point"].split(":")
    cls = getattr(importlib.import_module(module), name)
    with patch.dict(os.environ, {"GOGO_TERRAIN_FLAT_RATIO": "0.25", "GOGO_TERRAIN_NUM_COLS": "200"}):
        before, after = parent(), cls()
    old = before.scene.terrain.terrain_generator.sub_terrains["random_rough"]
    new = after.scene.terrain.terrain_generator.sub_terrains["random_rough"]
    assert isinstance(new, HfCurriculumRoughTerrainCfg)
    assert new.function is curriculum_rough_terrain
    assert not isinstance(old, HfCurriculumRoughTerrainCfg)
    for field in ("proportion", "size", "border_width", "horizontal_scale", "vertical_scale", "slope_threshold"):
        assert getattr(new, field) == getattr(old, field)
    assert new.amplitude_range == (0.01, 0.05)
    assert new.downsampled_scale == 0.2
    old_cfg, new_cfg = before.to_dict(), after.to_dict()
    for cfg in (old_cfg, new_cfg):
        cfg["scene"]["terrain"]["terrain_generator"]["sub_terrains"].pop("random_rough")
    assert old_cfg == new_cfg, "The terrain fix must preserve dynamics, commands, rewards and observations"
