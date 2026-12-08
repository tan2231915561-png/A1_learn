"""Collision changes must be explicit and independent of visual/mass geometry."""
from pathlib import Path
import importlib.util
import os
import sys

import pytest

_usd = next((Path(importlib.util.find_spec('isaacsim').origin).parent / 'extscache').glob('omni.usd.libs-*'))
sys.path.insert(0, str(_usd))
_dll = [os.add_dll_directory(str(p)) for p in (_usd / 'bin', _usd / 'lib') if p.is_dir()]
from pxr import Usd, UsdGeom

ASSET = Path(__file__).parents[1] / 'assets/gogo2/gogo2.usda'


def test_editable_collision_layer_preserves_existing_geometry(tmp_path):
    from gogo_learn.gogo2.collisions import create_collision_layer, inspect_collisions
    path = tmp_path / 'collisions.usda'
    create_collision_layer(ASSET, path)
    before = inspect_collisions(Usd.Stage.Open(str(ASSET)))
    after = inspect_collisions(Usd.Stage.Open(str(path)))
    assert len(after['colliders']) == 17
    assert before == after
    foot = after['feet']['FL']
    assert foot['radius_mm'] == pytest.approx(9.08792563)
    assert foot['sphere_bottom_below_visual_mm'] == pytest.approx(1.87397225, abs=1e-4)


def test_foot_edits_only_change_requested_collision_geometry(tmp_path):
    from gogo_learn.gogo2.collisions import create_collision_layer, edit_foot_collisions, inspect_collisions
    from gogo_learn.gogo2.asset_contract import _physical_snapshot
    path = tmp_path / 'collisions.usda'
    create_collision_layer(ASSET, path)
    stage = Usd.Stage.Open(str(path))
    before = _physical_snapshot(stage)
    old = inspect_collisions(stage)
    edit_foot_collisions(stage, radius_mm=8.7, offset_mm=(0, 0, 1))
    new = inspect_collisions(stage)
    for leg in ('FL', 'FR', 'RL', 'RR'):
        assert new['feet'][leg]['radius_mm'] == pytest.approx(8.7)
        assert new['feet'][leg]['center_world_m'][2] == pytest.approx(old['feet'][leg]['center_world_m'][2] + 0.001)
    after = _physical_snapshot(stage)
    # Collider transforms may move; visual geometry, COM and joint anchors must not.
    for key, value in before[0].items():
        if 'sf_collision' not in key:
            assert value == after[0][key]
    assert before[1:] == after[1:]
    with pytest.raises(ValueError):
        edit_foot_collisions(stage, radius_mm=-1)


def test_collision_display_does_not_change_physics(tmp_path):
    from gogo_learn.gogo2.collisions import create_collision_layer, inspect_collisions, show_collision_geometry
    path = tmp_path / 'collisions.usda'
    create_collision_layer(ASSET, path)
    stage = Usd.Stage.Open(str(path))
    before = inspect_collisions(stage)
    result = show_collision_geometry(stage, '/generated_robot', only=True)
    assert result['shown_colliders'] == 17
    assert result['hidden_visuals'] == 17
    assert before == inspect_collisions(stage)
    foot = stage.GetPrimAtPath('/generated_robot/FL_foot')
    assert UsdGeom.Imageable(foot.GetChild('sf_collision_1')).ComputeVisibility() == 'inherited'
    assert UsdGeom.Imageable(foot.GetChild('FL_foot_visual_1')).ComputeVisibility() == 'invisible'


def test_display_preserves_a_physics_material_bound_for_all_purposes(tmp_path):
    from pxr import UsdPhysics, UsdShade
    from gogo_learn.gogo2.collisions import create_collision_layer, show_collision_geometry
    path = tmp_path / 'collisions.usda'
    create_collision_layer(ASSET, path)
    stage = Usd.Stage.Open(str(path))
    foot = stage.GetPrimAtPath('/generated_robot/FL_foot/sf_collision_1')
    rubber = UsdShade.Material.Define(stage, '/Rubber')
    UsdPhysics.MaterialAPI.Apply(rubber.GetPrim()).CreateStaticFrictionAttr(0.6)
    UsdShade.MaterialBindingAPI.Apply(foot).Bind(rubber)
    show_collision_geometry(stage, '/generated_robot')
    resolved, _ = UsdShade.MaterialBindingAPI(foot).ComputeBoundMaterial('physics')
    assert resolved.GetPath() == rubber.GetPath()
