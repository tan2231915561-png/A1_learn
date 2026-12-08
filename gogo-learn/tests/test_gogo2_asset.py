"""Physical invariants for the supplied robot; run without starting Kit."""
from pathlib import Path
import hashlib
import importlib.util
import os
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Reuse the installed simulator's USD build, rather than installing another ABI.
_isaac = importlib.util.find_spec('isaacsim')
_usd = next((Path(_isaac.origin).parent / 'extscache').glob('omni.usd.libs-*'))
sys.path.insert(0, str(_usd))
_dll = [os.add_dll_directory(str(p)) for p in (_usd / 'bin', _usd / 'lib') if p.is_dir()]
from pxr import Gf, Usd, UsdGeom, UsdPhysics

SOURCE = ROOT / 'assets/gogo2/inspection_modified_final.usd'


def test_asset_adapter_preserves_physics_and_places_feet_at_collision_centers(tmp_path):
    from gogo_learn.gogo2.asset_contract import prepare_asset
    before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    output = tmp_path / 'gogo2.usda'
    report = prepare_asset(SOURCE, output)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == before
    assert report['source_sha256'] == before
    assert report['revolute_joint_count'] == 12
    assert report['fixed_joint_count'] == 4
    assert report['total_mass_kg'] == pytest.approx(0.6690734433941543)
    assert report['max_geometry_error_m'] < 1e-7
    assert report['max_com_error_m'] < 1e-7
    assert report['max_joint_anchor_error_m'] < 1e-7
    source = Usd.Stage.Open(str(SOURCE))
    stage = Usd.Stage.Open(str(output))
    cache = UsdGeom.XformCache()
    for leg in ('FL', 'FR', 'RL', 'RR'):
        foot = stage.GetPrimAtPath(f'/generated_robot/{leg}_foot')
        sphere = foot.GetChild('sf_collision_1')
        a = cache.GetLocalToWorldTransform(foot).ExtractTranslation()
        b = cache.GetLocalToWorldTransform(sphere).ExtractTranslation()
        assert (a - b).GetLength() < 1e-7
        for name in ('hip', 'thigh', 'calf'):
            path = f'/generated_robot/{leg}_{name}_joint'
            for attr in ('physics:lowerLimit', 'physics:upperLimit'):
                assert stage.GetPrimAtPath(path).GetAttribute(attr).Get() == source.GetPrimAtPath(path).GetAttribute(attr).Get()


def test_invalid_asset_is_rejected_before_creating_output(tmp_path):
    from gogo_learn.gogo2.asset_contract import prepare_asset
    bad = tmp_path / 'bad.usda'
    stage = Usd.Stage.CreateNew(str(bad))
    root = UsdGeom.Xform.Define(stage, '/robot').GetPrim()
    stage.SetDefaultPrim(root)
    stage.GetRootLayer().Save()
    output = tmp_path / 'gogo2.usda'
    with pytest.raises(ValueError, match='articulation|joint'):
        prepare_asset(bad, output)
    assert not output.exists()
