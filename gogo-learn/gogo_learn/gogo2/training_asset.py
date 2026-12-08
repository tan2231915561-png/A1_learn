"""Compose training mass and drive limits while preserving the supplied USD."""
from pathlib import Path
import os

TARGET_MASS_KG = 1.0
MAX_TORQUE_NM = 7.0 * 9.80665 * 0.01


def prepare_training_asset(source: Path, output: Path):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError('Training layer must not overwrite its source')
    original = Usd.Stage.Open(str(source))
    masses = {str(p.GetPath()): UsdPhysics.MassAPI(p).GetMassAttr().Get()
              for p in original.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    total = sum(masses.values())
    root_path = original.GetDefaultPrim().GetPath()
    trunk_path = root_path.AppendChild('trunk')
    old_mass = masses[str(trunk_path)]
    new_mass = old_mass + max(0.0, TARGET_MASS_KG - total)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    root = stage.OverridePrim(root_path)
    root.GetReferences().AddReference(os.path.relpath(source, output.parent).replace('\\', '/'))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    trunk = stage.GetPrimAtPath(trunk_path)
    mass_api = UsdPhysics.MassAPI(trunk)
    inertia = mass_api.GetDiagonalInertiaAttr().Get()
    mass_api.GetMassAttr().Set(new_mass)
    mass_api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*[v * new_mass / old_mass for v in inertia]))
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            UsdPhysics.DriveAPI(prim, 'angular').GetMaxForceAttr().Set(MAX_TORQUE_NM)
    stage.GetRootLayer().Save()
    return {'source_mass_kg': total, 'total_mass_kg': total + new_mass - old_mass,
            'added_trunk_mass_kg': new_mass - old_mass, 'torque_nm': MAX_TORQUE_NM}
