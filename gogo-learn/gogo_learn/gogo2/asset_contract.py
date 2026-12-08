"""Rebase exported foot frames without changing the physical robot."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path


LEGS = ('FL', 'FR', 'RL', 'RR')
JOINT_ORDER = tuple(f'{leg}_{joint}_joint' for joint in ('hip', 'thigh', 'calf') for leg in LEGS)
FOOT_NAMES = tuple(f'{leg}_foot' for leg in LEGS)


def _physical_snapshot(stage):
    from pxr import UsdGeom, UsdPhysics
    cache = UsdGeom.XformCache()
    geometry, com, anchors = {}, {}, {}
    for prim in stage.Traverse():
        world = cache.GetLocalToWorldTransform(prim) if prim.IsA(UsdGeom.Xformable) else None
        if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Sphere):
            geometry[str(prim.GetPath())] = world
        if prim.HasAPI(UsdPhysics.MassAPI):
            center = UsdPhysics.MassAPI(prim).GetCenterOfMassAttr().Get()
            if center is not None and world is not None:
                com[str(prim.GetPath())] = world.Transform(center)
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for side in (0, 1):
                bodies = (joint.GetBody0Rel() if side == 0 else joint.GetBody1Rel()).GetTargets()
                if bodies:
                    body = stage.GetPrimAtPath(bodies[0])
                    local = (joint.GetLocalPos0Attr() if side == 0 else joint.GetLocalPos1Attr()).Get()
                    anchors[f'{prim.GetPath()}:{side}'] = cache.GetLocalToWorldTransform(body).Transform(local)
    return geometry, com, anchors


def _set_transform(prim, matrix):
    from pxr import UsdGeom
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    # Existing CAD exports already use this named operation.
    op = next((op for op in xf.GetOrderedXformOps() if op.GetOpName() == 'xformOp:transform'), None)
    if op is None:
        attr = prim.GetAttribute('xformOp:transform')
        op = UsdGeom.XformOp(attr) if attr else xf.AddTransformOp()
    op.Set(matrix)
    xf.SetXformOpOrder([op])


def prepare_asset(source: Path, output: Path) -> dict:
    """Write a relative override layer; reject incomplete models before writing."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output.exists():
        raise FileExistsError(f'Refusing to overwrite an asset: {output}')
    stage = Usd.Stage.Open(str(source))
    root = stage.GetDefaultPrim()
    if not root or not root.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise ValueError('Default prim must be an articulation root')
    prefix = str(root.GetPath())
    revolute = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    fixed = [p for p in stage.Traverse() if p.IsA(UsdPhysics.FixedJoint)]
    if set(revolute) != set(JOINT_ORDER) or len(fixed) != 4:
        raise ValueError('Expected exactly the 12 gogo2 revolute joints and four fixed foot joints')
    rigid = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    masses = {p.GetName(): float(p.GetAttribute('physics:mass').Get()) for p in rigid}
    if not all(math.isfinite(m) and m > 0 for m in masses.values()):
        raise ValueError('Every rigid body must have positive finite mass')
    for name in FOOT_NAMES:
        foot = stage.GetPrimAtPath(f'{prefix}/{name}')
        sphere = foot.GetChild('sf_collision_1') if foot else None
        if not sphere or not sphere.IsA(UsdGeom.Sphere):
            raise ValueError(f'Missing foot collision sphere: {name}')
    before = _physical_snapshot(stage)
    original_cache = UsdGeom.XformCache()
    changes = []
    for name in FOOT_NAMES:
        foot = stage.GetPrimAtPath(f'{prefix}/{name}')
        old_world = original_cache.GetLocalToWorldTransform(foot)
        center = original_cache.GetLocalToWorldTransform(foot.GetChild('sf_collision_1')).ExtractTranslation()
        new_world = Gf.Matrix4d(old_world)
        new_world.SetTranslateOnly(center)
        parent_world = original_cache.GetLocalToWorldTransform(foot.GetParent())
        children = [(c.GetPath(), original_cache.GetLocalToWorldTransform(c)) for c in foot.GetChildren() if c.IsA(UsdGeom.Xformable)]
        old_com = UsdPhysics.MassAPI(foot).GetCenterOfMassAttr().Get()
        attachments = []
        for joint_prim in fixed:
            joint = UsdPhysics.Joint(joint_prim)
            if joint.GetBody1Rel().GetTargets() == [foot.GetPath()]:
                attachments.append((joint_prim.GetPath(), old_world.Transform(joint.GetLocalPos1Attr().Get())))
        changes.append((foot.GetPath(), new_world * parent_world.GetInverse(), new_world,
                        children, old_world.Transform(old_com), attachments))
    output.parent.mkdir(parents=True, exist_ok=True)
    adapted = Usd.Stage.CreateNew(str(output))
    out_root = adapted.OverridePrim(root.GetPath())
    out_root.GetReferences().AddReference(Path(os.path.relpath(source, output.parent)).as_posix())
    adapted.SetDefaultPrim(out_root)
    UsdGeom.SetStageUpAxis(adapted, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(adapted, UsdGeom.GetStageMetersPerUnit(stage))
    for path, local, new_world, children, com_world, attachments in changes:
        foot = adapted.OverridePrim(path)
        _set_transform(foot, local)
        for child_path, child_world in children:
            _set_transform(adapted.OverridePrim(child_path), child_world * new_world.GetInverse())
        com = new_world.GetInverse().Transform(com_world)
        UsdPhysics.MassAPI(foot).GetCenterOfMassAttr().Set(Gf.Vec3f(*com))
        for joint_path, anchor_world in attachments:
            anchor = new_world.GetInverse().Transform(anchor_world)
            UsdPhysics.Joint(adapted.OverridePrim(joint_path)).GetLocalPos1Attr().Set(Gf.Vec3f(*anchor))
    adapted.GetRootLayer().Save()
    after = _physical_snapshot(adapted)
    errors = []
    for i, (a, b) in enumerate(zip(before, after)):
        if a.keys() != b.keys():
            raise ValueError('Adaptation changed physical component inventory')
        if i == 0:
            error = max(max(abs(a[k][r][c] - b[k][r][c]) for r in range(4) for c in range(4)) for k in a)
        else:
            error = max((a[k] - b[k]).GetLength() for k in a)
        errors.append(error)
    if max(errors) > 1e-7:
        raise ValueError(f'Physical frame invariance failed: {errors}')
    limits = {name: [float(revolute[name].GetAttribute(f'physics:{edge}Limit').Get()) for edge in ('lower', 'upper')] for name in JOINT_ORDER}
    drives = {name: {field: revolute[name].GetAttribute(f'drive:angular:physics:{field}').Get()
                     for field in ('maxForce', 'stiffness', 'damping')} for name in JOINT_ORDER}
    return {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'source_file': source.name, 'asset_file': output.name,
            'up_axis': str(UsdGeom.GetStageUpAxis(stage)), 'meters_per_unit': UsdGeom.GetStageMetersPerUnit(stage),
            'root_prim': prefix, 'revolute_joint_count': len(revolute), 'fixed_joint_count': len(fixed),
            'joint_order': list(JOINT_ORDER), 'foot_names': list(FOOT_NAMES), 'body_masses_kg': masses,
            'total_mass_kg': sum(masses.values()), 'joint_limits_deg': limits, 'usd_drives': drives,
            'max_geometry_error_m': errors[0], 'max_com_error_m': errors[1], 'max_joint_anchor_error_m': errors[2],
            'drive_policy': 'Preserve authored USD values; not identified hardware parameters',
            'training_started': False}
