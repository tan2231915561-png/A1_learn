"""Inspect and edit explicit USD collision primitives without changing CAD visuals."""
from itertools import product
import math
import os
from pathlib import Path

from .asset_contract import LEGS, _set_transform


def _world_points(stage, prim):
    from pxr import Gf, UsdGeom
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    return [matrix.Transform(Gf.Vec3d(p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]


def inspect_collisions(stage, root_path=None):
    from pxr import Gf, UsdGeom, UsdPhysics
    root = stage.GetPrimAtPath(root_path) if root_path else stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    colliders = []
    feet = {}
    for prim in stage.Traverse():
        if not prim.GetPath().HasPrefix(root.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        matrix = cache.GetLocalToWorldTransform(prim)
        center = matrix.ExtractTranslation()
        row = {'path': str(prim.GetPath()), 'type': prim.GetTypeName(),
               'enabled': UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),
               'center_world_m': list(center),
               'transform_world': [[float(matrix[r][c]) for c in range(4)] for r in range(4)]}
        if prim.IsA(UsdGeom.Sphere):
            scales = [matrix.TransformDir(Gf.Vec3d(*(1 if j == i else 0 for j in range(3)))).GetLength() for i in range(3)]
            if max(scales) - min(scales) > 1e-6:
                raise ValueError(f'Nonuniform sphere scale needs separate inspection: {prim.GetPath()}')
            radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get() * scales[0]
            row['radius_mm'] = radius * 1000
            # A rotated enclosing cube overestimates a sphere's physical bounds.
            row['bounds_min_m'] = [float(v - radius) for v in center]
            row['bounds_max_m'] = [float(v + radius) for v in center]
        elif prim.IsA(UsdGeom.Cube):
            size = UsdGeom.Cube(prim).GetSizeAttr().Get()
            corners = [matrix.Transform(Gf.Vec3d(*v)) for v in product((-size/2, size/2), repeat=3)]
            row['bounds_min_m'] = [min(p[i] for p in corners) for i in range(3)]
            row['bounds_max_m'] = [max(p[i] for p in corners) for i in range(3)]
            row['size_local'] = size
            row['side_lengths_mm'] = [size * matrix.TransformDir(Gf.Vec3d(*(1 if j == i else 0 for j in range(3)))).GetLength() * 1000 for i in range(3)]
        else:
            raise ValueError(f'Unsupported collision primitive: {prim.GetPath()}')
        colliders.append(row)
        leg = prim.GetParent().GetName().removesuffix('_foot')
        if leg in LEGS and prim.GetParent().GetName().endswith('_foot'):
            visual = prim.GetParent().GetChild(f'{leg}_foot_visual_1')
            points = _world_points(stage, visual)
            low = [min(p[i] for p in points) for i in range(3)]
            high = [max(p[i] for p in points) for i in range(3)]
            feet[leg] = {
                'radius_mm': row['radius_mm'], 'center_world_m': list(center),
                'visual_bounds_min_m': low, 'visual_bounds_max_m': high,
                'visual_span_mm': [(high[i] - low[i]) * 1000 for i in range(3)],
                'sphere_bottom_below_visual_mm': (low[2] - row['bounds_min_m'][2]) * 1000,
                'max_visual_radius_from_sphere_mm': max((p - center).GetLength() for p in points) * 1000,
            }
    return {'colliders': colliders, 'feet': feet}


def create_collision_layer(source, output):
    """Create an editable reference layer with the same 17 existing primitives."""
    from pxr import Usd, UsdGeom, UsdPhysics
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output == source:
        raise FileExistsError(output)
    original = Usd.Stage.Open(str(source))
    root = original.GetDefaultPrim()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    target_root = stage.OverridePrim(root.GetPath())
    target_root.GetReferences().AddReference(Path(os.path.relpath(source, output.parent)).as_posix())
    stage.SetDefaultPrim(target_root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    for prim in original.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        target = stage.OverridePrim(prim.GetPath())
        UsdPhysics.CollisionAPI(target).GetCollisionEnabledAttr().Set(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
        _set_transform(target, UsdGeom.Xformable(prim).GetLocalTransformation())
        if prim.IsA(UsdGeom.Sphere):
            UsdGeom.Sphere(target).GetRadiusAttr().Set(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        elif prim.IsA(UsdGeom.Cube):
            UsdGeom.Cube(target).GetSizeAttr().Set(UsdGeom.Cube(prim).GetSizeAttr().Get())
    stage.GetRootLayer().Save()
    return output


def edit_foot_collisions(stage, *, radius_mm=None, offset_mm=None):
    """Set radius and absolute center offset in each rebased foot's local CAD axes."""
    from pxr import Gf, UsdGeom
    if radius_mm is not None and (not math.isfinite(radius_mm) or radius_mm <= 0):
        raise ValueError('Foot radius must be finite and positive')
    if offset_mm is not None and (len(offset_mm) != 3 or not all(math.isfinite(v) for v in offset_mm)):
        raise ValueError('Foot offset must contain three finite values')
    root = stage.GetDefaultPrim().GetPath()
    for leg in LEGS:
        prim = stage.GetPrimAtPath(f'{root}/{leg}_foot/sf_collision_1')
        if not prim.IsA(UsdGeom.Sphere):
            raise ValueError(f'Expected a foot sphere: {prim.GetPath()}')
        if radius_mm is not None:
            UsdGeom.Sphere(prim).GetRadiusAttr().Set(radius_mm / 1000)
        if offset_mm is not None:
            matrix = UsdGeom.Xformable(prim).GetLocalTransformation()
            matrix.SetTranslateOnly(Gf.Vec3d(*(v / 1000 for v in offset_mm)))
            _set_transform(prim, matrix)


def show_collision_geometry(stage, root_path, *, only=False):
    """Render actual collision Gprims; visibility/material edits do not affect physics."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    root = stage.GetPrimAtPath(root_path)
    material = UsdShade.Material.Define(stage, '/World/Gogo2CollisionDebugMaterial')
    shader = UsdShade.Shader.Define(stage, '/World/Gogo2CollisionDebugMaterial/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.08, 0.03))
    shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(1.0 if only else 0.28)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    shown, hidden, preserved = 0, 0, 0
    for prim in list(stage.Traverse()):
        if not prim.GetPath().HasPrefix(root.GetPath()) or not prim.IsA(UsdGeom.Gprim):
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            UsdGeom.Imageable(prim).MakeVisible()
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            physics_material, _ = binding.ComputeBoundMaterial('physics')
            binding.Bind(material)
            if physics_material:
                binding.Bind(physics_material, materialPurpose='physics')
                preserved += 1
            shown += 1
        elif only:
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden += 1
    return {'shown_colliders': shown, 'hidden_visuals': hidden, 'only': only,
            'physics_material_bindings_preserved': preserved}
