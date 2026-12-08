"""Write a collision audit and orthographic comparison figure without starting Kit."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
_usd = next((Path(importlib.util.find_spec('isaacsim').origin).parent / 'extscache').glob('omni.usd.libs-*'))
sys.path[:0] = [str(ROOT), str(_usd)]
_dll = [os.add_dll_directory(str(p)) for p in (_usd / 'bin', _usd / 'lib') if p.is_dir()]
from pxr import Gf, Usd, UsdGeom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Polygon
import numpy as np
from scipy.spatial import ConvexHull
from gogo_learn.gogo2.collisions import inspect_collisions


def render(stage, audit, output):
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    cache = UsdGeom.XformCache()
    trunk = stage.GetPrimAtPath(f'{stage.GetDefaultPrim().GetPath()}/trunk')
    origin = np.array(cache.GetLocalToWorldTransform(trunk).ExtractTranslation())
    visuals = {}
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Mesh):
            matrix = cache.GetLocalToWorldTransform(p)
            visuals[str(p.GetPath())] = np.array([matrix.Transform(Gf.Vec3d(v)) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    red, gray = '#dc3f35', '#657184'
    for ax, dims, title in zip(axes[0], ((0, 2), (1, 2)), ('整机侧视 X–Z', '整机正视 Y–Z')):
        for pts in visuals.values():
            xy = ((pts - origin) * 1000)[:, dims]
            hull = ConvexHull(xy)
            ax.add_patch(Polygon(xy[hull.vertices], facecolor=gray, edgecolor=gray, alpha=0.23, linewidth=0.7))
        for collider in audit['colliders']:
            if collider['type'] == 'Sphere':
                center = (np.array(collider['center_world_m']) - origin) * 1000
                ax.add_patch(Circle(center[list(dims)], collider['radius_mm'], fill=False, color=red, linewidth=1.1))
            else:
                matrix = Gf.Matrix4d(*[v for row in collider['transform_world'] for v in row])
                from itertools import product
                half = collider['size_local'] / 2
                corners = np.array([matrix.Transform(Gf.Vec3d(*v)) for v in product((-half, half), repeat=3)])
                xy = ((corners - origin) * 1000)[:, dims]
                hull = ConvexHull(xy)
                ax.add_patch(Polygon(xy[hull.vertices], fill=False, edgecolor=red, linewidth=1.1))
        ax.autoscale_view()
        ax.set_title(title)
        ax.set_xlabel(('X' if dims[0] == 0 else 'Y') + ' / mm')
        ax.set_ylabel('Z / mm')
        ax.set_aspect('equal')
        ax.grid(alpha=0.15)
    foot = audit['feet']['FL']
    center = np.array(foot['center_world_m'])
    pts = next(v for k, v in visuals.items() if k.endswith('/FL_foot_visual_1'))
    for ax, dims, title in zip(axes[1], ((0, 2), (1, 2)), ('左前脚侧视', '左前脚正视')):
        xy = ((pts - center) * 1000)[:, dims]
        hull = ConvexHull(xy)
        ax.add_patch(Polygon(xy[hull.vertices], facecolor=gray, edgecolor=gray, alpha=0.45, label='可视网格投影外轮廓'))
        ax.add_patch(Circle((0, 0), foot['radius_mm'], fill=False, linewidth=2, color=red, label='真实球形碰撞体'))
        ax.scatter([0], [0], s=15, color=red)
        sole = (foot['visual_bounds_min_m'][2] - center[2]) * 1000
        ax.axhline(sole, linestyle=':', color=gray, alpha=0.7)
        ax.annotate('', xy=(10.5, sole), xytext=(10.5, -foot['radius_mm']), arrowprops={'arrowstyle': '<->', 'color': red})
        ax.text(11.2, (sole-foot['radius_mm'])/2, f"{foot['sphere_bottom_below_visual_mm']:.2f} mm", va='center', color=red, fontsize=9)
        ax.set_title(f"{title}：碰撞球半径 {foot['radius_mm']:.2f} mm")
        ax.set_xlim(-12, 16)
        ax.set_ylim(-12, 12)
        ax.set_aspect('equal')
        ax.set_xlabel('相对球心 / mm')
        ax.set_ylabel('相对球心 Z / mm')
        ax.grid(alpha=0.15)
        ax.legend(loc='upper right', fontsize=8)
    fig.suptitle('gogo2 碰撞体核查：红色为碰撞体，灰色为可视网格投影（CAD 零位）', fontsize=14)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', type=Path, default=ROOT / 'assets/gogo2/gogo2_collisions.usda')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/collision_inspection')
    args = parser.parse_args()
    stage = Usd.Stage.Open(str(args.asset.resolve()))
    audit = inspect_collisions(stage)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'gogo2_collision_audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False), encoding='utf-8')
    render(stage, audit, args.output_dir / 'gogo2_collision_audit.png')
    print(json.dumps({'collider_count': len(audit['colliders']), 'feet': audit['feet']}, indent=2))
