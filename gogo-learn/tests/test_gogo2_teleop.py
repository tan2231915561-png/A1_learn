"""Exercise gogo2 terrain selection without starting Kit or loading a checkpoint."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from gogo_learn.dreamwaq.terrain_presets import resolve_terrain_preset


def entry_functions():
    path = Path(__file__).parents[1] / 'training/isaaclab_dreamwaq_teleop_follow.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in {'build_parser', 'configure_env_cfg'}]
    namespace = {
        'argparse': argparse, 'DEFAULT_TASK': 'Gogo2-DreamWaQ-Flat-v0',
        'cli_args': NS(add_rsl_rl_args=lambda parser: None),
        'AppLauncher': NS(add_app_launcher_args=lambda parser: None),
        'resolve_terrain_preset': resolve_terrain_preset,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def environment(rough=False):
    generator = NS(sub_terrains={'random_rough': object()}) if rough else None
    return NS(scene=NS(terrain=NS(terrain_generator=generator)),
              terminations=NS(base_contact=object()), events=NS(),
              rewards=NS(), curriculum=NS(terrain_levels=object()))


def test_gogo2_default_teleop_uses_flat():
    functions = entry_functions()
    functions['args_cli'] = functions['build_parser']().parse_args([])
    cfg = environment()
    functions['configure_env_cfg'](cfg)
    assert cfg.scene.terrain.terrain_type == 'plane'


def test_gogo2_rough_teleop_keeps_its_available_terrain():
    functions = entry_functions()
    functions['args_cli'] = functions['build_parser']().parse_args([
        '--task', 'Gogo2-DreamWaQ-Rough-v0', '--terrain-preset', 'rough',
    ])
    cfg = environment(rough=True)
    functions['configure_env_cfg'](cfg)
    assert set(cfg.scene.terrain.terrain_generator.sub_terrains) == {'random_rough'}


def test_gogo2_explicit_unknown_terrain_still_errors():
    functions = entry_functions()
    functions['args_cli'] = functions['build_parser']().parse_args([
        '--task', 'Gogo2-DreamWaQ-Rough-v0', '--terrain-preset', 'rough',
        '--terrain-types', 'not_a_real_terrain',
    ])
    with pytest.raises(ValueError, match='Unknown terrain types'):
        functions['configure_env_cfg'](environment(rough=True))
