"""CPU geometry tests; the installed IsaacLab contract is loaded without Kit."""

from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2, 7, 19, 42, 123, 2026)


def generate(difficulty, **kwargs):
    module = importlib.import_module("gogo_learn.dreamwaq.rough_terrain")
    return module.curriculum_rough_height_field(difficulty, **{"size": (7.5, 7.5), **kwargs})


@pytest.fixture(autouse=True)
def preserve_numpy_random_state():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("difficulty,amplitude", [(0.0, 0.01), (0.5, 0.03), (1.0, 0.05)])
def test_signed_amplitude_shape_and_quantization(seed, difficulty, amplitude):
    np.random.seed(seed)
    field = generate(difficulty)
    assert field.shape == (75, 75)
    assert field.dtype == np.int16
    heights = field.astype(float) * 0.005
    assert -amplitude - 1e-12 <= heights.min() < 0.0
    assert 0.0 < heights.max() <= amplitude + 1e-12
    assert np.max(np.abs(heights)) == pytest.approx(amplitude)


def test_same_seed_reproduces_and_difficulty_changes_terrain():
    np.random.seed(42)
    easy = generate(0.0)
    np.random.seed(42)
    hard = generate(1.0)
    np.random.seed(42)
    repeated = generate(1.0)
    np.testing.assert_array_equal(hard, repeated)
    assert not np.array_equal(easy, hard)
    assert np.std(hard) > 4 * np.std(easy)
    assert not np.array_equal(hard, generate(1.0))


@pytest.mark.parametrize("difficulty", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_bilinear_interpolation_at_known_knots_and_midpoints(monkeypatch, difficulty):
    # Two coarse knots per axis at 0 and 0.2 m, fine samples every 0.1 m.
    def saddle(low, high, size):
        return np.array([[low, high], [high, low]])

    monkeypatch.setattr(np.random, "uniform", saddle)
    field = generate(difficulty, size=(0.3, 0.3))
    units = 2 + 8 * difficulty
    expected = [[-units, 0, units], [0, 0, 0], [units, 0, -units]]
    np.testing.assert_array_equal(field, expected)


def test_interpolation_has_no_overshoot_or_flattened_peaks(monkeypatch):
    coarse = np.array([[-1, -1, 1, 1]] * 4, dtype=float)
    monkeypatch.setattr(np.random, "uniform", lambda low, high, size: coarse * high)
    field = generate(1.0, size=(0.7, 0.7))
    np.testing.assert_array_equal(field[::2, ::2], coarse * 10)
    np.testing.assert_array_equal(field[1], [-10, -10, -10, 0, 10, 10, 10])
    assert field.min() == -10
    assert field.max() == 10


@pytest.mark.parametrize("difficulty", [0.01, 0.11, 0.33, 0.99])
def test_quantization_never_rounds_outside_nonintegral_amplitude(difficulty):
    np.random.seed(42)
    amplitude = 0.01 + difficulty * 0.04
    heights = generate(difficulty).astype(float) * 0.005
    assert np.max(np.abs(heights)) <= amplitude


@pytest.mark.parametrize("size,shape", [((0.3, 0.7), (3, 7)), ((7.5, 5.5), (75, 55)), ((0.95, 1.05), (9, 10))])
def test_rectangular_and_fractional_sizes_follow_height_field_contract(size, shape):
    assert generate(0.5, size=size).shape == shape


def test_custom_scales_are_used_and_zero_amplitude_is_flat():
    np.random.seed(42)
    field = generate(1.0, size=(1.0, 1.5), horizontal_scale=0.05, vertical_scale=0.002,
                     downsampled_scale=0.1, amplitude_range=(0.008, 0.016))
    assert field.shape == (20, 30)
    assert np.max(np.abs(field)) <= 8
    np.testing.assert_array_equal(generate(0.5, amplitude_range=(0.0, 0.0)), np.zeros((75, 75)))


@pytest.mark.parametrize("difficulty", [-0.01, 1.01, np.nan, np.inf, -np.inf, None, "0.5", True])
def test_invalid_difficulty_is_rejected(difficulty):
    with pytest.raises(ValueError, match="difficulty"):
        generate(difficulty)


@pytest.mark.parametrize("kwargs,parameter", [
    ({"size": (0.0, 8.0)}, "size"),
    ({"size": (-1.0, 8.0)}, "size"),
    ({"size": (np.nan, 8.0)}, "size"),
    ({"size": (8.0, np.inf)}, "size"),
    ({"size": (0.1, 8.0)}, "size"),
    ({"size": (8.0,)}, "size"),
    ({"size": None}, "size"),
    ({"horizontal_scale": 0.0}, "horizontal_scale"),
    ({"horizontal_scale": np.nan}, "horizontal_scale"),
    ({"horizontal_scale": -0.1}, "horizontal_scale"),
    ({"vertical_scale": 0.0}, "vertical_scale"),
    ({"vertical_scale": -0.005}, "vertical_scale"),
    ({"vertical_scale": np.inf}, "vertical_scale"),
    ({"downsampled_scale": 0.05}, "downsampled_scale"),
    ({"downsampled_scale": np.nan}, "downsampled_scale"),
    ({"downsampled_scale": None}, "downsampled_scale"),
    ({"amplitude_range": (-0.01, 0.05)}, "amplitude_range"),
    ({"amplitude_range": (0.05, 0.01)}, "amplitude_range"),
    ({"amplitude_range": (0.01, np.inf)}, "amplitude_range"),
    ({"amplitude_range": (0.01,)}, "amplitude_range"),
    ({"amplitude_range": None}, "amplitude_range"),
    ({"amplitude_range": (0.01, 200.0)}, "int16"),
])
def test_invalid_parameters_are_rejected_before_random_sampling(kwargs, parameter):
    np.random.seed(42)
    expected_next = np.random.random()
    np.random.seed(42)
    with pytest.raises(ValueError, match=parameter):
        generate(0.5, **kwargs)
    assert np.random.random() == expected_next


def _exec_source(path, namespace, *, skip_imports=(), definitions=None):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    if definitions is not None:
        tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                     and node.name in definitions]
        assert len(tree.body) == len(definitions)
    else:
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.ImportFrom) and node.module in skip_imports
        )]
    exec(compile(tree, str(path), "exec"), namespace)


@pytest.fixture
def installed_contract(monkeypatch):
    lab_root = Path(os.environ.get("ISAACLAB_PATH", "D:/NVIDIA/IsaacLab"))
    lab = lab_root / "source/isaaclab/isaaclab"
    if not (lab / "terrains/height_field/utils.py").is_file():
        pytest.skip("Installed IsaacLab source unavailable; set ISAACLAB_PATH for contract tests")

    # Execute the installed definitions, omitting only package imports that start Kit.
    # configclass's dict conversion helpers are not used by these geometry tests.
    module = ModuleType("_cpu_curriculum_rough_terrain")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    namespace = vars(module)
    _exec_source(lab / "utils/configclass.py", namespace, skip_imports=("dict",))
    _exec_source(lab / "terrains/sub_terrain_cfg.py", namespace, skip_imports=("isaaclab.utils",))
    _exec_source(lab / "terrains/height_field/hf_terrains_cfg.py", namespace,
                 definitions={"HfTerrainBaseCfg"})
    _exec_source(lab / "terrains/height_field/utils.py", namespace)
    _exec_source(ROOT / "isaaclab_ext/a1_locomotion/curriculum_rough_terrain.py", namespace,
                 skip_imports=("isaaclab.terrains.height_field.hf_terrains_cfg",
                               "isaaclab.terrains.height_field.utils", "isaaclab.utils"))
    return module


def test_cfg_inherits_generator_fields_and_uses_installed_decorator(installed_contract):
    module = installed_contract
    cfg = module.HfCurriculumRoughTerrainCfg()
    base = module.HfTerrainBaseCfg()
    assert isinstance(cfg, module.HfTerrainBaseCfg)
    for name in ("size", "border_width", "horizontal_scale", "vertical_scale", "slope_threshold"):
        assert getattr(cfg, name) == getattr(base, name)
    assert cfg.amplitude_range == (0.01, 0.05)
    assert cfg.downsampled_scale == 0.2
    assert cfg.function is module.curriculum_rough_terrain
    assert cfg.function.__wrapped__.__name__ == "curriculum_rough_terrain"
    assert cfg.function.__code__.co_filename.endswith("utils.py")
    assert cfg.copy().function is cfg.function


@pytest.mark.parametrize("size,border", [((8.0, 8.0), 0.25), ((8.0, 6.0), 0.0), ((4.5, 5.5), 0.1)])
def test_installed_wrapper_shape_border_origin_and_config_preservation(installed_contract, size, border):
    module = installed_contract
    cfg = module.HfCurriculumRoughTerrainCfg(size=size, border_width=border, slope_threshold=0.75)
    before = vars(cfg).copy()
    captured = {}
    converter = module.convert_height_field_to_mesh

    def capture(field, horizontal_scale, vertical_scale, slope_threshold):
        captured["field"] = field.copy()
        return converter(field, horizontal_scale, vertical_scale, slope_threshold)

    module.convert_height_field_to_mesh = capture
    np.random.seed(42)
    meshes, origin = cfg.function(1.0, cfg)
    assert vars(cfg) == before
    assert len(meshes) == 1
    field = captured["field"]
    expected_shape = tuple(int(dim / 0.1) + 1 for dim in size)
    assert field.shape == expected_shape
    border_pixels = int(border / 0.1) + 1
    assert not field[:border_pixels].any()
    assert not field[-border_pixels:].any()
    assert not field[:, :border_pixels].any()
    assert not field[:, -border_pixels:].any()
    interior_size = tuple((dim - 2 * border_pixels) * 0.1 for dim in expected_shape)
    np.random.seed(42)
    np.testing.assert_array_equal(field[border_pixels:-border_pixels, border_pixels:-border_pixels],
                                  generate(1.0, size=interior_size))
    x1, x2 = (int((size[0] * 0.5 + offset) / 0.1) for offset in (-1, 1))
    y1, y2 = (int((size[1] * 0.5 + offset) / 0.1) for offset in (-1, 1))
    np.testing.assert_allclose(origin, [size[0] / 2, size[1] / 2, field[x1:x2, y1:y2].max() * 0.005])
    mesh = meshes[0]
    assert mesh.vertices.shape == (np.prod(expected_shape), 3)
    assert len(mesh.faces) == 2 * (expected_shape[0] - 1) * (expected_shape[1] - 1)
    np.testing.assert_allclose(mesh.bounds[:, :2], [[0, 0], list(size)], atol=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_default_slopes_do_not_trigger_installed_mesh_correction(installed_contract, seed, difficulty):
    module = installed_contract
    np.random.seed(seed)
    field = np.pad(generate(difficulty), 3)
    axis_differences = [np.diff(field, axis=0), np.diff(field, axis=1)]
    diagonal_differences = [field[1:, 1:] - field[:-1, :-1], field[1:, :-1] - field[:-1, 1:]]
    assert max(np.max(np.abs(delta)) * 0.005 / 0.1 for delta in axis_differences) < 0.75
    assert max(np.max(np.abs(delta)) * 0.005 / (np.sqrt(2) * 0.1)
               for delta in diagonal_differences) < 0.75
    # The converter uses horizontal_scale even for diagonals, and a strict >.
    # Equality (15 vertical units) must not cause vertical-surface correction.
    assert max(np.max(np.abs(delta)) for delta in axis_differences + diagonal_differences) <= 15
    vertices, faces = module.convert_height_field_to_mesh(field, 0.1, 0.005, 0.75)
    uncorrected, _ = module.convert_height_field_to_mesh(field, 0.1, 0.005, None)
    np.testing.assert_array_equal(vertices, uncorrected)
    points = vertices[faces]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    assert np.all(np.abs(normals[:, 2]) > 1e-8)


def test_wrapper_honors_custom_inherited_scales(installed_contract):
    cfg = installed_contract.HfCurriculumRoughTerrainCfg(
        size=(4.0, 3.0), border_width=0.1, horizontal_scale=0.05,
        vertical_scale=0.002, slope_threshold=None, amplitude_range=(0.008, 0.016), downsampled_scale=0.1,
    )
    np.random.seed(42)
    meshes, origin = cfg.function(1.0, cfg)
    assert len(meshes[0].vertices) == 81 * 61
    heights = meshes[0].vertices[:, 2]
    assert np.max(np.abs(heights)) <= 0.016 + 1e-8
    np.testing.assert_allclose(heights / 0.002, np.rint(heights / 0.002), atol=1e-6)
    np.testing.assert_allclose(origin[:2], [2.0, 1.5])
    assert cfg.size == (4.0, 3.0)


def test_wrapper_rejects_invalid_cfg(installed_contract):
    cfg = installed_contract.HfCurriculumRoughTerrainCfg(size=(8.0, 8.0), border_width=0.05)
    with pytest.raises(ValueError, match="border width"):
        cfg.function(0.5, cfg)
    cfg = installed_contract.HfCurriculumRoughTerrainCfg(downsampled_scale=0.01)
    with pytest.raises(ValueError, match="downsampled_scale"):
        cfg.function(0.5, cfg)
