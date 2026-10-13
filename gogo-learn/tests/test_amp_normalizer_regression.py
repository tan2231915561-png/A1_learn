from __future__ import annotations

from io import BytesIO

import pytest
import torch

from gogo_learn.dreamwaq.amp_style import AMPStateNormalizer


def make_normalizer(width: int = 3) -> AMPStateNormalizer:
    return AMPStateNormalizer(torch.zeros(width), torch.ones(width))


def test_constant_data_does_not_accumulate_epsilon() -> None:
    normalizer = make_normalizer(1)
    batch = torch.full((64, 1), 0.314)
    for _ in range(1000):
        normalizer.update(batch)
    assert normalizer.std.item() == pytest.approx(0.01, abs=1e-6)
    assert normalizer.var.item() < 1e-7


def test_reference_moments_are_independent_of_batch_partition() -> None:
    data = torch.tensor(
        [[0.302, -0.6, 0.01], [0.315, 0.8, -0.02], [0.322, 0.3, 0.04], [0.310, -0.1, -0.03]],
        dtype=torch.float64,
    )
    together, partitioned = make_normalizer(), make_normalizer()
    together.update(data)
    for batch in (data[:1], data[1:3], data[3:]):
        partitioned.update(batch)
    count = len(data) + 1e-4
    expected_mean = data.sum(0) / count
    expected_var = (data.square().sum(0) + 1e-4) / count - expected_mean.square()
    assert together.mean.dtype == torch.float64
    assert together.var.dtype == torch.float64
    torch.testing.assert_close(together.mean, expected_mean, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(together.var, expected_var, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(partitioned.var, together.var, rtol=1e-12, atol=1e-12)


def test_normalization_preserves_input_dtype_and_reference_epsilon() -> None:
    normalizer = make_normalizer(1)
    normalizer.update(torch.tensor([[0.3], [0.32]]))
    values = torch.tensor([[0.33], [100.0]], dtype=torch.float32)
    expected = ((values.double() - normalizer.mean) / torch.sqrt(normalizer.var + 1e-4)).clamp(-10, 10)
    result = normalizer(values)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, expected.float())


def test_saved_statistics_resume_without_changing_moments() -> None:
    original, restored = make_normalizer(), make_normalizer()
    original.update(torch.tensor([[0.3, 0.8, 0.1], [0.32, -0.2, -0.1]]))
    stream = BytesIO()
    torch.save(original.state_dict(), stream)
    stream.seek(0)
    state = torch.load(stream, weights_only=True)
    assert "var" in state and "format_version" in state
    assert "std" not in state
    restored.load_state_dict(state)
    batch = torch.tensor([[0.314, 0.3, 0.02]])
    original.update(batch)
    restored.update(batch)
    for name in ("mean", "var", "count"):
        torch.testing.assert_close(getattr(restored, name), getattr(original, name), rtol=0, atol=0)


def test_legacy_statistics_require_explicit_amp_reset() -> None:
    normalizer = make_normalizer()
    with pytest.raises(ValueError, match="legacy.*reset"):
        normalizer.load_state_dict({"mean": torch.zeros(3), "std": torch.full((3,), 3.32), "count": torch.tensor(1e9)})


def test_unknown_version_and_invalid_variance_are_rejected() -> None:
    normalizer = make_normalizer()
    state = {key: value.clone() for key, value in normalizer.state_dict().items()}
    state["format_version"] = torch.tensor(999)
    with pytest.raises(ValueError, match="version"):
        normalizer.load_state_dict(state)
    state["format_version"] = torch.tensor(2)
    state["var"] = torch.full((3,), -1.0)
    with pytest.raises(ValueError, match="variance"):
        normalizer.load_state_dict(state)
