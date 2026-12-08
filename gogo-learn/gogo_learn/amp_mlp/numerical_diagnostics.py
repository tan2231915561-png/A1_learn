from __future__ import annotations

from collections import deque
import copy
import math
from numbers import Real
from typing import Any, Iterable, Mapping

import torch


def _json_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return _json_safe(value.detach().cpu().item())
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Real) and not isinstance(value, bool):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def _finite_float(value: torch.Tensor) -> float | None:
    value = value.detach().to(dtype=torch.float64)
    if value.numel() != 1:
        raise ValueError(f"expected a scalar tensor, got shape {tuple(value.shape)}")
    number = float(value.cpu().item())
    return number if math.isfinite(number) else None


class NumericalAnomalyError(FloatingPointError):
    """Raised at the first detected numerical anomaly in the MLP path."""

    def __init__(self, event: dict[str, Any]) -> None:
        self.event = event
        label = event.get("label", "unknown")
        classification = event.get("classification", "numerical_anomaly")
        super().__init__(f"{classification} in {label}")


class NumericalTraceCollector:
    """Collect JSON-safe tensor diagnostics and stop at the first bad value."""

    def __init__(
        self,
        *,
        thresholds: Mapping[str, float] | None = None,
        ring_size: int = 64,
        enabled: bool = True,
        raise_on_anomaly: bool = True,
        top_k: int = 8,
    ) -> None:
        if ring_size <= 0:
            raise ValueError("ring_size must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.thresholds = {str(key): float(value) for key, value in (thresholds or {}).items()}
        if any(not math.isfinite(value) or value < 0.0 for value in self.thresholds.values()):
            raise ValueError("diagnostic thresholds must be finite and non-negative")
        self.enabled = bool(enabled)
        self.raise_on_anomaly = bool(raise_on_anomaly)
        self.top_k = int(top_k)
        self._records: dict[str, dict[str, Any]] = {}
        self._ring: deque[dict[str, Any]] = deque(maxlen=int(ring_size))
        self.first_anomaly: dict[str, Any] | None = None

    @staticmethod
    def _normalize_env_ids(env_ids: torch.Tensor | Iterable[int] | None, env_count: int) -> list[int]:
        if env_ids is None:
            return list(range(env_count))
        if isinstance(env_ids, torch.Tensor):
            values = env_ids.detach().cpu().reshape(-1).tolist()
        else:
            values = list(env_ids)
        if len(values) != env_count:
            raise ValueError(f"env_ids length {len(values)} does not match env count {env_count}")
        return [int(value) for value in values]

    def _summary(
        self,
        label: str,
        tensor: torch.Tensor,
        *,
        threshold: float | None,
        env_ids: torch.Tensor | Iterable[int] | None,
    ) -> tuple[dict[str, Any], list[int], list[int]]:
        detached = tensor.detach()
        # Keep reductions on the original device/dtype. Converting every rollout
        # batch to float64 and ranking every environment made diagnostics dominate
        # the Isaac Sim step time. We only materialize detailed offender values
        # after a threshold/non-finite condition is actually observed.
        numeric = detached if (detached.is_floating_point() or detached.is_complex()) else detached.to(dtype=torch.float32)
        flat = numeric.reshape(-1)
        finite_mask = torch.isfinite(numeric)
        finite_flat = flat[finite_mask.reshape(-1)]
        finite_count = int(finite_flat.numel())
        total_count = int(flat.numel())
        env_count = int(numeric.shape[0]) if numeric.ndim > 0 else 0
        normalized_env_ids = self._normalize_env_ids(env_ids, env_count) if env_count else []

        summary: dict[str, Any] = {
            "label": label,
            "shape": list(detached.shape),
            "dtype": str(detached.dtype),
            "numel": total_count,
            "finite": bool(finite_mask.all().item()),
            "finite_count": finite_count,
            "nonfinite_count": total_count - finite_count,
            "nan_count": int(torch.isnan(numeric).sum().item()),
            "posinf_count": int(torch.isposinf(numeric).sum().item()),
            "neginf_count": int(torch.isneginf(numeric).sum().item()),
            "min": float(finite_flat.min().cpu().item()) if finite_count else None,
            "max": float(finite_flat.max().cpu().item()) if finite_count else None,
            "mean": float(finite_flat.mean().cpu().item()) if finite_count else None,
            "abs_max": float(finite_flat.abs().max().cpu().item()) if finite_count else None,
            "env_count": env_count,
            "threshold": threshold,
            "bad_env_indices": [],
            "bad_env_ids": [],
            "top_abs_envs": [],
        }
        if env_count == 0:
            return summary, [], []

        # Per-environment reductions are only needed to identify offenders or
        # produce a top-k trace. Avoid this work on every healthy sample.
        bad_indices: list[int] = []
        if threshold is not None or not bool(finite_mask.all().item()):
            env_values = numeric.reshape(env_count, -1)
            env_finite = finite_mask.reshape(env_count, -1)
            bad_nonfinite = (~env_finite).any(dim=1)
            finite_env_abs_max = torch.where(
                env_finite, env_values.abs(), torch.zeros_like(env_values)
            ).amax(dim=1)
            bad_threshold = (
                finite_env_abs_max > threshold
                if threshold is not None
                else torch.zeros(env_count, dtype=torch.bool, device=numeric.device)
            )
            bad = bad_nonfinite | bad_threshold
            bad_indices = [int(index) for index in torch.nonzero(bad, as_tuple=False).reshape(-1).cpu().tolist()]
            summary["bad_env_indices"] = bad_indices[: self.top_k * 2]
            summary["bad_env_ids"] = [normalized_env_ids[index] for index in bad_indices[: self.top_k * 2]]

            top_count = min(self.top_k, env_count)
            top_values, top_indices = torch.topk(finite_env_abs_max, k=top_count, largest=True, sorted=True)
            for rank_value, index in zip(top_values.cpu().tolist(), top_indices.cpu().tolist()):
                summary["top_abs_envs"].append(
                    {
                        "env_index": int(index),
                        "env_id": normalized_env_ids[int(index)],
                        "abs_max": float(rank_value),
                    }
                )
        return summary, bad_indices, normalized_env_ids

    @staticmethod
    def _aggregate_record(summary: dict[str, Any], previous: dict[str, Any] | None) -> dict[str, Any]:
        if previous is None:
            previous = {
                "label": summary["label"],
                "calls": 0,
                "finite": True,
                "finite_count": 0,
                "nonfinite_count": 0,
                "nan_count": 0,
                "posinf_count": 0,
                "neginf_count": 0,
                "min": None,
                "max": None,
                "abs_max": None,
                "env_count": summary["env_count"],
                "bad_env_indices": [],
                "bad_env_ids": [],
            }
        previous["calls"] += 1
        previous["finite"] = bool(previous["finite"] and summary["finite"])
        for key in ("finite_count", "nonfinite_count", "nan_count", "posinf_count", "neginf_count"):
            previous[key] += summary[key]
        for key in ("min", "max", "abs_max"):
            value = summary[key]
            if value is None:
                continue
            if previous[key] is None:
                previous[key] = value
            elif key == "min":
                previous[key] = min(previous[key], value)
            else:
                previous[key] = max(previous[key], value)
        previous["env_count"] = max(previous["env_count"], summary["env_count"])
        previous["bad_env_indices"] = sorted(set(previous["bad_env_indices"]) | set(summary["bad_env_indices"]))[:32]
        previous["bad_env_ids"] = sorted(set(previous["bad_env_ids"]) | set(summary["bad_env_ids"]))[:32]
        return previous

    def record(
        self,
        label: str,
        tensor: torch.Tensor,
        *,
        threshold: float | None = None,
        env_ids: torch.Tensor | Iterable[int] | None = None,
        metadata: Mapping[str, Any] | None = None,
        include_values_on_anomaly: bool = True,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {}
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"diagnostic value for {label} must be a torch.Tensor")
        resolved_threshold = threshold if threshold is not None else self.thresholds.get(label)
        if resolved_threshold is not None:
            resolved_threshold = float(resolved_threshold)
            if not math.isfinite(resolved_threshold) or resolved_threshold < 0.0:
                raise ValueError(f"threshold for {label} must be finite and non-negative")

        summary, bad_indices, normalized_env_ids = self._summary(
            label,
            tensor,
            threshold=resolved_threshold,
            env_ids=env_ids,
        )
        self._records[label] = self._aggregate_record(summary, self._records.get(label))
        event = {
            "label": label,
            "classification": (
                "nonfinite_tensor"
                if summary["nonfinite_count"]
                else "threshold_exceeded"
                if bad_indices
                else None
            ),
            "summary": summary,
            "metadata": _json_safe(dict(metadata or {})),
        }
        if bad_indices and include_values_on_anomaly and tensor.ndim > 0:
            first_bad = bad_indices[0]
            values = tensor.detach()[first_bad].reshape(-1).to(device="cpu")
            event["offending_env_index"] = first_bad
            event["offending_env_id"] = normalized_env_ids[first_bad]
            event["offending_values"] = [
                _json_safe(item) for item in values.tolist()
            ]
        self._ring.append(event if event["classification"] else {"label": label, "summary": summary})
        if event["classification"] and self.first_anomaly is None:
            self.first_anomaly = event
            if self.raise_on_anomaly:
                raise NumericalAnomalyError(event)
        return summary

    def snapshot(self) -> dict[str, Any]:
        return {
            "records": copy.deepcopy(self._records),
            "first_anomaly": copy.deepcopy(self.first_anomaly),
            "ring_buffer": copy.deepcopy(list(self._ring)),
        }

    def raise_event(
        self,
        *,
        label: str,
        classification: str,
        observed_value: float | None = None,
        summary: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a non-tensor anomaly such as a norm aggregation overflow."""

        event = {
            "label": str(label),
            "classification": str(classification),
            "observed_value": _json_safe(observed_value),
            "summary": _json_safe(dict(summary or {})),
            "metadata": _json_safe(dict(metadata or {})),
        }
        self._ring.append(event)
        if self.first_anomaly is None:
            self.first_anomaly = event
            if self.raise_on_anomaly:
                raise NumericalAnomalyError(event)
        return event

    def scalars(self) -> dict[str, float]:
        values: dict[str, float] = {}
        for label, summary in self._records.items():
            for metric in ("min", "max", "mean", "abs_max", "nonfinite_count"):
                value = summary.get(metric)
                if value is not None and math.isfinite(float(value)):
                    values[f"{label}/{metric}"] = float(value)
        return values
