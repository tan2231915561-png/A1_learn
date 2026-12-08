from __future__ import annotations

import json

import pytest
import torch


def test_collector_records_environment_offender_and_first_bad_value():
    from gogo_learn.amp_mlp.numerical_diagnostics import NumericalTraceCollector

    collector = NumericalTraceCollector(
        thresholds={"policy_obs": 8.0},
        ring_size=4,
        raise_on_anomaly=False,
    )
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, -20.0]])

    summary = collector.record(
        "policy_obs",
        value,
        env_ids=torch.tensor([11, 12, 13]),
        metadata={"rollout_step": 7},
    )

    assert summary["finite"] is True
    assert summary["top_abs_envs"][0]["env_id"] == 13
    assert summary["top_abs_envs"][0]["abs_max"] == 20.0
    assert collector.first_anomaly is not None
    assert collector.first_anomaly["classification"] == "threshold_exceeded"
    assert collector.first_anomaly["label"] == "policy_obs"
    assert collector.first_anomaly["metadata"]["rollout_step"] == 7
    assert collector.first_anomaly["offending_values"] == [10.0, -20.0]


def test_collector_raises_before_later_events_and_keeps_bounded_ring():
    from gogo_learn.amp_mlp.numerical_diagnostics import NumericalAnomalyError, NumericalTraceCollector

    collector = NumericalTraceCollector(ring_size=2, raise_on_anomaly=True)
    collector.record("before_1", torch.ones(2, 3))
    collector.record("before_2", torch.ones(2, 3))

    with pytest.raises(NumericalAnomalyError) as caught:
        collector.record("returns", torch.tensor([[float("inf")], [1.0]]))

    assert caught.value.event["classification"] == "nonfinite_tensor"
    assert collector.first_anomaly is caught.value.event
    assert len(collector.snapshot()["ring_buffer"]) == 2

    collector.record("after", torch.zeros(2, 1))
    assert collector.first_anomaly is caught.value.event


def test_collector_scalars_and_snapshot_are_json_safe():
    from gogo_learn.amp_mlp.numerical_diagnostics import NumericalTraceCollector

    collector = NumericalTraceCollector(raise_on_anomaly=False)
    collector.record("finite", torch.tensor([[1.0, -2.0]]))
    payload = collector.snapshot()

    json.dumps(payload, allow_nan=False)
    scalars = collector.scalars()
    assert scalars["finite/abs_max"] == 2.0
    assert all(isinstance(key, str) for key in scalars)
