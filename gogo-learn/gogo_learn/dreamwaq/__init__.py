"""DreamWaQ policy components."""

from __future__ import annotations

from importlib import import_module

from .mpc_trace import MPCReplayStates, MPCTrace, build_replay_states, load_mpc_trace

_MODEL_EXPORTS = {
    "CENetOutput",
    "ContextAidedEstimator",
    "DreamWaQActorCritic",
    "DreamWaQPolicyCore",
    "DreamWaQValueCore",
    "adaboot_probability",
    "coefficient_of_variation",
}

__all__ = [
    "MPCReplayStates",
    "MPCTrace",
    "build_replay_states",
    "load_mpc_trace",
    "CENetOutput",
    "ContextAidedEstimator",
    "DreamWaQActorCritic",
    "DreamWaQPolicyCore",
    "DreamWaQValueCore",
    "adaboot_probability",
    "coefficient_of_variation",
]


def __getattr__(name: str):
    if name in _MODEL_EXPORTS:
        module = import_module(".model", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
