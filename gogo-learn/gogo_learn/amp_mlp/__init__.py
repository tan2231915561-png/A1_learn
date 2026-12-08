"""Isolated reference-style AMP path with a standard MLP actor and critic."""

from .amp_rsl_rl import AMPMLPPPO, AMPMLPOnPolicyRunner

__all__ = ["AMPMLPPPO", "AMPMLPOnPolicyRunner"]

