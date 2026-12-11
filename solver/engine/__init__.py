"""Vendored exact two-country model and light samplers (numpy + scipy only)."""
from .model import Model, TARGETS, solve_exact, annual_distribution, term_distribution, exact_targets  # noqa: F401
from .terms import DEFAULT_TIERS, DEFAULT_COND, canon  # noqa: F401
