"""Shared fixtures for the test suite.

No tests live here. Each module's tests build the objects they need — the pieces are small
and independent enough that a shared `env`/`gp`/`agent` scaffold would couple them back
together, which is the thing the package layout is trying to avoid. What is genuinely shared
is the seed.
"""

import numpy as np
import pytest

SEED = 42


@pytest.fixture(scope="session")
def seed() -> int:
    """Single source of truth for the suite's seed."""
    return SEED


@pytest.fixture
def rng(seed) -> np.random.Generator:
    """Fresh, independently seeded generator per test."""
    return np.random.default_rng(seed)
