"""Deterministic sweep generators for model-governance tests.

Each generator owns its own random generator so outcomes do not depend on
insertion order in other tests.
"""
import numpy as np

FACTOR_WEIGHTS = ((-1, 1.2), (-0.5, -1), (0.5, -1), (1, 1.2))


def _make(n, base, spread, slope, cross, seed):
    rng = np.random.default_rng(seed)
    out = []
    for row in range(n):
        level = float(rng.normal(0, spread))
        bands = []
        for k, (factor, weight) in enumerate(FACTOR_WEIGHTS):
            jitter = ((row + k) % 4 - 1.5) * spread * 0.25
            bands.append(round(base[k] + level + slope * factor + jitter + cross * weight, 3))
        out.append(bands)
    return out


def incumbent_training(n=16):
    # Broad, loose distribution -> tolerant incumbent
    return _make(n, [-4, -4, -4, -4], 0.6, 0.8, 0.0, seed=101)


def candidate_training(n=16):
    # Tight cluster around a different center
    return _make(n, [-3, -3, -3, -3], 0.12, 0.2, 0.0, seed=202)


def blind_candidate_wins(n=10):
    # Cross-band shape the loose incumbent rejects but the tight candidate accepts
    return _make(n, [-3, -3, -3, -3], 0.1, 0.0, 0.12, seed=303)


def blind_incumbent_wins(n=10):
    # Near incumbent's center: incumbent tolerates, candidate flags several
    return _make(n, [-5.5, -5.5, -5.5, -5.5], 0.15, 0.6, 0.0, seed=404)


def blind_tie(n=6):
    # Far outside both operating regions: both flag every sweep
    return _make(n, [-12, -12, -12, -12], 0.05, 0.0, 1.0, seed=505)
