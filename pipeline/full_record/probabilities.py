"""Explicit categorical distributions; singleton choices are fixed."""
import math


def validate_distribution(distribution, *, allowed=None):
    if not isinstance(distribution, dict) or not distribution:
        raise ValueError("A nonempty explicit probability distribution is required")
    if allowed is not None and not set(distribution) <= set(allowed):
        raise ValueError("Distribution contains an unsupported value")
    if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 < p <= 1
           for p in distribution.values()):
        raise ValueError("Declared probabilities must be finite and positive")
    if not math.isclose(sum(distribution.values()), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Declared probabilities must sum to one")
    return distribution


def normalize(counts):
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("No positive source weights")
    return {str(key): value / total for key, value in counts.items() if value > 0}


def draw(distribution, rng):
    validate_distribution(distribution)
    keys = list(distribution)
    return keys[0] if len(keys) == 1 else rng.choices(keys, weights=list(distribution.values()), k=1)[0]
