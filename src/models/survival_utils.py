"""Small, testable building blocks for the XGBoost AFT workflow."""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import gumbel_r, norm


def make_aft_bounds(duration, event):
    """Return XGBoost AFT interval labels.

    An observed event is an exact interval ``[T, T]``. A right-censored loan is
    only known to survive beyond ``T``, so its interval is ``[T, +inf]``.
    """
    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event, dtype=bool)
    if duration.shape != event.shape:
        raise ValueError("duration and event must have the same shape")
    if not np.isfinite(duration).all() or (duration < 0).any():
        raise ValueError("duration must be finite and non-negative")
    lower = duration.copy()
    upper = np.where(event, duration, np.inf)
    return lower, upper


def aft_survival_probability(predicted_time, times, scale=1.0, distribution="extreme"):
    """Evaluate AFT survival probabilities from XGBoost's predicted time."""
    predicted_time = np.asarray(predicted_time, dtype=float)
    times = np.asarray(times, dtype=float)
    if predicted_time.ndim != 1 or times.ndim != 1:
        raise ValueError("predicted_time and times must be one-dimensional")
    if not np.isfinite(predicted_time).all() or (predicted_time <= 0).any():
        raise ValueError("predicted_time must be finite and positive")
    if not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError("times must be finite and positive")
    if scale <= 0:
        raise ValueError("scale must be positive")

    z = np.log(times[None, :] / predicted_time[:, None]) / scale
    distribution = distribution.lower()
    if distribution == "normal":
        cdf = norm.cdf(z)
    elif distribution == "logistic":
        cdf = expit(z)
    elif distribution == "extreme":
        cdf = gumbel_r.cdf(z)
    else:
        raise ValueError(f"Unsupported AFT distribution: {distribution}")
    return np.clip(1.0 - cdf, 0.0, 1.0)
