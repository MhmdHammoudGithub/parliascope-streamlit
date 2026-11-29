"""Pure, deterministic calculations on speech-level sufficient statistics."""

from dataclasses import dataclass
from math import atanh, isfinite, sqrt, tanh
from typing import Any

MIN_SAMPLE = 50
Z_95 = 1.959963984540054
INTERVAL_NOTE = (
    "Approximate 95% intervals treat speeches as independent and omit score measurement error. "
    "Repeated speakers and debate days can make them too narrow."
)


@dataclass(frozen=True)
class Moments:
    """Scored count, sum and squared sum from a non-overlapping collection of speeches."""

    n: int = 0
    total: float = 0.0
    total_sq: float = 0.0

    @property
    def mean(self) -> float | None:
        return self.total / self.n if self.n else None

    @property
    def variance(self) -> float | None:
        if self.n < 2:
            return None
        centered = self.total_sq - self.total**2 / self.n
        if centered <= abs(self.total_sq) * 1e-12:
            return 0.0
        return centered / (self.n - 1)

    @property
    def se(self) -> float | None:
        return sqrt(self.variance / self.n) if self.variance is not None else None

    def __add__(self, other: "Moments") -> "Moments":
        return Moments(self.n + other.n, self.total + other.total, self.total_sq + other.total_sq)


def interval(value: float | None, se: float | None) -> tuple[float | None, float | None]:
    """Return a normal-approximation interval when a standard error is available."""
    if value is None or se is None:
        return None, None
    return value - Z_95 * se, value + Z_95 * se


def wilson_interval(count: int, n: int) -> tuple[float | None, float | None]:
    """Compute Wilson 95% limits for a binomial share."""
    if not n:
        return None, None
    rate = count / n
    denominator = 1 + Z_95**2 / n
    center = (rate + Z_95**2 / (2 * n)) / denominator
    margin = Z_95 * sqrt((rate * (1 - rate) + Z_95**2 / (4 * n)) / n) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def summarize(
    speech_count: int, moments: Moments, threshold: float | None = None, high: int | None = None
) -> dict[str, Any]:
    """Describe a sample. Display values and eligibility are reported separately."""
    eligible = moments.n >= MIN_SAMPLE
    low, upper = interval(moments.mean, moments.se) if eligible else (None, None)
    high = (high or 0) if threshold is not None and moments.n else None
    high_low, high_upper = wilson_interval(high, moments.n) if high is not None and eligible else (None, None)
    return {
        "speech_count": speech_count,
        "n": moments.n,
        "missing": speech_count - moments.n,
        "missing_share": (speech_count - moments.n) / speech_count if speech_count else None,
        "mean": moments.mean,
        "std": sqrt(moments.variance) if moments.variance is not None else None,
        "se": moments.se if eligible else None,
        "ci_low": low,
        "ci_high": upper,
        "threshold": threshold,
        "high_count": high,
        "high_share": high / moments.n if high is not None else None,
        "high_ci_low": high_low,
        "high_ci_high": high_upper,
        "eligible": eligible,
    }


def pearson(n: int, sx: float, sy: float, sxx: float, syy: float, sxy: float) -> float | None:
    """Compute the pairwise-complete Pearson coefficient from sufficient statistics."""
    if n < MIN_SAMPLE:
        return None
    vx = sxx - sx * sx / n
    vy = syy - sy * sy / n
    if vx <= 0 or vy <= 0:
        return None
    value = (sxy - sx * sy / n) / sqrt(vx * vy)
    return max(-1.0, min(1.0, value)) if isfinite(value) else None


def fisher_interval(r: float, n: int) -> tuple[float, float]:
    """Compute approximate Fisher-transformed 95% limits under independence."""
    if abs(r) >= 1:
        return r, r
    half_width = Z_95 / sqrt(n - 3)
    return tanh(atanh(r) - half_width), tanh(atanh(r) + half_width)
