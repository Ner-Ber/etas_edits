"""Fast NumPy inverse-CDF sampler for MAGNET Kumaraswamy mixtures.

Avoids per-draw TensorFlow Probability ``MixtureSameFamily`` construction on the
FINE thinning hot path while matching ``metrics.kumaraswamy_mixture_instance``
in parameter layout ``[a_1..a_n, b_1..b_n, w_1..w_n]`` and distribution.
"""

from __future__ import annotations

import numpy as np

VALID_MAGNITUDE_SAMPLERS = ("numpy", "tfp")
DEFAULT_MAGNITUDE_SAMPLER = "numpy"

_U_MIN = float(np.finfo(np.float64).tiny)
_U_MAX = float(np.nextafter(1.0, 0.0))


def normalize_magnitude_sampler(raw: str | None) -> str:
    """Validate and normalize ``magnet.magnitude_sampler`` (default ``'numpy'``)."""
    if raw is None:
        return DEFAULT_MAGNITUDE_SAMPLER
    key = str(raw).strip().lower()
    if key in VALID_MAGNITUDE_SAMPLERS:
        return key
    known = ", ".join(VALID_MAGNITUDE_SAMPLERS)
    raise ValueError(
        f"magnet.magnitude_sampler must be one of {{{known}}}; got {raw!r}"
    )


def derive_magnitude_rng(rng_seed: int) -> np.random.Generator:
    """Create a dedicated NumPy ``Generator`` for MAGNET magnitude draws.

    Derived via ``SeedSequence([int(rng_seed), 1])`` so the magnitude stream is
    independent of Ogata thinning (global ``np.random``) and of TensorFlow.
    """
    seed_int = int(rng_seed)
    if seed_int < 0:
        raise ValueError(f"rng_seed must be non-negative, got {rng_seed!r}")
    return np.random.default_rng(np.random.SeedSequence([seed_int, 1]))


def kumaraswamy_inverse_cdf(
    u: np.ndarray | float,
    a: np.ndarray | float,
    b: np.ndarray | float,
) -> np.ndarray:
    """Evaluate Kumaraswamy(a, b) inverse CDF stably with output strictly in (0, 1).

    For ``F(x) = 1 - (1 - x^a)^b``, the inverse is
    ``x = (-expm1(log1p(-U) / b)) ** (1 / a)``.
    Inputs at ``U <= 0`` or ``U >= 1`` and float64 underflow/rounding extremes
    are clamped strictly inside ``(0, 1)`` so results are always finite and open-interval.
    """
    u_safe = np.clip(np.asarray(u, dtype=np.float64), _U_MIN, _U_MAX)
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    base = -np.expm1(np.log1p(-u_safe) / b_arr)
    out = np.power(base, 1.0 / a_arr)
    return np.clip(out, _U_MIN, _U_MAX)


def kumaraswamy_mixture_cdf(
    u: np.ndarray | float,
    params: np.ndarray,
) -> np.ndarray:
    """Evaluate analytic Kumaraswamy mixture CDF ``F(u) = sum_k w_k (1 - (1 - u^a_k)^b_k)``.

    ``params`` is a 1-D vector of length ``3*n`` with layout ``[a_1..a_n, b_1..b_n, w_1..w_n]``.
    """
    vec = np.asarray(params, dtype=np.float64).reshape(-1)
    if vec.size == 0 or vec.size % 3 != 0:
        raise ValueError(f"params length must be a positive multiple of 3, got {vec.size}")
    n = vec.size // 3
    a = vec[:n]
    b = vec[n : 2 * n]
    w = vec[2 * n :]
    w_sum = float(w.sum())
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        raise ValueError("mixture weights must have a finite positive sum")
    probs = w / w_sum

    u_arr = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u_arr, dtype=np.float64)
    inside = (u_arr > 0.0) & (u_arr < 1.0)
    if np.any(inside):
        u_in = u_arr[inside]
        acc = np.zeros_like(u_in, dtype=np.float64)
        for ak, bk, wk in zip(a, b, probs):
            u_pow_a = np.power(u_in, ak)
            acc += wk * (-np.expm1(bk * np.log1p(-u_pow_a)))
        out[inside] = acc
    out[u_arr >= 1.0] = 1.0
    return out


def sample_kumaraswamy_mixture(
    params: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one normalized draw in (0, 1) per row of a Kumaraswamy mixture.

    Parameters
    ----------
    params : np.ndarray
        Array of shape ``(M, 3*n)`` with column layout ``[a_1..a_n, b_1..b_n, w_1..w_n]``,
        matching ``eq_mag_prediction.forecasting.metrics.kumaraswamy_mixture_instance``.
        Weights are normalized per row (``w / w.sum(axis=1)``). Supports ``n >= 1``.
    rng : np.random.Generator
        Dedicated NumPy random generator (never uses global ``np.random``).

    Returns
    -------
    np.ndarray
        Float64 array of shape ``(M,)`` with every element strictly in ``(0, 1)``
        and finite.
    """
    arr = np.asarray(params, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0 or arr.shape[1] % 3 != 0:
        raise ValueError(
            f"params must have shape (M, 3*n) with n >= 1, got {arr.shape}"
        )
    m, width = arr.shape
    if m == 0:
        return np.empty((0,), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("params must contain only finite values")

    n = width // 3
    a = arr[:, :n]
    b = arr[:, n : 2 * n]
    w = arr[:, 2 * n :]

    if np.any(a <= 0.0) or np.any(b <= 0.0):
        raise ValueError("Kumaraswamy parameters a and b must be strictly positive")
    if np.any(w < 0.0):
        raise ValueError("mixture weights must be non-negative")
    w_sum = w.sum(axis=1, keepdims=True)
    if np.any(w_sum <= 0.0):
        raise ValueError("mixture weights must have a positive sum per row")

    if n == 1:
        a_k = a[:, 0]
        b_k = b[:, 0]
    elif n == 2:
        p0 = w[:, 0] / w_sum[:, 0]
        u_cat = rng.random(m)
        use_first = u_cat < p0
        a_k = np.where(use_first, a[:, 0], a[:, 1])
        b_k = np.where(use_first, b[:, 0], b[:, 1])
    else:
        probs = w / w_sum
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        u_cat = rng.random(m)[:, None]
        idx = np.argmax(u_cat < cdf, axis=1)
        rows = np.arange(m)
        a_k = a[rows, idx]
        b_k = b[rows, idx]

    u_draw = rng.random(m)
    return kumaraswamy_inverse_cdf(u_draw, a_k, b_k)
