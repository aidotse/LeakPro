#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Model-free distances between raw time series.

LeakPro's signal layer offers two ways to turn a time series into a score, and
neither of them reaches a dataset-only attack:

* :mod:`leakpro.signals.functional` takes cached ``(logits, targets)`` pairs.
  Every function there is named for a model's output, and each time-series
  member asserts ``logits.shape == targets.shape`` before pairing the batch
  index-wise.
* :mod:`leakpro.signals.signal` holds class signals whose ``__call__`` takes
  ``(models, handler, indices)`` and reaches for ``model.get_logits``.

Both presuppose a trained model and an input handler. A synthetic-data audit has
neither, and the two series it wants to compare are typically unequal length: a
patient with 15 recorded visits against one with 20.

This module is the third path. Raw series in, distance out. No handler, no
checkpoint, no shadow population, no shape assertion.

The distances themselves are :func:`leakpro.signals.utils.dtw.mv_dtw_distance`
and :func:`leakpro.signals.utils.msm.mv_msm_distance`, both of which already
accept unequal lengths and univariate input. What is added here is the entry
point, validation, and an energy normalisation. The raw DTW is a summed squared
cost, so an unnormalised comparison mostly measures how long the two histories
are; dividing by ``sum(x**2) + sum(y**2)`` removes that for DTW exactly.

Distances are returned with the lower-is-more-similar orientation. A caller that
wants a similarity negates it or applies ``1 / (1 + d)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from joblib import Parallel, delayed

from leakpro.signals.utils.dtw import mv_dtw_distance
from leakpro.signals.utils.msm import mv_msm_distance

# Distances usable on raw, unequal-length series, keyed by the name an attack config may use.
DISTANCES: dict[str, Callable[..., float]] = {
    "dtw": lambda x, y, _msm_cost: mv_dtw_distance(x, y),
    "msm": lambda x, y, msm_cost: mv_msm_distance(x, y, cost=msm_cost),
}

# Method used when a caller does not name one.
DEFAULT_METHOD = "dtw"


def _as_series(values: np.ndarray, name: str) -> np.ndarray:
    """Coerce input to a float array, rejecting empty series.

    Args:
        values (np.ndarray): Raw series as shape ``(n,)`` or ``(n, n_variables)``.
        name (str): Argument name, used in the error message.

    Returns:
        np.ndarray: The input as a C-contiguous float array.

    Raises:
        ValueError: If the series has no time steps, or is not 1-D/2-D.

    """
    array = np.asarray(values, dtype=float)
    if array.ndim not in (1, 2):
        raise ValueError(f"{name} must have shape (n,) or (n, n_variables), got {array.shape}.")
    if array.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one time step.")
    return np.ascontiguousarray(array)


def _energy(x: np.ndarray, y: np.ndarray) -> float:
    """Total squared magnitude of both series, the normalising denominator.

    Args:
        x (np.ndarray): First series, shape ``(n,)`` or ``(n, n_variables)``.
        y (np.ndarray): Second series, shape ``(m,)`` or ``(m, n_variables)``.

    Returns:
        float: ``sum(x**2) + sum(y**2)``.

    """
    return float(np.sum(x * x) + np.sum(y * y))


def pairwise_distance(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = DEFAULT_METHOD,
    normalize: bool = True,
    msm_cost: float = 1.0,
) -> float:
    """Distance between two raw series, which may have different lengths.

    Args:
        x (np.ndarray): First series, shape ``(n,)`` or ``(n, n_variables)``.
        y (np.ndarray): Second series, shape ``(m,)`` or ``(m, n_variables)``; ``m`` need not
            equal ``n``.
        method (str): Key of :data:`DISTANCES`, i.e. ``"dtw"`` or ``"msm"``.
        normalize (bool): Divide by the combined energy ``sum(x**2) + sum(y**2)``.

            For DTW this is exact. Both numerator and denominator are homogeneous of degree
            two, so scaling both series by the same factor leaves the ratio unchanged, and
            the result is 0 only when an optimal warping path matches equal values
            throughout. It is **not** bounded by 1: ``x=[1]``, ``y=[-1]`` normalises to
            2.0, because the sign disagreement contributes and the warping path may be
            longer than either series.

            MSM charges a constant per split and merge, so it is not homogeneous and the
            ratio is not scale-invariant. Measured on ``x=[1,4,2]``, ``y=[2,9,1]``: the
            normalised value is 0.0654, 0.0093 when both are scaled by 7, and 65.4206 when
            both are scaled by 0.001. Normalising MSM still damps its growth with series
            length and magnitude, which is the property a candidate-pool ranking needs.

            If both series are identically zero there is no scale to divide by, so the raw
            cost is returned unchanged: DTW gives 0 because the values agree, MSM gives the
            split/merge cost of reconciling the different lengths.

        msm_cost (float): Split/merge constant passed to the MSM distance; ignored by DTW.

    Returns:
        float: The distance. Lower means more similar.

    Raises:
        ValueError: If ``method`` names no distance, or either series is empty.

    """
    if method not in DISTANCES:
        raise ValueError(f"Unknown distance '{method}'. Available: {sorted(DISTANCES)}.")
    a = _as_series(x, "x")
    b = _as_series(y, "y")
    distance = DISTANCES[method](a, b, msm_cost)
    if not normalize:
        return float(distance)
    denominator = _energy(a, b)
    if denominator == 0.0:
        return float(distance)
    return float(distance / denominator)


def _one_row(
    query: np.ndarray,
    candidates: Sequence[np.ndarray],
    method: str,
    normalize: bool,
    msm_cost: float,
) -> np.ndarray:
    """Distances from one query to every candidate.

    Args:
        query (np.ndarray): The query series.
        candidates (Sequence[np.ndarray]): Candidate series, all compared against ``query``.
        method (str): Key of :data:`DISTANCES`.
        normalize (bool): Whether to normalise.
        msm_cost (float): Split/merge constant for MSM.

    Returns:
        np.ndarray: Shape ``(len(candidates),)``, float.

    """
    return np.array(
        [pairwise_distance(query, c, method=method, normalize=normalize, msm_cost=msm_cost) for c in candidates],
        dtype=float,
    )


def pairwise_matrix(
    queries: Sequence[np.ndarray],
    candidates: Sequence[np.ndarray],
    *,
    method: str = DEFAULT_METHOD,
    normalize: bool = True,
    msm_cost: float = 1.0,
    n_jobs: int = 1,
) -> np.ndarray:
    """Full query-by-candidate distance matrix for a candidate-pool attack.

    Args:
        queries (Sequence[np.ndarray]): Query series, length ``n``.
        candidates (Sequence[np.ndarray]): Candidate series, length ``m``.
        method (str): Key of :data:`DISTANCES`.
        normalize (bool): Whether to normalise each pair.
        msm_cost (float): Split/merge constant for MSM.
        n_jobs (int): Parallel rows. ``1`` runs serially; ``-1`` uses all cores.

    Returns:
        np.ndarray: Shape ``(n, m)``, float; entry ``[i, j]`` is the distance from
        ``queries[i]`` to ``candidates[j]``.

    Raises:
        ValueError: If either collection is empty.

    """
    if not queries:
        raise ValueError("queries must contain at least one series.")
    if not candidates:
        raise ValueError("candidates must contain at least one series.")
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_one_row)(q, candidates, method, normalize, msm_cost) for q in queries
    )
    return np.vstack(rows)
