#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for the model-free pairwise distance entry point.

The contract under test is that a raw pair of series -- unequal lengths, no
model, no handler, no checkpoint -- is enough to obtain a distance, and that the
energy normalisation behaves the way the module documents it. Where the
documented behaviour is a measured quirk (DTW normalising above 1, MSM not being
scale-invariant) the test pins the quirk so a future change is visible.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from leakpro.signals import pairwise

# Modules the module must not import. Checked on the AST, not on the prose -- the
# docstring legitimately names the model-bound layers it is an alternative to.
FORBIDDEN_IMPORT_FRAGMENTS = (
    "leakpro.input_handler",
    "leakpro.signals.signal_extractor",
    "leakpro.signals.signal",
    "leakpro.attacks",
    "leakpro.utils.import_helper",
    "torch",
)


def _imported_modules() -> list[str]:
    """Absolute and relative module names imported by ``pairwise.py``.

    Returns:
        list[str]: Every module the file imports, resolved as written.

    """
    source = Path(pairwise.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * (node.level or 0)
            names.append(f"{prefix}{node.module or ''}")
    return names


class TestModelFreeContract:
    """``pairwise`` must be usable with nothing but two arrays."""

    def test_imports_no_model_bound_layer(self) -> None:
        """The module imports no input handler, model wrapper, attack or torch."""
        imported = _imported_modules()
        for module in imported:
            for forbidden in FORBIDDEN_IMPORT_FRAGMENTS:
                assert not module.startswith(forbidden), f"pairwise.py imports '{module}'"

    def test_only_reaches_its_own_distance_utilities(self) -> None:
        """Its sole LeakPro dependency is the distance maths under ``signals/utils``."""
        leakpro_modules = [m for m in _imported_modules() if "leakpro" in m]
        assert leakpro_modules, "expected the module to import its distance utilities"
        for module in leakpro_modules:
            assert module.startswith("leakpro.signals.utils."), f"unexpected LeakPro import '{module}'"

    def test_distance_from_two_bare_arrays(self) -> None:
        """The public API returns a float for two plain numpy arrays."""
        for method in ("dtw", "msm"):
            value = pairwise.pairwise_distance(np.array([1.0, 4.0, 2.0]), np.array([2.0, 9.0]), method=method)
            assert isinstance(value, float)


class TestSeriesShapes:
    """Unequal lengths, univariate and multivariate input all take the same path."""

    @pytest.mark.parametrize("method", ["dtw", "msm"])
    def test_unequal_lengths(self, method: str) -> None:
        """A 16-step series against a 7-step series must not raise."""
        long = np.arange(16, dtype=float)
        short = np.arange(7, dtype=float)
        assert np.isfinite(pairwise.pairwise_distance(long, short, method=method))

    @pytest.mark.parametrize("method", ["dtw", "msm"])
    def test_univariate_1d_input(self, method: str) -> None:
        """Shape ``(n,)`` is accepted."""
        assert np.isfinite(pairwise.pairwise_distance(np.array([0.0, 1.0, 5.0]), np.array([0.0, 2.0]), method=method))

    @pytest.mark.parametrize("method", ["dtw", "msm"])
    def test_multivariate_input(self, method: str) -> None:
        """Shape ``(n, n_variables)`` with matching variable count is accepted."""
        x = np.array([[0.0, 1.0], [1.0, 2.0], [5.0, 0.0]])
        y = np.array([[0.0, 1.0], [2.0, 3.0]])
        assert np.isfinite(pairwise.pairwise_distance(x, y, method=method))

    @pytest.mark.parametrize("method", ["dtw", "msm"])
    def test_variable_count_mismatch_is_rejected(self, method: str) -> None:
        """The underlying distances require the same variable count on both sides."""
        with pytest.raises(ValueError, match="variables"):
            pairwise.pairwise_distance(np.ones((4, 2)), np.ones((5, 3)), method=method)

    @pytest.mark.parametrize("method", ["dtw", "msm"])
    def test_identical_series_is_zero(self, method: str) -> None:
        """A series compared with itself normalises to zero."""
        x = np.array([0.0, 3.0, 7.0, 2.0])
        assert pairwise.pairwise_distance(x, x.copy(), method=method) == pytest.approx(0.0)

    def test_dtw_of_repeated_value_is_zero_despite_unequal_length(self) -> None:
        """[5] and [5, 5, 5] agree in value everywhere, so the DTW path cost is zero."""
        assert pairwise.pairwise_distance(np.array([5.0]), np.array([5.0, 5.0, 5.0]), method="dtw") == pytest.approx(0.0)

    def test_msm_of_repeated_value_is_not_zero_despite_unequal_length(self) -> None:
        """Measured: MSM charges 2.0 raw to split/merge the series into agreement.

        Normalised by the shared energy of 100 that becomes 0.02 -- nonzero either way.
        This is why the two distances are not interchangeable on unequal-length EHR series.
        """
        x, y = np.array([5.0]), np.array([5.0, 5.0, 5.0])
        raw = pairwise.pairwise_distance(x, y, method="msm", normalize=False)
        assert raw == pytest.approx(2.0)
        assert pairwise.pairwise_distance(x, y, method="msm") == pytest.approx(0.02)


class TestValidation:
    """Failures are raised at the entry point with actionable messages."""

    def test_unknown_method_lists_available(self) -> None:
        """A mistyped method names the available ones."""
        with pytest.raises(ValueError, match="dtw"):
            pairwise.pairwise_distance(np.array([1.0]), np.array([1.0]), method="euclid")

    @pytest.mark.parametrize("shape", [(0,), (0, 1)])
    def test_empty_series_rejected(self, shape: tuple[int, ...]) -> None:
        """At least one time step is required."""
        with pytest.raises(ValueError, match="at least one time step"):
            pairwise.pairwise_distance(np.empty(shape), np.array([1.0]))

    def test_three_dimensional_input_rejected(self) -> None:
        """Only 1-D and 2-D series are meaningful here."""
        with pytest.raises(ValueError, match="shape"):
            pairwise.pairwise_distance(np.ones((3, 2, 2)), np.ones((3, 2, 2)))

    def test_empty_queries_rejected(self) -> None:
        """An empty matrix is a caller error, not an empty result."""
        with pytest.raises(ValueError, match="queries"):
            pairwise.pairwise_matrix([], [np.array([1.0])])

    def test_empty_candidates_rejected(self) -> None:
        """Same for an empty candidate pool."""
        with pytest.raises(ValueError, match="candidates"):
            pairwise.pairwise_matrix([np.array([1.0])], [])


class TestNormalisation:
    """The documented behaviour of ``normalize``, including its measured quirks."""

    def test_dtw_normalisation_is_scale_invariant(self) -> None:
        """Scaling both series equally leaves normalised DTW unchanged."""
        x, y = np.array([1.0, 4.0, 2.0]), np.array([2.0, 9.0, 1.0])
        base = pairwise.pairwise_distance(x, y, method="dtw")
        for factor in (7.0, 0.001, -1.0):
            scaled = pairwise.pairwise_distance(factor * x, factor * y, method="dtw")
            assert scaled == pytest.approx(base, rel=1e-9), f"factor={factor}"

    def test_dtw_normalisation_is_not_bounded_by_one(self) -> None:
        """Documented quirk: sign disagreement normalises to 2.0, above 1."""
        value = pairwise.pairwise_distance(np.array([1.0]), np.array([-1.0]), method="dtw")
        assert value == pytest.approx(2.0)

    def test_msm_normalisation_is_not_scale_invariant(self) -> None:
        """Documented quirk: the MSM split/merge constant is not homogeneous."""
        x, y = np.array([1.0, 4.0, 2.0]), np.array([2.0, 9.0, 1.0])
        base = pairwise.pairwise_distance(x, y, method="msm")
        large = pairwise.pairwise_distance(7 * x, 7 * y, method="msm")
        small = pairwise.pairwise_distance(0.001 * x, 0.001 * y, method="msm")
        assert large != pytest.approx(base, rel=1e-6)
        assert small > base

    def test_unnormalised_differs_from_normalised(self) -> None:
        """``normalize=False`` returns the raw cost the utilities compute."""
        x, y = np.array([1.0, 4.0, 2.0]), np.array([2.0, 9.0, 1.0])
        raw = pairwise.pairwise_distance(x, y, method="dtw", normalize=False)
        normed = pairwise.pairwise_distance(x, y, method="dtw", normalize=True)
        assert raw > 0.0
        assert normed != pytest.approx(raw)

    @pytest.mark.parametrize(
        ("method", "expected"),
        [("dtw", 0.0), ("msm", 1.0)],
    )
    def test_zero_energy_series_returns_the_raw_cost(self, method: str, expected: float) -> None:
        """Two all-zero series have no scale to divide by, so the raw cost is returned."""
        value = pairwise.pairwise_distance(np.array([0.0, 0.0]), np.array([0.0, 0.0, 0.0]), method=method)
        assert value == pytest.approx(expected)

    def test_msm_cost_is_passed_through(self) -> None:
        """``msm_cost`` reaches the MSM distance and changes its value.

        Unequal lengths are required: an equal-length pair whose optimal path is the pure
        diagonal never calls the split/merge cost function, so ``msm_cost`` cannot matter
        there. Measured: 11.0 at cost 1 vs 60.0 at cost 50.
        """
        x, y = np.array([1.0, 4.0, 2.0]), np.array([2.0, 9.0, 1.0, 5.0])
        cheap = pairwise.pairwise_distance(x, y, method="msm", msm_cost=1.0, normalize=False)
        expensive = pairwise.pairwise_distance(x, y, method="msm", msm_cost=50.0, normalize=False)
        assert cheap == pytest.approx(11.0)
        assert expensive == pytest.approx(60.0)

    def test_dtw_ignores_msm_cost(self) -> None:
        """DTW has no split/merge constant, so the argument must not perturb it."""
        x, y = np.array([1.0, 4.0, 2.0]), np.array([2.0, 9.0, 1.0])
        assert pairwise.pairwise_distance(x, y, method="dtw", msm_cost=1.0) == pytest.approx(
            pairwise.pairwise_distance(x, y, method="dtw", msm_cost=99.0)
        )


class TestRankingOrientation:
    """Lower must mean more similar, which is what a candidate-pool ranking needs."""

    @pytest.mark.parametrize("method", ["dtw", "msm"])
    def test_true_match_ranks_ahead_of_a_distant_series(self, method: str) -> None:
        """A near-identical candidate scores lower than an unrelated one."""
        query = np.array([0.0, 10.0, 25.0, 40.0])
        near = np.array([0.0, 10.0, 25.0, 41.0])
        far = np.array([0.0, 900.0, 1200.0, 4000.0])
        assert pairwise.pairwise_distance(query, near, method=method) < pairwise.pairwise_distance(query, far, method=method)


class TestMatrix:
    """``pairwise_matrix`` is the candidate-pool shape an attack consumes."""

    def test_shape(self) -> None:
        """Output is (n_queries, n_candidates)."""
        queries = [np.array([0.0, 1.0]), np.array([0.0, 5.0]), np.array([1.0, 9.0])]
        candidates = [np.array([0.0, 1.0]), np.array([3.0, 4.0])]
        matrix = pairwise.pairwise_matrix(queries, candidates)
        assert matrix.shape == (3, 2)

    @pytest.mark.parametrize("method", ["dtw", "msm"])
    def test_matches_elementwise_computation(self, method: str) -> None:
        """Each cell equals the corresponding ``pairwise_distance`` call."""
        queries = [np.array([0.0, 1.0, 6.0]), np.array([0.0, 5.0])]
        candidates = [np.array([0.0, 1.0]), np.array([3.0, 4.0, 8.0])]
        matrix = pairwise.pairwise_matrix(queries, candidates, method=method)
        for i, q in enumerate(queries):
            for j, c in enumerate(candidates):
                assert matrix[i, j] == pytest.approx(pairwise.pairwise_distance(q, c, method=method))

    def test_parallel_rows_match_serial_rows(self) -> None:
        """``n_jobs=-1`` must not change the numbers."""
        queries = [np.arange(k, dtype=float) for k in (3, 5, 7, 4)]
        candidates = [np.arange(k, dtype=float) for k in (6, 2, 9)]
        serial = pairwise.pairwise_matrix(queries, candidates, n_jobs=1)
        parallel = pairwise.pairwise_matrix(queries, candidates, n_jobs=2)
        np.testing.assert_allclose(serial, parallel)

    def test_diagonal_of_self_match_is_zero(self) -> None:
        """A record ranked against a pool containing itself puts itself first."""
        pool = [np.array([0.0, 1.0, 6.0]), np.array([0.0, 5.0]), np.array([2.0, 9.0])]
        matrix = pairwise.pairwise_matrix(pool, pool)
        np.testing.assert_allclose(np.diag(matrix), np.zeros(len(pool)))
        for i in range(len(pool)):
            assert int(np.argmin(matrix[i])) == i
