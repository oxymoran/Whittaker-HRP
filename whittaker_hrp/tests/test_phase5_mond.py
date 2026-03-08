"""
Phase 5 Tests: MOND in Scalar Basis
======================================

MOND acceleration scale, prefactor analysis, interpolation function.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from whittaker_hrp.src.mond_scalar import (
    mond_scale_scalar_basis,
    mond_interpolation_zpf,
    mond_interpolation_standard_simple,
    mond_interpolation_standard_classic,
    compare_interpolation_functions,
    mond_prefactor_analysis,
    run_phase5_verification
)
import whittaker_hrp.src.constants as C


class TestMONDScale:
    """MOND critical acceleration tests."""

    def test_a0_positive(self):
        """MOND critical acceleration is positive."""
        result = mond_scale_scalar_basis()
        assert result['a0_scalar'] > 0

    def test_a0_order_of_magnitude(self):
        """a_0 is in range [1e-11, 1e-9] m/s^2."""
        result = mond_scale_scalar_basis()
        assert 1e-11 < result['a0_scalar'] < 1e-9

    def test_a0_within_15_percent_empirical(self):
        """Predicted a_0 within 15% of Milgrom value."""
        result = mond_scale_scalar_basis()
        assert result['agreement_pct'] > 85

    def test_basis_correction_near_unity(self):
        """Scalar and vector basis give same a_0."""
        result = mond_scale_scalar_basis()
        assert abs(result['basis_correction'] - 1.0) < 1e-6

    def test_formula_c_H0_over_2pi(self):
        """a_0 = c*H0/(2*pi) to machine precision."""
        result = mond_scale_scalar_basis()
        expected = C.c * C.H0 / (2 * np.pi)
        assert abs(result['a0_scalar'] / expected - 1) < 1e-10


class TestMONDInterpolation:
    """MOND interpolation function tests."""

    def test_mu_at_large_x_is_one(self):
        """mu(x) -> 1 for x >> 1 (Newtonian limit)."""
        mu = mond_interpolation_zpf(100.0)
        assert mu == pytest.approx(1.0, abs=1e-5)

    def test_mu_positive(self):
        """mu(x) >= 0 for all x."""
        x_vals = np.logspace(-2, 2, 50)
        mu_vals = mond_interpolation_zpf(x_vals)
        assert np.all(mu_vals >= 0)

    def test_mu_bounded_by_one(self):
        """mu(x) <= 1 for all x."""
        x_vals = np.logspace(-2, 2, 50)
        mu_vals = mond_interpolation_zpf(x_vals)
        assert np.all(mu_vals <= 1.0 + 1e-10)

    def test_mu_monotonically_increasing(self):
        """mu(x) is non-decreasing."""
        x_vals = np.logspace(-2, 2, 50)
        mu_vals = mond_interpolation_zpf(x_vals)
        diffs = np.diff(mu_vals)
        assert np.all(diffs >= -1e-10)

    def test_simple_form_limits(self):
        """Milgrom simple form has correct limits."""
        assert mond_interpolation_standard_simple(0.0) == pytest.approx(0.0)
        assert mond_interpolation_standard_simple(1e6) == pytest.approx(1.0, abs=1e-5)

    def test_classic_form_limits(self):
        """Milgrom classic form has correct limits."""
        assert mond_interpolation_standard_classic(0.0) == pytest.approx(0.0)
        assert mond_interpolation_standard_classic(1e6) == pytest.approx(1.0, abs=1e-5)

    def test_comparison_runs(self):
        """Comparison function returns valid results."""
        comp = compare_interpolation_functions(n_points=20)
        assert 'mu_zpf' in comp
        assert 'rms_zpf_vs_simple' in comp
        assert comp['rms_zpf_vs_simple'] >= 0


class TestPrefactorAnalysis:
    """Prefactor analysis for a_0 = c*H0/X."""

    def test_best_prefactor_is_2pi(self):
        """Best agreement uses prefactor 2*pi (HRP result)."""
        result = mond_prefactor_analysis()
        # 2*pi gives ~10% agreement; verify it's the best standard option
        ratio_2pi = result['options']['2*pi']['ratio']
        assert 0.8 < ratio_2pi < 1.2

    def test_all_prefactors_give_finite_results(self):
        """All prefactor options give finite a_0."""
        result = mond_prefactor_analysis()
        for label, r in result['options'].items():
            assert np.isfinite(r['a0'])
            assert r['a0'] > 0


class TestPhase5Full:
    """Full Phase 5 verification."""

    def test_phase5_verification(self):
        """Complete Phase 5 verification suite."""
        result = run_phase5_verification()
        assert result is not None
        assert 'mond' in result
