"""
Phase 2 Tests: ZPF in Scalar Basis
=====================================

V4 Cross-basis consistency tests.
ZPF mode amplitude and force verification.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from whittaker_hrp.src.zpf_scalar import (
    zpf_mode_amplitude_scalar, zpf_mode_amplitude_vector,
    zpf_force_scalar_basis, zpf_mode_count_scalar,
    zpf_scalar_in_rindler_frame,
    verify_cross_basis_consistency, verify_zpf_mode_amplitudes,
    run_phase2_verification
)
import whittaker_hrp.src.constants as C


class TestZPFModeAmplitudes:
    """Test ZPF amplitude formulas."""

    def test_scalar_amplitude_positive(self):
        """ZPF scalar amplitude is positive."""
        omegas = np.logspace(10, 20, 50)
        A = zpf_mode_amplitude_scalar(omegas)
        assert np.all(A > 0)

    def test_vector_amplitude_positive(self):
        """ZPF vector (E-field) amplitude is positive."""
        omegas = np.logspace(10, 20, 50)
        A = zpf_mode_amplitude_vector(omegas)
        assert np.all(A > 0)

    def test_scalar_amplitude_scales_as_omega_neg_half(self):
        """Scalar amplitude scales as omega^{-1/2}: A1/A2 = sqrt(omega2/omega1)."""
        omega1, omega2 = 1e10, 1e15
        A1 = zpf_mode_amplitude_scalar(omega1)
        A2 = zpf_mode_amplitude_scalar(omega2)
        # A ~ omega^{-1/2}, so A1/A2 = (omega2/omega1)^{1/2}
        expected_ratio = (omega2/omega1)**0.5
        assert abs(A1/A2 / expected_ratio - 1) < 1e-10

    def test_vector_amplitude_scales_as_omega_cubed_half(self):
        """Vector amplitude scales as omega^{3/2}."""
        omega1, omega2 = 1e10, 1e15
        A1 = zpf_mode_amplitude_vector(omega1)
        A2 = zpf_mode_amplitude_vector(omega2)
        expected_ratio = (omega1/omega2)**1.5
        assert abs(A1/A2 / expected_ratio - 1) < 1e-10

    def test_amplitude_normalization_check(self):
        """V2: ZPF amplitudes correctly normalized."""
        assert verify_zpf_mode_amplitudes() is True


class TestCrossBasisConsistency:
    """V4: Cross-basis consistency tests."""

    def test_force_equal_in_both_bases(self):
        """ZPF force equals in scalar and vector basis."""
        a = 1e-3
        result = zpf_force_scalar_basis(a)
        assert result['cross_basis_error'] < 1e-6

    def test_force_ratio_close_to_one(self):
        """Force ratio scalar/vector close to 1."""
        for a in [1e-5, 1e-3, 1e-1]:
            result = zpf_force_scalar_basis(a)
            assert abs(result['ratio'] - 1.0) < 1e-6

    def test_cross_basis_at_many_accelerations(self):
        """V4: Cross-basis consistency at many accelerations."""
        assert verify_cross_basis_consistency() is True

    def test_force_still_linear(self):
        """ZPF force linear in scalar basis."""
        a1, a2 = 1e-4, 1e-2
        r1 = zpf_force_scalar_basis(a1)
        r2 = zpf_force_scalar_basis(a2)
        mass1 = r1['force_scalar'] / a1
        mass2 = r2['force_scalar'] / a2
        assert abs(mass1 / mass2 - 1) < 1e-10


class TestModeCountScalar:
    """Mode count in scalar basis matches vector basis."""

    def test_mode_count_ratio_is_one(self):
        """Mode count ratio scalar/vector = 1."""
        result = zpf_mode_count_scalar(1e15, 1.001e15)
        assert abs(result['ratio'] - 1.0) < 1e-10

    def test_mode_density_scales_as_omega_squared(self):
        """Mode density scales as omega^2."""
        r1 = zpf_mode_count_scalar(1e10, 1.001e10)
        r2 = zpf_mode_count_scalar(1e15, 1.001e15)
        omega1 = 1e10
        omega2 = 1e15
        density1 = r1['mode_density']
        density2 = r2['mode_density']
        expected_ratio = (omega2/omega1)**2
        actual_ratio = density2 / density1
        assert abs(actual_ratio / expected_ratio - 1) < 1e-5


class TestRindlerFrame:
    """ZPF in accelerating (Rindler) frame."""

    def test_unruh_force_correction_small_at_g(self):
        """Unruh force correction to inertia is tiny at terrestrial g.

        The pointwise n_Unruh is large at low frequencies (omega ~ H0),
        but the fractional correction to total inertial force scales as
        omega_Unruh/omega_C = (g/c)/omega_C << 1.
        """
        result = zpf_scalar_in_rindler_frame(9.8)
        # Force correction ~ omega_Unruh/omega_C = (g/c) / (m_e*c^2/hbar)
        assert result['force_correction_estimate'] < 1e-20

    def test_non_relativistic_regime(self):
        """Unruh frequency << UV cutoff (non-relativistic condition)."""
        result = zpf_scalar_in_rindler_frame(9.8)
        assert result['is_non_relativistic'] is True

    def test_unruh_temperature_positive(self):
        """Unruh temperature is positive."""
        result = zpf_scalar_in_rindler_frame(1.0)
        assert result['T_unruh'] > 0

    def test_unruh_temperature_known_value(self):
        """Unruh temperature known: T = hbar*a / (2*pi*k_B*c)."""
        a = 1.0
        result = zpf_scalar_in_rindler_frame(a)
        T_expected = C.hbar * a / (2 * np.pi * C.k_B * C.c)
        assert abs(result['T_unruh'] / T_expected - 1) < 1e-10


class TestPhase2Full:
    """Full Phase 2 verification."""

    def test_phase2_verification(self):
        """Complete Phase 2 verification suite."""
        assert run_phase2_verification() is True
