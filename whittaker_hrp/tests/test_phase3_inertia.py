"""
Phase 3 Tests: Inertia in Scalar Basis
========================================

Form factor analysis and self-consistent mass tests.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from whittaker_hrp.src.inertia_scalar import (
    form_factor_point_charge, form_factor_gaussian, form_factor_lorentzian,
    form_factor_scalar_self_consistent,
    inertial_mass_with_form_factor,
    self_consistent_mass_scalar, form_factor_survey,
    run_phase3_verification
)
import whittaker_hrp.src.constants as C


class TestFormFactors:
    """Form factor shape and normalization tests."""

    def test_point_charge_ff_at_zero(self):
        """Point charge FF = 1 at low frequency."""
        ff = form_factor_point_charge(1e5, C.omega_C)
        assert ff == 1.0

    def test_point_charge_ff_above_cutoff(self):
        """Point charge FF = 0 above cutoff."""
        ff = form_factor_point_charge(C.omega_C * 2, C.omega_C)
        assert ff == 0.0

    def test_gaussian_ff_at_zero(self):
        """Gaussian FF = 1 at zero frequency."""
        ff = form_factor_gaussian(0.0, C.omega_C)
        assert ff == pytest.approx(1.0)

    def test_gaussian_ff_falls_off(self):
        """Gaussian FF decreases with frequency."""
        ff_low = form_factor_gaussian(C.omega_C * 0.1, C.omega_C)
        ff_high = form_factor_gaussian(C.omega_C * 10.0, C.omega_C)
        assert ff_low > ff_high

    def test_lorentzian_ff_at_zero(self):
        """Lorentzian FF = 1 at zero frequency."""
        ff = form_factor_lorentzian(0.0, C.omega_C)
        assert ff == pytest.approx(1.0)

    def test_lorentzian_ff_at_cutoff_is_half(self):
        """Lorentzian FF = 0.5 at omega = omega_C * gamma."""
        gamma = 1.0
        ff = form_factor_lorentzian(C.omega_C * gamma, C.omega_C, gamma)
        assert ff == pytest.approx(0.5)

    def test_self_consistent_ff_same_as_point_charge(self):
        """Self-consistent scalar FF equals point charge at leading order."""
        omega_test = C.omega_C * 0.5
        ff_sc = form_factor_scalar_self_consistent(omega_test, C.m_e)
        ff_pc = form_factor_point_charge(omega_test, C.omega_C)
        assert ff_sc == ff_pc


class TestInertialMassIntegral:
    """Test mass integral with various form factors."""

    def test_mass_positive(self):
        """Inertial mass is positive for any form factor."""
        m = inertial_mass_with_form_factor(form_factor_point_charge,
                                           omega_cutoff=C.omega_C)
        assert m > 0

    def test_mass_increases_with_cutoff(self):
        """Larger cutoff -> larger inertial mass."""
        m1 = inertial_mass_with_form_factor(form_factor_point_charge,
                                             omega_max=C.omega_C,
                                             omega_cutoff=C.omega_C)
        m2 = inertial_mass_with_form_factor(form_factor_point_charge,
                                             omega_max=C.omega_C * 2,
                                             omega_cutoff=C.omega_C * 2)
        assert m2 > m1

    def test_gaussian_gives_less_mass_than_point(self):
        """Gaussian form factor gives less mass than point charge (smooth cutoff)."""
        m_point = inertial_mass_with_form_factor(form_factor_point_charge,
                                                  omega_cutoff=C.omega_C)
        m_gauss = inertial_mass_with_form_factor(form_factor_gaussian,
                                                  omega_max=C.omega_C * 5,
                                                  omega_cutoff=C.omega_C,
                                                  sigma=0.5)
        assert m_gauss < m_point


class TestSelfConsistentMass:
    """Self-consistent mass equation in scalar basis."""

    def test_mass_positive(self):
        """Self-consistent mass is positive."""
        result = self_consistent_mass_scalar()
        assert result['m_sc'] > 0

    def test_basis_correction_near_unity(self):
        """Scalar and vector basis give same leading-order mass.

        Both use the same force formula and same self-consistency condition,
        so the basis correction should be ~1.0 (basis independence).
        """
        result = self_consistent_mass_scalar()
        # Same physics in both bases => correction within 20%
        assert abs(result['basis_correction'] - 1.0) < 0.20

    def test_ratio_in_expected_range(self):
        """m_sc/m_e in physically expected range."""
        result = self_consistent_mass_scalar()
        # Known from HRP: ~0.16; allow some range
        assert 0.05 < result['ratio'] < 0.5

    def test_finding_documented(self):
        """Finding field is populated."""
        result = self_consistent_mass_scalar()
        assert 'finding' in result
        assert len(result['finding']) > 0


class TestFormFactorSurvey:
    """Survey of form factors."""

    def test_survey_has_multiple_entries(self):
        """Survey covers multiple form factor shapes."""
        survey = form_factor_survey()
        assert len(survey) >= 4

    def test_all_masses_positive(self):
        """All form factors give positive mass."""
        survey = form_factor_survey()
        for entry in survey:
            assert entry['m_eff'] > 0, f"Negative mass for {entry['name']}"

    def test_survey_ratios_finite_and_positive(self):
        """All form factors give positive finite m_eff/m_e.

        NOTE: The survey evaluates m_eff at a FIXED omega_C (not self-consistent),
        which can give m_eff > m_e. The self-consistent mass (brentq) gives ~0.12.
        This survey tests sensitivity of mass integral to form factor shape.
        """
        survey = form_factor_survey()
        for entry in survey:
            assert entry['ratio'] > 0, f"Non-positive ratio for {entry['name']}"
            assert np.isfinite(entry['ratio']), f"Non-finite ratio for {entry['name']}"


class TestPhase3Full:
    """Full Phase 3 verification."""

    def test_phase3_verification(self):
        """Complete Phase 3 verification suite."""
        result = run_phase3_verification()
        assert result is not None
        assert 'm_sc' in result
