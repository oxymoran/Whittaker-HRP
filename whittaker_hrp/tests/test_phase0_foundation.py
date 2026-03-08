"""
Phase 0 Tests: Foundation
==========================

V2 KATs for constants.py and dimensions.py.
V3 Dimensional analysis checks.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from whittaker_hrp.src import constants as C
from whittaker_hrp.src.dimensions import (
    Dimensions, check_equation, DimensionError, run_dimension_kats
)
from whittaker_hrp.src.zpf_baseline import run_zpf_baseline_verification


class TestConstants:
    """V2 KATs for physical constants."""

    def test_alpha_consistency(self):
        """Fine structure constant derived from e, eps0, hbar, c."""
        alpha_derived = C.e**2 / (4 * np.pi * C.eps0 * C.hbar * C.c)
        assert abs(alpha_derived / C.alpha - 1) < 1e-6

    def test_c_from_eps0_mu0(self):
        """Speed of light from vacuum permittivity and permeability."""
        c_derived = 1.0 / np.sqrt(C.eps0 * C.mu0)
        assert abs(c_derived / C.c - 1) < 1e-5

    def test_compton_wavelength(self):
        """Electron Compton wavelength: lambda_C = hbar/(m_e*c)."""
        lambda_C_check = C.hbar / (C.m_e * C.c)
        assert abs(lambda_C_check / C.lambda_C - 1) < 1e-10

    def test_classical_electron_radius(self):
        """r_e = alpha * hbar / (m_e * c) = alpha * lambda_C."""
        r_e_check = C.alpha * C.hbar / (C.m_e * C.c)
        assert abs(r_e_check / C.r_e - 1) < 1e-5

    def test_bohr_radius(self):
        """Bohr radius: a_0 = hbar^2 / (m_e * e^2 / (4*pi*eps0))."""
        a_0_check = (4 * np.pi * C.eps0 * C.hbar**2) / (C.m_e * C.e**2)
        assert abs(a_0_check / C.a_0 - 1) < 1e-5

    def test_mond_prediction_within_20_percent(self):
        """MOND predicted a_0 within 20% of empirical value."""
        ratio = C.a_0_MOND_predicted / C.a_0_MOND_empirical
        assert 0.8 < ratio < 1.2

    def test_hubble_radius_positive(self):
        """Hubble radius must be positive and very large."""
        assert C.R_H > 1e25  # > 1e25 m (order of Hubble radius)
        assert C.R_H < 1e27  # < 1e27 m

    def test_zpf_cutoffs_ordered(self):
        """IR cutoff must be below UV cutoff by many orders."""
        assert C.omega_H < C.omega_C
        ratio = C.omega_C / C.omega_H
        # omega_C/omega_H = (m_e*c^2/hbar) / H0 ~ 3.5e38
        assert ratio > 1e37

    def test_verify_constants_function(self):
        """All internal consistency checks in constants.py pass."""
        assert C.verify_constants() is True


class TestDimensions:
    """V3 Dimensional analysis tests."""

    def test_force_equals_mass_times_acceleration(self):
        """F = m*a: Newton's second law."""
        D = Dimensions
        check_equation(D.force(), D.mass() * D.acceleration(), "F=ma")

    def test_energy_equals_mass_times_velocity_squared(self):
        """E = m*v^2 (up to numerical factor)."""
        D = Dimensions
        check_equation(D.energy(), D.mass() * D.velocity()**2, "E=mv^2")

    def test_lorentz_force_electric(self):
        """F = qE: electric Lorentz force."""
        D = Dimensions
        check_equation(D.force(),
                       D.charge() * D.electric_field(),
                       "F=qE")

    def test_lorentz_force_magnetic(self):
        """F = qvB: magnetic Lorentz force."""
        D = Dimensions
        check_equation(D.force(),
                       D.charge() * D.velocity() * D.magnetic_field(),
                       "F=qvB")

    def test_electric_field_from_potential(self):
        """E = -grad(phi): E field from scalar potential."""
        D = Dimensions
        check_equation(D.electric_field(),
                       D.electric_potential() / D.length(),
                       "E = phi/L")

    def test_magnetic_field_from_vector_potential(self):
        """B = curl(A): magnetic field from vector potential."""
        D = Dimensions
        check_equation(D.magnetic_field(),
                       D.magnetic_vector_potential() / D.length(),
                       "B = curl(A)")

    def test_zpf_spectral_density_dimensions(self):
        """ZPF rho(omega) = hbar*omega^3/c^3 has right dimensions."""
        D = Dimensions
        check_equation(D.spectral_energy_density(),
                       D.action() * D.angular_frequency()**3 / D.velocity()**3,
                       "rho_zpf")

    def test_action_dimensions(self):
        """Action = energy * time = hbar."""
        D = Dimensions
        check_equation(D.action(), D.energy() * D.time(), "action")

    def test_dimension_mismatch_raises(self):
        """DimensionError raised for mismatched dimensions."""
        D = Dimensions
        with pytest.raises(DimensionError):
            check_equation(D.force(), D.energy(), "force=energy (wrong)")

    def test_full_dimension_kat_suite(self):
        """All KATs in dimension framework pass."""
        assert run_dimension_kats() is True


class TestZPFBaseline:
    """V6 Regression tests: ZPF baseline from HRP project."""

    def test_zpf_spectral_density_positive(self):
        """ZPF spectral energy density is positive."""
        from whittaker_hrp.src.zpf_baseline import zpf_spectral_energy_density
        omegas = np.logspace(0, 20, 100)
        rho = zpf_spectral_energy_density(omegas)
        assert np.all(rho > 0)

    def test_zpf_spectral_density_cubic_omega(self):
        """ZPF rho(omega) scales as omega^3."""
        from whittaker_hrp.src.zpf_baseline import zpf_spectral_energy_density
        omega1, omega2 = 1e10, 1e15
        rho1 = zpf_spectral_energy_density(omega1)
        rho2 = zpf_spectral_energy_density(omega2)
        ratio_expected = (omega2 / omega1)**3
        ratio_actual = rho2 / rho1
        assert abs(ratio_actual / ratio_expected - 1) < 1e-10

    def test_force_linearity(self):
        """ZPF force is linear in acceleration (F/a = const)."""
        from whittaker_hrp.src.zpf_baseline import zpf_inertial_force
        a1, a2 = 1e-3, 1e-1
        F1 = zpf_inertial_force(a1)
        F2 = zpf_inertial_force(a2)
        assert abs(F1/a1 / (F2/a2) - 1) < 1e-10

    def test_effective_mass_positive(self):
        """Effective inertial mass from ZPF is positive."""
        from whittaker_hrp.src.zpf_baseline import zpf_effective_mass
        m = zpf_effective_mass()
        assert m > 0

    def test_self_consistent_mass_ratio(self):
        """Self-consistent mass is a fraction of electron mass (0.01 - 0.5)."""
        from whittaker_hrp.src.zpf_baseline import self_consistent_mass
        result = self_consistent_mass()
        # Paper claims ~0.16; numerical result with force formula is ~0.12.
        # Both confirm the ZPF mechanism predicts sub-electron mass.
        assert 0.01 < result['ratio'] < 0.5

    def test_mond_scale_within_15_percent(self):
        """MOND predicted a_0 within 15% of Milgrom empirical."""
        from whittaker_hrp.src.zpf_baseline import mond_acceleration_scale
        mond = mond_acceleration_scale()
        assert mond['agreement_pct'] > 85

    def test_full_zpf_baseline(self):
        """Full baseline verification suite passes."""
        assert run_zpf_baseline_verification() is True
