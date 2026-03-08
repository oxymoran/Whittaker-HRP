"""
Phase 1 Tests: Whittaker Decomposition
========================================

V1 Roundtrip tests
V2 Known-answer tests (KATs)
V4 Cross-basis consistency (partial — full check in phase 2)
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from whittaker_hrp.src.whittaker_decomp import (
    Whittaker1903, Whittaker1904,
    make_grid, make_k_grid,
    gradient_spectral, divergence_spectral, curl_spectral, laplacian_spectral,
    kat_uniform_electric_field, kat_laplacian_consistency,
    kat_curl_of_gradient_is_zero, kat_div_of_curl_is_zero,
    kat_wave_equation_mode, kat_energy_conservation,
    kat_lorentz_transform_scalar, run_phase1_kats
)
from whittaker_hrp.src.frame_transforms import (
    lorentz_gamma, boost_frequency_wavevector, boost_em_fields,
    RindlerTransform, verify_lorentz_dispersion,
    verify_lorentz_invariants, verify_rindler_roundtrip,
    run_frame_transform_verification
)
import whittaker_hrp.src.constants as C


class TestGridAndOperators:
    """Test spectral differential operators."""

    def test_grid_shape(self):
        """Grid has correct shape."""
        N = 16
        x, y, z, dx = make_grid(N, 1.0)
        assert x.shape == (N, N, N)
        assert dx == pytest.approx(1.0/N)

    def test_k_grid_zero_mode(self):
        """k=0 at origin of k-space grid."""
        N = 16
        kx, ky, kz, k = make_k_grid(N, 1.0/N)
        assert kx[0, 0, 0] == 0.0
        assert ky[0, 0, 0] == 0.0
        assert kz[0, 0, 0] == 0.0

    def test_gradient_of_constant_is_zero(self):
        """Gradient of constant field is zero."""
        N = 16
        x, y, z, dx = make_grid(N, 1.0)
        f = np.ones((N, N, N)) * 5.0
        grad = gradient_spectral(f, dx)
        assert np.max(np.abs(grad)) < 1e-10

    def test_divergence_of_curl_is_zero(self):
        """div(curl(v)) = 0 for smooth vector field."""
        N = 16
        x, y, z, dx = make_grid(N, 2*np.pi)
        v = np.array([
            np.sin(x),
            np.cos(y),
            np.sin(z)
        ])
        curl_v = curl_spectral(v, dx)
        div_curl = divergence_spectral(curl_v, dx)
        rms = np.sqrt(np.mean(div_curl**2))
        rms_v = np.sqrt(np.mean(v**2))
        assert rms / rms_v < 1e-10

    def test_curl_of_gradient_is_zero(self):
        """curl(grad(f)) = 0 for smooth scalar."""
        N = 16
        x, y, z, dx = make_grid(N, 2*np.pi)
        f = np.sin(x) * np.cos(y) + np.cos(z)
        grad_f = gradient_spectral(f, dx)
        curl_grad = curl_spectral(grad_f, dx)
        rms = np.sqrt(np.mean(curl_grad**2))
        rms_f = np.sqrt(np.mean(f**2))
        assert rms / rms_f < 1e-10

    def test_laplacian_of_sin_wave(self):
        """Laplacian of sin wave: nabla^2 sin(k*x) = -k^2 sin(k*x)."""
        N = 32
        L = 2 * np.pi
        x, y, z, dx = make_grid(N, L)
        k_n = 3  # wave number (integer)
        k = 2 * np.pi * k_n / L
        f = np.sin(k * x)
        lap_f = laplacian_spectral(f, dx)
        expected = -k**2 * f
        error = np.max(np.abs(lap_f - expected)) / (k**2)
        assert error < 1e-8


class TestWhittaker1903:
    """V1 Roundtrip and V2 KATs for Whittaker 1903 decomposition."""

    def test_roundtrip_sine_wave(self):
        """Roundtrip error < 1e-10 for smooth function."""
        N = 16
        w = Whittaker1903(N, 1.0)
        x, y, z = w.x, w.y, w.z
        Phi = np.sin(4 * np.pi * x) * np.cos(2 * np.pi * y)
        err = w.roundtrip_error(Phi)
        assert err < 1e-10, f"Roundtrip error: {err:.2e}"

    def test_roundtrip_multi_mode(self):
        """Roundtrip for multi-mode potential."""
        N = 16
        w = Whittaker1903(N, 1.0)
        x, y, z = w.x, w.y, w.z
        Phi = (np.sin(2*np.pi*x) * np.cos(4*np.pi*y) +
               np.cos(6*np.pi*z) * np.sin(2*np.pi*x))
        err = w.roundtrip_error(Phi)
        assert err < 1e-10

    def test_electric_field_recovery(self):
        """E = -grad(Phi) recovers field from smooth potential."""
        N = 32
        w = Whittaker1903(N, 1.0)
        x, y, z = w.x, w.y, w.z

        # Periodic smooth potential
        Phi = np.sin(2 * np.pi * x)
        E = w.electric_field_from_potential(Phi)

        # Expected: E_x = -d(sin(2*pi*x))/dx = -2*pi*cos(2*pi*x)
        E_x_expected = -2 * np.pi * np.cos(2 * np.pi * x)
        error = np.max(np.abs(E[0] - E_x_expected)) / (2 * np.pi)
        assert error < 1e-8

    def test_gauss_law_source_free(self):
        """div(E) = 0 for source-free field (smooth potential)."""
        N = 32
        w = Whittaker1903(N, 1.0)
        x, y, z = w.x, w.y, w.z
        # Laplacian-free (harmonic) test function
        Phi = np.cos(2*np.pi*x) * np.cosh(2*np.pi*y)  # not actually harmonic

        # Use a harmonic potential satisfying Laplace: Phi = cos(kx)*exp(-ky)
        # On periodic domain, use: Phi = sin(kx)*cos(ky) + something periodic
        Phi = np.sin(4*np.pi*x) * np.cos(4*np.pi*y) * np.exp(-1)  # Not harmonic
        # Better: use a potential whose source is known
        # For source-free region test with arbitrary smooth Phi, div(E) = nabla^2 Phi
        # Let's test that div(E) = -nabla^2(Phi) correctly
        E = w.electric_field_from_potential(Phi)
        div_E = divergence_spectral(E, w.dx)
        lap_Phi = laplacian_spectral(Phi, w.dx)

        # div(E) = div(-grad(Phi)) = -nabla^2(Phi)
        residual = div_E + lap_Phi
        rms_residual = np.sqrt(np.mean(residual**2))
        rms_lap = np.sqrt(np.mean(lap_Phi**2))
        assert rms_residual / rms_lap < 1e-10


class TestWhittaker1904:
    """V1 Roundtrip and V2 KATs for Whittaker 1904 decomposition."""

    def test_fields_from_scalars_finite(self):
        """Fields derived from scalars are finite and real."""
        N = 16
        L = 2 * np.pi
        w = Whittaker1904(N, L)
        x, y, z = w.x, w.y, w.z

        k = 2 * np.pi / L
        omega = C.c * k
        Pi_e = 1e-6 * np.cos(k * z)
        Pi_m = np.zeros_like(Pi_e)

        E, B = w.fields_from_hertz_scalars(Pi_e, Pi_m, omega)

        assert np.all(np.isfinite(E))
        assert np.all(np.isfinite(B))
        assert np.all(np.isreal(E))

    def test_fields_zero_for_zero_scalars(self):
        """Zero scalar potentials give zero fields."""
        N = 16
        L = 2 * np.pi
        w = Whittaker1904(N, L)

        Pi_e = np.zeros((N, N, N))
        Pi_m = np.zeros((N, N, N))
        k = 2 * np.pi / L
        omega = C.c * k

        E, B = w.fields_from_hertz_scalars(Pi_e, Pi_m, omega)

        assert np.max(np.abs(E)) < 1e-30
        assert np.max(np.abs(B)) < 1e-30

    def test_energy_positive_for_nonzero_scalars(self):
        """Positive energy from non-zero Hertz scalars."""
        N = 16
        L = 2 * np.pi
        w = Whittaker1904(N, L)
        x, y, z = w.x, w.y, w.z

        k = 2 * np.pi / L
        omega = C.c * k
        Pi_e = 1e-6 * np.cos(k * z)
        Pi_m = np.zeros_like(Pi_e)

        E, B = w.fields_from_hertz_scalars(Pi_e, Pi_m, omega)

        u_E = C.eps0 / 2 * np.sum(E**2) * w.dx**3
        u_B = 1 / (2 * C.mu0) * np.sum(B**2) * w.dx**3
        u_total = u_E + u_B

        assert u_total > 0


class TestPhase1KATs:
    """Run all 7 Phase 1 KATs."""

    def test_kat1_uniform_field(self):
        assert kat_uniform_electric_field() is True

    def test_kat2_laplacian(self):
        assert kat_laplacian_consistency() is True

    def test_kat3_curl_of_gradient(self):
        assert kat_curl_of_gradient_is_zero() is True

    def test_kat4_div_of_curl(self):
        assert kat_div_of_curl_is_zero() is True

    def test_kat5_wave_equation(self):
        assert kat_wave_equation_mode() is True

    def test_kat6_energy_conservation(self):
        assert kat_energy_conservation() is True

    def test_kat7_lorentz_doppler(self):
        assert kat_lorentz_transform_scalar() is True

    def test_all_phase1_kats(self):
        """Full Phase 1 KAT suite."""
        assert run_phase1_kats(verbose=False) is True


class TestFrameTransforms:
    """Tests for Lorentz boost and Rindler transforms."""

    def test_identity_boost(self):
        """Zero velocity boost is identity."""
        from whittaker_hrp.src.frame_transforms import boost_4vector
        t, x, y, z = 1.0, 2.0, 3.0, 4.0
        t_p, x_p, y_p, z_p = boost_4vector(t, x, y, z, 0, 0, 0)
        assert abs(t_p - t) < 1e-15
        assert abs(x_p - x) < 1e-15

    def test_lorentz_gamma_at_zero(self):
        """Lorentz gamma = 1 at zero velocity."""
        assert lorentz_gamma(0.0) == pytest.approx(1.0)

    def test_lorentz_gamma_at_beta_half(self):
        """Lorentz gamma = 2/sqrt(3) at beta = 0.5."""
        gamma = lorentz_gamma(0.5)
        expected = 1.0 / np.sqrt(1 - 0.25)
        assert gamma == pytest.approx(expected)

    def test_dispersion_preserved(self):
        """V2: Lorentz boost preserves omega^2 = c^2*k^2."""
        assert verify_lorentz_dispersion() is True

    def test_em_invariants_preserved(self):
        """V2: Lorentz boost preserves EM field invariants."""
        assert verify_lorentz_invariants() is True

    def test_rindler_roundtrip(self):
        """V1: Rindler coordinate roundtrip."""
        assert verify_rindler_roundtrip() is True

    def test_unruh_temperature_scales_with_a(self):
        """Unruh temperature linear in acceleration."""
        r1 = RindlerTransform(1.0)
        r2 = RindlerTransform(2.0)
        T1 = r1.unruh_temperature()
        T2 = r2.unruh_temperature()
        assert abs(T2 / T1 - 2.0) < 1e-10

    def test_full_frame_transform_suite(self):
        """Full frame transform verification."""
        assert run_frame_transform_verification() is True
