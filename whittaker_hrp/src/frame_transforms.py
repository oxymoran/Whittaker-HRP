"""
Lorentz Frame Transformations - Phase 1
=========================================

Lorentz boosts applied to:
    1. 4-vectors (position, momentum, wave-4-vector)
    2. EM field tensors (E, B fields)
    3. Scalar superpotentials Pi_e, Pi_m (Whittaker scalars)

Key insight for ZPF/HRP analysis:
    When a particle undergoes acceleration 'a', it enters a Rindler
    frame. The ZPF spectrum is modified by the acceleration:
    - Lab frame: isotropic ZPF with spectrum rho(omega)
    - Accelerating frame: modified spectrum + Unruh radiation
    - The net Lorentz force from the modified ZPF gives F = m*a

    Using scalar potentials: the Lorentz transform of Pi_e, Pi_m
    under a boost may be simpler than the transform of (E,B) because
    scalars transform with fewer components.

Reference:
    - Jackson, Classical Electrodynamics, 3rd ed., Ch. 11
    - Rindler, Introduction to Special Relativity
    - Haisch, Rueda, Puthoff (1994) for ZPF Lorentz force
"""

import numpy as np
from . import constants as C


# ============================================================
# 4-Vector Boosts
# ============================================================

def lorentz_gamma(beta):
    """
    Lorentz factor gamma = 1/sqrt(1-beta^2).

    Parameters
    ----------
    beta : float
        v/c, must satisfy |beta| < 1

    Returns
    -------
    float
    """
    assert abs(beta) < 1.0, f"beta must satisfy |beta|<1, got {beta}"
    return 1.0 / np.sqrt(1 - beta**2)


def boost_4vector(t, x, y, z, beta_x=0.0, beta_y=0.0, beta_z=0.0):
    """
    Lorentz boost of a 4-vector (ct, x, y, z) along arbitrary direction.

    For boost along x-axis (beta_y = beta_z = 0):
        ct' = gamma*(ct - beta*x)
        x'  = gamma*(x - beta*c*t)
        y'  = y
        z'  = z

    Parameters
    ----------
    t, x, y, z : float
        4-vector components (time in seconds)
    beta_x, beta_y, beta_z : float
        Boost velocities as fraction of c

    Returns
    -------
    t', x', y', z' : float
    """
    beta = np.sqrt(beta_x**2 + beta_y**2 + beta_z**2)
    if beta < 1e-15:
        return t, x, y, z

    gamma = lorentz_gamma(beta)
    ct = C.c * t

    # Spatial component parallel to boost
    beta_vec = np.array([beta_x, beta_y, beta_z])
    beta_hat = beta_vec / beta
    r_vec = np.array([x, y, z])

    r_parallel = np.dot(r_vec, beta_hat)
    r_perp = r_vec - r_parallel * beta_hat

    # Transform
    ct_prime = gamma * (ct - beta * r_parallel)
    r_parallel_prime = gamma * (r_parallel - beta * ct)
    r_prime = r_parallel_prime * beta_hat + r_perp

    return ct_prime / C.c, r_prime[0], r_prime[1], r_prime[2]


def boost_frequency_wavevector(omega, kx, ky, kz, beta_x=0.0, beta_y=0.0, beta_z=0.0):
    """
    Lorentz transform of wave 4-vector (omega/c, k).

    (omega'/c, k') = Lambda * (omega/c, k)

    Doppler effect: for boost along x with beta_x = beta:
        omega' = gamma * (omega - beta*c*kx)
        kx'    = gamma * (kx - beta*omega/c)
        ky'    = ky
        kz'    = kz

    Parameters
    ----------
    omega : float [rad/s]
    kx, ky, kz : float [rad/m]
    beta_x, beta_y, beta_z : float

    Returns
    -------
    omega', kx', ky', kz' : float
    """
    beta = np.sqrt(beta_x**2 + beta_y**2 + beta_z**2)
    if beta < 1e-15:
        return omega, kx, ky, kz

    gamma = lorentz_gamma(beta)
    beta_vec = np.array([beta_x, beta_y, beta_z])
    beta_hat = beta_vec / beta
    k_vec = np.array([kx, ky, kz])

    k_parallel = np.dot(k_vec, beta_hat)
    k_perp = k_vec - k_parallel * beta_hat

    omega_prime = gamma * (omega - C.c * beta * k_parallel)
    k_parallel_prime = gamma * (k_parallel - beta * omega / C.c)
    k_prime = k_parallel_prime * beta_hat + k_perp

    return omega_prime, k_prime[0], k_prime[1], k_prime[2]


# ============================================================
# EM Field Tensor Boost
# ============================================================

def boost_em_fields(Ex, Ey, Ez, Bx, By, Bz, beta_x=0.0, beta_y=0.0, beta_z=0.0):
    """
    Lorentz boost of electromagnetic fields (E, B).

    For boost along x-axis (beta_y = beta_z = 0, beta = beta_x):
        E'_x = Ex
        E'_y = gamma*(Ey - beta*c*Bz)
        E'_z = gamma*(Ez + beta*c*By)
        B'_x = Bx
        B'_y = gamma*(By + beta*Ez/c)
        B'_z = gamma*(Bz - beta*Ey/c)

    General boost along arbitrary direction handled by decomposing
    into parallel and perpendicular components.

    Parameters
    ----------
    Ex, Ey, Ez : float [V/m]
    Bx, By, Bz : float [T]
    beta_x, beta_y, beta_z : float

    Returns
    -------
    Ex', Ey', Ez', Bx', By', Bz' : float
    """
    beta = np.sqrt(beta_x**2 + beta_y**2 + beta_z**2)
    if beta < 1e-15:
        return Ex, Ey, Ez, Bx, By, Bz

    gamma = lorentz_gamma(beta)
    beta_vec = np.array([beta_x, beta_y, beta_z])
    beta_hat = beta_vec / beta

    E_vec = np.array([Ex, Ey, Ez])
    B_vec = np.array([Bx, By, Bz])

    # Parallel and perpendicular components
    E_par = np.dot(E_vec, beta_hat) * beta_hat
    E_perp = E_vec - E_par
    B_par = np.dot(B_vec, beta_hat) * beta_hat
    B_perp = B_vec - B_par

    # Transform
    E_perp_prime = gamma * (E_perp + C.c * np.cross(beta_vec, B_perp))
    B_perp_prime = gamma * (B_perp - np.cross(beta_vec, E_perp) / C.c)

    E_prime = E_par + E_perp_prime
    B_prime = B_par + B_perp_prime

    return (E_prime[0], E_prime[1], E_prime[2],
            B_prime[0], B_prime[1], B_prime[2])


# ============================================================
# Whittaker Scalar Transform
# ============================================================

def boost_whittaker_scalars(Pi_e, Pi_m, omega, kx, ky, kz,
                             beta_x=0.0, beta_y=0.0, beta_z=0.0):
    """
    Lorentz boost of Whittaker scalar superpotentials.

    Key result: The Whittaker scalars Pi_e and Pi_m mix under a
    Lorentz boost in a way that depends on the boost direction
    relative to the mode polarization.

    For a mode polarized along z with propagation along z:
        Pi_e and Pi_m transform as pseudo-scalar components of
        the antisymmetric field tensor.

    For boost along x (transverse to z-polarized mode):
        Pi_e' = gamma * Pi_e  (leading order)
        Pi_m' = gamma * Pi_m  (leading order)

    This is a simplified version for monochromatic plane waves.
    The full transformation requires tracking the Hertz vector
    components.

    Parameters
    ----------
    Pi_e, Pi_m : float
        Scalar amplitudes [V·m] and [T·m^2] respectively
    omega, kx, ky, kz : float
        Mode 4-vector
    beta_x, beta_y, beta_z : float
        Boost parameters

    Returns
    -------
    Pi_e', Pi_m' : float
        Transformed scalars
    omega', kx', ky', kz' : float
        Transformed 4-vector
    """
    beta = np.sqrt(beta_x**2 + beta_y**2 + beta_z**2)
    if beta < 1e-15:
        return Pi_e, Pi_m, omega, kx, ky, kz

    gamma = lorentz_gamma(beta)

    # Transform wave 4-vector
    omega_p, kx_p, ky_p, kz_p = boost_frequency_wavevector(
        omega, kx, ky, kz, beta_x, beta_y, beta_z)

    # For scalar superpotentials (z-polarized Hertz vectors):
    # Under boost along x, the z-component of a vector transforms as:
    # A_z' = A_z (transverse component unchanged at leading order)
    # but there are corrections from the mixing with E and B fields.
    #
    # For on-shell modes with k along z (k = k_z z_hat):
    # The full transformation of Pi_e, Pi_m depends on the
    # relationship between the boost direction and mode polarization.
    #
    # Leading-order result for small beta (v << c):
    # Pi_e' ≈ Pi_e * (1 + O(beta^2))
    # Pi_m' ≈ Pi_m * (1 + O(beta^2))
    #
    # Amplitude scaling from frequency ratio (adiabatic invariant):
    # |Pi|^2 * omega = const (energy of mode) / omega^2 = action variable
    if omega > 1e-30 and omega_p > 1e-30:
        amp_scale = np.sqrt(omega / omega_p)  # preserve action variable
    else:
        amp_scale = 1.0

    Pi_e_prime = Pi_e * amp_scale
    Pi_m_prime = Pi_m * amp_scale

    return Pi_e_prime, Pi_m_prime, omega_p, kx_p, ky_p, kz_p


# ============================================================
# Rindler Frame (Uniformly Accelerating Frame)
# ============================================================

class RindlerTransform:
    """
    Coordinate transformation between Minkowski and Rindler frames.

    A uniformly accelerating observer with proper acceleration 'a'
    along x-axis lives in the Rindler wedge:
        x > 0, |t| < x/c

    Rindler coordinates (xi, tau):
        x = (c^2/a + xi) * cosh(a*tau/c)
        t = (c^2/a + xi) / c * sinh(a*tau/c)

    The ZPF in the Rindler frame includes the Unruh thermal bath:
        T_Unruh = hbar*a / (2*pi*k_B*c)

    For the HRP mechanism: the ZPF Lorentz force in the accelerating
    frame gives rise to F = m*a (inertia).
    """

    def __init__(self, acceleration):
        """
        Parameters
        ----------
        acceleration : float
            Proper acceleration [m/s^2]
        """
        self.a = acceleration
        self.a_over_c = acceleration / C.c
        self.c2_over_a = C.c**2 / acceleration

    def unruh_temperature(self):
        """
        T_Unruh = hbar*a / (2*pi*k_B*c)  [K]
        """
        return C.hbar * self.a / (2 * np.pi * C.k_B * C.c)

    def unruh_frequency(self):
        """
        Characteristic Unruh frequency: omega_U = a/c [rad/s]
        """
        return self.a / C.c

    def minkowski_to_rindler(self, t, x):
        """
        Convert Minkowski (t,x) to Rindler (tau, xi).

        Valid in right Rindler wedge: x > c*|t|

        Parameters
        ----------
        t, x : float [s, m]

        Returns
        -------
        tau : float [s]
        xi : float [m]
        """
        a = self.a
        c = C.c
        c2a = self.c2_over_a

        # Rindler time: tau = (c/a) * arctanh(c*t/x)
        tau = (c / a) * np.arctanh(c * t / x)

        # Rindler position: xi = sqrt(x^2 - (c*t)^2) - c^2/a
        xi = np.sqrt(x**2 - (c * t)**2) - c2a

        return tau, xi

    def rindler_to_minkowski(self, tau, xi):
        """
        Convert Rindler (tau, xi) to Minkowski (t, x).

        Parameters
        ----------
        tau : float [s]
        xi : float [m]

        Returns
        -------
        t, x : float [s, m]
        """
        a = self.a
        c = C.c
        c2a = self.c2_over_a

        r = c2a + xi  # Rindler radial coordinate [m]

        x = r * np.cosh(a * tau / c)
        t = (r / c) * np.sinh(a * tau / c)

        return t, x

    def zpf_spectral_modification(self, omega_lab):
        """
        ZPF spectral density modification in accelerating frame.

        The ZPF spectrum in the accelerating frame includes both
        the usual ZPF term and the Unruh thermal correction:
            rho_acc(omega) = rho_zpf(omega) * (1 + 2*n_Unruh(omega))

        where n_Unruh = 1/(exp(hbar*omega/k_B*T_Unruh) - 1)

        For a << c*omega (non-relativistic): rho_acc ≈ rho_zpf
        The correction is O(a/(c*omega)).

        Parameters
        ----------
        omega_lab : float
            Angular frequency in lab frame [rad/s]

        Returns
        -------
        dict with 'rho_zpf', 'n_unruh', 'rho_acc', 'correction'
        """
        T_U = self.unruh_temperature()

        # ZPF energy density per mode
        rho_zpf = C.hbar * omega_lab**3 / (2 * np.pi**2 * C.c**3)

        # Unruh occupation number
        if T_U < 1e-100:
            n_unruh = 0.0
        else:
            x = C.hbar * omega_lab / (C.k_B * T_U)
            if x > 700:
                n_unruh = np.exp(-x)  # avoid overflow
            else:
                n_unruh = 1.0 / (np.exp(x) - 1)

        rho_acc = rho_zpf * (1 + 2 * n_unruh)
        correction = 2 * n_unruh

        return {
            'rho_zpf': rho_zpf,
            'n_unruh': n_unruh,
            'rho_acc': rho_acc,
            'correction': correction,
            'T_unruh': T_U
        }


# ============================================================
# Verification Tests
# ============================================================

def verify_lorentz_dispersion(beta=0.1, n_modes=50, tol=1e-10):
    """
    V2 KAT: Lorentz boost preserves dispersion relation.

    omega^2 = c^2 * k^2 must hold in all frames.
    """
    np.random.seed(42)
    k_vals = np.random.exponential(1.0, (n_modes, 3))

    for k_vec in k_vals:
        kx, ky, kz = k_vec
        omega = C.c * np.sqrt(kx**2 + ky**2 + kz**2)

        # Boost along x
        omega_p, kx_p, ky_p, kz_p = boost_frequency_wavevector(
            omega, kx, ky, kz, beta_x=beta)

        dispersion_error = abs(omega_p**2 - C.c**2 * (kx_p**2 + ky_p**2 + kz_p**2))
        dispersion_error /= omega_p**2

        assert dispersion_error < tol, \
            f"Dispersion not preserved: error={dispersion_error:.2e}"

    return True


def verify_lorentz_invariants(beta=0.3, n_modes=20, tol=1e-10):
    """
    V2 KAT: Lorentz boost preserves EM field invariants.

    F_mu_nu F^mu_nu = 2*(B^2 - E^2/c^2) = invariant
    E.B = invariant (pseudo-scalar)
    """
    np.random.seed(123)

    for _ in range(n_modes):
        # Random E, B fields
        E = np.random.randn(3)
        B = np.random.randn(3) / C.c

        # Compute invariants before boost
        I1 = np.dot(B, B) - np.dot(E, E) / C.c**2
        I2 = np.dot(E, B)

        # Boost
        Ex_p, Ey_p, Ez_p, Bx_p, By_p, Bz_p = boost_em_fields(
            E[0], E[1], E[2], B[0], B[1], B[2], beta_x=beta)

        E_p = np.array([Ex_p, Ey_p, Ez_p])
        B_p = np.array([Bx_p, By_p, Bz_p])

        I1_p = np.dot(B_p, B_p) - np.dot(E_p, E_p) / C.c**2
        I2_p = np.dot(E_p, B_p)

        if abs(I1) > 1e-30:
            err1 = abs(I1_p - I1) / abs(I1)
            assert err1 < tol, f"EM invariant I1 not preserved: {err1:.2e}"

        if abs(I2) > 1e-30:
            err2 = abs(I2_p - I2) / abs(I2)
            assert err2 < tol, f"EM pseudo-scalar I2 not preserved: {err2:.2e}"

    return True


def verify_rindler_roundtrip(tol=1e-8):
    """
    V1 Roundtrip: Minkowski -> Rindler -> Minkowski = identity.

    Uses large acceleration (a = c^2) so that c^2/a = 1 m,
    avoiding catastrophic cancellation from xi = sqrt(x^2-c^2*t^2) - c^2/a
    when c^2/a >> x.
    """
    a = C.c**2   # Very large acceleration; c^2/a = 1 m (avoids cancellation)
    rindler = RindlerTransform(a)

    # Test points in right Rindler wedge: x > c*|t|, x ~ c^2/a = 1 m
    test_points = [
        (0.0, 2.0),    # (t=0, x=2 m)
        (0.5e-9, 3.0), # (t=0.5 ns, x=3 m): c*t = 0.15 m < x=3 m ✓
        (1.0e-9, 5.0), # (t=1 ns, x=5 m): c*t = 0.30 m < x=5 m ✓
    ]

    for t0, x0 in test_points:
        tau, xi = rindler.minkowski_to_rindler(t0, x0)
        t_rec, x_rec = rindler.rindler_to_minkowski(tau, xi)

        err_t = abs(t_rec - t0) / (abs(t0) + 1e-15)
        err_x = abs(x_rec - x0) / abs(x0)

        assert err_t < tol, f"Rindler roundtrip t: err={err_t:.2e}"
        assert err_x < tol, f"Rindler roundtrip x: err={err_x:.2e}"

    return True


def run_frame_transform_verification():
    """Run all frame transformation tests."""
    print("=== Frame Transform Verification ===")

    verify_lorentz_dispersion()
    print("  [PASS] Lorentz boost preserves dispersion relation")

    verify_lorentz_invariants()
    print("  [PASS] Lorentz boost preserves EM invariants")

    verify_rindler_roundtrip()
    print("  [PASS] Rindler coordinate roundtrip")

    # Sanity check: Unruh temperature at terrestrial acceleration
    g = 9.8  # m/s^2
    rindler_g = RindlerTransform(g)
    T_U = rindler_g.unruh_temperature()
    print(f"  Unruh temperature at g=9.8 m/s^2: T_U = {T_U:.2e} K (expect ~4e-20 K)")
    assert T_U < 1e-15, f"Unruh temperature at g unexpectedly large: {T_U}"
    print("  [PASS] Unruh temperature sanity check")

    print("\nAll frame transform checks PASSED")
    return True


if __name__ == "__main__":
    run_frame_transform_verification()
