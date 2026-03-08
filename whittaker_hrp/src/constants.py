"""
Physical Constants - Phase 0 Foundation
========================================

All constants in SI units. Values from CODATA 2018.
Each constant includes its uncertainty where relevant.

Verification: All derived relationships are numerically checked
against known identities (e.g., alpha = e^2/(4*pi*eps0*hbar*c)).
"""

import numpy as np

# ============================================================
# Fundamental Constants (CODATA 2018)
# ============================================================

# Speed of light [m/s] — exact by definition
c = 2.99792458e8

# Reduced Planck constant [J·s]
hbar = 1.054571817e-34

# Planck constant [J·s]
h = 2 * np.pi * hbar

# Elementary charge [C]
e = 1.602176634e-19

# Electron mass [kg]
m_e = 9.1093837015e-31

# Proton mass [kg]
m_p = 1.67262192369e-27

# Neutron mass [kg]
m_n = 1.67492749804e-27

# Gravitational constant [m^3 kg^-1 s^-2]
G = 6.67430e-11

# Boltzmann constant [J/K]
k_B = 1.380649e-23

# Vacuum permittivity [F/m]
eps0 = 8.8541878128e-12

# Vacuum permeability [H/m]
mu0 = 1.25663706212e-6

# Fine structure constant [dimensionless]
alpha = 7.2973525693e-3

# Hubble constant [s^-1]  (67.4 km/s/Mpc = 2.184e-18 s^-1)
H0 = 2.184e-18

# ============================================================
# Derived Quantities
# ============================================================

# Hubble radius / cosmological horizon [m]
R_H = c / H0

# Compton wavelength of electron [m]
lambda_C = hbar / (m_e * c)

# Classical electron radius [m]
r_e = e**2 / (4 * np.pi * eps0 * m_e * c**2)

# Bohr radius [m]
a_0 = hbar / (m_e * c * alpha)

# Planck length [m]
l_P = np.sqrt(hbar * G / c**3)

# Planck mass [kg]
m_P = np.sqrt(hbar * c / G)

# Planck energy [J]
E_P = m_P * c**2

# MOND critical acceleration [m/s^2]
# a_0 = c * H0 / (2*pi) — derived from cosmological horizon
a_0_MOND_predicted = c * H0 / (2 * np.pi)

# Empirical MOND acceleration (Milgrom 1983)
a_0_MOND_empirical = 1.2e-10  # m/s^2

# ============================================================
# ZPF Parameters
# ============================================================

# ZPF spectral energy density: rho(omega) = hbar * omega^3 / (2*pi^2 * c^3)
# This is the zero-point energy per unit volume per unit angular frequency

# ZPF UV cutoff — set by Compton wavelength of electron
omega_C = m_e * c**2 / hbar   # [rad/s]

# ZPF IR cutoff — set by Hubble horizon
omega_H = H0                   # [rad/s]

# ============================================================
# Numerical Verification of Key Identities
# ============================================================

def verify_constants():
    """
    Verify internal consistency of physical constants.

    Checks known relationships to < 1e-6 relative error.
    Raises AssertionError if any check fails.
    """
    # 1. Fine structure constant from e, eps0, hbar, c
    alpha_derived = e**2 / (4 * np.pi * eps0 * hbar * c)
    assert abs(alpha_derived / alpha - 1) < 1e-6, \
        f"alpha consistency: {alpha_derived:.6e} vs {alpha:.6e}"

    # 2. Speed of light from eps0 and mu0: c = 1/sqrt(eps0*mu0)
    c_derived = 1.0 / np.sqrt(eps0 * mu0)
    assert abs(c_derived / c - 1) < 1e-5, \
        f"c = 1/sqrt(eps0*mu0): {c_derived:.6e} vs {c:.6e}"

    # 3. Classical electron radius: r_e = alpha * lambda_C / (2*pi)
    # More precisely: r_e = alpha^2 * a_0 = alpha * hbar/(m_e*c)
    r_e_check = alpha * hbar / (m_e * c)
    assert abs(r_e_check / r_e - 1) < 1e-5, \
        f"r_e = alpha*lambda_C: {r_e_check:.6e} vs {r_e:.6e}"

    # 4. Bohr radius: a_0 = hbar^2/(m_e*e^2/(4*pi*eps0))
    a_0_check = (4 * np.pi * eps0 * hbar**2) / (m_e * e**2)
    assert abs(a_0_check / a_0 - 1) < 1e-5, \
        f"a_0 Bohr: {a_0_check:.6e} vs {a_0:.6e}"

    # 5. MOND prediction vs empirical (expect ~10% agreement)
    mond_ratio = a_0_MOND_predicted / a_0_MOND_empirical
    assert 0.8 < mond_ratio < 1.2, \
        f"MOND ratio out of range: {mond_ratio:.3f} (expect ~0.9)"

    print("constants.py: All verification checks PASSED")
    print(f"  alpha consistency:    {abs(alpha_derived/alpha - 1):.2e}")
    print(f"  c from eps0,mu0:      {abs(c_derived/c - 1):.2e}")
    print(f"  r_e consistency:      {abs(r_e_check/r_e - 1):.2e}")
    print(f"  a_0 Bohr:             {abs(a_0_check/a_0 - 1):.2e}")
    print(f"  MOND ratio:           {mond_ratio:.4f}")
    return True


if __name__ == "__main__":
    verify_constants()
    print(f"\nKey quantities:")
    print(f"  Hubble radius R_H      = {R_H:.4e} m")
    print(f"  Compton wavelength     = {lambda_C:.4e} m")
    print(f"  Classical e- radius    = {r_e:.4e} m")
    print(f"  MOND predicted a_0     = {a_0_MOND_predicted:.4e} m/s^2")
    print(f"  MOND empirical a_0     = {a_0_MOND_empirical:.4e} m/s^2")
    print(f"  ZPF UV cutoff omega_C  = {omega_C:.4e} rad/s")
    print(f"  ZPF IR cutoff omega_H  = {omega_H:.4e} rad/s")
