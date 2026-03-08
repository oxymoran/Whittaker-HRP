"""
Dimensional Analysis Framework - Phase 0 Foundation
=====================================================

Custom SymPy-based dimensional validator.
Every symbolic equation is checked before use.

Dimensions tracked: M (mass), L (length), T (time), Q (charge)
All quantities reduced to [M, L, T, Q] basis.

Usage:
    from dimensions import Dimensions, check_equation, SI

    F = Dimensions.force()
    a = Dimensions.acceleration()
    m = Dimensions.mass()

    # Check F = m*a
    check_equation(F, m * a, "Newton's 2nd law")
"""

from sympy import Symbol, sqrt, pi, Rational, simplify
from sympy import symbols, Eq, latex
import numpy as np


# ============================================================
# Base Dimension Symbols
# ============================================================

M, L, T, Q = symbols('M L T Q', positive=True)


class Dimensions:
    """
    Catalogue of physical dimensions in [M, L, T, Q] basis.

    All dimensions returned as SymPy expressions.
    """

    # --- Mechanical ---
    @staticmethod
    def mass():
        return M

    @staticmethod
    def length():
        return L

    @staticmethod
    def time():
        return T

    @staticmethod
    def velocity():
        return L / T

    @staticmethod
    def acceleration():
        return L / T**2

    @staticmethod
    def force():
        return M * L / T**2

    @staticmethod
    def energy():
        return M * L**2 / T**2

    @staticmethod
    def power():
        return M * L**2 / T**3

    @staticmethod
    def momentum():
        return M * L / T

    @staticmethod
    def angular_momentum():
        return M * L**2 / T

    @staticmethod
    def pressure():
        return M / (L * T**2)

    @staticmethod
    def frequency():
        return 1 / T

    @staticmethod
    def angular_frequency():
        return 1 / T

    @staticmethod
    def wave_number():
        return 1 / L

    # --- Electromagnetic ---
    @staticmethod
    def charge():
        return Q

    @staticmethod
    def current():
        return Q / T

    @staticmethod
    def voltage():
        return M * L**2 / (T**2 * Q)

    @staticmethod
    def electric_field():
        return M * L / (T**2 * Q)

    @staticmethod
    def magnetic_field():
        return M / (T * Q)

    @staticmethod
    def electric_potential():
        return M * L**2 / (T**2 * Q)

    @staticmethod
    def magnetic_vector_potential():
        return M * L / (T * Q)

    @staticmethod
    def magnetic_scalar_potential():
        """
        Whittaker scalar potential Omega.
        [Omega] = [A·L] = M*L^2/(T*Q)
        """
        return M * L**2 / (T * Q)

    @staticmethod
    def whittaker_scalar_W():
        """
        Whittaker W scalar (1904 decomposition).
        Dimensions of magnetic vector potential times length.
        [W] = M*L^2/(T*Q)
        """
        return M * L**2 / (T * Q)

    @staticmethod
    def permittivity():
        return Q**2 * T**2 / (M * L**3)

    @staticmethod
    def permeability():
        return M * L / Q**2

    @staticmethod
    def impedance():
        return M * L**2 / (T * Q**2)

    @staticmethod
    def energy_density():
        """Energy per unit volume [J/m^3]"""
        return M / (L * T**2)

    @staticmethod
    def spectral_energy_density():
        """Energy per unit volume per unit angular frequency [J·s/m^3]"""
        return M / (L * T)

    @staticmethod
    def action():
        """[J·s] = [kg·m^2/s]"""
        return M * L**2 / T

    # --- Gravitational ---
    @staticmethod
    def gravitational_constant():
        return L**3 / (M * T**2)


# ============================================================
# SI values for dimensional symbols (for numerical checks)
# ============================================================

class SI:
    """
    Map dimension symbols to SI unit sizes (all = 1).
    Used to numerically verify dimensional equations.
    """
    M = 1.0
    L = 1.0
    T = 1.0
    Q = 1.0


def dim_to_tuple(expr):
    """
    Extract (M_exp, L_exp, T_exp, Q_exp) from a SymPy dimension expression.
    """
    simplified = simplify(expr)
    m_exp = simplified.as_coeff_exponent(M)[1]
    l_exp = simplified.as_coeff_exponent(L)[1]
    t_exp = simplified.as_coeff_exponent(T)[1]
    q_exp = simplified.as_coeff_exponent(Q)[1]
    return (float(m_exp), float(l_exp), float(t_exp), float(q_exp))


def check_equation(lhs_dim, rhs_dim, name="equation", tol=1e-10):
    """
    Verify dimensional consistency of an equation.

    Compares the exponent of each base dimension (M, L, T, Q) in both
    expressions. Raises DimensionError if any exponent differs by more
    than tol.

    Parameters
    ----------
    lhs_dim : sympy expression
        Dimension of left-hand side.
    rhs_dim : sympy expression
        Dimension of right-hand side.
    name : str
        Name of equation for error messages.
    tol : float
        Tolerance for exponent comparison.

    Returns
    -------
    bool
        True if dimensions match.

    Raises
    ------
    DimensionError
        If dimensions do not match.
    """
    from sympy import Pow, Symbol

    def get_exponent(expr, var):
        """Extract the exponent of var in a monomial SymPy expression."""
        simplified = simplify(expr)
        # Collect exponent by differentiating log(expr) w.r.t log(var)
        # Equivalent to: exponent = var * d(simplified)/d(var) / simplified
        # For monomials, this equals the power of var.
        # Use as_coeff_exponent on just the variable.
        coeff, exp = simplified.as_independent(var, as_Add=False)
        # as_independent returns (coeff, rest_containing_var)
        # We need the exponent of var in the 'rest' part
        rest = simplified / coeff if coeff != 0 else simplified
        # Extract power of var from rest
        _, power = rest.as_coeff_exponent(var)
        return float(power)

    # Compare exponents for each base dimension
    mismatches = []
    for dim_sym, dim_name in [(M, 'M'), (L, 'L'), (T, 'T'), (Q, 'Q')]:
        exp_lhs = get_exponent(lhs_dim, dim_sym)
        exp_rhs = get_exponent(rhs_dim, dim_sym)
        if abs(exp_lhs - exp_rhs) > tol:
            mismatches.append((dim_name, exp_lhs, exp_rhs))

    if mismatches:
        lhs_t = dim_to_tuple(lhs_dim)
        rhs_t = dim_to_tuple(rhs_dim)
        mismatch_str = ', '.join(
            f"{n}: {l:.2g} vs {r:.2g}" for n, l, r in mismatches
        )
        raise DimensionError(
            f"Dimension mismatch in '{name}' ({mismatch_str}):\n"
            f"  LHS: M^{lhs_t[0]} L^{lhs_t[1]} T^{lhs_t[2]} Q^{lhs_t[3]}\n"
            f"  RHS: M^{rhs_t[0]} L^{rhs_t[1]} T^{rhs_t[2]} Q^{rhs_t[3]}"
        )

    return True


class DimensionError(Exception):
    """Raised when dimensional analysis detects an inconsistency."""
    pass


# ============================================================
# Known-Answer Tests (KATs) for dimensional framework
# ============================================================

def run_dimension_kats():
    """
    V2: Known-Answer Tests for dimensional framework.

    Verifies that well-known physical equations are dimensionally
    consistent according to our framework.
    """
    D = Dimensions
    results = []

    tests = [
        # (name, lhs_dim, rhs_dim)
        ("Newton F=ma",
         D.force(), D.mass() * D.acceleration()),

        ("Kinetic energy E=0.5*m*v^2",
         D.energy(), D.mass() * D.velocity()**2),

        ("Momentum p=mv",
         D.momentum(), D.mass() * D.velocity()),

        ("Power P=F*v",
         D.power(), D.force() * D.velocity()),

        ("hbar action",
         D.action(), D.energy() * D.time()),

        ("ZPF rho(omega): [hbar*omega^3/c^3]",
         D.spectral_energy_density(),
         D.action() * D.angular_frequency()**3 / D.velocity()**3),

        ("Lorentz force F=qE",
         D.force(), D.charge() * D.electric_field()),

        ("Lorentz force F=qvB",
         D.force(), D.charge() * D.velocity() * D.magnetic_field()),

        ("Maxwell: E field from potential E = -grad(phi)",
         D.electric_field(), D.electric_potential() / D.length()),

        ("Maxwell: B = curl A",
         D.magnetic_field(), D.magnetic_vector_potential() / D.length()),

        ("Whittaker scalar: A = grad(Omega)",
         D.magnetic_vector_potential(),
         D.magnetic_scalar_potential() / D.length()),

        ("Energy density: eps0*E^2",
         D.energy_density(), D.permittivity() * D.electric_field()**2),
    ]

    for name, lhs, rhs in tests:
        try:
            check_equation(lhs, rhs, name)
            results.append((name, True, None))
        except DimensionError as err:
            results.append((name, False, str(err)))

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_pass

    print(f"Dimensional KATs: {n_pass}/{len(results)} passed")
    for name, ok, err in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}")
        if err:
            print(f"         {err}")

    if n_fail > 0:
        raise AssertionError(f"{n_fail} dimensional KAT(s) FAILED")

    return True


if __name__ == "__main__":
    run_dimension_kats()
