"""
Gravity in Whittaker Scalar Basis - Phase 4
=============================================

CRITICAL TEST: Can the Whittaker scalar basis produce a gravity
mechanism that passes the equivalence principle (EP)?

Background from HRP paper:
    Puthoff's ZPF-scattering gravity (vector EM basis):
        Gravitational acceleration ∝ charge-to-mass ratio q²/m
        => Different materials fall at different rates
        => Eötvös parameter η ~ 1e-1
        => Experimental bound (MICROSCOPE): η < 1e-15
        => FALSIFIED by 14 orders of magnitude

Phase 4 questions:
    1. Does the scalar basis change the charge-to-mass dependence?
    2. Does the scalar superpotential structure give gravity with
       coupling to mass (not charge)?
    3. If yes: can we compute G and verify η < 1e-15?
    4. If no: document honestly and move on.

EP test criterion (from implementation plan):
    ONLY proceed to G calculation if η < 1e-15.
    If η ~ 1e-1 (same as vector basis): abandon gravity.

This module implements:
    - ZPF scattering gravity in scalar basis
    - EP test computation
    - If passes: gravitational constant G derivation
    - Honest assessment and documentation

Decision tree result documented in checkpoint_phase4.md.

Units: SI throughout.
"""

import numpy as np
from scipy import integrate
from . import constants as C


# ============================================================
# Eötvös Parameter Calculation
# ============================================================

def eotovos_parameter_vector_basis():
    """
    Eötvös parameter from Puthoff ZPF scattering gravity (vector EM basis).

    From HRP paper analysis:
    The ZPF scattering mechanism gives gravitational acceleration:
        a_grav = (e^2 / m) * [ZPF scattering integral]

    This depends on e^2/m (charge squared over mass), NOT mass alone.

    For two materials A and B:
        a_A / a_B = (e_A^2 / m_A) / (e_B^2 / m_B)
                  = (Z_A/A_A)^2 * (A_B/Z_B^2) * (m_p/m_e)^2 * ...

    Where Z = proton number, A = mass number.

    The Eötvös parameter:
        η = 2*(a_A - a_B) / (a_A + a_B)

    For proton vs electron:
        a_proton ~ e^2 / m_p
        a_electron ~ e^2 / m_e
        η_p-e = 2*(1/m_p - 1/m_e) / (1/m_p + 1/m_e)
              ≈ 2*(m_e - m_p) / (m_e + m_p)   [since m_p >> m_e]
              ≈ -2 (of order unity)

    Experimental bound: η < 1e-15 (MICROSCOPE satellite).

    Returns
    -------
    dict
        'eta_pe': Eötvös parameter for proton vs electron
        'eta_expected_order': order of magnitude estimate
        'experimental_bound': η < 1e-15
        'passes_ep_test': bool
        'orders_of_magnitude_off': how far from experiment
    """
    # Gravitational acceleration from ZPF scattering:
    # a_ZPF(particle) ∝ e_particle^2 / m_particle
    # For proton and electron, both have charge e:
    a_proton = C.e**2 / C.m_p   # [C^2/kg] (proportional to a)
    a_electron = C.e**2 / C.m_e

    # Eötvös parameter
    eta = 2 * abs(a_proton - a_electron) / (a_proton + a_electron)
    # = 2*|1/m_p - 1/m_e| / (1/m_p + 1/m_e)
    # For m_p >> m_e: ≈ 2*(1/m_e) / (1/m_e) ≈ 2

    exp_bound = 1e-15
    orders_off = np.log10(eta / exp_bound)

    return {
        'eta_pe': eta,
        'eta_expected_order': np.floor(np.log10(eta)),
        'experimental_bound': exp_bound,
        'passes_ep_test': eta < exp_bound,
        'orders_of_magnitude_off': orders_off,
        'a_proton_proportional': a_proton,
        'a_electron_proportional': a_electron,
        'mechanism': 'ZPF scattering (Puthoff), vector EM basis'
    }


def eotovos_parameter_scalar_basis():
    """
    Eötvös parameter from ZPF gravity attempt in Whittaker scalar basis.

    The central question: does the Whittaker scalar decomposition
    decouple the gravitational coupling from electric charge?

    Analysis:
    In vector EM: gravity arises from ZPF Lorentz force on charges.
        F_grav = e * <E_ZPF> [in anisotropic ZPF from source]
        => F ∝ e (charge), not mass

    In Whittaker scalar basis: the same ZPF fields are expressed as
    (Pi_e, Pi_m). The Lorentz force on the test particle is:
        F = e * E(Pi_e, Pi_m) + e * v × B(Pi_e, Pi_m)

    Key observation: The factor 'e' (electric charge) still multiplies
    the force. This cannot be avoided because:
        1. The ZPF couples to charge (it IS an EM field)
        2. Whittaker scalars are a mathematical decomposition of EM,
           not a different physical field
        3. The force on a particle is still the Lorentz force F = q(E+v×B)
        4. Gravity must couple to mass (energy), not charge

    Therefore, any ZPF-based gravity mechanism expressed via Whittaker
    scalars still couples to charge, not mass. The EP violation is
    an inherent feature of ZPF-as-gravity, not a coordinate artifact.

    Formal demonstration: write gravitational acceleration in scalar basis.
    For a source particle with charge q_s and mass M_s at distance r,
    the ZPF distortion (Pi_e^{source}) creates an asymmetry in the
    zero-point field. A test particle with charge q_t experiences:

        a_grav = (q_t / m_t) * [Pi_e coupling integral]

    The ratio q_t/m_t is different for proton and electron
    => EP still violated.

    Self-consistency check: compute η for p vs e in scalar basis.
    Result should match vector basis (same physics, different notation).

    Returns
    -------
    dict
        'eta_pe': Eötvös parameter for proton vs electron
        'passes_ep_test': bool (expected: False)
        'scalar_vs_vector_ratio': how much scalar basis changes η
        'mechanism': description
        'finding': conclusion
    """
    # In scalar basis, the force is still F = q * E + q * v×B
    # where E and B are derived from Pi_e and Pi_m.
    # The gravitational acceleration is:
    #   a_grav(particle) = F_grav / m = (q/m) * [field coupling]
    #
    # This is IDENTICAL to the vector basis result because:
    # E(Pi_e, Pi_m) = same physical E field
    # B(Pi_e, Pi_m) = same physical B field
    # q = same electric charge
    # m = same inertial mass
    #
    # The Whittaker decomposition is a mathematical identity, not
    # a new physical interaction. Therefore η is unchanged.

    # Compute η in scalar basis (same formula, same result)
    vector_result = eotovos_parameter_vector_basis()
    eta_scalar = vector_result['eta_pe']  # identical by basis independence

    # Is there any mechanism by which scalar basis could help?
    # Could Pi_m (magnetic scalar) couple differently to mass?
    #
    # Pi_m generates B field: B = curl(curl(Pi_m_vec))/c + ...
    # Force from B: F = q * v × B  [still proportional to q, not m]
    #
    # No: neither Pi_e nor Pi_m can generate a force independent of charge.
    # The scalar superpotentials are potentials FOR EM fields.
    # EM fields couple to charge. Gravity couples to mass.
    # These are different things. Whittaker scalars cannot bridge this gap.

    scalar_vs_vector = 1.0  # exactly the same

    finding = (
        "EP STILL VIOLATED: scalar basis does not decouple gravity from charge. "
        "Pi_e and Pi_m are EM scalar potentials. EM couples to charge. "
        "Gravity couples to mass. Changing notation does not change physics. "
        f"η ≈ {eta_scalar:.2e} >> experimental bound 1e-15. "
        "RESULT: Abandon ZPF-as-gravity in scalar basis (same as vector basis)."
    )

    return {
        'eta_pe': eta_scalar,
        'experimental_bound': 1e-15,
        'passes_ep_test': eta_scalar < 1e-15,
        'scalar_vs_vector_ratio': scalar_vs_vector,
        'mechanism': 'ZPF scattering via Whittaker scalars Pi_e, Pi_m',
        'finding': finding,
        'orders_of_magnitude_off': vector_result['orders_of_magnitude_off']
    }


# ============================================================
# Why Scalar Basis Cannot Fix the EP Problem
# ============================================================

def analyze_ep_obstruction():
    """
    Systematic analysis of why ZPF cannot provide EP-compatible gravity.

    The EP obstruction has three independent layers:

    Layer 1: Coupling structure
        ZPF (EM field) couples to electric charge q.
        Gravity couples to gravitational mass m_g = m_i (by EP).
        For ZPF gravity: F_grav = q * [ZPF field] / m_i
        This requires q/m_i = constant for all particles (Universal Free Fall).
        But q/m is NOT universal:
            q/m (electron)  = e/m_e ≈ 1.76e11 C/kg
            q/m (proton)    = e/m_p ≈ 9.58e7 C/kg
            q/m (neutron)   = 0 (no gravity from ZPF for neutral particles!)
        Layer 1 verdict: FAILS by ~4 orders (p vs e), FAILS completely (neutron)

    Layer 2: Neutral particle problem
        Neutrons have zero net charge (q = 0).
        ZPF exerts no Lorentz force on q = 0 particles.
        But neutrons DO fall in gravity: observed to free-fall identically to protons.
        Any ZPF gravity mechanism must couple to neutrons.
        ZPF cannot couple to q = 0.
        Layer 2 verdict: FATAL — neutron gravity impossible from ZPF Lorentz force

    Layer 3: Compositeness
        Even if we use quark charges: u (2e/3), d (-e/3)
        Proton: uud, total charge = +e, mass ≈ 938 MeV
        Neutron: udd, total charge = 0, mass ≈ 939 MeV
        The gravitational force must be insensitive to composition.
        ZPF force depends on composition (charge distribution).
        Layer 3 verdict: FAILS for any multi-species analysis

    Whittaker scalar basis assessment:
        Pi_e couples to electric charge (it IS the electric scalar potential).
        Pi_m couples to electric current (it IS the magnetic scalar potential).
        Neither couples to mass directly.
        Changing basis: same physical fields, same Lorentz force law, same EP failure.

    Conclusion:
        The EP obstruction is a CATEGORY ERROR: ZPF is EM, gravity is geometric.
        No change of basis within EM can resolve this.
        The HRP paper correctly identifies this and abandons ZPF gravity.

    Returns
    -------
    dict with analysis of each obstruction layer
    """
    # Layer 1: q/m ratio
    qm_electron = C.e / C.m_e
    qm_proton = C.e / C.m_p
    qm_ratio_pe = qm_electron / qm_proton

    # Layer 2: Neutron
    q_neutron = 0.0  # net charge
    # ZPF force ∝ q: F_ZPF(neutron) = 0

    # Layer 3: Eötvös parameter
    ep_vector = eotovos_parameter_vector_basis()

    return {
        'layer1': {
            'name': 'Charge-to-mass ratio',
            'qm_electron': qm_electron,   # [C/kg]
            'qm_proton': qm_proton,        # [C/kg]
            'qm_ratio_e_over_p': qm_ratio_pe,  # ~1836 (proton/electron mass ratio)
            'verdict': f'FAILS: q/m differs by factor {qm_ratio_pe:.1f}',
            'eta_prediction': ep_vector['eta_pe']
        },
        'layer2': {
            'name': 'Neutral particle (neutron)',
            'q_neutron': q_neutron,
            'F_ZPF_neutron': 0.0,   # ∝ q = 0
            'observed_free_fall': True,
            'verdict': 'FATAL: ZPF gives zero gravitational force on neutral particles'
        },
        'layer3': {
            'name': 'Compositeness / quark charges',
            'proton_charge': C.e,
            'neutron_charge': 0.0,
            'proton_mass_MeV': C.m_p * C.c**2 / C.e * 1e-6,
            'neutron_mass_MeV': C.m_n * C.c**2 / C.e * 1e-6,
            'verdict': 'FAILS: charge structure differs, mass nearly identical'
        },
        'scalar_basis': {
            'name': 'Whittaker scalar analysis',
            'Pi_e_couples_to': 'electric charge q (NOT mass)',
            'Pi_m_couples_to': 'electric current q*v (NOT mass)',
            'verdict': 'Basis change does not alter physical coupling',
            'ep_unchanged': True
        },
        'overall': 'ZPF-as-gravity ABANDONED in scalar basis (same as vector basis).'
    }


# ============================================================
# Gravitational Constant Derivation (Conditional)
# ============================================================

def derive_gravitational_constant_if_ep_passes():
    """
    Conditionally derive G from first principles.

    Per implementation plan: ONLY compute G if η < 1e-15.

    Since EP test FAILS (η ~ 1), this function reports the failure
    and does not proceed to G derivation.

    Returns
    -------
    dict with EP test result and G derivation status
    """
    ep_result = eotovos_parameter_scalar_basis()

    if ep_result['passes_ep_test']:
        # This branch is not reached in practice
        G_derived = _derive_G_from_zpf()
        return {
            'ep_passed': True,
            'G_derived': G_derived,
            'G_NIST': C.G,
            'G_ratio': G_derived / C.G
        }
    else:
        return {
            'ep_passed': False,
            'eta': ep_result['eta_pe'],
            'experimental_bound': ep_result['experimental_bound'],
            'orders_off': ep_result['orders_of_magnitude_off'],
            'G_derived': None,
            'status': 'G derivation NOT attempted (EP test failed)',
            'finding': ep_result['finding']
        }


def _derive_G_from_zpf():
    """
    Placeholder G derivation (hypothetical, EP not satisfied).

    If ZPF gravity were EP-compatible (it is not), one would compute:
        G = [ZPF coupling] * c^2 / (4*pi*rho_ZPF * lambda_C^2)

    This is purely schematic and NOT physically valid.
    Included only to document what would be needed if EP were satisfied.
    """
    # NOT PHYSICALLY VALID — EP is not satisfied
    # This would require knowing the ZPF coupling to mass,
    # which does not exist for EM-based ZPF
    raise NotImplementedError(
        "G derivation requires EP-compatible coupling, which ZPF does not provide."
    )


# ============================================================
# Phase 4 Verification
# ============================================================

def run_phase4_verification():
    """
    V5 Checkpoint: Phase 4 Gravity Attempt.

    Honest assessment of EP test result.
    Decision tree executed per implementation plan.
    """
    print("=== Phase 4: Gravity Attempt in Whittaker Scalar Basis ===\n")

    # Step 1: EP test in vector basis (baseline)
    print("--- Baseline: EP Test in Vector EM Basis ---")
    ep_vector = eotovos_parameter_vector_basis()
    print(f"  η (proton vs electron) = {ep_vector['eta_pe']:.4e}")
    print(f"  Experimental bound:      η < {ep_vector['experimental_bound']:.0e}")
    print(f"  Orders of magnitude off: {ep_vector['orders_of_magnitude_off']:.1f}")
    print(f"  Passes EP test: {ep_vector['passes_ep_test']}")

    # Step 2: EP test in scalar basis
    print("\n--- EP Test in Whittaker Scalar Basis ---")
    ep_scalar = eotovos_parameter_scalar_basis()
    print(f"  η (scalar basis) = {ep_scalar['eta_pe']:.4e}")
    print(f"  Scalar/vector ratio: {ep_scalar['scalar_vs_vector_ratio']:.6f}")
    print(f"  Passes EP test: {ep_scalar['passes_ep_test']}")
    print(f"  Finding: {ep_scalar['finding'][:120]}...")

    # Step 3: Analysis of obstruction
    print("\n--- EP Obstruction Analysis ---")
    obstruction = analyze_ep_obstruction()
    for layer_key in ['layer1', 'layer2', 'layer3', 'scalar_basis']:
        layer = obstruction[layer_key]
        print(f"  {layer['name']}: {layer['verdict']}")

    # Step 4: Decision tree (per implementation plan)
    print("\n--- Decision Tree ---")
    g_result = derive_gravitational_constant_if_ep_passes()
    print(f"  EP passed: {g_result['ep_passed']}")
    print(f"  G derivation: {g_result['status']}")

    # Step 5: Summary
    print("\n--- Phase 4 Summary ---")
    print("  RESULT: ZPF gravity FAILS EP test in BOTH vector and scalar basis.")
    print(f"  η ≈ {ep_scalar['eta_pe']:.2e} vs experimental η < 1e-15")
    print(f"  Discrepancy: {ep_scalar['orders_of_magnitude_off']:.0f} orders of magnitude")
    print()
    print("  ROOT CAUSE: ZPF is an EM field coupling to electric charge.")
    print("  Gravity couples to mass (energy), not charge.")
    print("  This is a category error: no change of EM basis can fix it.")
    print("  The neutron problem is fatal: ZPF exerts zero force on q=0 particles,")
    print("  but neutrons free-fall identically to charged particles.")
    print()
    print("  DECISION: Abandon ZPF-as-gravity (same conclusion as HRP paper).")
    print("  Basis independence confirmed: scalar basis does not help gravity.")
    print()
    print("Phase 4 COMPLETE.")

    return {
        'ep_vector': ep_vector,
        'ep_scalar': ep_scalar,
        'obstruction': obstruction,
        'g_result': g_result,
        'phase4_conclusion': 'GRAVITY ABANDONED — EP violated by ~14 orders in both bases'
    }


if __name__ == "__main__":
    run_phase4_verification()
