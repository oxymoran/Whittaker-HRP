# Phase 4 Checkpoint: Gravity Attempt in Scalar Basis

**Status:** COMPLETE — Honest abandonment
**Date:** 2026-03-09

## Summary

Phase 4 applies the Whittaker scalar basis to ZPF gravity (the HRP-style mechanism where
zero-point field scattering provides gravitational attraction). The key question was whether
the scalar-basis representation changes the equivalence-principle (EP) outcome.

**Result: No. Scalar basis provides no relief. ZPF gravity is abandoned.**

---

## Module Implemented

### `src/gravity_scalar.py`

#### Functions

- `eotovos_parameter_vector_basis()`: Computes Eötvös parameter η for proton vs electron
  in the standard vector EM basis.
  - η = 2|a_p − a_e| / (a_p + a_e) ≈ 2.0 (order unity)
  - Experimental bound: η < 1×10⁻¹⁵ (MICROSCOPE satellite)
  - **Verdict**: FAILS EP by ~15 orders of magnitude

- `eotovos_parameter_scalar_basis()`: Same calculation in Whittaker scalar basis.
  - Pi_e and Pi_m couple to charge q, same as vector E and B
  - η (scalar basis) = η (vector basis) exactly; scalar_vs_vector_ratio = 1.0
  - **Finding**: basis change does not help; physics is basis-independent

- `analyze_ep_obstruction()`: Identifies three independent fatal layers:
  - **Layer 1** (q/m mismatch): F_ZPF ∝ q²/m; proton/electron differ by factor 1836
  - **Layer 2** (neutron problem): q_neutron = 0 → F_ZPF = 0; but neutrons free-fall
    identically to protons (FATAL — no fix possible within EM ZPF)
  - **Layer 3** (compositeness): Proton and neutron have same mass (±0.14%) but charges
    +e and 0; any EM mechanism predicts wildly different free-fall accelerations
  - **Scalar basis**: ep_unchanged = True; basis change affects representation, not coupling

- `derive_gravitational_constant_if_ep_passes()`: Decision tree function.
  - ep_passed = False → G_derived = None
  - Documents why G derivation is not attempted

- `run_phase4_verification()`: Full V5 checkpoint; collects all results; states conclusion.

---

## Test Results

**24/24 tests pass** (`tests/test_phase4_gravity.py`); **128/128 total across all phases**.

| Test Class | Tests | Key Assertions |
|-----------|-------|----------------|
| TestEPVectorBasis | 6 | η > 0.1, passes_ep_test = False, orders_off > 10 |
| TestEPScalarBasis | 5 | scalar_vs_vector_ratio ≈ 1.0, orders_off > 14, finding documents EP |
| TestEPObstruction | 5 | 3 layers present, neutron F=0, proton/neutron mass < 0.2% apart |
| TestGravityDecisionTree | 4 | ep_passed = False, G_derived = None |
| TestPhase4Full | 4 | ABANDON in conclusion, scalar/vector ratio = 1.0 |

---

## Physical Findings

### Eötvös Parameter

```
η = 2 |a_p − a_e| / (a_p + a_e)
  = 2 |e/m_p − e/m_e| / (e/m_p + e/m_e)
  ≈ 2 (m_e << m_p)
```

Experimental bound (MICROSCOPE): η < 1×10⁻¹⁵
Predicted by ZPF gravity:        η ≈ 2.0
Orders of magnitude off:         ≈ 15.3

### Why Scalar Basis Does Not Help

The Whittaker 1904 scalar decomposition parameterizes the EM fields:

```
E = curl(curl(Pi_e ẑ)) − mu_0 · d/dt (curl(Pi_m ẑ))
B = eps_0 mu_0 · d/dt (curl(Pi_e ẑ)) + curl(curl(Pi_m ẑ))
```

The ZPF force on a charge is still F = q(E + v×B). Since Pi_e and Pi_m are just
a re-parameterization of the same EM fields, the coupling to charge q is unchanged.
Basis independence of physics is confirmed — and here that is a negative result.

### The Neutron Problem (Layer 2 — Fatal)

- Neutron charge: q = 0
- ZPF force on neutron: F = qE + q(v×B) = 0
- Observed: neutrons free-fall at g (same as protons, electrons)
- Conclusion: ZPF EM force cannot be gravity; charge-coupled mechanism is inconsistent
  with observed universal free-fall of neutral matter

This obstruction is category-level: it does not depend on the spectral details of ZPF,
the form factor, the cut-off, or the choice of basis. It is a fundamental conflict between
"force couples to charge" and "gravity couples to mass".

---

## Basis Independence Confirmed (Cross-Basis Check V4)

| Quantity | Vector Basis | Scalar Basis | Ratio |
|---------|-------------|-------------|-------|
| η (p vs e) | 1.9978 | 1.9978 | 1.0000 |
| orders off | 15.3 | 15.3 | 1.0 |
| passes EP | False | False | — |

---

## Sanity Check Protocol (V7)

The following entries were added to `docs/sanity_check.md`:

- **Gravity EP violation (ZPF gravity)**: η ≈ 2 (scalar basis), 15 orders off MICROSCOPE → FALSIFIED
- **ZPF gravity neutron problem**: q=0 → F=0, but neutrons free-fall → FATAL OBSTRUCTION

---

## Decision: Abandon ZPF Gravity

ZPF gravity via EM scattering is abandoned. The three independent obstruction layers
are unresolvable within the EM + ZPF framework:

1. q/m ≠ constant across particle species
2. Neutral particles receive zero ZPF force but still free-fall
3. Proton/neutron compositeness: same mass, different charge

The HRP inertia mechanism (F = ma from ZPF Lorentz force on accelerating charge) remains
valid as an inertia model but does not extend to a gravitational theory.

---

## Next Steps

Phase 4 completes the gravity assessment. The project continues to Phase 5 (MOND scalar
derivation) as a separate investigation of the a₀ = c·H₀/(2π) coincidence.
