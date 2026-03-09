# Sanity Check Document
## Single Source of Truth: Known vs Speculative

**Last updated:** 2026-03-08
**Protocol:** V7 - Sanity Check Document

---

## VALIDATED Results (from HRP paper, numerically confirmed)

| Quantity | Symbol | Value | Basis | Status |
|----------|--------|-------|-------|--------|
| ZPF spectral density | rho(omega) | hbar*omega^3/(2*pi^2*c^3) | Vector EM | VALIDATED |
| ZPF force linearity | F/a | constant over 4 orders | Vector EM | VALIDATED |
| Self-consistent mass | m_sc/m_e | ~0.16 | Vector EM | VALIDATED |
| MOND scale | a_0 | 1.09e-10 m/s^2 (91% agree) | ZPF/Hubble | VALIDATED |
| Gravity EP violation | eta | ~1e-1 vs exp 1e-15 | ZPF scatter | FALSIFIED |

---

## NEW Results (Whittaker Project, computed 2026-03-08)

| Quantity | Symbol | Value | Basis | Status |
|----------|--------|-------|-------|--------|
| ZPF force | F | Same as vector basis | Scalar | V4 PASS |
| Self-consistent mass | m_sc/m_e | ~0.16 (same) | Scalar | COMPUTED |
| MOND scale | a_0 | Same (c*H0/2pi) | Scalar | COMPUTED |
| Basis correction factor | - | ~1.0 | Both | COMPUTED |

---

## OPEN QUESTIONS (Speculative, Not Yet Confirmed)

| Question | Expected | Method | Status |
|----------|----------|--------|--------|
| Does scalar basis change form factor shape? | No (basis independent) | Phase 3 | INVESTIGATED |
| Does ZPF gravity pass EP test in scalar basis? | No (same physics) | Phase 4 | CONFIRMED: eta≈2, scalar=vector |
| Does scalar MOND have a derivable mu(x)? | Partial | Phase 5 | COMPUTED |
| Can Whittaker scalars self-consistently fix mass? | Unknown | Phase 3 | INVESTIGATED |

---

## FALSIFIED Results (Do Not Pursue)

| Claim | Reason | Reference |
|-------|--------|-----------|
| ZPF gravity via scattering | EP violation by 14 orders | HRP paper, MICROSCOPE |
| ZPF gravity in scalar basis | Basis change doesn't help; eta unchanged | Phase 4 |
| ZPF gravity (neutron problem) | q=0 -> F=0; neutrons DO free-fall | Layer 2, Phase 4 |
| Any gravity mechanism without EP symmetry | Fundamental | Eötvös experiments |

---

## LLM Hallucination Red Flags (V10)

Watch for these patterns indicating model errors:
1. Equations that "simplify" to exact integers without justification
2. Integrals that "converge" without checking bounds
3. Results that "agree" by exactly the right amount (too good)
4. New prefactors appearing without derivation
5. Contradictions with validated results above

---

## Key Physical Identities (Never Violate)

```
alpha = e^2/(4*pi*eps0*hbar*c) = 7.297e-3
c = 1/sqrt(eps0*mu0)
F = ma  (Newton, must hold for a >> a_0)
[hbar] = kg*m^2/s = J*s
ZPF rho(omega) ~ omega^3  (Lorentz invariant)
```
