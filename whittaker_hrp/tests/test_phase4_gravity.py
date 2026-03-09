"""
Phase 4 Tests: Gravity Attempt in Scalar Basis
================================================

EP test, obstruction analysis, and honest assessment.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from whittaker_hrp.src.gravity_scalar import (
    eotovos_parameter_vector_basis,
    eotovos_parameter_scalar_basis,
    analyze_ep_obstruction,
    derive_gravitational_constant_if_ep_passes,
    run_phase4_verification
)
import whittaker_hrp.src.constants as C


class TestEPVectorBasis:
    """Equivalence principle test in vector EM basis (baseline)."""

    def test_eta_positive(self):
        """Eötvös parameter is positive."""
        result = eotovos_parameter_vector_basis()
        assert result['eta_pe'] > 0

    def test_eta_order_unity(self):
        """η ~ O(1) for proton vs electron from ZPF gravity."""
        result = eotovos_parameter_vector_basis()
        # e/m_e >> e/m_p, so η is close to 2 (extreme violation)
        assert result['eta_pe'] > 0.1

    def test_ep_fails(self):
        """EP test must FAIL for vector basis ZPF gravity."""
        result = eotovos_parameter_vector_basis()
        assert result['passes_ep_test'] is False

    def test_orders_of_magnitude_off(self):
        """EP violation must be ~14+ orders of magnitude."""
        result = eotovos_parameter_vector_basis()
        assert result['orders_of_magnitude_off'] > 10

    def test_a_proton_less_than_electron(self):
        """Proton has smaller ZPF gravitational acceleration than electron."""
        result = eotovos_parameter_vector_basis()
        # a ∝ e^2/m; m_p >> m_e => a_p << a_e
        assert result['a_proton_proportional'] < result['a_electron_proportional']

    def test_ratio_matches_mass_ratio(self):
        """a_electron/a_proton = m_p/m_e (proton-to-electron mass ratio)."""
        result = eotovos_parameter_vector_basis()
        ratio = result['a_electron_proportional'] / result['a_proton_proportional']
        expected = C.m_p / C.m_e  # ≈ 1836
        assert abs(ratio / expected - 1) < 1e-6


class TestEPScalarBasis:
    """EP test in Whittaker scalar basis — key Phase 4 result."""

    def test_eta_same_as_vector(self):
        """η in scalar basis equals vector basis (basis independence)."""
        ep_s = eotovos_parameter_scalar_basis()
        ep_v = eotovos_parameter_vector_basis()
        assert abs(ep_s['eta_pe'] / ep_v['eta_pe'] - 1) < 1e-10

    def test_scalar_vector_ratio_unity(self):
        """Scalar/vector η ratio = 1.0 exactly."""
        result = eotovos_parameter_scalar_basis()
        assert result['scalar_vs_vector_ratio'] == pytest.approx(1.0)

    def test_ep_fails_in_scalar_basis(self):
        """EP test FAILS in scalar basis."""
        result = eotovos_parameter_scalar_basis()
        assert result['passes_ep_test'] is False

    def test_finding_documented(self):
        """Finding field documents EP failure."""
        result = eotovos_parameter_scalar_basis()
        assert 'finding' in result
        assert 'EP' in result['finding'] or 'VIOLATED' in result['finding']
        assert len(result['finding']) > 50

    def test_orders_off_exceeds_14(self):
        """EP violation exceeds 14 orders (MICROSCOPE bound)."""
        result = eotovos_parameter_scalar_basis()
        assert result['orders_of_magnitude_off'] > 14


class TestEPObstruction:
    """Analysis of the three EP obstruction layers."""

    def test_three_layers_present(self):
        """All three obstruction layers are analyzed."""
        result = analyze_ep_obstruction()
        assert 'layer1' in result
        assert 'layer2' in result
        assert 'layer3' in result
        assert 'scalar_basis' in result

    def test_layer1_qm_ratio(self):
        """Layer 1: q/m differs between proton and electron."""
        result = analyze_ep_obstruction()
        layer = result['layer1']
        # q/m ratio should differ by ~1836 (proton-electron mass ratio)
        ratio = layer['qm_ratio_e_over_p']
        assert ratio == pytest.approx(C.m_p / C.m_e, rel=1e-4)

    def test_layer2_neutron_fatal(self):
        """Layer 2: ZPF gives zero force on neutron."""
        result = analyze_ep_obstruction()
        layer = result['layer2']
        assert layer['q_neutron'] == 0.0
        assert layer['F_ZPF_neutron'] == 0.0
        assert layer['observed_free_fall'] is True

    def test_layer3_compositeness(self):
        """Layer 3: Proton and neutron have same mass but different charge."""
        result = analyze_ep_obstruction()
        layer = result['layer3']
        assert layer['proton_charge'] == C.e
        assert layer['neutron_charge'] == 0.0
        # Masses nearly identical
        assert abs(layer['proton_mass_MeV'] / layer['neutron_mass_MeV'] - 1) < 0.002

    def test_scalar_basis_assessment(self):
        """Scalar basis assessment confirms basis change doesn't help."""
        result = analyze_ep_obstruction()
        layer = result['scalar_basis']
        assert layer['ep_unchanged'] is True

    def test_overall_verdict(self):
        """Overall verdict is abandonment of ZPF gravity."""
        result = analyze_ep_obstruction()
        verdict = result['overall'].upper()
        assert 'ABANDON' in verdict or 'FAILED' in verdict or 'FAIL' in verdict


class TestGravityDecisionTree:
    """Decision tree: only compute G if EP passes."""

    def test_ep_not_passed(self):
        """G derivation not attempted because EP fails."""
        result = derive_gravitational_constant_if_ep_passes()
        assert result['ep_passed'] is False

    def test_g_not_derived(self):
        """G is None when EP fails."""
        result = derive_gravitational_constant_if_ep_passes()
        assert result['G_derived'] is None

    def test_status_explains_no_derivation(self):
        """Status string explains why G was not derived."""
        result = derive_gravitational_constant_if_ep_passes()
        assert 'NOT' in result['status'] or 'failed' in result['status'].lower()

    def test_eta_reported(self):
        """Actual η value reported."""
        result = derive_gravitational_constant_if_ep_passes()
        assert 'eta' in result
        assert result['eta'] > 1e-2


class TestPhase4Full:
    """Full Phase 4 verification."""

    def test_phase4_verification_runs(self):
        """Full Phase 4 verification completes."""
        result = run_phase4_verification()
        assert result is not None

    def test_phase4_conclusion_documented(self):
        """Phase 4 conclusion is documented."""
        result = run_phase4_verification()
        conclusion = result['phase4_conclusion'].upper()
        assert 'ABANDON' in conclusion or 'FAIL' in conclusion

    def test_phase4_basis_independence_confirmed(self):
        """Scalar basis gives same EP result as vector (basis independence)."""
        result = run_phase4_verification()
        ratio = result['ep_scalar']['scalar_vs_vector_ratio']
        assert ratio == pytest.approx(1.0)
