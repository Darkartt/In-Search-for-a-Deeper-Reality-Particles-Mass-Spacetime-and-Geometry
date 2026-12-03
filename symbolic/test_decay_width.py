"""
Tier 2 Symbolic Verification — Part 3:
Tree-Level Decay Width Gamma(Phi -> chi chi) via Two Independent Derivations:
  1. Canonical spatial-coordinate & field rescaling (Revised Eqs. 10.8-10.11)
  2. Direct Fermi's Golden Rule in box quantization (no spatial rescaling)
Plus analysis of the Lorentzian invariant Delta_{mu nu} Delta^{mu nu} (Section 12).
"""

import pytest
import sympy as sp


def test_canonical_rescaling_derivation_eqs_10_10_to_10_13():
    """Derive Eqs. (10.10)-(10.13) from first principles starting directly from the
    Lagrangian density in a locally inertial frame with static isotropic diagonal Delta."""
    lam = sp.Symbol("lambda", nonnegative=True)
    eps0, epss = sp.symbols("eps0 epss", real=True)
    M0, m0, mu = sp.symbols("M0 m0 mu", positive=True)

    Z = 1 + lam * eps0**2
    Zs = 1 + lam * epss**2
    c_eff = sp.sqrt(Zs / Z)

    # Eq. (10.8): c_eff^2 = Zs / Z
    assert sp.simplify(c_eff**2 - (1 + lam * epss**2) / (1 + lam * eps0**2)) == 0

    # Action in original coordinates (t, x):
    # S = int dt d^3x [ (Z/2) Phidot^2 - (Zs/2) (grad Phi)^2 - (1/2) M0^2 Phi^2
    #                 + (Z/2) chidot^2 - (Zs/2) (grad chi)^2 - (1/2) m0^2 chi^2
    #                 - (mu/2) Phi chi^2 ]
    # Rescale x_tilde = x / c_eff => d^3x = c_eff^3 d^3x_tilde, grad_x = (1/c_eff) grad_tilde
    # Rescale Phi_bar = alpha * Phi, chi_bar = alpha * chi, where alpha = sqrt(Z * c_eff^3)
    alpha = sp.sqrt(Z * c_eff**3)
    d3x_jac = c_eff**3

    # Coefficients of (1/2) Phi_bar_dot^2 and -(1/2) (grad_tilde Phi_bar)^2:
    coeff_time_kin = sp.simplify(d3x_jac * Z / alpha**2)
    coeff_space_kin = sp.simplify(d3x_jac * Zs * (1 / c_eff**2) / alpha**2)
    assert coeff_time_kin == 1
    assert coeff_space_kin == 1

    # Effective masses and cubic coupling in canonical action:
    M_eff_sq = sp.simplify(d3x_jac * M0**2 / alpha**2)
    m_eff_sq = sp.simplify(d3x_jac * m0**2 / alpha**2)
    mu_bar = sp.simplify(d3x_jac * mu / alpha**3)

    M_eff = sp.sqrt(M_eff_sq)
    m_eff = sp.sqrt(m_eff_sq)
    mu_eff = mu / Z**sp.Rational(3, 2)

    # Check Eq. (10.9):
    assert sp.simplify(M_eff - M0 / sp.sqrt(Z)) == 0
    assert sp.simplify(m_eff - m0 / sp.sqrt(Z)) == 0
    assert sp.simplify(mu_bar - mu_eff / c_eff**sp.Rational(3, 2)) == 0

    # Kinematic factor invariance:
    beta_eff = sp.sqrt(1 - 4 * m_eff**2 / M_eff**2)
    beta_0 = sp.sqrt(1 - 4 * m0**2 / M0**2)
    assert sp.simplify(beta_eff - beta_0) == 0

    # Tree-level decay width: Gamma = mu_bar^2 * beta_0 / (32 * pi * M_eff)
    Gamma_0 = mu**2 * beta_0 / (32 * sp.pi * M0)
    Gamma = mu_bar**2 * beta_eff / (32 * sp.pi * M_eff)

    # Check Eq. (10.10):
    ratio_Gamma = sp.simplify(Gamma / Gamma_0)
    assert sp.simplify(ratio_Gamma - 1 / (Z**sp.Rational(5, 2) * c_eff**3)) == 0
    assert sp.simplify(ratio_Gamma - 1 / (Z * Zs**sp.Rational(3, 2))) == 0

    series_Gamma = sp.series(ratio_Gamma, lam, 0, 2).removeO()
    assert sp.simplify(series_Gamma - (1 - lam / 2 * (2 * eps0**2 + 3 * epss**2))) == 0

    # Check Eq. (10.11): dimensionless clock-independent ratio
    ratio_dimless = sp.simplify((Gamma / M_eff) / (Gamma_0 / M0))
    assert sp.simplify(ratio_dimless - 1 / (sp.sqrt(Z) * Zs**sp.Rational(3, 2))) == 0

    series_dimless = sp.series(ratio_dimless, lam, 0, 2).removeO()
    assert sp.simplify(series_dimless - (1 - lam / 2 * (eps0**2 + 3 * epss**2))) == 0


def test_fermi_golden_rule_box_quantization_matches_canonical():
    """Independent derivation of Gamma(Phi -> chi chi) directly from Fermi's Golden Rule
    in box quantization WITHOUT rescaling spatial coordinates x."""
    Z, Zs = sp.symbols("Z Zs", positive=True)
    M0, m0, mu, V = sp.symbols("M0 m0 mu V", positive=True)
    k, E = sp.symbols("k E", positive=True)

    # Equations of motion in original (t, x) coordinates:
    # Z d_t^2 Phi - Zs nabla^2 Phi + M0^2 Phi = 0 => E_Phi(k)^2 = (Zs/Z) k^2 + M0^2/Z
    c_eff = sp.sqrt(Zs / Z)
    M_eff = M0 / sp.sqrt(Z)
    m_eff = m0 / sp.sqrt(Z)

    # Canonical momentum: pi_Phi = dL / d(Phidot) = Z * Phidot
    # Equal-time CCR [Phi(x), pi_Phi(y)] = i delta(x-y) => [Phi(x), Phidot(y)] = (i/Z) delta(x-y)
    # Mode normalization in box volume V: Phi(x) = sum_k N_Phi(k) (a_k e^{ikx} + h.c.)
    # Requiring [Phi, Phidot] = (i/Z) (1/V) sum_k e^{ik(x-y)} gives 2 E_Phi(k) N_Phi(k)^2 = 1/(Z V)
    # => N_Phi(k) = 1 / sqrt(2 Z E_Phi(k) V)
    N_Phi_rest = 1 / sp.sqrt(2 * Z * M_eff * V)
    N_chi_k = 1 / sp.sqrt(2 * Z * E * V)

    # Interaction Hamiltonian H_int = int_V d^3x (mu/2) Phi chi^2
    # Two identical contractions of chi^2 with <k, -k| cancels the 1/2:
    # <k, -k | H_int | Phi(0)> = mu * V * N_Phi_rest * N_chi_k^2
    M_fi = sp.simplify(mu * V * N_Phi_rest * N_chi_k**2)

    # Fermi's Golden Rule with identical-particle symmetry factor S = 1/2:
    # Gamma = (1/2) * 2*pi * int [V * 4*pi*k^2 dk / (2*pi)^3] * |M_fi|^2 * delta(M_eff - 2 E)
    # Dispersion: E^2 = c_eff^2 k^2 + m_eff^2 => k dk = E dE / c_eff^2, k(E) = sqrt(E^2 - m_eff^2)/c_eff
    # delta(M_eff - 2 E) = (1/2) delta(E - M_eff/2)
    k_of_E = sp.sqrt(E**2 - m_eff**2) / c_eff
    dk_factor_dE = E / (c_eff**2 * k_of_E)  # dk / dE

    integrand_dE = (
        sp.Rational(1, 2)  # identical final-state scalars
        * 2 * sp.pi
        * (V * 4 * sp.pi * k_of_E**2 * dk_factor_dE / (2 * sp.pi)**3)
        * M_fi**2
        * sp.Rational(1, 2)  # Jacobian from delta(M_eff - 2 E)
    )

    # Evaluate at E = M_eff / 2 (assuming M0 > 2 m0 so M_eff^2/4 - m_eff^2 > 0)
    Gamma_FGR = sp.simplify(integrand_dE.subs(E, M_eff / 2))

    # Compare with Eq. (10.10)
    beta_0 = sp.sqrt(1 - 4 * m0**2 / M0**2)
    Gamma_canonical = mu**2 * beta_0 / (32 * sp.pi * M0 * Z * Zs**sp.Rational(3, 2))

    # Substitute M0 = 3 * m0 (concrete positive kinematic test) and symbolic ratio
    # Simplify ratio under M0 > 2*m0 > 0:
    ratio = sp.simplify(Gamma_FGR / Gamma_canonical)
    # Check ratio^2 == 1 and positivity (handles sqrt(M0^2 - 4 m0^2) / (M0 * sqrt(1 - 4 m0^2/M0^2)))
    assert sp.simplify(ratio**2 - 1) == 0
    assert float(ratio.subs({M0: 5, m0: 1, Z: 1.3, Zs: 1.1})) == pytest.approx(1.0, rel=1e-14)
    # Volume V must cancel identically:
    assert V not in Gamma_FGR.free_symbols


def test_lorentzian_invariant_indefiniteness_section_12():
    """Verify Delta_{mu nu} Delta^{mu nu} = eps0^2 + 3 epss^2 for isotropic diagonal Delta,
    and construct an explicit non-zero off-diagonal Delta with Delta_{mu nu} Delta^{mu nu} = 0
    yet M^{mu nu} != 0 (referee critique of Section 12)."""
    eta = sp.diag(-1, 1, 1, 1)
    eps0, epss = sp.symbols("eps0 epss", real=True)

    # Diagonal case:
    D_diag = eta * sp.diag(eps0, epss, epss, epss)
    inv_diag = (eta * D_diag * eta * D_diag).trace()
    assert sp.simplify(inv_diag - (eps0**2 + 3 * epss**2)) == 0

    # Counterexample: Delta_{00} = -eps0, Delta_{01} = v, Delta_{ij} = 0 with eps0^2 = 2 v^2
    v = sp.Symbol("v", positive=True)
    D_null = sp.Matrix([
        [-sp.sqrt(2) * v, v, 0, 0],
        [v, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ])
    inv_null = sp.simplify((eta * D_null * eta * D_null).trace())
    assert inv_null == 0  # Lorentzian scalar invariant vanishes identically!

    M_null = sp.simplify(eta * D_null * eta * D_null * eta)
    assert M_null != sp.zeros(4, 4)  # Yet M^{mu nu} is strictly non-zero!
    assert sp.simplify(M_null[0, 0] + v**2) == 0
    assert sp.simplify(M_null[1, 1] + v**2) == 0
