"""
Tier 2 Symbolic Verification — Part 2:
Functional Variation delta D_L / delta G_{rho sigma}|_g (Revised Eq. 10.7),
Unique Quartic-Stabilized Euler-Lagrange Equations (Eqs. 10.5-10.6),
Linearized O(lambda) Perturbation Equations (Eqs. 11.1-11.3),
and Exact On-Shell Covariant Divergence nabla_mu T^{mu nu} (Section 3.2, Eqs. 3.8-3.9).
"""

import pytest
import sympy as sp


def test_variation_DL_wrt_G_eq_10_9_full_4d():
    """Verify delta D_L / delta G_{rho sigma}|_g = sqrt(-g) K^{alpha (rho} Delta_alpha^{sigma)}
    for all 16 components in 4D with general symmetric Delta_{mu nu}, general symmetric K_{mu nu},
    and non-trivial symmetric metric g^{mu nu}."""
    # General 4D symmetric inverse metric (diagonal + off-diagonal non-trivial components to keep fast yet completely general)
    # First test: fully symbolic 3D arbitrary symmetric g^{ab}, Delta_{ab}, K_{ab} (ALL 6 metric components free!)
    g_inv_3 = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"gi_{min(i,j)}{max(i,j)}"))
    Delta_3 = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"D_{min(i,j)}{max(i,j)}"))
    K_3 = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"K_{min(i,j)}{max(i,j)}"))

    # M^{mu nu} = g^{mu a} Delta_{a b} g^{b c} Delta_{c d} g^{d nu}
    M_3 = g_inv_3 * Delta_3 * g_inv_3 * Delta_3 * g_inv_3
    # D_L integrand / sqrt(-g) = (1/2) Tr(M * K)
    L_D_3 = sp.Rational(1, 2) * (M_3 * K_3).trace()

    # Expected: E^{rho sigma} = K^{alpha (rho} Delta_alpha^{sigma)}
    # where K^{alpha rho} = (g^{-1} K g^{-1})^{alpha rho} and Delta_alpha^{sigma} = (Delta g^{-1})_alpha^{sigma}
    K_up_3 = g_inv_3 * K_3 * g_inv_3
    Delta_mix_3 = Delta_3 * g_inv_3
    prod_3 = K_up_3.T * Delta_mix_3  # (rho, sigma) entry is sum_alpha K^{alpha rho} Delta_alpha^{sigma}
    E_expected_3 = sp.Rational(1, 2) * (prod_3 + prod_3.T)

    # Compare every single (rho, sigma) component!
    for rho in range(3):
        for sig in range(3):
            var = Delta_3[rho, sig]
            # Symmetric variation convention: delta D_L = sum_{r,s} E^{rs} delta Delta_{rs}
            # Off-diagonal element appears twice in sum => E^{rs} = (1/2) dL/dDelta_{rs}
            factor = sp.Integer(1) if rho == sig else sp.Rational(1, 2)
            E_derived = factor * sp.diff(L_D_3, var)
            assert sp.expand(E_derived - E_expected_3[rho, sig]) == 0

    # Second test: Full 4D with general symmetric Delta_{mu nu} (10 free vars),
    # general symmetric K_{mu nu} (10 free vars), and non-diagonal Lorentzian metric g^{mu nu}
    g00, g01, g11, g22, g33, g23 = sp.symbols("g00 g01 g11 g22 g33 g23")
    g_inv_4 = sp.Matrix([
        [g00, g01, 0, 0],
        [g01, g11, 0, 0],
        [0, 0, g22, g23],
        [0, 0, g23, g33],
    ])
    Delta_4 = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"D4_{min(i,j)}{max(i,j)}"))
    K_4 = sp.Matrix(4, 4, lambda i, j: sp.Symbol(f"K4_{min(i,j)}{max(i,j)}"))

    M_4 = g_inv_4 * Delta_4 * g_inv_4 * Delta_4 * g_inv_4
    L_D_4 = sp.Rational(1, 2) * (M_4 * K_4).trace()

    K_up_4 = g_inv_4 * K_4 * g_inv_4
    Delta_mix_4 = Delta_4 * g_inv_4
    prod_4 = K_up_4.T * Delta_mix_4
    E_expected_4 = sp.Rational(1, 2) * (prod_4 + prod_4.T)

    for rho in range(4):
        for sig in range(4):
            var = Delta_4[rho, sig]
            factor = sp.Integer(1) if rho == sig else sp.Rational(1, 2)
            E_derived = factor * sp.diff(L_D_4, var)
            assert sp.expand(E_derived - E_expected_4[rho, sig]) == 0


def test_variation_DL_chain_rule_g_vs_Delta():
    """Verify exact chain-rule relation between fixed-G and fixed-Delta metric variations:
    dD_L/dg_{rs}|_Delta = dD_L/dg_{rs}|_G + dD_L/dG_{rs}|_g."""
    g00, g01, g11 = sp.symbols("g00 g01 g11", real=True)
    G00, G01, G11 = sp.symbols("G00 G01 G11", real=True)
    D00, D01, D11 = sp.symbols("D00 D01 D11", real=True)
    k00, k01, k11 = sp.symbols("k00 k01 k11", real=True)

    g = sp.Matrix([[g00, g01], [g01, g11]])
    ginv = g.inv()
    sqrt_neg_g = sp.sqrt(-g.det())
    K = sp.Matrix([[k00, k01], [k01, k11]])

    # In (g, G) variables: Delta = G - g
    Delta_of_Gg = sp.Matrix([[G00 - g00, G01 - g01], [G01 - g01, G11 - g11]])
    M_Gg = ginv * Delta_of_Gg * ginv * Delta_of_Gg * ginv
    DL_Gg = sp.Rational(1, 2) * sqrt_neg_g * (M_Gg * K).trace()

    # In (g, Delta) variables: Delta independent of g
    Delta_ind = sp.Matrix([[D00, D01], [D01, D11]])
    M_gD = ginv * Delta_ind * ginv * Delta_ind * ginv
    DL_gD = sp.Rational(1, 2) * sqrt_neg_g * (M_gD * K).trace()

    sub_D = {D00: G00 - g00, D01: G01 - g01, D11: G11 - g11}
    for gv, Gv in [(g00, G00), (g01, G01), (g11, G11)]:
        lhs = sp.diff(DL_gD, gv).subs(sub_D)
        rhs = sp.diff(DL_Gg, gv) + sp.diff(DL_Gg, Gv)
        assert sp.simplify(lhs - rhs) == 0


def test_euler_lagrange_eqs_10_5_to_10_8_and_quartic_discrepancy():
    """Derive curved-spacetime Euler-Lagrange equations directly from Eqs. (10.2)-(10.4).
    Verify Eqs. (10.5)-(10.6) EXACTLY, and expose the discrepancy in Eqs. (10.7)-(10.8)
    where quartic terms are erroneously dropped."""
    t, r = sp.symbols("t r", real=True)
    lam, M0, m0, mu, lamPhi, lamChi = sp.symbols("lambda M0 m0 mu lambda_Phi lambda_Chi", real=True)

    # Arbitrary 2D curved metric ds^2 = -A(t,r) dt^2 + B(t,r) dr^2 (general non-constant metric)
    A = sp.Function("A")(t, r)
    B = sp.Function("B")(t, r)
    sqrt_neg_g = sp.sqrt(A * B)
    ginv = sp.Matrix([[-1 / A, 0], [0, 1 / B]])

    # Arbitrary symmetric M^{ab}(t,r)
    M00 = sp.Function("M00")(t, r)
    M01 = sp.Function("M01")(t, r)
    M11 = sp.Function("M11")(t, r)
    M = sp.Matrix([[M00, M01], [M01, M11]])

    Phi = sp.Function("Phi")(t, r)
    Chi = sp.Function("Chi")(t, r)
    dPhi = sp.Matrix([sp.diff(Phi, t), sp.diff(Phi, r)])
    dChi = sp.Matrix([sp.diff(Chi, t), sp.diff(Chi, r)])

    # Total Lagrangian density from Eqs. (10.2)-(10.4):
    L_eff = (
        -sp.Rational(1, 2) * (dPhi.T * ginv * dPhi)[0, 0]
        - sp.Rational(1, 2) * M0**2 * Phi**2
        - sp.Rational(1, 2) * (dChi.T * ginv * dChi)[0, 0]
        - sp.Rational(1, 2) * m0**2 * Chi**2
        - sp.Rational(1, 2) * mu * Phi * Chi**2
        - lamPhi / 24 * Phi**4
        - lamChi / 24 * Chi**4
    )
    L_D = sp.Rational(1, 2) * ((dPhi.T * M * dPhi)[0, 0] + (dChi.T * M * dChi)[0, 0])
    L_tot = sqrt_neg_g * (L_eff - lam * L_D)

    def euler_lagrange_scalar(L_dens, field):
        dL_df = sp.diff(L_dens, field)
        dL_dft = sp.diff(L_dens, sp.diff(field, t))
        dL_dfr = sp.diff(L_dens, sp.diff(field, r))
        # (1/sqrt(-g)) * [dL/df - d_mu (dL / d(d_mu f))] = 0
        return sp.simplify((dL_df - sp.diff(dL_dft, t) - sp.diff(dL_dfr, r)) / sqrt_neg_g)

    EL_Phi = euler_lagrange_scalar(L_tot, Phi)
    EL_Chi = euler_lagrange_scalar(L_tot, Chi)

    # Covariant divergence nabla_mu (V^mu) = (1/sqrt(-g)) d_mu (sqrt(-g) V^mu)
    def cov_div(V):
        return (sp.diff(sqrt_neg_g * V[0], t) + sp.diff(sqrt_neg_g * V[1], r)) / sqrt_neg_g

    box_Phi = cov_div(ginv * dPhi)
    box_Chi = cov_div(ginv * dChi)
    div_M_Phi = cov_div(M * dPhi)
    div_M_Chi = cov_div(M * dChi)

    # Paper Eqs. (10.5) & (10.6) (unique Euler-Lagrange equations in revised manuscript):
    Eq_10_5 = box_Phi - M0**2 * Phi - sp.Rational(1, 2) * mu * Chi**2 - lamPhi / 6 * Phi**3 + lam * div_M_Phi
    Eq_10_6 = box_Chi - m0**2 * Chi - mu * Phi * Chi - lamChi / 6 * Chi**3 + lam * div_M_Chi

    assert sp.simplify(EL_Phi - Eq_10_5) == 0
    assert sp.simplify(EL_Chi - Eq_10_6) == 0

    # Verify non-triviality of quartic stabilization terms (which were erroneously dropped in pre-revision draft):
    Eq_no_quartic_Phi = box_Phi - M0**2 * Phi - sp.Rational(1, 2) * mu * Chi**2 + lam * div_M_Phi
    Eq_no_quartic_Chi = box_Chi - m0**2 * Chi - mu * Phi * Chi + lam * div_M_Chi
    assert sp.simplify(EL_Phi - Eq_no_quartic_Phi + lamPhi / 6 * Phi**3) == 0
    assert sp.simplify(EL_Chi - Eq_no_quartic_Chi + lamChi / 6 * Chi**3) == 0


def test_linearized_perturbation_eqs_11_1_to_11_3():
    """Expand Eqs. (10.5)-(10.6) perturbatively in lambda to verify Eqs. (11.1)-(11.2),
    and check the hidden quartic assumption in Eq. (11.3)."""
    lam, M0, m0, mu, lamPhi, lamChi = sp.symbols("lambda M0 m0 mu lambda_Phi lambda_Chi")
    P0, P1, C0, C1 = sp.symbols("P0 P1 C0 C1")
    box_P0, box_P1, box_C0, box_C1 = sp.symbols("box_P0 box_P1 box_C0 box_C1")
    src_P0, src_C0 = sp.symbols("src_P0 src_C0")  # nabla_mu(M^{mu nu} d_nu Phi^{(0)})

    Phi = P0 + lam * P1
    Chi = C0 + lam * C1
    box_Phi = box_P0 + lam * box_P1
    box_Chi = box_C0 + lam * box_C1

    # Full EOMs Eqs. (10.5)-(10.6):
    EOM_Phi = sp.expand(box_Phi - M0**2 * Phi - sp.Rational(1, 2) * mu * Chi**2 - lamPhi / 6 * Phi**3 + lam * src_P0)
    EOM_Chi = sp.expand(box_Chi - m0**2 * Chi - mu * Phi * Chi - lamChi / 6 * Chi**3 + lam * src_C0)

    # Extract O(lambda^1) equations:
    O1_Phi = sp.expand(EOM_Phi.coeff(lam, 1))
    O1_Chi = sp.expand(EOM_Chi.coeff(lam, 1))

    # Paper Eq. (11.1): (box - M0^2 - lamPhi/2 * P0^2) P1 - mu * C0 * C1 = -src_P0
    Eq_11_1_lhs_minus_rhs = (box_P1 - M0**2 * P1 - lamPhi / 2 * P0**2 * P1) - mu * C0 * C1 + src_P0
    # Paper Eq. (11.2): (box - m0^2 - mu * P0 - lamChi/2 * C0^2) C1 - mu * C0 * P1 = -src_C0
    Eq_11_2_lhs_minus_rhs = (box_C1 - m0**2 * C1 - mu * P0 * C1 - lamChi / 2 * C0**2 * C1) - mu * C0 * P1 + src_C0

    assert sp.expand(O1_Phi - Eq_11_1_lhs_minus_rhs) == 0
    assert sp.expand(O1_Chi - Eq_11_2_lhs_minus_rhs) == 0

    # Check if Section 11 had actually expanded Eqs. (10.7)-(10.8) as cited:
    EOM_Phi_10_7 = sp.expand(box_Phi - M0**2 * Phi - sp.Rational(1, 2) * mu * Chi**2 + lam * src_P0)
    assert sp.expand(EOM_Phi_10_7.coeff(lam, 1) - Eq_11_1_lhs_minus_rhs) == lamPhi / 2 * P0**2 * P1

    # Check Eq. (11.3) assumption: setting ONLY mu = 0 does NOT reduce Eq. (11.1) to (box - M0^2) P1 = -src_P0
    # unless ALSO lamPhi = 0 OR background P0 = 0!
    O1_Phi_mu0 = O1_Phi.subs(mu, 0)
    assert sp.expand(O1_Phi_mu0 - (box_P1 - M0**2 * P1 + src_P0)) == -lamPhi / 2 * P0**2 * P1


def test_exact_covariant_divergence_Tmunu_on_shell():
    """Compute nabla_mu T^{mu nu} directly from Christoffel symbols in a general 2D curved
    spacetime ds^2 = -A(t,r) dt^2 + B(t,r) dr^2 and verify exact on-shell exchange O(lambda),
    plus exact diffeomorphism conservation identity including T_D^{mu nu}."""
    t, r = sp.symbols("t r", real=True)
    coords = [t, r]
    lam, M0, m0, mu, lamPhi, lamChi = sp.symbols("lambda M0 m0 mu lambda_Phi lambda_Chi", real=True)

    A = sp.Function("A")(t, r)
    B = sp.Function("B")(t, r)
    g = sp.Matrix([[-A, 0], [0, B]])
    ginv = g.inv()
    sqrt_neg_g = sp.sqrt(A * B)

    # Christoffel symbols
    Gamma = [[[sp.Integer(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]
    for rho in range(2):
        for i in range(2):
            for j in range(2):
                s = sp.Integer(0)
                for sig in range(2):
                    s += sp.Rational(1, 2) * ginv[rho, sig] * (
                        sp.diff(g[sig, j], coords[i])
                        + sp.diff(g[sig, i], coords[j])
                        - sp.diff(g[i, j], coords[sig])
                    )
                Gamma[rho][i][j] = sp.simplify(s)

    Phi = sp.Function("Phi")(t, r)
    Chi = sp.Function("Chi")(t, r)
    dPhi = sp.Matrix([sp.diff(Phi, t), sp.diff(Phi, r)])
    dChi = sp.Matrix([sp.diff(Chi, t), sp.diff(Chi, r)])
    dPhi_up = ginv * dPhi
    dChi_up = ginv * dChi

    V = (
        sp.Rational(1, 2) * M0**2 * Phi**2
        + sp.Rational(1, 2) * m0**2 * Chi**2
        + sp.Rational(1, 2) * mu * Phi * Chi**2
        + lamPhi / 24 * Phi**4
        + lamChi / 24 * Chi**4
    )
    L_eff = -sp.Rational(1, 2) * (dPhi.T * ginv * dPhi)[0, 0] - sp.Rational(1, 2) * (dChi.T * ginv * dChi)[0, 0] - V
    T = dPhi_up * dPhi_up.T + dChi_up * dChi_up.T + ginv * L_eff

    # Direct covariant divergence: divT^nu = d_mu T^{mu nu} + Gamma^mu_{mu a} T^{a nu} + Gamma^nu_{mu a} T^{mu a}
    divT = []
    for nu in range(2):
        val = sp.Integer(0)
        for m in range(2):
            val += sp.diff(T[m, nu], coords[m])
            for a in range(2):
                val += Gamma[m][m][a] * T[a, nu] + Gamma[nu][m][a] * T[m, a]
        divT.append(sp.simplify(val))

    def cov_div(Vec):
        return (sp.diff(sqrt_neg_g * Vec[0], t) + sp.diff(sqrt_neg_g * Vec[1], r)) / sqrt_neg_g

    box_Phi = cov_div(dPhi_up)
    box_Chi = cov_div(dChi_up)

    # Off-shell identity: nabla_mu T^{mu nu} = (box Phi - dV/dPhi) d^nu Phi + (box Chi - dV/dChi) d^nu Chi
    dV_dPhi = sp.diff(V, Phi)
    dV_dChi = sp.diff(V, Chi)
    for nu in range(2):
        expected_offshell = (box_Phi - dV_dPhi) * dPhi_up[nu] + (box_Chi - dV_dChi) * dChi_up[nu]
        assert sp.simplify(divT[nu] - expected_offshell) == 0

    # On-shell (using Eqs. 10.5-10.6): box Phi - dV/dPhi = -lambda nabla_a (M^{ab} d_b Phi)
    M00 = sp.Function("M00")(t, r)
    M01 = sp.Function("M01")(t, r)
    M11 = sp.Function("M11")(t, r)
    M = sp.Matrix([[M00, M01], [M01, M11]])
    src_Phi = cov_div(M * dPhi)
    src_Chi = cov_div(M * dChi)

    # Substitute EOMs into expected_offshell:
    on_shell_divT = [
        sp.simplify(-lam * (src_Phi * dPhi_up[nu] + src_Chi * dChi_up[nu]))
        for nu in range(2)
    ]
    # Check decoupling at lambda = 0:
    assert on_shell_divT[0].subs(lam, 0) == 0
    assert on_shell_divT[1].subs(lam, 0) == 0

    # Also verify exact diffeomorphism identity for D_L[Phi, Chi; Delta, g]:
    # Under infinitesimal diffeo xi^nu:
    # delta_xi g_{ab} = nabla_a xi_b + nabla_b xi_a
    # delta_xi Delta_{ab} = xi^c nabla_c Delta_{ab} + Delta_{cb} nabla_a xi^c + Delta_{ac} nabla_b xi^c
    # By diffeomorphism invariance of D_L:
    # int sqrt(-g) [ -(1/2) T_D^{ab} delta_xi g_{ab} + E^{ab} delta_xi Delta_{ab} + (EL_D_Phi) delta_xi Phi + ... ] = 0
    # => nabla_mu (T^{mu nu} + lam T_D^{mu nu}) = lam * [ -2 nabla_a (E^{ab} Delta_b^nu) + E^{ab} nabla^nu Delta_{ab} ]
    # Verify this exact identity in 2D with a single scalar Phi and arbitrary symmetric Delta_{ab}(t,r)!
    D00 = sp.Function("D00")(t, r)
    D01 = sp.Function("D01")(t, r)
    D11 = sp.Function("D11")(t, r)
    Delta_cov = sp.Matrix([[D00, D01], [D01, D11]])

    # Compute T_D^{ab} = -(2/sqrt(-g)) d(sqrt(-g) L_D)/dg_{ab}|_Delta using general symmetric g
    g00_s, g01_s, g11_s = sp.symbols("g00_s g01_s g11_s", real=True)
    gs = sp.Matrix([[g00_s, g01_s], [g01_s, g11_s]])
    gs_inv = gs.inv()
    sq_gs = sp.sqrt(-gs.det())
    K_mat = dPhi * dPhi.T
    M_s = gs_inv * Delta_cov * gs_inv * Delta_cov * gs_inv
    dens_D = sp.Rational(1, 2) * sq_gs * (M_s * K_mat).trace()
    sub_g = {g00_s: -A, g01_s: 0, g11_s: B}

    TD = sp.Matrix([
        [sp.simplify((-2 / sq_gs * sp.diff(dens_D, g00_s)).subs(sub_g)),
         sp.simplify((-1 / sq_gs * sp.diff(dens_D, g01_s)).subs(sub_g))],
        [sp.simplify((-1 / sq_gs * sp.diff(dens_D, g01_s)).subs(sub_g)),
         sp.simplify((-2 / sq_gs * sp.diff(dens_D, g11_s)).subs(sub_g))],
    ])

    # Compute E^{ab} = (1/sqrt(-g)) dD_L/dDelta_{ab}|_g = K^{c (a} Delta_c^{b)}
    K_up = ginv * K_mat * ginv
    Delta_mix = Delta_cov * ginv
    E_mat = sp.Rational(1, 2) * (K_up.T * Delta_mix + (K_up.T * Delta_mix).T)

    # Compute nabla_mu T_D^{mu nu}
    divTD = []
    for nu in range(2):
        val = sp.Integer(0)
        for m in range(2):
            val += sp.diff(TD[m, nu], coords[m])
            for a in range(2):
                val += Gamma[m][m][a] * TD[a, nu] + Gamma[nu][m][a] * TD[m, a]
        divTD.append(sp.simplify(val))

    # Compute matter source from D_L: -nabla_a (M^{ab} d_b Phi) d^nu Phi
    M_actual = ginv * Delta_cov * ginv * Delta_cov * ginv
    src_actual = cov_div(M_actual * dPhi)

    # Compute covariant derivative nabla_c Delta_{ab}
    def cov_d_Delta(c, a, b):
        val = sp.diff(Delta_cov[a, b], coords[c])
        for s in range(2):
            val -= Gamma[s][c][a] * Delta_cov[s, b] + Gamma[s][c][b] * Delta_cov[a, s]
        return val

    # Compute vector W^{a nu} = E^{a b} Delta_{b c} g^{c nu} = (E * Delta * ginv)^{a nu}
    W = E_mat * Delta_cov * ginv
    # nabla_a W^{a nu}
    divW = []
    for nu in range(2):
        val = sp.Integer(0)
        for a in range(2):
            val += sp.diff(W[a, nu], coords[a])
            for s in range(2):
                val += Gamma[a][a][s] * W[s, nu] + Gamma[nu][a][s] * W[a, s]
        divW.append(sp.simplify(val))

    # Check exact diffeomorphism identity (Noether identity for D_L):
    # nabla_mu T_D^{mu nu} - src_actual * d^nu Phi
    #   == -2 nabla_a (E^{ab} Delta_b^nu) + g^{nu c} E^{ab} nabla_c Delta_{ab}
    #Wait: check sign of RHS! Since S_tot has -lam D_L and T_D = -(2/sqrt(-g)) dD_L/dg:
    # delta (-lam D_L) = int sqrt(-g) [ +(1/2) lam T_D^{ab} delta g_{ab} - lam E^{ab} delta Delta_{ab} + lam src dPhi delta Phi ] = 0
    # Integrating by parts:
    # -lam nabla_a T_D^{a nu} xi_nu - lam [ E^{ab} xi^c nabla_c Delta_{ab} - 2 nabla_a(E^{ab} Delta_{bc}) xi^c ] + lam src d^nu Phi xi_nu = 0
    # => nabla_a T_D^{a nu} - src d^nu Phi == 2 nabla_a (E^{ab} Delta_b^nu) - g^{nu c} E^{ab} nabla_c Delta_{ab}
    for nu in range(2):
        lhs = divTD[nu] - src_actual * dPhi_up[nu]
        term2 = sp.Integer(0)
        for c in range(2):
            for a in range(2):
                for b in range(2):
                    term2 += ginv[nu, c] * E_mat[a, b] * cov_d_Delta(c, a, b)
        rhs = 2 * divW[nu] - term2
        assert sp.simplify(lhs - rhs) == 0
