"""
Tier 2 Symbolic Verification — Part 1:
Wick Rotation, Euclidean Fit Functional, Hilbert Stress-Energy Tensor,
Einstein-Hilbert Limit, Chain-Rule Projection Split, and Hessian Operator.

Covers Paper Equations: (3.1)-(3.8), (4.1), (5.1)-(5.2), (10.1), (10.3)-(10.4).
All formulas are derived from first principles without copying intermediate results.
"""

import pytest
import sympy as sp


def test_wick_rotation_diagonal_and_offdiagonal():
    """Verify Wick rotation t = -i*tau maps i*S_tot -> -F_tot for static diagonal
    Delta_{0i}=0, and verify failure of D_E >= 0 when real Lorentzian Delta_{0i} != 0."""
    lam = sp.Symbol("lambda", nonnegative=True)
    m0 = sp.Symbol("m0", real=True)
    eps0, epss = sp.symbols("eps0 epss", real=True)
    dphi_tau, dphi_x, dphi_y, dphi_z, phi = sp.symbols(
        "dphi_tau dphi_x dphi_y dphi_z phi", real=True
    )

    # Under t = -i*tau: dt = -i*dtau, d/dt = i*d/dtau
    dphi_t = sp.I * dphi_tau
    dt_factor = -sp.I  # d^4 x = (-i) d^4 x_E

    # Lorentzian flat metric eta = diag(-1, 1, 1, 1)
    eta = sp.diag(-1, 1, 1, 1)
    eta_inv = eta.inv()
    dphi_L = sp.Matrix([dphi_t, dphi_x, dphi_y, dphi_z])

    # --- Case 1: Static diagonal mismatch Delta^0_0 = eps0, Delta^i_j = epss delta^i_j ---
    # Delta_{mu nu} = g_{mu alpha} Delta^alpha_nu
    Delta_mix_diag = sp.diag(eps0, epss, epss, epss)
    Delta_cov_diag = eta * Delta_mix_diag  # diag(-eps0, epss, epss, epss)
    M_L_diag = eta_inv * Delta_cov_diag * eta_inv * Delta_cov_diag * eta_inv

    # Lorentzian Lagrangian densities: L_eff - lam * L_D
    L_eff = -sp.Rational(1, 2) * (dphi_L.T * eta_inv * dphi_L)[0, 0] - sp.Rational(1, 2) * m0**2 * phi**2
    L_D = sp.Rational(1, 2) * (dphi_L.T * M_L_diag * dphi_L)[0, 0]

    # i * S_tot integrand = i * dt_factor * (L_eff - lam * L_D)
    # Since i * S_tot -> -F_tot, Euclidean integrand F_density = - i * dt_factor * (L_eff - lam * L_D)
    F_density = sp.simplify(-sp.I * dt_factor * (L_eff - lam * L_D))

    # Direct Euclidean calculation: g_E = I_4, Delta_E = diag(eps0, epss, epss, epss)
    gE = sp.eye(4)
    dphi_E = sp.Matrix([dphi_tau, dphi_x, dphi_y, dphi_z])
    Delta_E = sp.diag(eps0, epss, epss, epss)
    M_E = gE * Delta_E * gE * Delta_E * gE

    L_E_eff = sp.Rational(1, 2) * (dphi_E.T * gE * dphi_E)[0, 0] + sp.Rational(1, 2) * m0**2 * phi**2
    L_E_D = sp.Rational(1, 2) * (dphi_E.T * M_E * dphi_E)[0, 0]
    F_expected = sp.simplify(L_E_eff + lam * L_E_D)

    assert sp.simplify(F_density - F_expected) == 0

    # Verify both S_{E,eff} and D_E terms are strictly sums of squares (>= 0)
    assert sp.simplify(L_E_D - sp.Rational(1, 2) * (eps0**2 * dphi_tau**2 + epss**2 * (dphi_x**2 + dphi_y**2 + dphi_z**2))) == 0

    # --- Case 2: Nonzero real Lorentzian off-diagonal Delta_{01} = v ---
    v = sp.Symbol("v", real=True, nonzero=True)
    Delta_cov_off = sp.Matrix([
        [0, v, 0, 0],
        [v, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ])
    M_L_off = eta_inv * Delta_cov_off * eta_inv * Delta_cov_off * eta_inv
    # Check Lorentzian M^{00} = +v^2 > 0 (WRONG sign relative to eta^{00} = -1!)
    assert sp.simplify(M_L_off[0, 0] - v**2) == 0
    assert sp.simplify(M_L_off[1, 1] + v**2) == 0

    # Under Wick rotation dt = -i*dtau: Delta_{mu nu} dx^mu dx^nu -> Delta_{E,tau x} = -i * v
    J = sp.diag(-sp.I, 1, 1, 1)  # dx^mu / dx_E^a
    Delta_E_from_L = J.T * Delta_cov_off * J
    assert Delta_E_from_L[0, 1] == -sp.I * v
    M_E_from_L = Delta_E_from_L * Delta_E_from_L
    # Check M_E^{tau tau} = -v^2 < 0! Thus D_E is NOT nonnegative for real Lorentzian Delta_{0i} != 0!
    assert sp.simplify(M_E_from_L[0, 0] + v**2) == 0
    assert sp.simplify(M_E_from_L[1, 1] + v**2) == 0

    L_D_off = sp.Rational(1, 2) * (dphi_L.T * M_L_off * dphi_L)[0, 0]
    D_E_off = sp.simplify(sp.I * dt_factor * L_D_off)
    # Wait: i * (-lam D_L) = -lam * (i * dt_factor * L_D) -> F gets +lam * D_E_off
    # Check D_E_off = -1/2 v^2 (dphi_tau^2 + dphi_x^2) <= 0!
    assert sp.simplify(D_E_off + sp.Rational(1, 2) * v**2 * (dphi_tau**2 + dphi_x**2)) == 0


def test_hilbert_stress_energy_tensor_and_positivity():
    """Derive T^{mu nu} = (2/sqrt(-g)) * d(sqrt(-g) L_eff)/dg_{mu nu} directly by
    differentiating a general 2D metric (and diagonal 4D metric) and verify T^{00} >= 0."""
    # General symmetric 2x2 Lorentzian metric g_{ab}
    g00, g01, g11 = sp.symbols("g00 g01 g11", real=True)
    d0, d1, V = sp.symbols("d0 d1 V", real=True)
    g = sp.Matrix([[g00, g01], [g01, g11]])
    detg = g.det()
    sqrt_neg_g = sp.sqrt(-detg)
    ginv = g.inv()
    dphi = sp.Matrix([d0, d1])

    L_eff = -sp.Rational(1, 2) * (dphi.T * ginv * dphi)[0, 0] - V
    density = sqrt_neg_g * L_eff

    # Symmetric tensor variational derivative: delta S = sum_{a,b} (1/2 sqrt(-g) T^{ab}) delta g_{ab}
    # For off-diagonal (a != b), g01 appears twice in sum_{a,b} T^{ab} delta g_{ab}, so factor 1/2.
    T_derived = sp.Matrix([
        [sp.simplify(2 / sqrt_neg_g * sp.diff(density, g00)),
         sp.simplify(1 / sqrt_neg_g * sp.diff(density, g01))],
        [sp.simplify(1 / sqrt_neg_g * sp.diff(density, g01)),
         sp.simplify(2 / sqrt_neg_g * sp.diff(density, g11))],
    ])

    # Standard textbook expression: T^{ab} = d^a phi d^b phi + g^{ab} L_eff
    dphi_up = ginv * dphi
    T_formula = dphi_up * dphi_up.T + ginv * L_eff

    for a in range(2):
        for b in range(2):
            assert sp.simplify(T_derived[a, b] - T_formula[a, b]) == 0

    # Evaluate in 4D locally inertial frame g_{mu nu} = diag(-1, 1, 1, 1)
    dt, dx, dy, dz = sp.symbols("dt dx dy dz", real=True)
    eta = sp.diag(-1, 1, 1, 1)
    d4 = sp.Matrix([dt, dx, dy, dz])
    d4_up = eta * d4
    L4 = -sp.Rational(1, 2) * (d4.T * eta * d4)[0, 0] - V
    T4 = d4_up * d4_up.T + eta * L4
    T00 = sp.simplify(T4[0, 0])
    assert sp.simplify(T00 - (sp.Rational(1, 2) * (dt**2 + dx**2 + dy**2 + dz**2) + V)) == 0


def test_einstein_hilbert_variation_sign_from_christoffels():
    """Verify the exact sign of delta S_EH / delta g_{mu nu} = -sqrt(-g)/(16 pi G_N) (G^{mu nu} + Lambda g^{mu nu})
    from first principles using FLRW minisuperspace metric ds^2 = -N(t)^2 dt^2 + a(t)^2 (dx^2+dy^2+dz^2)."""
    t = sp.Symbol("t", real=True)
    G_N, Lambda = sp.symbols("G_N Lambda", positive=True)
    N = sp.Function("N")(t)
    a = sp.Function("a")(t)

    # Metric g_{mu nu} = diag(-N(t)^2, a(t)^2, a(t)^2, a(t)^2)
    g = sp.diag(-N**2, a**2, a**2, a**2)
    ginv = g.inv()
    coords = [t, sp.Symbol("x"), sp.Symbol("y"), sp.Symbol("z")]

    # Compute Christoffel symbols from scratch
    Gamma = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for rho in range(4):
        for mu in range(4):
            for nu in range(4):
                s = sp.Integer(0)
                for sig in range(4):
                    s += sp.Rational(1, 2) * ginv[rho, sig] * (
                        sp.diff(g[sig, nu], coords[mu])
                        + sp.diff(g[sig, mu], coords[nu])
                        - sp.diff(g[mu, nu], coords[sig])
                    )
                Gamma[rho][mu][nu] = sp.simplify(s)

    # Compute Ricci tensor R_{mu nu} = d_rho Gamma^rho_{mu nu} - d_nu Gamma^rho_{mu rho}
    #                                + Gamma^rho_{rho sig} Gamma^sig_{mu nu} - Gamma^rho_{nu sig} Gamma^sig_{mu rho}
    Ric = sp.zeros(4, 4)
    for mu in range(4):
        for nu in range(4):
            val = sp.Integer(0)
            for rho in range(4):
                val += sp.diff(Gamma[rho][mu][nu], coords[rho]) - sp.diff(Gamma[rho][mu][rho], coords[nu])
                for sig in range(4):
                    val += Gamma[rho][rho][sig] * Gamma[sig][mu][nu] - Gamma[rho][nu][sig] * Gamma[sig][mu][rho]
            Ric[mu, nu] = sp.simplify(val)

    R_scalar = sp.simplify(sum(ginv[mu, nu] * Ric[mu, nu] for mu in range(4) for nu in range(4)))
    G_cov = sp.Matrix(4, 4, lambda mu, nu: sp.simplify(Ric[mu, nu] - sp.Rational(1, 2) * R_scalar * g[mu, nu]))
    G_up = sp.simplify(ginv * G_cov * ginv)

    sqrt_neg_g = N * a**3  # assuming N > 0, a > 0
    # S_EH integrand (Eq. 3.7): (1 / (16 pi G_N)) * sqrt(-g) * (R - 2 Lambda)
    L_EH = sqrt_neg_g * (R_scalar - 2 * Lambda) / (16 * sp.pi * G_N)

    # Euler-Lagrange variation w.r.t. N(t): dL/dN - d/dt(dL/dN') + d^2/dt^2(dL/dN'')
    EL_N = sp.simplify(
        sp.diff(L_EH, N)
        - sp.diff(sp.diff(L_EH, sp.diff(N, t)), t)
        + sp.diff(sp.diff(L_EH, sp.diff(N, t, 2)), t, 2)
    )
    # Chain rule: delta g_{00} = -2 N delta N, so delta S_EH / delta g_{00} = (1 / (-2 N)) * EL_N
    dSEH_dg00 = sp.simplify(EL_N / (-2 * N))
    expected_dg00 = sp.simplify(-sqrt_neg_g / (16 * sp.pi * G_N) * (G_up[0, 0] + Lambda * ginv[0, 0]))
    assert sp.simplify(dSEH_dg00 - expected_dg00) == 0

    # Also check spatial variation w.r.t. a(t): delta g_{ii} = 2 a delta a (3 equal components)
    EL_a = sp.simplify(
        sp.diff(L_EH, a)
        - sp.diff(sp.diff(L_EH, sp.diff(a, t)), t)
        + sp.diff(sp.diff(L_EH, sp.diff(a, t, 2)), t, 2)
    )
    # sum_{i=1}^3 (delta S_EH / delta g_{ii}) * (2 a) = EL_a => delta S_EH / delta g_{11} = EL_a / (6 a)
    dSEH_dg11 = sp.simplify(EL_a / (6 * a))
    expected_dg11 = sp.simplify(-sqrt_neg_g / (16 * sp.pi * G_N) * (G_up[1, 1] + Lambda * ginv[1, 1]))
    assert sp.simplify(dSEH_dg11 - expected_dg11) == 0

    # Combine with matter variation +(1/2) sqrt(-g) T^{mu nu} = 0 => Eq. (3.9):
    # -sqrt(-g)/(16 pi G_N) (G^{mu nu} + Lambda g^{mu nu}) + (1/2) sqrt(-g) T^{mu nu} = 0
    # <=> G^{mu nu} + Lambda g^{mu nu} = 8 pi G_N T^{mu nu}
    T00, T11 = sp.symbols("T00 T11")
    einstein_00 = sp.simplify(
        (dSEH_dg00 + sp.Rational(1, 2) * sqrt_neg_g * T00) * (-16 * sp.pi * G_N / sqrt_neg_g)
    )
    assert sp.simplify(einstein_00 - (G_up[0, 0] + Lambda * ginv[0, 0] - 8 * sp.pi * G_N * T00)) == 0

    einstein_11 = sp.simplify(
        (dSEH_dg11 + sp.Rational(1, 2) * sqrt_neg_g * T11) * (-16 * sp.pi * G_N / sqrt_neg_g)
    )
    assert sp.simplify(einstein_11 - (G_up[1, 1] + Lambda * ginv[1, 1] - 8 * sp.pi * G_N * T11)) == 0


def test_projection_chain_rule_split_and_non_surjective_obstruction():
    """Verify Eq. (3.4) -> Eq. (3.6) algebraic split for an idempotent projection Pi_IR,
    and verify that Pi_IR^dagger(E) = 0 implies E = 0 ONLY when Pi_IR^dagger is injective
    on the target space (extended bundle vs coarse-graining projection)."""
    # Model a finite-dimensional extended tensor space V = R^3 with idempotent Pi:
    # Mode 0, 1 are IR modes; Mode 2 is a kernel mode.
    Pi = sp.Matrix([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ])
    assert Pi * Pi == Pi  # idempotent
    I = sp.eye(3)
    Q = I - Pi
    assert Q * Q == Q
    assert Pi * Q == sp.zeros(3, 3)

    # Arbitrary variation vectors representing derivatives in (G, g) vs (g, Delta) variables
    # Let S_tot(G, g) with g = Pi G, Delta = (I - Pi) G => G = g + Delta
    # Represent linear functional derivatives as column vectors:
    dSdeep_dG = sp.Matrix(sp.symbols("s0 s1 s2"))
    half_T = sp.Matrix(sp.symbols("t0 t1 t2"))
    dDL_dg_at_G = sp.Matrix(sp.symbols("a0 a1 a2"))
    dDL_dG_at_g = sp.Matrix(sp.symbols("b0 b1 b2"))
    lam = sp.Symbol("lambda")

    # Eq. (3.4): E_G = dSdeep/dG + Pi^T (half_T - lam dDL/dg|_G) - lam dDL/dG|_g = 0
    E_G = dSdeep_dG + Pi.T * (half_T - lam * dDL_dg_at_G) - lam * dDL_dG_at_g

    # Change of variables (G, g) -> (g, Delta) with G = g + Delta:
    # dSdeep/dg|_Delta = dSdeep/dG, dSdeep/dDelta|_g = dSdeep/dG
    # dDL/dg|_Delta = dDL/dg|_G + dDL/dG|_g, dDL/dDelta|_g = dDL/dG|_g
    dDL_dg_at_Delta = dDL_dg_at_G + dDL_dG_at_g

    # Eq. (3.6) projected equations:
    IR_eq = Pi.T * (dSdeep_dG + half_T - lam * dDL_dg_at_Delta)
    ker_eq = Q.T * (dSdeep_dG - lam * dDL_dG_at_g)

    # Verify Eq. (3.4) <=> (IR_eq = 0 AND ker_eq = 0)
    assert sp.simplify(Pi.T * E_G - IR_eq) == sp.zeros(3, 1)
    assert sp.simplify(Q.T * E_G - ker_eq) == sp.zeros(3, 1)
    assert sp.simplify(IR_eq + ker_eq - E_G) == sp.zeros(3, 1)

    # Obstruction check: if E represents Einstein equation residual [e0, e1, e2]
    # where component 2 is a UV metric mode in ker(Pi), then Pi^T E = 0 allows e2 != 0!
    E_res = sp.Matrix([0, 0, sp.Symbol("e_UV", nonzero=True)])
    assert Pi.T * E_res == sp.zeros(3, 1)
    assert E_res != sp.zeros(3, 1)


def test_hessian_eq_5_2_second_variation():
    """Verify the Euclidean second-variation Hessian K_hat (Eq. 5.2) around phi_0 = 0
    and confirm positive-semidefiniteness of M_E^{mu nu}."""
    x, y = sp.symbols("x y", real=True)
    lam, m0 = sp.symbols("lambda m0", nonnegative=True)
    eps = sp.Symbol("eps", real=True)
    # Use 2D Euclidean metric g_E = diag(1, 1) with spatially varying Delta_E
    d00 = sp.Function("d00")(x, y)
    d01 = sp.Function("d01")(x, y)
    d11 = sp.Function("d11")(x, y)
    Delta_E = sp.Matrix([[d00, d01], [d01, d11]])
    M_E = Delta_E * Delta_E

    # Verify M_E is symmetric and v^T M_E v = ||Delta_E v||^2 >= 0
    v0, v1 = sp.symbols("v0 v1", real=True)
    v = sp.Matrix([v0, v1])
    w = Delta_E * v
    assert sp.simplify((v.T * M_E * v)[0, 0] - (w[0]**2 + w[1]**2)) == 0

    # Compute second variation of F[eps * eta] = int dx dy [1/2 (I + lam M_E)^{ab} d_a phi d_b phi + 1/2 m0^2 phi^2]
    eta = sp.Function("eta")(x, y)
    grad_eta = sp.Matrix([sp.diff(eta, x), sp.diff(eta, y)])
    g_eff_E = sp.eye(2) + lam * M_E
    F_integrand = sp.Rational(1, 2) * (grad_eta.T * g_eff_E * grad_eta)[0, 0] + sp.Rational(1, 2) * m0**2 * eta**2

    # Integration by parts gives eta * K_hat(eta) + div(J), where
    # K_hat(eta) = - d_a [ (g_E^{ab} + lam M_E^{ab}) d_b eta ] + m0^2 eta
    flux = g_eff_E * grad_eta
    K_hat_eta = -(sp.diff(flux[0], x) + sp.diff(flux[1], y)) + m0**2 * eta
    div_J = sp.diff(eta * flux[0], x) + sp.diff(eta * flux[1], y)

    # Check exact identity: 2 * F_integrand == eta * K_hat(eta) + div(J)
    assert sp.simplify(2 * F_integrand - (eta * K_hat_eta + div_J)) == 0
