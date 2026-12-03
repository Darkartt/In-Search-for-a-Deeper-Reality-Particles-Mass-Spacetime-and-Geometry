"""
Tier 2 Symbolic Verification — Part 4:
Horizon Regularity, Surface Gravity Cancellation (Schwarzschild & Eddington-Finkelstein),
General Stationary Zero-Flux Surface Gravity Formula (Eq. 8.8),
Dynamical Horizon Shift & Light-Cone Inclusions (Eq. 8.19), Full Liouville Transformation to
Regge-Wheeler Potential delta V_ell (Eq. 8.12), Massless Born Kernel U_ell (Eq. 8.14),
and Low-Frequency s-Wave Limit (Eqs. 8.16-8.17).

Covers Revised Paper Equations: (8.1)-(8.19).
"""

import pytest
import sympy as sp


def test_ef_transformation_and_exact_surface_gravity_cancellation():
    """Verify Eqs. (8.3)-(8.7) directly from coordinate Jacobian dv = dt + dr/f(r),
    and compute the exact Christoffel-symbol surface gravity kappa_tilde in EF (v,r)
    coordinates with arbitrary finite b = Delta^v_r(r_H)."""
    r = sp.Symbol("r", positive=True)
    lam = sp.Symbol("lambda", nonnegative=True)
    f = sp.Function("f")(r)
    et = sp.Function("et")(r)
    er = sp.Function("er")(r)

    # Static metric and diagonal mismatch in (t, r) coordinates:
    g_tr = sp.Matrix([[-f, 0], [0, 1 / f]])
    Delta_mix_tr = sp.Matrix([[et, 0], [0, er]])
    Delta_cov_tr = g_tr * Delta_mix_tr  # diag(-f*et, er/f)

    # Transformation (v, r) -> (t, r): t = v - int dr/f => dt = dv - dr/f, dr = dr
    J = sp.Matrix([[1, -1 / f], [0, 1]])  # d(t, r) / d(v, r)
    g_vr = sp.simplify(J.T * g_tr * J)
    g_vr_inv = sp.simplify(g_vr.inv())
    assert g_vr == sp.Matrix([[-f, 1], [1, 0]])
    assert g_vr_inv == sp.Matrix([[0, 1], [1, f]])

    Delta_cov_vr = sp.simplify(J.T * Delta_cov_tr * J)
    Delta_mix_vr = sp.simplify(g_vr_inv * Delta_cov_vr)

    # Check Eq. (8.3) components:
    assert sp.simplify(Delta_cov_vr[0, 0] - (-f * et)) == 0
    assert sp.simplify(Delta_cov_vr[0, 1] - et) == 0
    assert sp.simplify(Delta_cov_vr[1, 1] - (er - et) / f) == 0
    assert sp.simplify(Delta_mix_vr[0, 0] - et) == 0
    assert sp.simplify(Delta_mix_vr[1, 1] - er) == 0
    assert sp.simplify(Delta_mix_vr[1, 0]) == 0
    assert sp.simplify(Delta_mix_vr[0, 1] - (er - et) / f) == 0

    # Compute M^{ab} and g_tilde^{ab} in (t, r) and (v, r):
    Zt = 1 + lam * et**2
    Zr = 1 + lam * er**2
    M_tr = sp.simplify(g_tr.inv() * Delta_cov_tr * g_tr.inv() * Delta_cov_tr * g_tr.inv())
    gtilde_inv_tr = sp.simplify(g_tr.inv() + lam * M_tr)
    gtilde_tr = sp.simplify(gtilde_inv_tr.inv())

    # Check Eq. (8.6):
    assert sp.simplify(gtilde_tr[0, 0] - (-f / Zt)) == 0
    assert sp.simplify(gtilde_tr[1, 1] - (1 / (Zr * f))) == 0

    # Now compute directly in EF (v, r) coordinates, writing er(r) = et(r) + f(r) * B(r)
    # where B(r) = Delta^v_r(r) is an ARBITRARY smooth function with finite value b = B(r_H)!
    B = sp.Function("B")(r)
    sub_reg = {er: et + f * B}
    M_vr = sp.simplify((g_vr_inv * Delta_cov_vr * g_vr_inv * Delta_cov_vr * g_vr_inv).subs(sub_reg))
    gtilde_inv_vr = sp.simplify((g_vr_inv + lam * M_vr))
    gtilde_vr = sp.simplify(gtilde_inv_vr.inv())

    # Check determinant of gtilde_inv_vr = -Zt * Zr
    Zt_s = 1 + lam * et**2
    Zr_s = 1 + lam * (et + f * B)**2
    assert sp.simplify(gtilde_inv_vr.det() + Zt_s * Zr_s) == 0

    # Exact Killing surface gravity in EF (v, r) for xi = d/dv:
    # xi^a tilde_nabla_a xi^b = tilde_Gamma^b_{vv} = -(1/2) gtilde^{b r} d_r (gtilde_{vv})
    # (since metric is v-independent!)
    Gamma_v_vv = sp.simplify(-sp.Rational(1, 2) * gtilde_inv_vr[0, 1] * sp.diff(gtilde_vr[0, 0], r))
    Gamma_r_vv = sp.simplify(-sp.Rational(1, 2) * gtilde_inv_vr[1, 1] * sp.diff(gtilde_vr[0, 0], r))

    # Evaluate at the horizon f(r_H) = 0 with f'(r_H) = 2 * kappa_0, et(r_H) = eH, B(r_H) = bH (arbitrary finite!):
    kappa0, eH, bH, etp = sp.symbols("kappa0 eH bH etp", real=True)
    horizon_subs = {
        sp.diff(f, r): 2 * kappa0,
        f: 0,
        et: eH,
        sp.diff(et, r): etp,
        B: bH,
    }
    kappa_tilde_EF = sp.simplify(Gamma_v_vv.subs(horizon_subs))
    r_component_EF = sp.simplify(Gamma_r_vv.subs(horizon_subs))

    # EXACT cancellation to ALL orders in lambda, independent of bH and eH!
    assert kappa_tilde_EF == kappa0
    assert r_component_EF == 0

    # Also verify Schwarzschild (t, r) formula Eq. (8.7):
    # kappa_tilde = (1/2) d_r(-gtilde_tt) / sqrt(-gtilde_tt * gtilde_rr) at f = 0
    num_S = sp.Rational(1, 2) * sp.diff(-gtilde_tr[0, 0].subs(sub_reg), r)
    den_S_sq = sp.simplify((-gtilde_tr[0, 0] * gtilde_tr[1, 1]).subs(sub_reg))
    assert sp.simplify(num_S.subs(horizon_subs) - kappa0 / (1 + lam * eH**2)) == 0
    assert sp.simplify(den_S_sq.subs(horizon_subs) - 1 / (1 + lam * eH**2)**2) == 0


def test_stationary_zero_flux_surface_gravity_eq_8_8_arbitrary_b():
    """Verify the general stationary zero-flux surface-gravity formula Eq. (8.8):
        kappa_tilde = kappa_0 * [1 + lam * d_H * (2 d_H + c'(r_H)/kappa_0) / (1 + lam d_H^2)]
    for arbitrary smooth functions f(r), c(r) = Delta_{vv}(r), d(r) = Delta_{vr}(r), b(r) = Delta_{rr}(r)
    with f(r_H) = 0, f'(r_H) = 2 kappa_0, c(r_H) = 0 — confirming independence of b(r_H) and b'(r_H)."""
    r = sp.Symbol("r", positive=True)
    lam, kappa0, c_p, dH, d_p, bH, b_p = sp.symbols("lambda kappa0 c_p dH d_p bH b_p", real=True)
    f = sp.Function("f")(r)
    c = sp.Function("c")(r)
    d = sp.Function("d")(r)
    b = sp.Function("b")(r)

    g_inv = sp.Matrix([[0, 1], [1, f]])
    Delta_cov = sp.Matrix([[c, d], [d, b]])
    M = sp.simplify(g_inv * Delta_cov * g_inv * Delta_cov * g_inv)
    gtilde_inv = sp.simplify(g_inv + lam * M)
    gtilde = sp.simplify(gtilde_inv.inv())

    # Exact Killing surface gravity at unshifted horizon (f = 0, c = 0):
    # kappa_tilde = -(1/2) gtilde^{vr} d_r(gtilde_{vv})
    kappa_expr = sp.simplify(-sp.Rational(1, 2) * gtilde_inv[0, 1] * sp.diff(gtilde[0, 0], r))
    subs_H = {
        sp.diff(f, r): 2 * kappa0,
        sp.diff(c, r): c_p,
        sp.diff(d, r): d_p,
        sp.diff(b, r): b_p,
        f: 0,
        c: 0,
        d: dH,
        b: bH,
    }
    kappa_H = sp.simplify(kappa_expr.subs(subs_H))
    eq_8_8 = kappa0 * (1 + lam * dH * (2 * dH + c_p / kappa0) / (1 + lam * dH**2))
    assert sp.simplify(kappa_H - eq_8_8) == 0
    # Confirm complete independence of bH, b_p, and d_p:
    assert bH not in kappa_H.free_symbols
    assert b_p not in kappa_H.free_symbols
    assert d_p not in kappa_H.free_symbols
    # Confirm exact static cancellation when c_p = -2 * kappa0 * dH:
    assert sp.simplify(kappa_H.subs(c_p, -2 * kappa0 * dH) - kappa0) == 0
    # Confirm causal zero-flux non-static example c(r) = -2 f(r) d(r) => c_p = -4 kappa0 dH:
    assert sp.simplify(kappa_H.subs(c_p, -4 * kappa0 * dH) - kappa0 * (1 - lam * dH**2) / (1 + lam * dH**2)) == 0


def test_dynamical_horizon_shift_and_light_cone_inclusions_eq_8_19():
    """Verify general symmetric EF mismatch identity Delta^r_r - Delta^v_v = f Delta^v_r,
    trapping surface displacement Eq. (8.19), ingoing null ray shift, two-sided light-cone
    inclusion inequalities (c_H d_H <= 0 and b_H d_H <= 0), and verify that stationary
    non-static flows shift kappa_tilde at O(lambda) in agreement with Eq. (8.8)."""
    lam, f, kappa0 = sp.symbols("lambda f kappa0", real=True)
    a, b, c, d = sp.symbols("a b c d", real=True)
    bH, cH, dH = sp.symbols("bH cH dH", real=True)

    g_vr = sp.Matrix([[-f, 1], [1, 0]])
    g_vr_inv = sp.Matrix([[0, 1], [1, f]])

    # General mixed tensor Delta^p_q = [[a, b], [c, d]]
    Delta_mix = sp.Matrix([[a, b], [c, d]])
    Delta_cov = g_vr * Delta_mix
    # Symmetry Delta_{vr} = Delta_{rv} forces d - a = f * b!
    assert sp.simplify(Delta_cov[0, 1] - Delta_cov[1, 0] - ((d - a) - f * b)) == 0

    # Enforce symmetry a = d - f * b:
    Delta_cov_sym = Delta_cov.subs(a, d - f * b)
    assert Delta_cov_sym == Delta_cov_sym.T
    # At horizon f = 0: Delta_{vv} = c, Delta_{vr} = d, Delta_{rr} = b
    Delta_cov_H = Delta_cov_sym.subs({f: 0, b: bH, c: cH, d: dH})
    assert Delta_cov_H == sp.Matrix([[cH, dH], [dH, bH]])

    # Compute M^{pq} and gtilde^{pq}:
    M_vr = sp.simplify(g_vr_inv * Delta_cov_sym * g_vr_inv * Delta_cov_sym * g_vr_inv)
    gtilde_inv = sp.simplify(g_vr_inv + lam * M_vr)

    # Check exact gtilde^{rr} = f (1 + lam d^2) + 2 lam c d
    assert sp.simplify(gtilde_inv[1, 1] - (f * (1 + lam * d**2) + 2 * lam * c * d)) == 0

    # At horizon f = 0:
    gtilde_inv_H = sp.simplify(gtilde_inv.subs({f: 0, b: bH, c: cH, d: dH}))
    assert gtilde_inv_H[0, 0] == 2 * lam * bH * dH
    assert gtilde_inv_H[0, 1] == 1 + lam * (dH**2 + bH * cH)
    assert gtilde_inv_H[1, 1] == 2 * lam * cH * dH

    # Solve trapping surface gtilde^{rr}(r_H + dr) = 0 with f = 2 kappa0 dr + O(dr^2):
    dr = sp.Symbol("dr")
    eq_trap = (2 * kappa0 * dr) * (1 + lam * dH**2) + 2 * lam * cH * dH
    dr_sol = sp.series(sp.solve(eq_trap, dr)[0], lam, 0, 2).removeO()
    assert sp.simplify(dr_sol - (-lam * cH * dH / kappa0)) == 0

    # Null rays at r = r_H from d s_tilde^2 = gtilde_{ab}(r_H) dx^a dx^b = 0:
    gtilde_H = sp.simplify(gtilde_inv_H.inv())
    dv, dr_v = sp.symbols("dv dr_v")
    ds_tilde_sq = sp.simplify((sp.Matrix([dv, dr_v]).T * gtilde_H * sp.Matrix([dv, dr_v]))[0, 0])

    # Outgoing ray: dr_v / dv = s_out (perturbation around 0)
    s_out = sp.Symbol("s_out")
    roots_out = sp.solve(sp.simplify(ds_tilde_sq.subs({dv: 1, dr_v: s_out})), s_out)
    # Pick the root that vanishes as lam -> 0
    out_series = [sp.series(rt, lam, 0, 2).removeO() for rt in roots_out]
    assert any(sp.simplify(rt - lam * cH * dH) == 0 for rt in out_series)

    # Ingoing ray: dv / dr_v = s_in (perturbation around 0)
    s_in = sp.Symbol("s_in")
    roots_in = sp.solve(sp.simplify(ds_tilde_sq.subs({dr_v: 1, dv: s_in})), s_in)
    in_series = [sp.series(rt, lam, 0, 2).removeO() for rt in roots_in]
    assert any(sp.simplify(rt - lam * bH * dH) == 0 for rt in in_series)

    # Check STATIONARY (v-independent) counterexamples to Section 8.2 "any stationary horizon" claim!
    # Counterexample A: constant Delta_{vv} = cH, Delta_{vr} = dH, Delta_{rr} = 0 on Schwarzschild f(r) = 1 - rH/r
    r, rH = sp.symbols("r rH", positive=True)
    f_sch = 1 - rH / r
    g_s = sp.Matrix([[-f_sch, 1], [1, 0]])
    g_s_inv = sp.Matrix([[0, 1], [1, f_sch]])
    D_stat = sp.Matrix([[cH, dH], [dH, 0]])  # completely stationary (v-independent) & smooth across rH!
    gtilde_s_inv = sp.simplify(g_s_inv + lam * (g_s_inv * D_stat * g_s_inv * D_stat * g_s_inv))
    gtilde_s = sp.simplify(gtilde_s_inv.inv())
    r_tilde = sp.solve(gtilde_s_inv[1, 1], r)[0]
    r_tilde_series = sp.series(r_tilde, lam, 0, 2).removeO()
    assert sp.simplify(r_tilde_series - (rH - 2 * rH * lam * cH * dH)) == 0
    kappa_stat = sp.simplify((-sp.Rational(1, 2) * gtilde_s_inv[0, 1] * sp.diff(gtilde_s[0, 0], r)).subs(r, r_tilde))
    kappa_stat_series = sp.series(kappa_stat, lam, 0, 2).removeO()
    dkappa_dlam = sp.simplify(sp.diff(kappa_stat_series, lam))
    # Even at cH = 0, dkappa/dlam = dH^2 / rH != 0 because Delta^r_v = f * dH has nonzero radial slope at rH!
    assert sp.simplify(dkappa_dlam - dH * (2 * cH + dH) / rH) == 0

    # Counterexample B (CAUSAL, SUBLUMINAL, ASYMPTOTICALLY DECAYING, ZERO CROSS-HORIZON FLUX cH = 0!):
    # Take stationary, spherically symmetric, smooth EF mismatch:
    #   Delta_{vv}(r) = -2 f(r) d(r),  Delta_{vr}(r) = d(r),  Delta_{rr}(r) = 0,  d(r) = dH * (rH/r)^2
    # Check: c_H = Delta_{vv}(rH) = 0, Delta^r_v(r) = -f(r) d(r) (vanishes at rH, but nonzero slope!),
    #        gtilde^{vv} = 0, gtilde^{vr} = 1 + lam d^2, gtilde^{rr} = f (1 - lam d^2) => horizon UNSHIFTED at r = rH!
    #        Subluminal everywhere on r >= rH for all lam d^2 < 1!
    #        YET exact Killing surface gravity is kappa_tilde = kappa_0 * (1 - lam dH^2)/(1 + lam dH^2) != kappa_0!
    d_prof = dH * (rH / r) ** 2
    D_causal_ce = sp.Matrix([[-2 * f_sch * d_prof, d_prof], [d_prof, 0]])
    gtilde_ce_inv = sp.simplify(g_s_inv + lam * (g_s_inv * D_causal_ce * g_s_inv * D_causal_ce * g_s_inv))
    assert sp.simplify(gtilde_ce_inv[0, 0]) == 0
    assert sp.simplify(gtilde_ce_inv[0, 1] - (1 + lam * d_prof**2)) == 0
    assert sp.simplify(gtilde_ce_inv[1, 1] - f_sch * (1 - lam * d_prof**2)) == 0

    # Verify strict subluminality on r >= rH for both g-null covectors k1 = (1, 0) and k2 = (-f/2, 1):
    k1 = sp.Matrix([1, 0])
    k2 = sp.Matrix([-f_sch / 2, 1])
    assert sp.simplify((k1.T * g_s_inv * k1)[0, 0]) == 0
    assert sp.simplify((k2.T * g_s_inv * k2)[0, 0]) == 0
    assert sp.simplify((k1.T * gtilde_ce_inv * k1)[0, 0]) == 0
    assert sp.simplify((k2.T * gtilde_ce_inv * k2)[0, 0] - (-2 * lam * f_sch * d_prof**2)) == 0  # <= 0 everywhere!

    # Compute exact Killing surface gravity at the unshifted horizon r = rH:
    gtilde_ce = sp.simplify(gtilde_ce_inv.inv())
    kappa_ce = sp.simplify((-sp.Rational(1, 2) * gtilde_ce_inv[0, 1] * sp.diff(gtilde_ce[0, 0], r)).subs(r, rH))
    kappa0_sch = 1 / (2 * rH)
    assert sp.simplify(kappa_ce - kappa0_sch * (1 - lam * dH**2) / (1 + lam * dH**2)) == 0


def test_liouville_transformation_regge_wheeler_and_born_kernel():
    """Verify Eqs. (8.9)-(8.14) directly from the 4D scalar wave equation without
    copying any intermediate formula, plus conformal vanishing and low-frequency limit (8.16)-(8.17)."""
    r, lam, omega, ell, m0 = sp.symbols("r lambda omega ell m0", real=True)
    f = sp.Function("f")(r)
    et = sp.Function("et")(r)
    er = sp.Function("er")(r)
    eO = sp.Function("eO")(r)

    Zt = 1 + lam * et**2
    Zr = 1 + lam * er**2
    ZO = 1 + lam * eO**2

    R = sp.Function("R")(r)

    # Eq. (8.9): radial equation from (1/sqrt(-g)) d_mu(sqrt(-g) gtilde^{mu nu} d_nu phi) - m0^2 phi = 0
    # with sqrt(-g) = r^2 sin(theta), phi = e^{-i omega t} R(r) Y_{lm}(theta, phi):
    LHS_8_9 = (
        sp.diff(r**2 * f * Zr * sp.diff(R, r), r) / r**2
        + (omega**2 * Zt / f - ell * (ell + 1) * ZO / r**2 - m0**2) * R
    )

    # --- Part A: Effective tortoise r_tilde_* and Regge-Wheeler Eqs. (8.11)-(8.12) ---
    # d/dr_tilde_* = f * sqrt(Zr / Zt) * d/dr
    def D_tilde(expr):
        return f * sp.sqrt(Zr / Zt) * sp.diff(expr, r)

    A = r * (Zt * Zr)**sp.Rational(1, 4)
    psi = sp.Function("psi")(r)
    # Substitute R(r) = psi(r) / A(r) into LHS_8_9:
    LHS_sub = LHS_8_9.subs(R, psi / A).doit()
    # Multiply by f * A / Zt so the coefficient of D_tilde^2(psi) is 1:
    RW_derived = sp.simplify(LHS_sub * f * A / Zt)

    # Compare with Eq. (8.11): D_tilde^2(psi) + [omega^2 - V_tilde] * psi = 0
    V_tilde_eq_8_11 = f * (ell * (ell + 1) / r**2 * ZO / Zt + m0**2 / Zt) + D_tilde(D_tilde(A)) / A
    RW_expected = D_tilde(D_tilde(psi)) + (omega**2 - V_tilde_eq_8_11) * psi
    assert sp.simplify(RW_derived - RW_expected) == 0

    # Expand V_tilde(r) = V0(r) + lam * deltaV(r) + O(lam^2):
    V0_derived = sp.simplify(V_tilde_eq_8_11.subs(lam, 0))
    V0_expected = f * (ell * (ell + 1) / r**2 + sp.diff(f, r) / r + m0**2)
    assert sp.simplify(V0_derived - V0_expected) == 0

    deltaV_derived = sp.simplify(sp.diff(V_tilde_eq_8_11, lam).subs(lam, 0))

    # Paper Eq. (8.12):
    def D_star(expr):
        return f * sp.diff(expr, r)

    deltaV_eq_8_12 = (
        f * (
            ell * (ell + 1) / r**2 * (eO**2 - et**2)
            - m0**2 * et**2
            + sp.diff(f, r) / r * (er**2 - et**2)
            + f / r * sp.diff(er**2, r)
        )
        + sp.Rational(1, 4) * D_star(D_star(er**2 + et**2))
    )
    assert sp.simplify(deltaV_derived - deltaV_eq_8_12) == 0

    # --- Part B: Unperturbed tortoise r_* and Born kernel Eqs. (8.13)-(8.14) (m0 = 0) ---
    chi = sp.Function("chi")(r)
    B = r * sp.sqrt(Zr)
    LHS_m0 = LHS_8_9.subs(m0, 0).subs(R, chi / B).doit()
    ODE_8_13_derived = sp.simplify(LHS_m0 * r**2 * f / B)

    ODE_8_13_expected = D_star(D_star(chi)) + (
        omega**2 * Zt / Zr
        - f * ell * (ell + 1) * ZO / (r**2 * Zr)
        - D_star(D_star(B)) / B
    ) * chi
    assert sp.simplify(ODE_8_13_derived - ODE_8_13_expected) == 0

    # Extract bracket Q(r; lam) = [omega^2 Zt/Zr - f l(l+1) ZO/(r^2 Zr) - D_star^2(B)/B]
    # Eq. (8.14): Q(r; lam) = omega^2 - V0(r) - lam * U_ell(r; omega) + O(lam^2)
    # => U_ell = - dQ/dlam|_{lam=0}
    Q_bracket = omega**2 * Zt / Zr - f * ell * (ell + 1) * ZO / (r**2 * Zr) - D_star(D_star(B)) / B
    assert sp.simplify(Q_bracket.subs(lam, 0) - (omega**2 - V0_expected.subs(m0, 0))) == 0

    U_derived = sp.simplify(-sp.diff(Q_bracket, lam).subs(lam, 0))
    box_g_er2 = sp.diff(r**2 * f * sp.diff(er**2, r), r) / r**2
    U_eq_8_14 = (
        omega**2 * (er**2 - et**2)
        + f * (ell * (ell + 1) / r**2 * (eO**2 - er**2) + sp.Rational(1, 2) * box_g_er2)
    )
    assert sp.simplify(U_derived - U_eq_8_14) == 0

    # --- Part C: Conformal invariance check (et = er = eO = eH const, m0 = 0) ---
    eH = sp.Symbol("eH", real=True)
    conf_subs = {et: eH, er: eH, eO: eH, m0: 0}
    assert sp.simplify(deltaV_eq_8_12.subs(conf_subs).doit()) == 0
    assert sp.simplify(U_eq_8_14.subs(conf_subs).doit()) == 0


def test_low_frequency_s_wave_limit_and_das_gibbons_mathur_area():
    """Symbolically evaluate the Born integral Eq. (8.15) in the low-frequency s-wave
    limit for three distinct radial profiles on Schwarzschild and verify lim_{w->0} f_0 = +eH^2 (Eq. 8.16),
    plus verify the Das-Gibbons-Mathur effective horizon area A_hat = A_H (1 + lam eH^2) (Eq. 8.17)."""
    r, rH, eH, omega = sp.symbols("r rH eH omega", positive=True)
    f_sch = 1 - rH / r

    # Exact integral I(r) = int_r^infty drbar / (rbar^2 f(rbar)) = -(1/rH) ln(1 - rH/r)
    I_r = -sp.log(1 - rH / r) / rH
    assert sp.simplify(sp.diff(I_r, r) - (-1 / (r**2 * f_sch))) == 0

    # Low-frequency modes: T0 = -2 i omega rH, u_in = -2 i omega r, u_up = -2 i omega rH r I(r)
    T0 = -2 * sp.I * omega * rH
    Gamma0 = 4 * omega**2 * rH**2
    u_in = -2 * sp.I * omega * r
    u_up = -2 * sp.I * omega * rH * r * I_r

    # Three distinct profiles satisfying er(rH) = eH and er(r) = o(r^{-1/2}):
    # (exact closed-form symbolic integration for power-law profiles r^{-2}, r^{-3}, r^{-4},
    # plus exact general integration-by-parts identity for arbitrary smooth profile g(r)!)
    profiles = [
        eH**2 * (rH / r)**2,
        eH**2 * (rH / r)**3,
        eH**2 * (rH / r)**4,
    ]

    for er2 in profiles:
        # U_0(r; w->0) = (1/2) f * box_g(er^2) = (1/2) f / r^2 * d/dr [ r^2 f d(er^2)/dr ]
        U0 = sp.Rational(1, 2) * f_sch / r**2 * sp.diff(r**2 * f_sch * sp.diff(er2, r), r)
        # Integrand in r (since dr_* = dr / f_sch):
        integrand_r = sp.simplify(U0 * u_up * u_in / f_sch)
        integral_val = sp.integrate(integrand_r, (r, rH, sp.oo))
        f0_val = sp.simplify(sp.im(sp.conjugate(T0) * integral_val) / (omega * Gamma0))
        assert sp.simplify(f0_val - eH**2) == 0

    # General profile integration-by-parts identity for arbitrary g(r) = eps_r(r)^2 on general f(r):
    f_gen = sp.Function("f_gen")(r)
    g_gen = sp.Function("g_gen")(r)
    I_gen = sp.Function("I_gen")(r)
    # Using I_gen'(r) = -1 / (r^2 * f_gen(r)):
    U0_gen = sp.Rational(1, 2) * f_gen / r**2 * sp.diff(r**2 * f_gen * sp.diff(g_gen, r), r)
    u_up_gen = -2 * sp.I * omega * rH * r * I_gen
    integrand_gen = sp.simplify(U0_gen * u_up_gen * u_in / f_gen)
    # Exact total-derivative decomposition:
    # integrand_gen == d/dr [ -2 omega^2 rH * (I_gen * r^2 * f_gen * g_gen' + g_gen) ] (when I_gen' = -1/(r^2 f_gen))!
    antideriv = -2 * omega**2 * rH * (I_gen * r**2 * f_gen * sp.diff(g_gen, r) + g_gen)
    diff_check = sp.simplify(sp.diff(antideriv, r).subs(sp.diff(I_gen, r), -1 / (r**2 * f_gen)) - integrand_gen)
    assert diff_check == 0
    # Evaluating [antideriv]_{rH}^{oo} with I_gen*f_gen -> 0 at rH and r->oo, g_gen(oo) = 0, g_gen(rH) = eH^2:
    # integral = +2 omega^2 rH * eH^2 => f_0 = Im[(+2 i omega rH)(+2 omega^2 rH eH^2)] / (4 omega^3 rH^2) = +eH^2!
    assert sp.simplify(sp.im(sp.conjugate(T0) * (2 * omega**2 * rH * eH**2)) / (omega * Gamma0) - eH**2) == 0

    # Das-Gibbons-Mathur check: find effective metric g_hat such that sqrt(-g_hat) g_hat^{mu nu} = sqrt(-g) g_tilde^{mu nu}
    Zt, Zr, ZO = sp.symbols("Zt Zr ZO", positive=True)
    # In 4D: det(sqrt(-g) g_tilde^{-1}) = (-g)^2 det(g_tilde^{-1}) = (-g) * (Zt * Zr * ZO^2)
    # Meanwhile det(sqrt(-g_hat) g_hat^{-1}) = -g_hat
    # => sqrt(-g_hat) = sqrt(-g) * sqrt(Zt * Zr) * ZO
    # => g_hat^{mu nu} = g_tilde^{mu nu} / (sqrt(Zt * Zr) * ZO)
    # => g_hat_{theta theta} = 1 / g_hat^{theta theta} = r^2 * sqrt(Zt * Zr)
    g_hat_theta_theta = sp.simplify(1 / ((ZO / r**2) / (sp.sqrt(Zt * Zr) * ZO)))
    assert sp.simplify(g_hat_theta_theta - r**2 * sp.sqrt(Zt * Zr)) == 0
    # At horizon Zt = Zr = 1 + lam * eH^2: A_hat = 4 pi g_hat_{theta theta}(rH) = 4 pi rH^2 (1 + lam eH^2)!
    lam = sp.Symbol("lambda", nonnegative=True)
    A_hat = sp.simplify(4 * sp.pi * g_hat_theta_theta.subs({r: rH, Zt: 1 + lam * eH**2, Zr: 1 + lam * eH**2}))
    assert sp.simplify(A_hat - 4 * sp.pi * rH**2 * (1 + lam * eH**2)) == 0
