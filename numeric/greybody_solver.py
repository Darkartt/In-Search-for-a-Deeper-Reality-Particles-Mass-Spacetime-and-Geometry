"""
High-precision Schwarzschild greybody ODE solver (DOP853, rtol=1e-11) and
Wronskian Born perturbation integral for Gravity_Revised.pdf Section 8.3.

Works in horizon-safe coordinate y = r - r_H (with r_H = 1, kappa_0 = 1/2)
to eliminate catastrophic cancellation near the horizon r -> r_H.
"""

from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp


def rstar_to_y(rstar: float | np.ndarray) -> float | np.ndarray:
    """Invert r_* = 1 + y + ln(y) for y = r - 1 > 0 using Newton's method in u = ln(y).
    Accurate to machine precision even for r_* = -35 (y ~ 1e-16)."""
    scalar = np.isscalar(rstar)
    rs = np.atleast_1d(np.asarray(rstar, dtype=np.float64))
    # Initial guess for u = ln(y):
    # For rs <= 1: u ~ rs - 1; for rs > 1: y ~ rs - 1 - ln(rs - 1) => u ~ ln(max(rs - 1, 1))
    u = np.where(rs <= 2.0, rs - 1.0, np.log(np.maximum(rs - 1.0, 1.0)))
    for _ in range(25):
        eu = np.exp(np.clip(u, -700.0, 700.0))
        val = 1.0 + eu + u - rs
        der = eu + 1.0
        du = val / der
        u -= du
        if np.max(np.abs(du)) < 1e-15:
            break
    y = np.exp(u)
    return float(y[0]) if scalar else y


class MismatchProfile:
    """Base class for radial mismatch profiles eps_t(r), eps_r(r), eps_Omega(r)
    on Schwarzschild (r_H = 1) with exact analytic derivatives of eps_r(r)^2."""

    def __init__(self, eps_H: float = 0.5):
        self.eps_H = float(eps_H)

    def eval_all(self, y: float | np.ndarray):
        """Return (et2, er2, eO2, der2_dr, d2er2_dr2) as functions of y = r - 1."""
        raise NotImplementedError


class AnisotropicPowerProfile(MismatchProfile):
    """Anisotropic horizon-regular profile:
        eps_t(r) = eps_H / r^2
        eps_r(r) = eps_H / r^2 * (1 - alpha * f(r)),  f(r) = y / (1 + y)
        eps_O(r) = beta * eps_H / r^3
    Satisfies eps_t(1) = eps_r(1) = eps_H, eps_r(r) != eps_t(r) != eps_O(r) for r > 1,
    and causal (eps_r^2 <= eps_t^2) for 0 <= alpha <= 1."""

    def __init__(self, eps_H: float = 0.5, alpha: float = 0.6, beta: float = 0.7):
        super().__init__(eps_H)
        self.alpha = float(alpha)
        self.beta = float(beta)

    def eval_all(self, y):
        r = 1.0 + y
        inv_r = 1.0 / r
        f = y * inv_r  # 1 - 1/r
        et = self.eps_H * inv_r**2
        # er = eps_H * ((1 - alpha) r^{-2} + alpha r^{-3})
        c2 = 1.0 - self.alpha
        c3 = self.alpha
        er = self.eps_H * (c2 * inv_r**2 + c3 * inv_r**3)
        eO = self.beta * self.eps_H * inv_r**3

        et2 = et**2
        # er^2 = eps_H^2 * (c2^2 r^{-4} + 2 c2 c3 r^{-5} + c3^2 r^{-6})
        eH2 = self.eps_H**2
        a4 = eH2 * c2**2
        a5 = eH2 * 2.0 * c2 * c3
        a6 = eH2 * c3**2
        er2 = a4 * inv_r**4 + a5 * inv_r**5 + a6 * inv_r**6
        der2 = -4.0 * a4 * inv_r**5 - 5.0 * a5 * inv_r**6 - 6.0 * a6 * inv_r**7
        d2er2 = 20.0 * a4 * inv_r**6 + 30.0 * a5 * inv_r**7 + 42.0 * a6 * inv_r**8
        eO2 = eO**2
        return et2, er2, eO2, der2, d2er2


class ExponentialAnisotropicProfile(MismatchProfile):
    """Exponentially decaying anisotropic profile:
        eps_t(r) = eps_H * exp(-0.8 * y)
        eps_r(r) = eps_H * exp(-1.2 * y)
        eps_O(r) = 0.4 * eps_H * exp(-1.5 * y)
    Horizon-regular since eps_t(1) = eps_r(1) = eps_H and eps_r - eps_t = O(y) = O(f)."""

    def __init__(self, eps_H: float = 0.5, kt: float = 0.8, kr: float = 1.2, kO: float = 1.5):
        super().__init__(eps_H)
        self.kt = float(kt)
        self.kr = float(kr)
        self.kO = float(kO)

    def eval_all(self, y):
        eH2 = self.eps_H**2
        et2 = eH2 * np.exp(-2.0 * self.kt * y)
        er2 = eH2 * np.exp(-2.0 * self.kr * y)
        eO2 = (0.4 * self.eps_H) ** 2 * np.exp(-2.0 * self.kO * y)
        k2 = 2.0 * self.kr
        der2 = -k2 * er2
        d2er2 = (k2**2) * er2
        return et2, er2, eO2, der2, d2er2


class NonMonotonicBumpProfile(MismatchProfile):
    """Non-monotonic profile with a radial peak outside the horizon:
        eps_t(r)^2 = eps_H^2 * (1 + 2.5 * y) * exp(-2.0 * y)
        eps_r(r)^2 = eps_H^2 * (1 + 1.5 * y) * exp(-2.0 * y)
        eps_O(r)^2 = eps_H^2 * (0.5 + 1.0 * y) * exp(-2.5 * y)
    Regular at horizon (eps_t^2(1) = eps_r^2(1) = eps_H^2, difference = O(y)),
    non-monotonic in r (rises before decaying exponentially), tests universality of lim f_0 = +eps_H^2."""

    def __init__(self, eps_H: float = 0.5):
        super().__init__(eps_H)

    def eval_all(self, y):
        eH2 = self.eps_H**2
        exp2 = np.exp(-2.0 * y)
        et2 = eH2 * (1.0 + 2.5 * y) * exp2
        er2 = eH2 * (1.0 + 1.5 * y) * exp2
        eO2 = eH2 * (0.5 + 1.0 * y) * np.exp(-2.5 * y)
        # d/dy [(1 + 1.5 y) e^{-2y}] = (1.5 - 2 - 3 y) e^{-2y} = (-0.5 - 3 y) e^{-2y}
        der2 = eH2 * (-0.5 - 3.0 * y) * exp2
        # d^2/dy^2 = (-3 + 1 + 6 y) e^{-2y} = (-2 + 6 y) e^{-2y}
        d2er2 = eH2 * (-2.0 + 6.0 * y) * exp2
        return et2, er2, eO2, der2, d2er2


def Q_exact(rstar: float, omega: float, ell: int, lam: float, profile: MismatchProfile) -> float:
    """Exact potential-shifted coefficient Q_ell(r_*; omega, lam) in Eq. (8.13):
        chi'' + Q_exact * chi = 0."""
    y = rstar_to_y(rstar)
    r = 1.0 + y
    inv_r = 1.0 / r
    f = y * inv_r
    fp = inv_r**2

    et2, er2, eO2, der2, d2er2 = profile.eval_all(y)
    Zt = 1.0 + lam * et2
    Zr = 1.0 + lam * er2
    ZO = 1.0 + lam * eO2
    Zrp = lam * der2
    Zrpp = lam * d2er2

    # (1 / (r sqrt(Zr))) * d^2(r sqrt(Zr)) / dr_*^2
    term_B = (
        (f * fp * inv_r) * (1.0 + 0.5 * r * Zrp / Zr)
        + (f * f * inv_r) * (Zrp / Zr + 0.5 * r * Zrpp / Zr - 0.25 * r * (Zrp / Zr) ** 2)
    )
    return omega**2 * (Zt / Zr) - f * ell * (ell + 1) * (inv_r**2) * (ZO / Zr) - term_B


def U_born_kernel(rstar: float, omega: float, ell: int, profile: MismatchProfile) -> float:
    """Exact O(lambda) Born scattering kernel U_ell(r; omega) from Eq. (8.14)."""
    y = rstar_to_y(rstar)
    r = 1.0 + y
    inv_r = 1.0 / r
    f = y * inv_r
    fp = inv_r**2

    et2, er2, eO2, der2, d2er2 = profile.eval_all(y)
    # box_g(er^2) = (1/r^2) d/dr [ r^2 f der2 ] = (2 f / r + f') der2 + f d2er2
    box_g_er2 = (2.0 * f * inv_r + fp) * der2 + f * d2er2
    return (
        omega**2 * (er2 - et2)
        + f * (ell * (ell + 1) * (inv_r**2) * (eO2 - er2) + 0.5 * box_g_er2)
    )


def asymptotic_outgoing_wave(rstar: float, omega: float, ell: int, n_terms: int = 10) -> tuple[complex, complex]:
    """Return (h^+(r_*), dh^+/dr_*) for the exact Schwarzschild outgoing asymptotic wave
    h^+(r_*) = exp(+i omega r_*) sum_{k=0}^{n_terms} c_k r^{-k}."""
    y = rstar_to_y(rstar)
    r = 1.0 + y
    f = y / r
    c = np.zeros(n_terms + 1, dtype=np.complex128)
    c[0] = 1.0 + 0.0j
    for n in range(1, n_terms + 1):
        c_nm1 = c[n - 1]
        c_nm2 = c[n - 2] if n >= 2 else 0.0j
        c[n] = ((n * (n - 1) - ell * (ell + 1)) * c_nm1 - ((n - 1) ** 2) * c_nm2) / (2.0j * omega * n)
    inv_r = 1.0 / r
    S = 0.0j
    dS_dr = 0.0j
    p = 1.0
    for k in range(n_terms + 1):
        S += c[k] * p
        if k >= 1:
            dS_dr += -k * c[k] * p * inv_r
        p *= inv_r
    phase = np.exp(1.0j * omega * rstar)
    h = phase * S
    dh_drstar = phase * (1.0j * omega * S + f * dS_dr)
    return complex(h), complex(dh_drstar)


def horizon_ingoing_wave(rstar: float, omega: float, ell: int, lam: float, profile: MismatchProfile) -> tuple[complex, complex]:
    """Horizon ingoing boundary condition at r_* = r_*_min << -1.
    At r_*_min = -32, y ~ 4.6e-15 so V_eff ~ O(y) < 1e-14 and exp(-i omega r_*) is exact."""
    phase = np.exp(-1.0j * omega * rstar)
    return complex(phase), complex(-1.0j * omega * phase)


def solve_scattering(
    omega: float,
    ell: int,
    lam: float,
    profile: MismatchProfile,
    rstar_min: float = -32.0,
    rstar_max: float | None = None,
    rtol: float = 1e-11,
    atol: float = 1e-13,
    dense_output: bool = False,
):
    """Integrate Eq. (8.13) outward from rstar_min to rstar_max using DOP853 and extract
    exact transmission amplitude T_ell, reflection amplitude R_ell, and greybody factor Gamma_ell."""
    if rstar_max is None:
        # Ensure omega * rstar_max >= 60 AND rstar_max >= 200 so both Hankel series and profile decay are < 1e-12
        rstar_max = max(250.0, 80.0 / omega)

    def rhs(rs, state):
        # state = [Re chi, Im chi, Re chi', Im chi']
        q = Q_exact(rs, omega, ell, lam, profile)
        return [state[2], state[3], -q * state[0], -q * state[1]]

    chi0, dchi0 = horizon_ingoing_wave(rstar_min, omega, ell, lam, profile)
    y0 = [chi0.real, chi0.imag, dchi0.real, dchi0.imag]

    sol = solve_ivp(
        rhs,
        (rstar_min, rstar_max),
        y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=dense_output,
    )
    if not sol.success:
        raise RuntimeError(f"DOP853 failed for omega={omega}, ell={ell}, lam={lam}: {sol.message}")

    u_end = complex(sol.y[0, -1], sol.y[1, -1])
    du_end = complex(sol.y[2, -1], sol.y[3, -1])

    hp, dhp = asymptotic_outgoing_wave(rstar_max, omega, ell)
    hm, dhm = hp.conjugate(), dhp.conjugate()

    W_mp = hm * dhp - dhm * hp  # ~ 2 i omega
    A_in = (u_end * dhp - du_end * hp) / W_mp
    A_out = (hm * du_end - dhm * u_end) / W_mp

    T_ell = 1.0 / A_in
    R_ell = A_out / A_in
    Gamma = abs(T_ell) ** 2
    unitarity_err = abs(abs(T_ell) ** 2 + abs(R_ell) ** 2 - 1.0)
    return {
        "T": T_ell,
        "R": R_ell,
        "Gamma": Gamma,
        "unitarity_err": unitarity_err,
        "rstar_min": rstar_min,
        "rstar_max": rstar_max,
        "sol": sol,
    }


def compute_born_f_ell(
    omega: float,
    ell: int,
    profile: MismatchProfile,
    rstar_min: float = -32.0,
    rstar_max: float | None = None,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> dict:
    """Compute the Wronskian Born integral f_ell(omega, kappa_0) of Eq. (8.15) to high precision
    by solving the unperturbed (lam = 0) ODE for u_in (outward) and u_up (inward) with DOP853,
    and integrating U_ell * u_up * u_in dr_* directly inside DOP853 alongside u_up!"""
    if rstar_max is None:
        rstar_max = max(250.0, 80.0 / omega)

    # Step 1: Solve unperturbed u_in outward with dense output
    res_in = solve_scattering(
        omega, ell, 0.0, profile,
        rstar_min=rstar_min, rstar_max=rstar_max,
        rtol=rtol, atol=atol, dense_output=True,
    )
    T0 = res_in["T"]
    Gamma0 = res_in["Gamma"]
    sol_in = res_in["sol"]

    # Step 2: Integrate u_up BACKWARDS from rstar_max to rstar_min together with
    # the cumulative Born integral I(r_*) = int_{r_*}^{rstar_max} U_ell * u_up * u_in dr_*
    # (so dI/dr_* = - U_ell * u_up * u_in, hence integrating backward gives +int_{rstar_min}^{rstar_max}!)
    hp, dhp = asymptotic_outgoing_wave(rstar_max, omega, ell)
    # Normalized u_up(rstar_max) = T0 * h^+(rstar_max)
    u_up_init = T0 * hp
    du_up_init = T0 * dhp

    def rhs_up_and_born(rs, state):
        # state = [Re u_up, Im u_up, Re u_up', Im u_up', Re I, Im I]
        q = Q_exact(rs, omega, ell, 0.0, profile)
        u_up_c = complex(state[0], state[1])
        # Evaluate normalized u_in(rs) = T0 * sol_in(rs)
        s_in = sol_in.sol(rs)
        u_in_c = T0 * complex(s_in[0], s_in[1])
        U_val = U_born_kernel(rs, omega, ell, profile)
        prod = U_val * u_up_c * u_in_c
        # Since integrating from rstar_max down to rstar_min:
        # I(rstar_min) - I(rstar_max) = int_{rstar_max}^{rstar_min} (-prod) dr_* = +int_{rstar_min}^{rstar_max} prod dr_*
        return [
            state[2],
            state[3],
            -q * state[0],
            -q * state[1],
            -prod.real,
            -prod.imag,
        ]

    y0_up = [u_up_init.real, u_up_init.imag, du_up_init.real, du_up_init.imag, 0.0, 0.0]
    sol_up = solve_ivp(
        rhs_up_and_born,
        (rstar_max, rstar_min),
        y0_up,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not sol_up.success:
        raise RuntimeError(f"Backward DOP853 failed for omega={omega}, ell={ell}: {sol_up.message}")

    born_integral = complex(sol_up.y[4, -1], sol_up.y[5, -1])

    # Check Wronskian W[u_in, u_up] = 2 i omega T0 at horizon rstar_min!
    s_in_h = sol_in.sol(rstar_min)
    u_in_h = T0 * complex(s_in_h[0], s_in_h[1])
    du_in_h = T0 * complex(s_in_h[2], s_in_h[3])
    u_up_h = complex(sol_up.y[0, -1], sol_up.y[1, -1])
    du_up_h = complex(sol_up.y[2, -1], sol_up.y[3, -1])
    W_h = u_in_h * du_up_h - du_in_h * u_up_h
    W_expected = 2.0j * omega * T0
    wronskian_rel_err = abs(W_h - W_expected) / abs(W_expected)

    # Eq. (8.15): f_ell = (1 / (omega * Gamma0)) * Im[ T0^* * born_integral ]
    f_ell = (T0.conjugate() * born_integral).imag / (omega * Gamma0)
    return {
        "f_ell": float(f_ell),
        "T0": T0,
        "Gamma0": Gamma0,
        "born_integral": born_integral,
        "wronskian_rel_err": float(wronskian_rel_err),
        "unitarity_err": res_in["unitarity_err"],
    }


def finite_diff_dlnGamma_dlam(
    omega: float,
    ell: int,
    profile: MismatchProfile,
    dlam: float = 1e-4,
    rstar_min: float = -32.0,
    rstar_max: float | None = None,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> dict:
    """Direct central finite-difference estimate of d(ln Gamma_ell)/dlambda|_{lambda=0}
    using DOP853 shooting at lambda = +dlam and lambda = -dlam (plus lambda = 0)."""
    if rstar_max is None:
        rstar_max = max(250.0, 80.0 / omega)
    res_p = solve_scattering(omega, ell, +dlam, profile, rstar_min, rstar_max, rtol, atol)
    res_m = solve_scattering(omega, ell, -dlam, profile, rstar_min, rstar_max, rtol, atol)
    dlnG = (np.log(res_p["Gamma"]) - np.log(res_m["Gamma"])) / (2.0 * dlam)
    return {
        "dlnGamma_dlam": float(dlnG),
        "Gamma_plus": res_p["Gamma"],
        "Gamma_minus": res_m["Gamma"],
        "max_unitarity_err": max(res_p["unitarity_err"], res_m["unitarity_err"]),
    }
