"""
Tier 3 Numerical Verification — Part 1:
High-precision DOP853 (rtol=1e-11) ODE shooting vs. Wronskian Born integral Eq. (8.15)
for greybody transmission probability T_ell(omega) across ell = 0, 1, 2 (low, intermediate,
and high frequencies) with anisotropic profiles (eps_t != eps_r != eps_Omega), plus
universal low-frequency s-wave limit Eq. (8.16) and absorption cross-section Eq. (8.17)
across 3 distinct radial profiles.
"""

import numpy as np
import pytest
from greybody_solver import (
    AnisotropicPowerProfile,
    ExponentialAnisotropicProfile,
    NonMonotonicBumpProfile,
    compute_born_f_ell,
    finite_diff_dlnGamma_dlam,
    solve_scattering,
)


# Test grid covering ell = 0, 1, 2 and low, intermediate, and high omega
# Note: on Schwarzschild with r_H = 1 (2M = 1), QNM / barrier peaks scale as
# omega_peak ~ (ell + 1/2) * 2 / (3 sqrt(3)) ~ 0.385 * (ell + 0.5):
#   ell = 0: barrier peak ~ 0.19 -> low=0.05, inter=0.25, high=0.70
#   ell = 1: barrier peak ~ 0.58 -> low=0.25, inter=0.60, high=1.10
#   ell = 2: barrier peak ~ 0.96 -> low=0.55, inter=0.95, high=1.50
SCATTERING_CASES = [
    (0, 0.05),
    (0, 0.25),
    (0, 0.70),
    (1, 0.25),
    (1, 0.60),
    (1, 1.10),
    (2, 0.55),
    (2, 0.95),
    (2, 1.50),
]


@pytest.mark.parametrize("ell,omega", SCATTERING_CASES)
def test_born_integral_matches_direct_ode_shooting_anisotropic(ell: int, omega: float):
    """Compare direct central finite-difference d(ln Gamma_ell)/dlambda|_{lambda=0}
    from DOP853 (rtol=1e-11) against the Wronskian Born integral f_ell(omega, kappa_0)
    for a strongly anisotropic horizon-regular profile eps_t(r) != eps_r(r) != eps_Omega(r)."""
    profile = AnisotropicPowerProfile(eps_H=0.5, alpha=0.6, beta=0.7)
    born = compute_born_f_ell(omega, ell, profile, rtol=1e-11, atol=1e-13)
    fd = finite_diff_dlnGamma_dlam(omega, ell, profile, dlam=1e-4, rtol=1e-11, atol=1e-13)

    # Verify conservation of Wronskian and unitarity |T|^2 + |R|^2 = 1
    assert born["wronskian_rel_err"] < 1e-8
    assert born["unitarity_err"] < 1e-8
    assert fd["max_unitarity_err"] < 1e-8

    f_born = born["f_ell"]
    f_fd = fd["dlnGamma_dlam"]
    abs_err = abs(f_born - f_fd)
    rel_err = abs_err / max(abs(f_born), 1e-6)

    print(
        f"[ell={ell}, omega={omega:.2f}] Gamma0={born['Gamma0']:.6e} | "
        f"f_born={f_born:+.10f} | f_fd={f_fd:+.10f} | "
        f"abs_err={abs_err:.2e} | rel_err={rel_err:.2e}"
    )
    assert rel_err < 1e-5 or abs_err < 1e-6


def test_born_matches_shooting_exponential_anisotropic_profile():
    """Cross-check Born vs. DOP853 shooting on a second distinct anisotropic profile
    (exponential decay) across ell = 0, 1, 2."""
    profile = ExponentialAnisotropicProfile(eps_H=0.6, kt=0.8, kr=1.2, kO=1.5)
    for ell, omega in [(0, 0.20), (1, 0.60), (2, 1.00)]:
        born = compute_born_f_ell(omega, ell, profile, rtol=1e-11, atol=1e-13)
        fd = finite_diff_dlnGamma_dlam(omega, ell, profile, dlam=1e-4, rtol=1e-11, atol=1e-13)
        rel_err = abs(born["f_ell"] - fd["dlnGamma_dlam"]) / max(abs(born["f_ell"]), 1e-6)
        assert born["wronskian_rel_err"] < 1e-8
        assert rel_err < 1e-5


def test_conformal_mismatch_zero_shift():
    """Verify numerically that constant conformal mismatch eps_t = eps_r = eps_O = eps_H
    yields identically zero Born shift f_ell = 0 (and unchanged Gamma_ell)."""
    class ConstantConformalProfile:
        def __init__(self, eps_H=0.5):
            self.eps_H = eps_H

        def eval_all(self, y):
            e2 = self.eps_H**2
            zeros = np.zeros_like(y) if not np.isscalar(y) else 0.0
            return e2, e2, e2, zeros, zeros

    prof = ConstantConformalProfile(eps_H=0.5)
    for ell, omega in [(0, 0.25), (1, 0.60), (2, 1.00)]:
        born = compute_born_f_ell(omega, ell, prof, rtol=1e-11, atol=1e-13)
        res0 = solve_scattering(omega, ell, 0.0, prof, rtol=1e-11, atol=1e-13)
        res1 = solve_scattering(omega, ell, 0.3, prof, rtol=1e-11, atol=1e-13)
        assert abs(born["f_ell"]) < 1e-12
        assert abs(res1["Gamma"] - res0["Gamma"]) / res0["Gamma"] < 1e-10


@pytest.mark.parametrize(
    "name,profile",
    [
        ("AnisotropicPower", AnisotropicPowerProfile(eps_H=0.5, alpha=0.6, beta=0.7)),
        ("ExponentialAnisotropic", ExponentialAnisotropicProfile(eps_H=0.6, kt=0.8, kr=1.2, kO=1.5)),
        ("NonMonotonicBump", NonMonotonicBumpProfile(eps_H=0.4)),
    ],
)
def test_universal_low_frequency_s_wave_limit_three_profiles(name: str, profile):
    """Verify lim_{omega -> 0} f_0(omega, kappa_0) = +eps_H^2 across 3 distinct radial profiles (Eq. 8.16),
    AND verify the exact non-perturbative cross-section sigma_abs -> A_H (1 + lam eps_H^2) (Eq. 8.17)."""
    target = profile.eps_H**2
    omegas = [0.05, 0.02, 0.01, 0.005]
    vals = []
    for w in omegas:
        res = compute_born_f_ell(
            w, 0, profile,
            rstar_min=-32.0,
            rstar_max=max(350.0, 90.0 / w),
            rtol=1e-11,
            atol=1e-13,
        )
        assert res["wronskian_rel_err"] < 1e-7
        vals.append(res["f_ell"])

    errs = [abs(v - target) for v in vals]
    print(
        f"[{name}] target=+eps_H^2={target:.6f} | "
        + " | ".join(f"w={w}: f0={v:.6f} (err={e:.2e})" for w, v, e in zip(omegas, vals, errs))
    )
    # Monotone convergence as omega -> 0 and tight agreement at omega = 0.005
    assert errs[-1] < errs[0]
    assert errs[-1] / target < 5e-3

    # Also check non-perturbative Eq. (8.17): Gamma_0(w; lam) / (4 w^2 r_H^2) -> 1 + lam * eps_H^2
    lam_test = 0.4
    w_low = 0.005
    r_max = max(350.0, 90.0 / w_low)
    res_np = solve_scattering(w_low, 0, lam_test, profile, rstar_min=-32.0, rstar_max=r_max, rtol=1e-11, atol=1e-13)
    res_0 = solve_scattering(w_low, 0, 0.0, profile, rstar_min=-32.0, rstar_max=r_max, rtol=1e-11, atol=1e-13)
    ratio_np = res_np["Gamma"] / res_0["Gamma"]
    expected_np = 1.0 + lam_test * target
    rel_err_np = abs(ratio_np - expected_np) / expected_np
    print(
        f"[{name} non-pert lam={lam_test}, w={w_low}] "
        f"Gamma/Gamma0={ratio_np:.6f} vs 1+lam*eps_H^2={expected_np:.6f} (rel_err={rel_err_np:.2e})"
    )
    assert rel_err_np < 2e-3
