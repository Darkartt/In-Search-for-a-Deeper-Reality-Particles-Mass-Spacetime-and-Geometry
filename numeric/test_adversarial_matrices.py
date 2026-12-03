"""
Tier 3 Adversarial Stress Testing — Part 2:
10,000+ randomized 4x4 symmetric matrices Delta_{mu nu} stress-testing:
  1. Hyperbolicity, Lorentzian (-,+,+,+) signature, ghost-freedom (gtilde^{00} < 0),
     and spatial positive-definiteness under the bound lambda * ||Delta||_op^2 < 1.
  2. Sharpness of the threshold lambda * ||Delta||_op^2 = 1 (explicit signature-flip
     and ghost counterexamples when lambda * ||Delta||_op^2 >= 1).
  3. Causality (subluminality: gtilde^{mu nu} k_mu k_nu <= 0 for all g-null covectors k_mu)
     — explicitly flagging adversarial counterexamples INSIDE lambda * ||Delta||_op^2 < 1
     (both diagonal eps_s^2 > eps_0^2 and off-diagonal Delta_{0i} != 0!).
  4. Indefiniteness of the Lorentzian scalar invariant Delta_{mu nu} Delta^{mu nu} (Section 12).
"""

import numpy as np
import pytest

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def compute_effective_inv_metric(Delta: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Given symmetric 4x4 covariant Delta_{mu nu}, compute M^{mu nu} and gtilde^{mu nu} = eta + lam M."""
    M = ETA @ Delta @ ETA @ Delta @ ETA
    gtilde_inv = ETA + lam * M
    return M, gtilde_inv


def check_hyperbolic_ghost_free(gtilde_inv: np.ndarray) -> dict:
    """Check Lorentzian (-,+,+,+) signature, ghost-freedom gtilde^{00} < 0,
    positive-definite spatial block gtilde^{ij}, and timelike d_t (gtilde_{00} < 0)."""
    eigs = np.linalg.eigvalsh(gtilde_inv)
    n_neg = int(np.sum(eigs < -1e-12))
    n_pos = int(np.sum(eigs > 1e-12))
    is_lorentzian = (n_neg == 1) and (n_pos == 3)
    ghost_free_t = bool(gtilde_inv[0, 0] < -1e-12)
    spatial_eigs = np.linalg.eigvalsh(gtilde_inv[1:, 1:])
    spatial_pd = bool(np.all(spatial_eigs > 1e-12))

    # Also check inverse metric gtilde_{mu nu} when invertible
    timelike_dt = False
    induced_spatial_pd = False
    if is_lorentzian:
        gtilde = np.linalg.inv(gtilde_inv)
        timelike_dt = bool(gtilde[0, 0] < -1e-12)
        induced_spatial_pd = bool(np.all(np.linalg.eigvalsh(gtilde[1:, 1:]) > 1e-12))

    return {
        "is_lorentzian": is_lorentzian,
        "ghost_free_t": ghost_free_t,
        "spatial_pd": spatial_pd,
        "timelike_dt": timelike_dt,
        "induced_spatial_pd": induced_spatial_pd,
        "eigs": eigs,
    }


def max_null_covector_contraction(gtilde_inv: np.ndarray, dirs: np.ndarray) -> float:
    """Compute max_{||n||=1} gtilde^{mu nu} k_mu k_nu for g-null covectors k_mu = (-1, n).
    Subluminality (effective light cone inside g light cone) holds iff max <= 0."""
    # k is shape (N, 4) with k[:, 0] = -1, k[:, 1:] = dirs
    k = np.empty((dirs.shape[0], 4), dtype=np.float64)
    k[:, 0] = -1.0
    k[:, 1:] = dirs
    vals = np.einsum("ni,ij,nj->n", k, gtilde_inv, k)
    return float(np.max(vals))


def fibonacci_sphere(n_points: int = 200) -> np.ndarray:
    """Deterministic quasi-uniform unit vectors on S^2 plus coordinate axes."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    pts = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
    axes = np.array([
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]
    ], dtype=np.float64)
    return np.vstack([axes, pts])


def test_10000_adversarial_symmetric_matrices():
    """Stress-test 10,000 randomized 4x4 symmetric matrices Delta_{mu nu} across diverse
    regimes: strictly inside bound, near threshold, beyond threshold, and off-diagonal causal traps."""
    rng = np.random.default_rng(20260523)
    dirs = fibonacci_sphere(160)

    n_inside = 6000
    n_outside = 2500
    n_adversarial_causal = 1500
    total = n_inside + n_outside + n_adversarial_causal
    assert total == 10000

    # --- Group 1: 6,000 random symmetric matrices strictly inside lambda ||Delta||_op^2 < 1 ---
    inside_hyperbolicity_failures = 0
    inside_superluminal_count = 0
    worst_superluminal_inside = (-np.inf, None, None)

    for i in range(n_inside):
        A = rng.standard_normal((4, 4))
        D = 0.5 * (A + A.T)
        # Mix in heavy off-diagonal boosts on 1/3 of samples
        if i % 3 == 0:
            D[0, 0] *= 0.1
            D[1:, 1:] *= 0.1
        op_norm = float(np.linalg.norm(D, ord=2))
        if op_norm < 1e-12:
            continue
        # Sample rho = lam * ||D||_op^2 in (0, 0.999]
        rho = float(rng.uniform(0.01, 0.999))
        lam = rho / (op_norm**2)

        _, gtilde_inv = compute_effective_inv_metric(D, lam)
        st = check_hyperbolic_ghost_free(gtilde_inv)
        if not (st["is_lorentzian"] and st["ghost_free_t"] and st["spatial_pd"] and st["timelike_dt"] and st["induced_spatial_pd"]):
            inside_hyperbolicity_failures += 1

        max_null = max_null_covector_contraction(gtilde_inv, dirs)
        if max_null > 1e-9:
            inside_superluminal_count += 1
            if max_null > worst_superluminal_inside[0]:
                worst_superluminal_inside = (max_null, rho, D.copy())

    # Theorem check: ZERO hyperbolicity / ghost / signature failures inside lam ||Delta||_op^2 < 1!
    assert inside_hyperbolicity_failures == 0
    # Adversarial finding: a LARGE fraction of matrices inside lam ||Delta||_op^2 < 1 ARE SUPERLUMINAL!
    assert inside_superluminal_count > 0

    # --- Group 2: 2,500 random symmetric matrices with lambda ||Delta||_op^2 > 1 ---
    outside_ghost_or_sig_failures = 0
    outside_lorentzian_but_time_flipped = 0
    outside_signature_change = 0

    for i in range(n_outside):
        A = rng.standard_normal((4, 4))
        D = 0.5 * (A + A.T)
        if i % 2 == 0:
            # Boost-dominated off-diagonal matrices to aggressively trigger threshold crossings
            D[0, 0] = 0.0
            D[1:, 1:] = 0.0
        op_norm = float(np.linalg.norm(D, ord=2))
        rho = float(rng.uniform(1.01, 5.0))
        lam = rho / (op_norm**2)
        _, gtilde_inv = compute_effective_inv_metric(D, lam)
        st = check_hyperbolic_ghost_free(gtilde_inv)
        if not (st["is_lorentzian"] and st["ghost_free_t"] and st["spatial_pd"]):
            outside_ghost_or_sig_failures += 1
            if st["is_lorentzian"] and not st["ghost_free_t"]:
                outside_lorentzian_but_time_flipped += 1
            if not st["is_lorentzian"]:
                outside_signature_change += 1

    # Confirm threshold sharpness: failures occur immediately once rho > 1!
    assert outside_ghost_or_sig_failures > 0
    assert outside_lorentzian_but_time_flipped > 0

    # --- Group 3: 1,500 adversarial matrices testing causal diagonal condition |Delta^0_0| >= |Delta^i_i|
    #     PLUS nonzero off-diagonal Delta_{0i} inside lam ||Delta||_op^2 < 1 ---
    # Tests whether naive extension of diagonal causality (eps_s^2 <= eps_0^2) protects against off-diagonal Delta_{0i}!
    diag_causal_offdiag_superluminal = 0
    for i in range(n_adversarial_causal):
        eps0 = float(rng.uniform(0.2, 1.0))
        eps_s = rng.uniform(-eps0, eps0, size=3)  # strictly satisfies eps_s^2 <= eps_0^2!
        v = rng.uniform(-0.8, 0.8, size=3)
        D = np.zeros((4, 4))
        D[0, 0] = -eps0  # Delta^0_0 = eps0
        D[1, 1], D[2, 2], D[3, 3] = eps_s
        D[0, 1:] = v
        D[1:, 0] = v
        op_norm = float(np.linalg.norm(D, ord=2))
        rho = float(rng.uniform(0.05, 0.95))
        lam = rho / (op_norm**2)

        _, gtilde_inv = compute_effective_inv_metric(D, lam)
        st = check_hyperbolic_ghost_free(gtilde_inv)
        assert st["is_lorentzian"] and st["ghost_free_t"] and st["spatial_pd"]
        max_null = max_null_covector_contraction(gtilde_inv, dirs)
        if max_null > 1e-9:
            diag_causal_offdiag_superluminal += 1

    assert diag_causal_offdiag_superluminal > 0

    print(
        f"\n[Adversarial 10,000 Matrix Audit Summary]\n"
        f"  Group 1 (lam||D||_op^2 < 1, N={n_inside}):\n"
        f"    Hyperbolicity/Ghost/Signature failures : {inside_hyperbolicity_failures} / {n_inside} (PASS)\n"
        f"    Superluminal counterexamples INSIDE bound: {inside_superluminal_count} / {n_inside} "
        f"({100.0 * inside_superluminal_count / n_inside:.1f}%) [max k.gtilde^{-1}.k = {worst_superluminal_inside[0]:.4f}]\n"
        f"  Group 2 (lam||D||_op^2 > 1, N={n_outside}):\n"
        f"    Ghost/Hyperbolicity failures beyond bound: {outside_ghost_or_sig_failures} / {n_outside}\n"
        f"    Time-space flip (still (-,+,+,+) but gtilde^00 > 0): {outside_lorentzian_but_time_flipped}\n"
        f"    Full signature loss (not (-,+,+,+)): {outside_signature_change}\n"
        f"  Group 3 (|Delta^i_i| <= |Delta^0_0| + off-diag Delta_0i, lam||D||_op^2 < 1, N={n_adversarial_causal}):\n"
        f"    Superluminal counterexamples: {diag_causal_offdiag_superluminal} / {n_adversarial_causal} "
        f"({100.0 * diag_causal_offdiag_superluminal / n_adversarial_causal:.1f}%)"
    )


def test_explicit_sharp_counterexamples():
    """Verify explicit analytic counterexamples for:
    1. Exact threshold singularity at lambda ||Delta||_op^2 = 1 (pure off-diagonal Delta_{01} = v).
    2. Arbitrary-small-norm superluminality for pure off-diagonal Delta_{01} = v in 3+1D.
    3. Vanishing Lorentzian invariant Delta_{mu nu} Delta^{mu nu} = 0 with large M^{mu nu} != 0."""
    # 1. Exact threshold singularity and ghost flip for pure Delta_{01} = 1:
    D_off = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    assert np.isclose(np.linalg.norm(D_off, ord=2), 1.0)

    # At lam = 1.0: degenerate (det = 0)!
    _, ginv_crit = compute_effective_inv_metric(D_off, 1.0)
    assert np.isclose(np.linalg.det(ginv_crit), 0.0)
    assert np.isclose(ginv_crit[0, 0], 0.0) and np.isclose(ginv_crit[1, 1], 0.0)

    # At lam = 1.01: ghost in t (gtilde^{00} = +0.01 > 0) AND spatial tachyonic (gtilde^{11} = -0.01 < 0)!
    _, ginv_super = compute_effective_inv_metric(D_off, 1.01)
    assert ginv_super[0, 0] > 0.0
    assert ginv_super[1, 1] < 0.0

    # 2. Arbitrarily small lam = 1e-4 << 1: transverse wave in x^2 direction is STRICTLY SUPERLUMINAL!
    # Dispersion: (-1 + lam) omega^2 + k_2^2 = 0 => (omega / k_2)^2 = 1 / (1 - lam) > 1!
    lam_tiny = 1e-4
    _, ginv_tiny = compute_effective_inv_metric(D_off, lam_tiny)
    c_transverse_sq = -ginv_tiny[2, 2] / ginv_tiny[0, 0]
    assert c_transverse_sq == pytest.approx(1.0 / (1.0 - lam_tiny), rel=1e-14)
    assert c_transverse_sq > 1.0

    # 3. Vanishing invariant Delta_{mu nu} Delta^{mu nu} = 0 with nonzero M^{mu nu}:
    D_null = np.array([
        [-np.sqrt(2.0), 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    inv_val = float(np.trace(ETA @ D_null @ ETA @ D_null))
    M_null, _ = compute_effective_inv_metric(D_null, 0.1)
    assert abs(inv_val) < 1e-14
    assert np.linalg.norm(M_null, ord=2) >= 1.0
