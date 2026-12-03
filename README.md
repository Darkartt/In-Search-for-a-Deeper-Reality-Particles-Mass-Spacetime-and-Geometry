# In Search for a Deeper Reality: Particles, Mass, Spacetime, and Geometry

**Author:** Velislav Tsvetanov (Independent Researcher)  
**Manuscript Date:** December 3, 2026  
**Files:** [`Gravity_Revised.pdf`](./Gravity_Revised.pdf) | [`Gravity_Revised.tex`](./Gravity_Revised.tex)

This repository accompanies the paper *In Search for a Deeper Reality: Particles, Mass, Spacetime, and Geometry*. It contains the manuscript (compiled PDF and LaTeX source) together with an independent three-layer mathematical verification suite—formal proofs in **Lean 4 + Mathlib**, symbolic derivations in **SymPy**, and high-precision numerical checks in **SciPy/NumPy**—covering the core algebraic, spectral, causal, horizon, scattering, and decay-width results of the paper.

---

## Overview of the Framework

The paper formulates a perturbative toy effective field theory controlled by a nonnegative coupling $`\lambda \ge 0`$, in which classical spacetime $`g_{\mu\nu} = \Pi_{\mathrm{IR}}(G)_{\mu\nu}`$ emerges from a deeper symmetric tensor structure $`G_{\mu\nu}`$ through a linear, idempotent coarse-graining projection $`\Pi_{\mathrm{IR}}`$, leaving a residual kernel mismatch $`\Delta_{\mu\nu} = (1 - \Pi_{\mathrm{IR}})(G)_{\mu\nu} \in \ker(\Pi_{\mathrm{IR}})`$.

Key quantitative results verified in this repository include:

1. **Euclidean Stability & Back-Reaction (§3–§5, §10.1):** Wick rotation maps the Lorentzian action $`S_{\mathrm{tot}} = S_{\mathrm{eff}} - \lambda \mathcal{D}_L + S_{\mathrm{deep}}`$ in $`(-,+,+,+)`$ signature to a bounded-below Euclidean fit functional $`\mathcal{F}_{\mathrm{tot}}`$, chain-rule back-reaction recovers Einstein's equations as $`\lambda \to 0`$, $`\Delta_{\mu\nu} \to 0`$, and the quartic-stabilized scalar potential $`V(\Phi, \chi)`$ is globally bounded below for $`\lambda_\Phi, \lambda_\chi > 0`$ with exact global-minimum conditions $`3\mu^2 \le \lambda_\chi M_0^2`$ and $`(3\mu^2 - \lambda_\chi M_0^2)^2 \le \lambda_\Phi \lambda_\chi m_0^4`$.
2. **Ghost-Freedom, Lorentzian Signature & Causality (§10.2):** For any real symmetric $`4 \times 4`$ mismatch tensor $`\Delta_{\mu\nu}`$, the Euclidean operator-norm bound $`\lambda \lVert\Delta\rVert_{\mathrm{op}}^2 < 1`$ guarantees exact $`(-,+,+,+)`$ signature (1 negative and 3 positive eigenvalues of $`\tilde{g}^{\mu\nu}`$), ghost-freedom ($`\tilde{g}^{00} < 0`$), and hyperbolicity. Subluminal propagation requires the additional light-cone condition $`M^{\mu\nu} k_\mu k_\nu \le 0`$ for all $`g`$-null covectors $`k_\mu`$, reducing in the static isotropic diagonal frame to $`c_{\mathrm{eff}}^2 = (1 + \lambda\epsilon_s^2)/(1 + \lambda\epsilon_0^2) \le 1 \iff \epsilon_s^2 \le \epsilon_0^2`$.
3. **Scalar Decay-Width Suppression (§10.2):** In the two-field $`\Phi \to \chi\chi`$ sector, kinetic-stiffness rescaling yields $`\Gamma/\Gamma_0 = (Z Z_s^{3/2})^{-1}`$ and the clock-independent ratio $`(\Gamma/M_{\mathrm{eff}})/(\Gamma_0/M_0) = (Z^{1/2} Z_s^{3/2})^{-1} = 1 - \frac{\lambda}{2}(\epsilon_0^2 + 3\epsilon_s^2) + \mathcal{O}(\lambda^2)`$, confirmed independently by box-quantized Fermi's Golden Rule.
4. **Black Hole Horizons & Greybody Shifts (§8):**
   - For static, spherically symmetric Killing horizons ($`\Delta_{tr} = 0`$, equivalently $`\Delta^r{}_v \equiv 0`$)—and more generally stationary spherically symmetric horizons with $`\Delta^r{}_v = \mathcal{O}(f^2)`$ at $`r_H`$—the Hawking temperature $`T_H = \hbar\kappa_0/(2\pi c k_B)`$ is preserved identically to all orders in $`\lambda`$ in both Schwarzschild and ingoing Eddington–Finkelstein coordinates.
   - For general stationary zero-flux mismatches ($`c(r_H) = 0`$), the exact Killing surface gravity is $`\tilde{\kappa} = \kappa_0\bigl[1 + \lambda d_H(2 d_H + c'(r_H)/\kappa_0)/(1 + \lambda d_H^2)\bigr]`$ (Eq. 8.8), independent of $`b(r) = \Delta_{rr}(r)`$.
   - Outside the horizon, radial gradients and anisotropy shift the massless greybody transmission probability $`\mathcal{T}_\ell(\omega)`$ via the Wronskian Born integral $`f_\ell(\omega, \kappa_0)`$ (Eq. 8.15), with the universal low-frequency $`s`$-wave limit $`\lim_{\omega \to 0} f_0(\omega, \kappa_0) = +\epsilon_H^2`$ and absorption cross-section $`\sigma_{\mathrm{abs}}(\omega \to 0) = A_H(1 + \lambda\epsilon_H^2)`$ (Eqs. 8.16–8.17).
   - With cross-horizon flux $`c_H = \Delta_{vv}(r_H) \neq 0`$, the effective trapping surface shifts to $`\tilde{r}_H = r_H - \lambda c_H d_H/\kappa_0 + \mathcal{O}(\lambda^2)`$ (Eq. 8.19), and two-sided horizon light-cone inclusion holds iff $`c_H d_H \le 0`$ and $`b_H d_H \le 0`$.

---

## Repository Structure

```text
.
├── Gravity_Revised.pdf                # Compiled manuscript (December 3, 2026; 13 pages)
├── Gravity_Revised.tex                # LaTeX source (compiles cleanly with XeLaTeX / Tectonic)
├── lean/                              # Tier 1: Lean 4.36.0 + Mathlib formal proofs (53 theorems)
│   ├── lean-toolchain                 # leanprover/lean4:v4.36.0
│   ├── lakefile.toml
│   ├── lake-manifest.json
│   ├── GravityVerification.lean
│   ├── Audit.lean                     # #print axioms audit covering all 53 theorems
│   └── GravityVerification/
│       ├── Potential.lean             #  7 theorems — Eq. (10.3), §4, §10.1
│       ├── CausalityAndSpectrum.lean  # 18 theorems — Eqs. (10.1), (10.8), §10.2
│       ├── DecayWidth.lean            #  9 theorems — Eqs. (10.9)–(10.11), §10.2
│       ├── Horizons.lean              # 13 theorems — Eqs. (8.1)–(8.8), (8.19), §8.2, §8.4
│       └── ReggeWheeler.lean          #  6 theorems — Eqs. (8.12), (8.14), (8.16), §8.3
├── symbolic/                          # Tier 2: Python + SymPy derivations (18 tests)
│   ├── test_wick_and_einstein.py      # Wick rotation, Hilbert T^{μν}, Einstein limit, Hessian
│   ├── test_variations_eom_conservation.py  # δD_L/δG, EOMs, linearization, ∇_μ T^{μν}
│   ├── test_decay_width.py            # Canonical rescaling vs. box-quantized Fermi's Golden Rule
│   └── test_horizon_and_regge_wheeler.py    # EF horizon proofs, Eq. (8.8), Liouville & Born kernel
├── numeric/                           # Tier 3: SciPy + NumPy numerical checks (16 tests)
│   ├── greybody_solver.py             # DOP853 (rtol=1e-11) Schwarzschild scattering & Born solver
│   ├── test_greybody_born.py          # Shooting vs. Born integral & universal s-wave limit
│   └── test_adversarial_matrices.py   # 10,000 random 4×4 symmetric matrix stress tests
├── requirements.txt
└── LICENSE
```

---

## Verification Summary

| Layer | Toolchain | Scope | Result |
| :--- | :--- | :--- | :--- |
| **Formal Proofs (`lean/`)** | Lean `v4.36.0` + Mathlib `v4.36.0` | Potential stability, 4×4 spectral signature & causality, decay-width expansions, exact EF horizon surface gravity, trapping shifts, light-cone inclusions, Regge–Wheeler limits | **53 / 53 theorems proved** (`lake build` exit `0`, zero `sorry`/`admit`/custom axioms/`native_decide`) |
| **Symbolic Algebra (`symbolic/`)** | Python 3.11 + SymPy 1.14 | Wick rotation, Christoffel variation, functional derivatives, Euler–Lagrange & linearized equations, covariant conservation, Fermi's Golden Rule, Liouville transform | **18 / 18 tests passing** |
| **Numerical Stress Tests (`numeric/`)** | SciPy 1.17 (`DOP853`, `rtol=1e-11`) + NumPy 2.4 | Direct ODE shooting vs. Wronskian Born integral across $`\ell \in \{0, 1, 2\}`$ and anisotropic profiles; low-frequency $`s`$-wave limit across 3 profiles; 10,000 randomized $`4 \times 4`$ symmetric matrices | **16 / 16 tests passing** |

### Lean 4 Axiom Audit (`lean/Audit.lean`)

Every theorem across all five Lean modules is audited via `#print axioms` in [`lean/Audit.lean`](./lean/Audit.lean). All **53 / 53** theorems depend exclusively on the three standard Lean 4 axioms:

- `propext`
- `Classical.choice`
- `Quot.sound`

No `sorryAx`, custom axioms, or `native_decide` / compiler-trust shortcuts are used anywhere.

| Module | Manuscript Reference | Theorems | Highlights |
| :--- | :--- | :---: | :--- |
| [`Potential.lean`](./lean/GravityVerification/Potential.lean) | Eq. (10.3), §4, §10.1 | 7 | `potential_bounded_below`, `potential_unique_global_min_sufficient`, `potential_unique_global_min_sharper`, `potential_false_vacuum_counterexample` |
| [`CausalityAndSpectrum.lean`](./lean/GravityVerification/CausalityAndSpectrum.lean) | Eqs. (10.1), (10.8), §10.2 | 18 | `diag_causality_iff`, `op_norm_bound_preserves_lorentzian_signature`, `off_diagonal_threshold_degeneracy_and_flip`, `g_tilde_null_cone_iff`, `diag_plus_off_transverse_causality_iff` |
| [`DecayWidth.lean`](./lean/GravityVerification/DecayWidth.lean) | Eqs. (10.9)–(10.11), §10.2 | 9 | `decay_width_ratio_sq_from_rescaling`, `decay_width_dimless_ratio_sq_from_rescaling`, `decay_width_first_order_deriv`, `decay_width_dimless_first_order_deriv`, `decay_width_strict_suppression` |
| [`Horizons.lean`](./lean/GravityVerification/Horizons.lean) | Eqs. (8.1)–(8.8), (8.19), §8.2, §8.4 | 13 | `schwarzschild_surface_gravity_cancellation`, `ef_surface_gravity_cancellation_arbitrary_b`, `stationary_zero_flux_surface_gravity_exact`, `dynamical_trapping_horizon_shift`, `horizon_light_cone_inclusions_iff` |
| [`ReggeWheeler.lean`](./lean/GravityVerification/ReggeWheeler.lean) | Eqs. (8.12), (8.14), (8.16), §8.3 | 6 | `conformal_vanishing_deltaV_massless`, `conformal_vanishing_U_massless`, `Dstar_Dstar_expand`, `low_frequency_s_wave_antiderivative` |

---

## Reproducing the Verification Locally

### 1. Lean 4 Formal Proofs

Requires [`elan`](https://github.com/leanprover/elan) (which automatically selects `leanprover/lean4:v4.36.0` from `lean/lean-toolchain`). Fetching the prebuilt Mathlib cache avoids compiling Mathlib from source:

```bash
cd lean
lake exe cache get
lake build
```

Running `lake build` compiles both `GravityVerification` and `Audit`, printing the exact axiom dependencies for all 53 theorems.

### 2. Symbolic and Numerical Verification (Python)

Requires Python 3.10+:

```bash
pip install -r requirements.txt
pytest -v symbolic/ numeric/
```

To run the symbolic or numerical suites separately (with `-s` to display the `DOP853` convergence tables and matrix statistics):

```bash
pytest -v symbolic/
pytest -v -s numeric/
```

### 3. Recompiling the Manuscript

The LaTeX source [`Gravity_Revised.tex`](./Gravity_Revised.tex) compiles cleanly with zero warnings using either [Tectonic](https://tectonic-typesetting.github.io/) or XeLaTeX:

```bash
tectonic -X compile Gravity_Revised.tex
# or:
xelatex Gravity_Revised.tex && xelatex Gravity_Revised.tex
```

---

## Citation

If you refer to the paper or reuse the verification code, please cite:

```bibtex
@misc{tsvetanov2026deeper,
  author       = {Tsvetanov, Velislav},
  title        = {In Search for a Deeper Reality: Particles, Mass, Spacetime, and Geometry},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/Darkartt/In-Search-for-a-Deeper-Reality-Particles-Mass-Spacetime-and-Geometry}
}
```

---

## License

The verification code (Lean 4 proofs and Python scripts) is released under the [MIT License](./LICENSE).
