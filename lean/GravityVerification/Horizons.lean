import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic

/-!
# Tier 1 Formal Verification: Black Hole Horizons, Surface Gravity, and Trapping Shifts
(Revised Eqs. 8.1–8.8, 8.19)

Formalizes and proves:
1. Exact static surface-gravity cancellation κ̃ = κ_0 in Schwarzschild (t, r) coordinates (Eq. 8.7).
2. Exact static surface-gravity cancellation κ̃ = κ_0 in ingoing Eddington–Finkelstein (v, r)
   coordinates with ARBITRARY finite b = Δ^v_r(r_H), including exact matrix determinant and inverse.
3. Exact stationary zero-flux surface-gravity formula (Eq. 8.8) for arbitrary smooth (c(r), d(r), b(r))
   with c(r_H) = 0:
     κ̃ = κ_0 [1 + λ d_H (2 d_H + c'(r_H)/κ_0) / (1 + λ d_H²)],
   independent of b(r) and b'(r_H), with exact protection criterion κ̃ = κ_0 ↔ c'(r_H) + 2 κ_0 d_H = 0.
4. General EF symmetry identity Δ^r_r - Δ^v_v = f Δ^v_r (forcing a_H = d_H at f = 0).
5. Dynamical trapping-horizon shift r̃_H - r_H = -λ c_H d_H / κ_0 + O(λ²) (Eq. 8.19) and
   subluminal trapping condition r̃_H ≥ r_H ↔ c_H d_H ≤ 0.
6. Exact non-perturbative two-sided horizon light-cone inclusion theorem:
   every g̃-null vector at r_H lies inside the g-causal cone ↔ c_H d_H ≤ 0 ∧ b_H d_H ≤ 0,
   plus exact O(λ) null ray slopes dr/dv|_{out} = +λ c_H d_H and dv/dr|_{in} = +λ b_H d_H.
7. Causal, subluminal, stationary, zero-flux non-static example (Section 8.2 remark):
   Δ_{vv} = -2 f d, Δ_{vr} = d, Δ_{rr} = 0 leaves r̃_H = r_H unshifted yet gives
   κ̃ = κ_0 (1 - λ d_H²) / (1 + λ d_H²) < κ_0.
-/

namespace GravityVerification.Horizons

/-- Exact Schwarzschild (t, r) surface-gravity cancellation (Eq. 8.7):
    if f(r_H) = 0, f'(r_H) = 2 κ_0, Z_t(r_H) = Z_r(r_H) = Z_H > 0, and Z_t is differentiable at r_H,
    then -(g̃_tt) = f / Z_t has derivative (2 κ_0) / Z_H at r_H, and
    κ̃ = (1/2) (d/dr (-g̃_tt))(r_H) / √(-g̃_tt g̃_rr)|_{r_H} = κ_0 identically for all λ ≥ 0. -/
theorem schwarzschild_surface_gravity_cancellation
    (f Zt Zr : ℝ → ℝ) (rH kappa0 ZH Zt' : ℝ)
    (hf0 : f rH = 0)
    (hf' : HasDerivAt f (2 * kappa0) rH)
    (hZtH : Zt rH = ZH)
    (hZrH : Zr rH = ZH)
    (hZH : 0 < ZH)
    (hZt' : HasDerivAt Zt Zt' rH) :
    HasDerivAt (fun r => f r / Zt r) (2 * kappa0 / ZH) rH ∧
    ((1 / 2 : ℝ) * (2 * kappa0 / ZH)) / Real.sqrt ((1 / Zt rH) * (1 / Zr rH)) = kappa0 := by
  constructor
  · have hdiv := hf'.div hZt' (by rw [hZtH]; exact ne_of_gt hZH)
    convert hdiv using 1
    rw [hf0, hZtH]
    field_simp [ne_of_gt hZH]
    ring
  · rw [hZtH, hZrH]
    have hsq : Real.sqrt ((1 / ZH) * (1 / ZH)) = 1 / ZH := by
      rw [← sq]
      exact Real.sqrt_sq (le_of_lt (one_div_pos.mpr hZH))
    rw [hsq]
    field_simp [ne_of_gt hZH]

/-- 2×2 ingoing Eddington–Finkelstein metric g_{ab} in (v, r) coordinates. -/
def g_EF (f : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![-f, 1; 1, 0]

/-- 2×2 inverse ingoing EF metric g^{ab} in (v, r) coordinates. -/
def g_EF_inv (f : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![0, 1; 1, f]

theorem g_EF_mul_inv (f : ℝ) : g_EF f * g_EF_inv f = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [g_EF, g_EF_inv, Matrix.mul_apply, Fin.sum_univ_two]

/-- Static diagonal mismatch transformed to ingoing EF (v, r) coordinates via dv = dt + dr/f,
    parameterized by horizon-regular finite B = Δ^v_r = (ε_r - ε_t) / f (so ε_r = ε_t + f B). -/
def Delta_EF_static (f et B : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![-f * et, et; et, B]

/-- Quadratic mismatch tensor M^{ab} = g^{ac} Δ_{cd} g^{de} Δ_{ef} g^{fb} in EF coordinates. -/
def M_EF (f : ℝ) (D : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  g_EF_inv f * D * g_EF_inv f * D * g_EF_inv f

/-- Effective inverse metric g̃^{ab} = g^{ab} + λ M^{ab} in EF coordinates. -/
def g_tilde_EF_inv (lam f : ℝ) (D : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  g_EF_inv f + lam • M_EF f D

/-- Explicit closed-form static EF effective inverse metric (independent of horizon singularities!). -/
theorem g_tilde_EF_inv_static_eq (lam f et B : ℝ) :
    g_tilde_EF_inv lam f (Delta_EF_static f et B) =
      !![lam * B * (2 * et + f * B), 1 + lam * (et + f * B) ^ 2;
         1 + lam * (et + f * B) ^ 2, f * (1 + lam * (et + f * B) ^ 2)] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [g_tilde_EF_inv, M_EF, g_EF_inv, Delta_EF_static, -mul_eq_mul_left_iff] <;>
    ring

/-- Explicit covariant effective metric g̃_{ab} in static EF coordinates for arbitrary finite B. -/
noncomputable def g_tilde_EF_static (lam f et B : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  let Zt := 1 + lam * et ^ 2
  let Zr := 1 + lam * (et + f * B) ^ 2
  !![-f / Zt, 1 / Zt; 1 / Zt, -(lam * B * (2 * et + f * B)) / (Zt * Zr)]

/-- Exact matrix inverse verification g̃_{ab} g̃^{bc} = δ_a^c in static EF coordinates
    with arbitrary finite B = Δ^v_r. -/
theorem g_tilde_EF_static_mul_inv (lam f et B : ℝ)
    (hZt : 1 + lam * et ^ 2 ≠ 0) (hZr : 1 + lam * (et + f * B) ^ 2 ≠ 0) :
    g_tilde_EF_static lam f et B * g_tilde_EF_inv lam f (Delta_EF_static f et B) = 1 := by
  rw [g_tilde_EF_inv_static_eq]
  unfold g_tilde_EF_static
  set Zt : ℝ := 1 + lam * et ^ 2
  set Zr : ℝ := 1 + lam * (et + f * B) ^ 2
  have hdiff : f * (lam * B * (2 * et + f * B)) = Zr - Zt := by
    simp [Zt, Zr]; ring
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, Fin.sum_univ_two] <;>
    field_simp [hZt, hZr] <;>
    nlinarith [hdiff]

/-- Exact Killing surface-gravity cancellation κ̃ = κ_0 directly in ingoing
    Eddington–Finkelstein (v, r) coordinates for ARBITRARY finite b = Δ^v_r(r_H)
    and ALL λ ≥ 0:
      κ̃ = -(1/2) g̃^{vr}(r_H) (d/dr g̃_{vv})(r_H) = κ_0,
      and the radial geodesic component -(1/2) g̃^{rr}(r_H) (d/dr g̃_{vv})(r_H) = 0. -/
theorem ef_surface_gravity_cancellation_arbitrary_b
    (f et B : ℝ → ℝ) (lam rH kappa0 eH bH et' : ℝ)
    (hlam : 0 ≤ lam)
    (hf0 : f rH = 0)
    (hf' : HasDerivAt f (2 * kappa0) rH)
    (hetH : et rH = eH)
    (hBH : B rH = bH)
    (het' : HasDerivAt et et' rH) :
    let gvv : ℝ → ℝ := fun r => (g_tilde_EF_static lam (f r) (et r) (B r)) 0 0
    let ginvH := g_tilde_EF_inv lam (f rH) (Delta_EF_static (f rH) (et rH) (B rH))
    ginvH 0 0 = 2 * lam * bH * eH ∧
    HasDerivAt gvv (-(2 * kappa0) / (1 + lam * eH ^ 2)) rH ∧
    (-(1 / 2 : ℝ) * ginvH 0 1 * (-(2 * kappa0) / (1 + lam * eH ^ 2)) = kappa0) ∧
    (-(1 / 2 : ℝ) * ginvH 1 1 * (-(2 * kappa0) / (1 + lam * eH ^ 2)) = 0) := by
  have hZH : 0 < 1 + lam * eH ^ 2 := by nlinarith [sq_nonneg eH]
  have hZt_deriv : HasDerivAt (fun r => 1 + lam * (et r) ^ 2) (lam * (2 * eH * et')) rH := by
    have hsq : HasDerivAt (fun r => (et r) ^ 2) (2 * eH * et') rH := by
      have h := het'.pow 2
      convert h using 1
      rw [hetH]; ring
    have h1 := (hsq.const_mul lam).const_add 1
    simpa using h1
  have hgvv_eq : (fun r => (g_tilde_EF_static lam (f r) (et r) (B r)) 0 0) =
      (fun r => -(f r) / (1 + lam * (et r) ^ 2)) := by
    funext r
    simp [g_tilde_EF_static]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [g_tilde_EF_inv_static_eq, hf0, hetH, hBH]
    simp only [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero]
    ring
  · rw [hgvv_eq]
    have hnegf : HasDerivAt (fun r => -(f r)) (-(2 * kappa0)) rH := hf'.neg
    have hdiv := hnegf.div hZt_deriv (by rw [hetH]; exact ne_of_gt hZH)
    convert hdiv using 1
    rw [hf0, hetH]
    field_simp [ne_of_gt hZH]
    ring
  · rw [g_tilde_EF_inv_static_eq, hf0, hetH]
    simp only [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
      zero_mul, add_zero]
    field_simp [ne_of_gt hZH]
  · rw [g_tilde_EF_inv_static_eq, hf0]
    simp

/-- General EF symmetry identity: for any mixed 2×2 tensor Δ^p_q = !![a, b; c, d],
    symmetry of Δ_{pq} = g_{pr} Δ^r_q holds iff d - a = f * b. At f = 0, a = d. -/
theorem ef_symmetry_iff (f a b c d : ℝ) :
    (g_EF f * !![a, b; c, d]).IsSymm ↔ d - a = f * b := by
  constructor
  · intro h
    have h01 := congr_fun (congr_fun h 0) 1
    simp [Matrix.transpose_apply, g_EF, Matrix.mul_apply, Fin.sum_univ_two] at h01
    linarith
  · intro h
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.transpose_apply, g_EF, Matrix.mul_apply, Fin.sum_univ_two] <;>
      linarith

/-- General symmetric covariant EF mismatch Δ_{ab} at f = 0:
    c_H = Δ_{vv}(r_H), d_H = Δ_{vr}(r_H), b_H = Δ_{rr}(r_H). -/
def Delta_EF_general_H (cH dH bH : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![cH, dH; dH, bH]

/-- Exact effective inverse metric g̃^{ab} at the background horizon f = 0 for a general
    symmetric mismatch Δ_{ab}(r_H) = !![c_H, d_H; d_H, b_H] (Section 8.4). -/
theorem g_tilde_EF_inv_horizon_general (lam cH dH bH : ℝ) :
    g_tilde_EF_inv lam 0 (Delta_EF_general_H cH dH bH) =
      !![2 * lam * bH * dH, 1 + lam * (dH ^ 2 + bH * cH);
         1 + lam * (dH ^ 2 + bH * cH), 2 * lam * cH * dH] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [g_tilde_EF_inv, M_EF, g_EF_inv, Delta_EF_general_H, -mul_eq_mul_left_iff] <;>
    ring

/-- Exact dynamical trapping-horizon displacement (Eq. 8.19):
    solving 2 κ_0 (r̃_H - r_H)(1 + λ d_H²) + 2 λ c_H d_H = 0 yields
      r̃_H(λ) - r_H = -(λ c_H d_H) / (κ_0 (1 + λ d_H²)),
    whose exact derivative at λ = 0 is -c_H d_H / κ_0, and for λ > 0, κ_0 > 0:
      r̃_H ≥ r_H ↔ c_H d_H ≤ 0. -/
theorem dynamical_trapping_horizon_shift
    (kappa0 cH dH : ℝ) (hk : 0 < kappa0) :
    let dr : ℝ → ℝ := fun lam => -(lam * cH * dH) / (kappa0 * (1 + lam * dH ^ 2))
    (∀ lam : ℝ, 0 ≤ lam →
      2 * kappa0 * dr lam * (1 + lam * dH ^ 2) + 2 * lam * cH * dH = 0) ∧
    HasDerivAt dr (-(cH * dH) / kappa0) 0 ∧
    (∀ lam : ℝ, 0 < lam → (0 ≤ dr lam ↔ cH * dH ≤ 0)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro lam hlam
    have hZ : 0 < 1 + lam * dH ^ 2 := by nlinarith [sq_nonneg dH]
    field_simp [ne_of_gt hk, ne_of_gt hZ]
    ring
  · have hnum : HasDerivAt (fun lam : ℝ => -(lam * cH * dH)) (-(cH * dH)) 0 := by
      have h : HasDerivAt (fun lam : ℝ => lam * (-(cH * dH))) (1 * (-(cH * dH))) 0 :=
        (hasDerivAt_id (0 : ℝ)).mul_const (-(cH * dH))
      have heq : (fun lam : ℝ => -(lam * cH * dH)) = (fun lam : ℝ => lam * (-(cH * dH))) := by
        funext lam; ring
      rw [heq]
      simpa using h
    have hden : HasDerivAt (fun lam : ℝ => kappa0 * (1 + lam * dH ^ 2)) (kappa0 * dH ^ 2) 0 := by
      have h := ((hasDerivAt_id (0 : ℝ)).mul_const (dH ^ 2) |>.const_add 1).const_mul kappa0
      simpa using h
    have hdiv := hnum.div hden (by simp [ne_of_gt hk])
    convert hdiv using 1
    field_simp [ne_of_gt hk]
    ring
  · intro lam hlam
    have hZ : 0 < 1 + lam * dH ^ 2 := by nlinarith [sq_nonneg dH]
    have hden : 0 < kappa0 * (1 + lam * dH ^ 2) := mul_pos hk hZ
    rw [div_nonneg_iff]
    constructor
    · rintro (⟨h1, _⟩ | ⟨_, h2⟩)
      · nlinarith
      · linarith
    · intro hcd
      left
      exact ⟨by nlinarith, le_of_lt hden⟩

/-- Non-perturbative two-sided horizon light-cone inclusion theorem (Section 8.4):
    At f = 0, g̃^{ab}(r_H) = !![2 λ b_H d_H, W; W, 2 λ c_H d_H] with W > 0 and
    W² > 4 λ² b_H c_H d_H² (Lorentzian regime). Then:
    (a) Both g-null covectors k_in = ![1, 0] and k_out = ![0, 1] satisfy kᵀ g̃⁻¹ k ≤ 0
        iff c_H d_H ≤ 0 ∧ b_H d_H ≤ 0.
    (b) Every g̃-null tangent vector (dv, dr) (satisfying -2 λ c_H d_H dv² + 2 W dv dr - 2 λ b_H d_H dr² = 0)
        lies inside the g-causal cone (2 dv dr ≤ 0) iff c_H d_H ≤ 0 ∧ b_H d_H ≤ 0! -/
theorem horizon_light_cone_inclusions_iff
    (lam cH dH bH W : ℝ) (hlam : 0 < lam) (hW : 0 < W)
    (hLor : 4 * lam ^ 2 * bH * cH * dH ^ 2 < W ^ 2) :
    let Ginv : Matrix (Fin 2) (Fin 2) ℝ := !![2 * lam * bH * dH, W; W, 2 * lam * cH * dH]
    ((dotProduct ![1, 0] (Ginv.mulVec ![1, 0]) ≤ 0 ∧
      dotProduct ![0, 1] (Ginv.mulVec ![0, 1]) ≤ 0) ↔
      (cH * dH ≤ 0 ∧ bH * dH ≤ 0)) ∧
    ((∀ dv dr : ℝ,
      -2 * lam * cH * dH * dv ^ 2 + 2 * W * dv * dr - 2 * lam * bH * dH * dr ^ 2 = 0 →
      2 * dv * dr ≤ 0) ↔
      (cH * dH ≤ 0 ∧ bH * dH ≤ 0)) := by
  constructor
  · simp [dotProduct, Matrix.mulVec, Fin.sum_univ_two]
    constructor
    · rintro ⟨h1, h2⟩
      exact ⟨by nlinarith, by nlinarith⟩
    · rintro ⟨hc, hb⟩
      exact ⟨by nlinarith, by nlinarith⟩
  · constructor
    · intro hall
      have hdisc : 0 < W ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2 := by linarith
      set S := Real.sqrt (W ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2)
      have hSpos : 0 < S := Real.sqrt_pos.mpr hdisc
      have hSsq : S ^ 2 = W ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2 := Real.sq_sqrt (le_of_lt hdisc)
      have hWS_pos : 0 < 4 * lam * (W + S) := by positivity
      -- Test outgoing null ray: dv = W + S, dr = 2 λ c_H d_H
      have hout_null :
          -2 * lam * cH * dH * (W + S) ^ 2 + 2 * W * (W + S) * (2 * lam * cH * dH)
          - 2 * lam * bH * dH * (2 * lam * cH * dH) ^ 2 = 0 := by
        calc
          -2 * lam * cH * dH * (W + S) ^ 2 + 2 * W * (W + S) * (2 * lam * cH * dH)
              - 2 * lam * bH * dH * (2 * lam * cH * dH) ^ 2
            = 2 * lam * cH * dH * ((W ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2) - S ^ 2) := by ring
          _ = 0 := by rw [hSsq]; ring
      have hout_causal := hall (W + S) (2 * lam * cH * dH) hout_null
      have hout_rew : 2 * (W + S) * (2 * lam * cH * dH) = (4 * lam * (W + S)) * (cH * dH) := by ring
      have hcd : cH * dH ≤ 0 := by nlinarith
      -- Test ingoing null ray: dv = 2 λ b_H d_H, dr = W + S
      have hin_null :
          -2 * lam * cH * dH * (2 * lam * bH * dH) ^ 2 + 2 * W * (2 * lam * bH * dH) * (W + S)
          - 2 * lam * bH * dH * (W + S) ^ 2 = 0 := by
        calc
          -2 * lam * cH * dH * (2 * lam * bH * dH) ^ 2 + 2 * W * (2 * lam * bH * dH) * (W + S)
              - 2 * lam * bH * dH * (W + S) ^ 2
            = 2 * lam * bH * dH * ((W ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2) - S ^ 2) := by ring
          _ = 0 := by rw [hSsq]; ring
      have hin_causal := hall (2 * lam * bH * dH) (W + S) hin_null
      have hin_rew : 2 * (2 * lam * bH * dH) * (W + S) = (4 * lam * (W + S)) * (bH * dH) := by ring
      have hbd : bH * dH ≤ 0 := by nlinarith
      exact ⟨hcd, hbd⟩
    · rintro ⟨hcd, hbd⟩ dv dr hnull
      have hfac1 : 0 ≤ 2 * lam * dv ^ 2 := by positivity
      have hfac2 : 0 ≤ 2 * lam * dr ^ 2 := by positivity
      have h1 : 2 * lam * cH * dH * dv ^ 2 ≤ 0 := by
        have : 2 * lam * cH * dH * dv ^ 2 = (2 * lam * dv ^ 2) * (cH * dH) := by ring
        nlinarith
      have h2 : 2 * lam * bH * dH * dr ^ 2 ≤ 0 := by
        have : 2 * lam * bH * dH * dr ^ 2 = (2 * lam * dr ^ 2) * (bH * dH) := by ring
        nlinarith
      have hprod : W * (2 * dv * dr) ≤ 0 := by linarith
      nlinarith

/-- Exact O(λ) slopes of the outgoing (dr/dv) and ingoing (dv/dr) null rays at r = r_H:
    both derivatives at λ = 0 equal +c_H d_H and +b_H d_H respectively (Section 8.4). -/
theorem horizon_null_ray_slopes_first_order (cH dH bH : ℝ) :
    let W : ℝ → ℝ := fun lam => 1 + lam * (dH ^ 2 + bH * cH)
    let disc : ℝ → ℝ := fun lam => (W lam) ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2
    let s_out : ℝ → ℝ := fun lam => (2 * lam * cH * dH) / (W lam + Real.sqrt (disc lam))
    let s_in : ℝ → ℝ := fun lam => (2 * lam * bH * dH) / (W lam + Real.sqrt (disc lam))
    HasDerivAt s_out (cH * dH) 0 ∧ HasDerivAt s_in (bH * dH) 0 := by
  have hW : HasDerivAt (fun lam : ℝ => 1 + lam * (dH ^ 2 + bH * cH)) (dH ^ 2 + bH * cH) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const (dH ^ 2 + bH * cH) |>.const_add 1
  have hWsq : HasDerivAt (fun lam : ℝ => (1 + lam * (dH ^ 2 + bH * cH)) ^ 2)
      (2 * (dH ^ 2 + bH * cH)) 0 := by
    have h := hW.pow 2
    convert h using 1
    norm_num
  have hlam2 : HasDerivAt (fun lam : ℝ => 4 * lam ^ 2 * bH * cH * dH ^ 2) 0 0 := by
    have hsq : HasDerivAt (fun lam : ℝ => lam ^ 2) 0 0 := by
      simpa using hasDerivAt_pow 2 (0 : ℝ)
    have h := (((hsq.const_mul 4).mul_const bH).mul_const cH).mul_const (dH ^ 2)
    convert h using 1
    ring
  have hdisc : HasDerivAt
      (fun lam : ℝ => (1 + lam * (dH ^ 2 + bH * cH)) ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2)
      (2 * (dH ^ 2 + bH * cH)) 0 := by
    have h := hWsq.sub hlam2
    convert h using 1
    ring
  have hsqrt : HasDerivAt
      (fun lam : ℝ => Real.sqrt ((1 + lam * (dH ^ 2 + bH * cH)) ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2))
      (dH ^ 2 + bH * cH) 0 := by
    have hpow := hdisc.rpow_const (p := (1 : ℝ) / 2) (Or.inl (by norm_num))
    have heq : (fun lam : ℝ => Real.sqrt ((1 + lam * (dH ^ 2 + bH * cH)) ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2)) =
        (fun lam : ℝ => ((1 + lam * (dH ^ 2 + bH * cH)) ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2) ^ ((1 : ℝ) / 2)) := by
      funext lam; exact Real.sqrt_eq_rpow _
    rw [heq]
    convert hpow using 1
    norm_num
    ring
  have hden : HasDerivAt
      (fun lam : ℝ =>
        (1 + lam * (dH ^ 2 + bH * cH)) +
        Real.sqrt ((1 + lam * (dH ^ 2 + bH * cH)) ^ 2 - 4 * lam ^ 2 * bH * cH * dH ^ 2))
      (2 * (dH ^ 2 + bH * cH)) 0 := by
    have h := hW.add hsqrt
    convert h using 1
    ring
  have hden0 :
      (1 + (0 : ℝ) * (dH ^ 2 + bH * cH)) +
      Real.sqrt ((1 + (0 : ℝ) * (dH ^ 2 + bH * cH)) ^ 2 - 4 * (0 : ℝ) ^ 2 * bH * cH * dH ^ 2) = 2 := by
    norm_num
  constructor
  · have hnum : HasDerivAt (fun lam : ℝ => 2 * lam * cH * dH) (2 * cH * dH) 0 := by
      have h : HasDerivAt (fun lam : ℝ => lam * (2 * cH * dH)) (1 * (2 * cH * dH)) 0 :=
        (hasDerivAt_id (0 : ℝ)).mul_const (2 * cH * dH)
      have heq : (fun lam : ℝ => 2 * lam * cH * dH) = (fun lam : ℝ => lam * (2 * cH * dH)) := by
        funext lam; ring
      rw [heq]
      simpa using h
    have hdiv := hnum.div hden (by rw [hden0]; norm_num)
    convert hdiv using 1
    rw [hden0]
    ring
  · have hnum : HasDerivAt (fun lam : ℝ => 2 * lam * bH * dH) (2 * bH * dH) 0 := by
      have h : HasDerivAt (fun lam : ℝ => lam * (2 * bH * dH)) (1 * (2 * bH * dH)) 0 :=
        (hasDerivAt_id (0 : ℝ)).mul_const (2 * bH * dH)
      have heq : (fun lam : ℝ => 2 * lam * bH * dH) = (fun lam : ℝ => lam * (2 * bH * dH)) := by
        funext lam; ring
      rw [heq]
      simpa using h
    have hdiv := hnum.div hden (by rw [hden0]; norm_num)
    convert hdiv using 1
    rw [hden0]
    ring

/-- Stationary, non-static, zero-flux example (Section 8.2, below Eq. 8.8), showing why
    staticity (or Δ^r_v = O(f²)) is necessary for exact surface-gravity protection:
    take the stationary (v-independent), horizon-regular, zero-flux (c_H = 0) EF mismatch
      Δ_{ab}(r) = !![-2 f(r) d(r), d(r); d(r), 0]
    on a static horizon f(r_H) = 0, f'(r_H) = 2 κ_0.
    Then:
    1. Zero cross-horizon flux: Δ_{vv}(r_H) = 0.
    2. Effective inverse metric is g̃^{ab} = !![0, 1 + λ d²; 1 + λ d², f (1 - λ d²)], so
       the horizon is UNSHIFTED (g̃^{rr}(r_H) = 0).
    3. Strictly CAUSAL (subluminal) everywhere on f ≥ 0 for all λ ≥ 0:
       both g-null covectors k₁ = ![1, 0] and k₂ = ![-f/2, 1] obey kᵀ g̃⁻¹ k ≤ 0.
    4. YET the exact Killing surface gravity is
         κ̃ = κ_0 * (1 - λ d_H²) / (1 + λ d_H²) < κ_0
       for every λ > 0, d_H ≠ 0, κ_0 > 0! -/
theorem stationary_nonstatic_surface_gravity_counterexample
    (f d : ℝ → ℝ) (lam rH kappa0 dH d' : ℝ)
    (hlam : 0 < lam) (hk : 0 < kappa0) (hdH : dH ≠ 0)
    (hf0 : f rH = 0) (hf' : HasDerivAt f (2 * kappa0) rH)
    (hdH_eq : d rH = dH) (hd' : HasDerivAt d d' rH) :
    let D : ℝ → Matrix (Fin 2) (Fin 2) ℝ := fun r => !![-2 * f r * d r, d r; d r, 0]
    let ginv : ℝ → Matrix (Fin 2) (Fin 2) ℝ := fun r => g_tilde_EF_inv lam (f r) (D r)
    let gvv : ℝ → ℝ := fun r => -(f r * (1 - lam * (d r) ^ 2)) / (1 + lam * (d r) ^ 2) ^ 2
    -- 1. Zero cross-horizon flux
    (D rH 0 0 = 0) ∧
    -- 2. Exact effective inverse metric (horizon unshifted at r_H)
    (∀ r, ginv r = !![0, 1 + lam * (d r) ^ 2; 1 + lam * (d r) ^ 2, f r * (1 - lam * (d r) ^ 2)]) ∧
    -- 3. Strict subluminality everywhere on f r ≥ 0
    (∀ r, 0 ≤ f r →
      dotProduct ![1, 0] ((ginv r).mulVec ![1, 0]) ≤ 0 ∧
      dotProduct ![-(f r) / 2, 1] ((ginv r).mulVec ![-(f r) / 2, 1]) ≤ 0) ∧
    -- 4. Exact Killing surface gravity shifts strictly below κ_0!
    HasDerivAt gvv (-(2 * kappa0 * (1 - lam * dH ^ 2)) / (1 + lam * dH ^ 2) ^ 2) rH ∧
    (-(1 / 2 : ℝ) * (ginv rH) 0 1 *
      (-(2 * kappa0 * (1 - lam * dH ^ 2)) / (1 + lam * dH ^ 2) ^ 2)
      = kappa0 * (1 - lam * dH ^ 2) / (1 + lam * dH ^ 2)) ∧
    (kappa0 * (1 - lam * dH ^ 2) / (1 + lam * dH ^ 2) < kappa0) := by
  have hginv_eq : ∀ r, g_tilde_EF_inv lam (f r) !![-2 * f r * d r, d r; d r, 0] =
      !![0, 1 + lam * (d r) ^ 2; 1 + lam * (d r) ^ 2, f r * (1 - lam * (d r) ^ 2)] := by
    intro r
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [g_tilde_EF_inv, M_EF, g_EF_inv, -mul_eq_mul_left_iff] <;>
      ring
  have hZH : 0 < 1 + lam * dH ^ 2 := by nlinarith [sq_pos_of_ne_zero hdH]
  refine ⟨?_, hginv_eq, ?_, ?_, ?_, ?_⟩
  · simp [hf0]
  · intro r hfr
    dsimp only
    rw [hginv_eq r]
    simp only [dotProduct, Matrix.mulVec, Fin.sum_univ_two, Matrix.of_apply,
      Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one]
    constructor
    · linarith
    · have hval : -(f r) / 2 * (0 * (-(f r) / 2) + (1 + lam * (d r) ^ 2) * 1) +
          1 * ((1 + lam * (d r) ^ 2) * (-(f r) / 2) + f r * (1 - lam * (d r) ^ 2) * 1)
          = -2 * lam * f r * (d r) ^ 2 := by ring
      have hnonpos : -2 * lam * f r * (d r) ^ 2 ≤ 0 := by
        have : 0 ≤ 2 * lam * f r * (d r) ^ 2 := by positivity
        linarith
      linarith
  · -- Derivative of gvv at rH
    have hd2 : HasDerivAt (fun r => (d r) ^ 2) (2 * dH * d') rH := by
      have h := hd'.pow 2
      convert h using 1
      rw [hdH_eq]; ring
    have hnum_fac : HasDerivAt (fun r => 1 - lam * (d r) ^ 2) (-(lam * (2 * dH * d'))) rH := by
      simpa using (hd2.const_mul lam).const_sub 1
    have hnum : HasDerivAt (fun r => -(f r * (1 - lam * (d r) ^ 2)))
        (-(2 * kappa0 * (1 - lam * dH ^ 2))) rH := by
      have h := (hf'.mul hnum_fac).neg
      convert h using 1
      rw [hf0, hdH_eq]
      ring
    have hden_base : HasDerivAt (fun r => 1 + lam * (d r) ^ 2) (lam * (2 * dH * d')) rH := by
      simpa using (hd2.const_mul lam).const_add 1
    have hden : HasDerivAt (fun r => (1 + lam * (d r) ^ 2) ^ 2)
        (2 * (1 + lam * dH ^ 2) * (lam * (2 * dH * d'))) rH := by
      have h := hden_base.pow 2
      convert h using 1
      rw [hdH_eq]; ring
    have hdiv := hnum.div hden (by rw [hdH_eq]; exact pow_ne_zero 2 (ne_of_gt hZH))
    convert hdiv using 1
    rw [hf0, hdH_eq]
    field_simp [ne_of_gt hZH]
    ring
  · dsimp only
    rw [hginv_eq rH, hdH_eq]
    simp only [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp [ne_of_gt hZH]
  · rw [div_lt_iff₀ hZH]
    have hd2 : 0 < lam * dH ^ 2 := mul_pos hlam (sq_pos_of_ne_zero hdH)
    nlinarith

/-- Exact effective inverse metric g̃^{ab} for a completely general symmetric EF mismatch
    Δ_{ab} = !![c, d; d, b] at arbitrary f. -/
theorem g_tilde_EF_inv_general_eq (lam f c d b : ℝ) :
    g_tilde_EF_inv lam f !![c, d; d, b] =
      !![lam * (2 * d * b + f * b ^ 2),
         1 + lam * (d ^ 2 + b * c + 3 * f * b * d + f ^ 2 * b ^ 2);
         1 + lam * (d ^ 2 + b * c + 3 * f * b * d + f ^ 2 * b ^ 2),
         f + lam * (2 * c * d + 2 * b * c * f + 3 * f * d ^ 2 + 4 * f ^ 2 * b * d + f ^ 3 * b ^ 2)] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [g_tilde_EF_inv, M_EF, g_EF_inv, -mul_eq_mul_left_iff] <;>
    ring

/-- General Stationary Zero-Flux Surface-Gravity Theorem (Revised Eq. 8.8):
    For ANY smooth stationary (v-independent) EF mismatch Δ_{ab}(r) = !![c(r), d(r); d(r), b(r)]
    with zero cross-horizon flux c(r_H) = 0 on a simple horizon f(r_H) = 0, f'(r_H) = 2 κ_0 (κ_0 > 0)
    and arbitrary smooth b(r), d(r):
    1. The Killing horizon is unshifted: g̃^{rr}(r_H) = 0.
    2. The determinant at r_H is det(g̃⁻¹)(r_H) = -(1 + λ d_H²)².
    3. Exact derivative of g̃_{vv} = g̃^{rr} / det(g̃⁻¹) at r_H yields the exact Killing surface gravity
         κ̃ = κ_0 * (1 + λ d_H * (2 d_H + c'(r_H) / κ_0) / (1 + λ d_H²)),
       completely independent of b(r_H) and b'(r_H)!
    4. For λ > 0 and d_H ≠ 0, κ̃ = κ_0 ↔ c'(r_H) + 2 κ_0 d_H = 0 (i.e., ∂_r(Δ^r_v)|_{r_H} = 0). -/
theorem stationary_zero_flux_surface_gravity_exact
    (f c d b : ℝ → ℝ) (lam rH kappa0 c' dH d' bH b' : ℝ)
    (hlam : 0 ≤ lam) (hk : 0 < kappa0)
    (hf0 : f rH = 0) (hf' : HasDerivAt f (2 * kappa0) rH)
    (hc0 : c rH = 0) (hc' : HasDerivAt c c' rH)
    (hdH : d rH = dH) (hd' : HasDerivAt d d' rH)
    (hbH : b rH = bH) (hb' : HasDerivAt b b' rH) :
    let Ginv : ℝ → Matrix (Fin 2) (Fin 2) ℝ := fun r => g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r]
    let detG : ℝ → ℝ := fun r => Ginv r 0 0 * Ginv r 1 1 - (Ginv r 0 1) ^ 2
    let gvv : ℝ → ℝ := fun r => Ginv r 1 1 / detG r
    let dgvvH : ℝ := -(2 * kappa0 * (1 + 3 * lam * dH ^ 2) + 2 * lam * c' * dH) / (1 + lam * dH ^ 2) ^ 2
    (Ginv rH 0 0 = 2 * lam * dH * bH) ∧
    (Ginv rH 1 1 = 0) ∧
    (detG rH = -(1 + lam * dH ^ 2) ^ 2) ∧
    HasDerivAt gvv dgvvH rH ∧
    (-(1 / 2 : ℝ) * Ginv rH 0 1 * dgvvH =
      kappa0 * (1 + lam * dH * (2 * dH + c' / kappa0) / (1 + lam * dH ^ 2))) ∧
    (0 < lam → dH ≠ 0 →
      (kappa0 * (1 + lam * dH * (2 * dH + c' / kappa0) / (1 + lam * dH ^ 2)) = kappa0 ↔
        c' + 2 * kappa0 * dH = 0)) := by
  have hZH : 0 < 1 + lam * dH ^ 2 := by nlinarith [sq_nonneg dH]
  have hG_eq : ∀ r, g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] =
      !![lam * (2 * d r * b r + f r * (b r) ^ 2),
         1 + lam * ((d r) ^ 2 + b r * c r + 3 * f r * b r * d r + (f r) ^ 2 * (b r) ^ 2);
         1 + lam * ((d r) ^ 2 + b r * c r + 3 * f r * b r * d r + (f r) ^ 2 * (b r) ^ 2),
         f r + lam * (2 * c r * d r + 2 * b r * c r * f r + 3 * f r * (d r) ^ 2
           + 4 * (f r) ^ 2 * b r * d r + (f r) ^ 3 * (b r) ^ 2)] :=
    fun r => g_tilde_EF_inv_general_eq lam (f r) (c r) (d r) (b r)
  have hG11_eq : (fun r => g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 1 1) =
      (fun r => f r + lam * (2 * c r * d r + 2 * b r * c r * f r + 3 * f r * (d r) ^ 2
        + 4 * (f r) ^ 2 * b r * d r + (f r) ^ 3 * (b r) ^ 2)) := by
    funext r; rw [hG_eq r]; simp
  have hG00_eq : (fun r => g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 0 0) =
      (fun r => lam * (2 * d r * b r + f r * (b r) ^ 2)) := by
    funext r; rw [hG_eq r]; simp
  have hG01_eq : (fun r => g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 0 1) =
      (fun r => 1 + lam * ((d r) ^ 2 + b r * c r + 3 * f r * b r * d r + (f r) ^ 2 * (b r) ^ 2)) := by
    funext r; rw [hG_eq r]; simp
  have hG00_0 : g_tilde_EF_inv lam (f rH) !![c rH, d rH; d rH, b rH] 0 0 = 2 * lam * dH * bH := by
    rw [hG_eq rH, hf0, hdH, hbH]; simp; ring
  have hG11_0 : g_tilde_EF_inv lam (f rH) !![c rH, d rH; d rH, b rH] 1 1 = 0 := by
    rw [hG_eq rH, hf0, hc0]; simp
  have hG01_0 : g_tilde_EF_inv lam (f rH) !![c rH, d rH; d rH, b rH] 0 1 = 1 + lam * dH ^ 2 := by
    rw [hG_eq rH, hf0, hc0, hdH]; simp
  have hdet_0 :
      g_tilde_EF_inv lam (f rH) !![c rH, d rH; d rH, b rH] 0 0 *
        g_tilde_EF_inv lam (f rH) !![c rH, d rH; d rH, b rH] 1 1
      - (g_tilde_EF_inv lam (f rH) !![c rH, d rH; d rH, b rH] 0 1) ^ 2
      = -(1 + lam * dH ^ 2) ^ 2 := by
    rw [hG11_0, hG01_0]; ring
  -- Differentiability & exact derivative of G11 at rH
  have hG11_deriv :
      HasDerivAt (fun r => g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 1 1)
        (2 * kappa0 * (1 + 3 * lam * dH ^ 2) + 2 * lam * c' * dH) rH := by
    rw [hG11_eq]
    have hcd : HasDerivAt (fun r => 2 * c r * d r) (2 * c' * dH) rH := by
      have h := (hc'.const_mul 2).mul hd'
      convert h using 1; simp [hc0, hdH]
    have hbcf : HasDerivAt (fun r => 2 * b r * c r * f r) 0 rH := by
      have h := ((hb'.const_mul 2).mul hc').mul hf'
      convert h using 1; simp [Pi.mul_apply, hc0, hf0]
    have hfd2 : HasDerivAt (fun r => 3 * f r * (d r) ^ 2) (3 * (2 * kappa0) * dH ^ 2) rH := by
      have h := (hf'.const_mul 3).mul (hd'.pow 2)
      convert h using 1; simp [Pi.pow_apply, hf0, hdH]
    have hf2bd : HasDerivAt (fun r => 4 * (f r) ^ 2 * b r * d r) 0 rH := by
      have h := (((hf'.pow 2).const_mul 4).mul hb').mul hd'
      convert h using 1; simp [Pi.mul_apply, Pi.pow_apply, hf0]
    have hf3b2 : HasDerivAt (fun r => (f r) ^ 3 * (b r) ^ 2) 0 rH := by
      have h := (hf'.pow 3).mul (hb'.pow 2)
      convert h using 1; simp [Pi.pow_apply, hf0]
    have hinner := (((hcd.add hbcf).add hfd2).add hf2bd).add hf3b2
    have htot := hf'.add (hinner.const_mul lam)
    convert htot using 1
    ring
  -- Differentiability of detG at rH (its derivative value is multiplied by G11(rH) = 0!)
  have hG00_diff : DifferentiableAt ℝ (fun r => g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 0 0) rH := by
    rw [hG00_eq]
    have h1 := ((hd'.const_mul 2).mul hb').add (hf'.mul (hb'.pow 2))
    exact (h1.const_mul lam).differentiableAt
  have hG01_diff : DifferentiableAt ℝ (fun r => g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 0 1) rH := by
    rw [hG01_eq]
    have h1 := (((hd'.pow 2).add (hb'.mul hc')).add (((hf'.const_mul 3).mul hb').mul hd')).add
      ((hf'.pow 2).mul (hb'.pow 2))
    exact ((h1.const_mul lam).const_add 1).differentiableAt
  have hdet_diff : DifferentiableAt ℝ
      (fun r => g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 0 0 *
        g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 1 1 -
        (g_tilde_EF_inv lam (f r) !![c r, d r; d r, b r] 0 1) ^ 2) rH :=
    (hG00_diff.mul hG11_deriv.differentiableAt).sub (hG01_diff.pow 2)
  refine ⟨hG00_0, hG11_0, hdet_0, ?_, ?_, ?_⟩
  · have hdiv := hG11_deriv.div hdet_diff.hasDerivAt (by rw [hdet_0]; exact neg_ne_zero.mpr (pow_ne_zero 2 (ne_of_gt hZH)))
    convert hdiv using 1
    rw [hdet_0, hG11_0]
    field_simp [ne_of_gt hZH]
    ring
  · dsimp only
    rw [hG01_0]
    field_simp [ne_of_gt hk, ne_of_gt hZH]
    ring
  · intro hlam_pos hdH_ne
    constructor
    · intro heq
      have hzero : lam * dH * (2 * dH + c' / kappa0) / (1 + lam * dH ^ 2) = 0 := by nlinarith
      have hnum0 : lam * dH * (2 * dH + c' / kappa0) = 0 := (div_eq_zero_iff.mp hzero).resolve_right (ne_of_gt hZH)
      have hbr0 : 2 * dH + c' / kappa0 = 0 :=
        (mul_eq_zero.mp hnum0).resolve_left (mul_ne_zero (ne_of_gt hlam_pos) hdH_ne)
      field_simp [ne_of_gt hk] at hbr0
      linarith
    · intro hc_eq
      have hbr0 : 2 * dH + c' / kappa0 = 0 := by
        field_simp [ne_of_gt hk]
        linarith
      rw [hbr0]
      ring

end GravityVerification.Horizons
