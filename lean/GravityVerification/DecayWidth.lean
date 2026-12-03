import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Tactic

/-!
# Tier 1 Formal Verification: Decay-Width Ratios & Polynomial Expansions (Revised Eqs. 10.9–10.11)

Formalizes and proves:
1. Exact polynomial expansions of (Γ_0 / Γ)² = Z² Z_s³ and ((Γ_0/M_0)/(Γ/M_eff))² = Z Z_s³.
2. Exact derivation of (Γ_0 / Γ)² and ((Γ_0/M_0)/(Γ/M_eff))² directly from canonical rescaling Eq. (10.9).
3. Exact first-order derivatives at λ = 0 confirming the O(λ) expansions in Eqs. (10.10)–(10.11):
     d/dλ (Γ/Γ_0)|_{λ=0} = -(1/2)(2 ε_0² + 3 ε_s²),
     d/dλ ((Γ/M_eff)/(Γ_0/M_0))|_{λ=0} = -(1/2)(ε_0² + 3 ε_s²).
4. Strict decay-width suppression Γ < Γ_0 and Γ/M_eff < Γ_0/M_0 whenever λ > 0 and (ε_0 ≠ 0 ∨ ε_s ≠ 0).
-/

namespace GravityVerification.DecayWidth

noncomputable def Z (lam eps0 : ℝ) : ℝ := 1 + lam * eps0 ^ 2
noncomputable def Zs (lam epss : ℝ) : ℝ := 1 + lam * epss ^ 2

theorem Z_pos {lam : ℝ} (hlam : 0 ≤ lam) (eps0 : ℝ) : 0 < Z lam eps0 := by
  unfold Z; nlinarith [sq_nonneg eps0]

theorem Zs_pos {lam : ℝ} (hlam : 0 ≤ lam) (epss : ℝ) : 0 < Zs lam epss := by
  unfold Zs; nlinarith [sq_nonneg epss]

/-- Exact polynomial expansion for (Γ_0 / Γ)² = Z² Z_s³ (Eq. 10.10). -/
theorem decay_width_ratio_sq_exact_poly (lam eps0 epss : ℝ) :
    (Z lam eps0) ^ 2 * (Zs lam epss) ^ 3 =
      1
      + lam * (2 * eps0 ^ 2 + 3 * epss ^ 2)
      + lam ^ 2 * (eps0 ^ 4 + 6 * eps0 ^ 2 * epss ^ 2 + 3 * epss ^ 4)
      + lam ^ 3 * (3 * eps0 ^ 4 * epss ^ 2 + 6 * eps0 ^ 2 * epss ^ 4 + epss ^ 6)
      + lam ^ 4 * (3 * eps0 ^ 4 * epss ^ 4 + 2 * eps0 ^ 2 * epss ^ 6)
      + lam ^ 5 * (eps0 ^ 4 * epss ^ 6) := by
  unfold Z Zs
  ring

/-- Exact polynomial expansion for ((Γ_0/M_0) / (Γ/M_eff))² = Z Z_s³ (Eq. 10.11). -/
theorem decay_width_dimless_ratio_sq_exact_poly (lam eps0 epss : ℝ) :
    (Z lam eps0) * (Zs lam epss) ^ 3 =
      1
      + lam * (eps0 ^ 2 + 3 * epss ^ 2)
      + lam ^ 2 * (3 * eps0 ^ 2 * epss ^ 2 + 3 * epss ^ 4)
      + lam ^ 3 * (3 * eps0 ^ 2 * epss ^ 4 + epss ^ 6)
      + lam ^ 4 * (eps0 ^ 2 * epss ^ 6) := by
  unfold Z Zs
  ring

/-- Effective parameters and tree-level decay widths from Eq. (10.9). -/
noncomputable def c_eff (lam eps0 epss : ℝ) : ℝ := Real.sqrt (Zs lam epss / Z lam eps0)
noncomputable def M_eff (M0 lam eps0 : ℝ) : ℝ := M0 / Real.sqrt (Z lam eps0)
noncomputable def mu_eff (mu lam eps0 : ℝ) : ℝ := mu / (Z lam eps0) ^ ((3 : ℝ) / 2)
noncomputable def mu_bar (mu lam eps0 epss : ℝ) : ℝ :=
  mu_eff mu lam eps0 / (c_eff lam eps0 epss) ^ ((3 : ℝ) / 2)
noncomputable def Gamma0_width (mu beta0 M0 : ℝ) : ℝ := mu ^ 2 * beta0 / (32 * Real.pi * M0)
noncomputable def Gamma_width (mu beta0 M0 lam eps0 epss : ℝ) : ℝ :=
  (mu_bar mu lam eps0 epss) ^ 2 * beta0 / (32 * Real.pi * M_eff M0 lam eps0)

/-- Exact identity: (Γ_0 / Γ)² = Z² Z_s³ directly from the canonical rescaling Eq. (10.9). -/
theorem decay_width_ratio_sq_from_rescaling
    (mu beta0 M0 lam eps0 epss : ℝ)
    (hmu : mu ≠ 0) (hbeta : beta0 ≠ 0) (hM0 : 0 < M0) (hlam : 0 ≤ lam) :
    (Gamma0_width mu beta0 M0 / Gamma_width mu beta0 M0 lam eps0 epss) ^ 2 =
      (Z lam eps0) ^ 2 * (Zs lam epss) ^ 3 := by
  have hZ : 0 < Z lam eps0 := Z_pos hlam eps0
  have hZs : 0 < Zs lam epss := Zs_pos hlam epss
  have hce : 0 < c_eff lam eps0 epss := Real.sqrt_pos.mpr (div_pos hZs hZ)
  have hsqZ : 0 < Real.sqrt (Z lam eps0) := Real.sqrt_pos.mpr hZ
  have hZ3 : 0 < (Z lam eps0) ^ ((3 : ℝ) / 2) := Real.rpow_pos_of_pos hZ _
  have hc3 : 0 < (c_eff lam eps0 epss) ^ ((3 : ℝ) / 2) := Real.rpow_pos_of_pos hce _
  have hpi : (Real.pi : ℝ) ≠ 0 := Real.pi_ne_zero
  -- Compute ((Z^{3/2} * c_eff^{3/2})^2 / sqrt(Z))^2 = Z^2 * Zs^3
  have hZ3_sq : ((Z lam eps0) ^ ((3 : ℝ) / 2)) ^ 2 = (Z lam eps0) ^ 3 := by
    rw [← Real.rpow_natCast ((Z lam eps0) ^ ((3 : ℝ) / 2)) 2, ← Real.rpow_mul (le_of_lt hZ)]
    norm_num
  have hc_sq : (c_eff lam eps0 epss) ^ 2 = Zs lam epss / Z lam eps0 := by
    unfold c_eff
    exact Real.sq_sqrt (le_of_lt (div_pos hZs hZ))
  have hc3_sq : ((c_eff lam eps0 epss) ^ ((3 : ℝ) / 2)) ^ 2 = (c_eff lam eps0 epss) ^ 3 := by
    rw [← Real.rpow_natCast ((c_eff lam eps0 epss) ^ ((3 : ℝ) / 2)) 2, ← Real.rpow_mul (le_of_lt hce)]
    norm_num
  have hc6 : ((c_eff lam eps0 epss) ^ 3) ^ 2 = (Zs lam epss / Z lam eps0) ^ 3 := by
    calc ((c_eff lam eps0 epss) ^ 3) ^ 2 = ((c_eff lam eps0 epss) ^ 2) ^ 3 := by ring
      _ = (Zs lam epss / Z lam eps0) ^ 3 := by rw [hc_sq]
  have hsqZ_sq : (Real.sqrt (Z lam eps0)) ^ 2 = Z lam eps0 := Real.sq_sqrt (le_of_lt hZ)
  -- Express Gamma0 / Gamma explicitly
  have hratio :
      Gamma0_width mu beta0 M0 / Gamma_width mu beta0 M0 lam eps0 epss =
        ((Z lam eps0) ^ ((3 : ℝ) / 2)) ^ 2 * ((c_eff lam eps0 epss) ^ ((3 : ℝ) / 2)) ^ 2
        / Real.sqrt (Z lam eps0) := by
    unfold Gamma0_width Gamma_width mu_bar mu_eff M_eff
    field_simp [hmu, hbeta, ne_of_gt hM0, hpi, ne_of_gt hsqZ, ne_of_gt hZ3, ne_of_gt hc3]
  rw [hratio, hZ3_sq, hc3_sq, div_pow, mul_pow, hsqZ_sq, hc6]
  field_simp [ne_of_gt hZ]

/-- Exact identity: ((Γ_0/M_0) / (Γ/M_eff))² = Z Z_s³ directly from Eq. (10.9). -/
theorem decay_width_dimless_ratio_sq_from_rescaling
    (mu beta0 M0 lam eps0 epss : ℝ)
    (hmu : mu ≠ 0) (hbeta : beta0 ≠ 0) (hM0 : 0 < M0) (hlam : 0 ≤ lam) :
    ((Gamma0_width mu beta0 M0 / M0) /
      (Gamma_width mu beta0 M0 lam eps0 epss / M_eff M0 lam eps0)) ^ 2 =
      (Z lam eps0) * (Zs lam epss) ^ 3 := by
  have hZ : 0 < Z lam eps0 := Z_pos hlam eps0
  have hsqZ : 0 < Real.sqrt (Z lam eps0) := Real.sqrt_pos.mpr hZ
  have hsqZ_sq : (Real.sqrt (Z lam eps0)) ^ 2 = Z lam eps0 := Real.sq_sqrt (le_of_lt hZ)
  have h1 := decay_width_ratio_sq_from_rescaling mu beta0 M0 lam eps0 epss hmu hbeta hM0 hlam
  have hrew :
      ((Gamma0_width mu beta0 M0 / M0) /
        (Gamma_width mu beta0 M0 lam eps0 epss / M_eff M0 lam eps0)) ^ 2 =
        (Gamma0_width mu beta0 M0 / Gamma_width mu beta0 M0 lam eps0 epss) ^ 2
        / (Real.sqrt (Z lam eps0)) ^ 2 := by
    unfold M_eff
    field_simp [ne_of_gt hM0, ne_of_gt hsqZ]
  rw [hrew, h1, hsqZ_sq]
  field_simp [ne_of_gt hZ]

/-- Exact first-order derivative at λ = 0 of Γ/Γ_0 = (Z Z_s^{3/2})⁻¹,
    proving the O(λ) coefficient -(2 ε_0² + 3 ε_s²)/2 in Eq. (10.10). -/
theorem decay_width_first_order_deriv (eps0 epss : ℝ) :
    HasDerivAt
      (fun lam : ℝ => ((1 + lam * eps0 ^ 2) * (1 + lam * epss ^ 2) ^ ((3 : ℝ) / 2))⁻¹)
      (-(1 / 2 : ℝ) * (2 * eps0 ^ 2 + 3 * epss ^ 2)) 0 := by
  have hZ : HasDerivAt (fun lam : ℝ => 1 + lam * eps0 ^ 2) (eps0 ^ 2) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const (eps0 ^ 2) |>.const_add 1
  have hZs : HasDerivAt (fun lam : ℝ => 1 + lam * epss ^ 2) (epss ^ 2) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const (epss ^ 2) |>.const_add 1
  have hZs_pow :
      HasDerivAt (fun lam : ℝ => (1 + lam * epss ^ 2) ^ ((3 : ℝ) / 2))
        (((3 : ℝ) / 2) * epss ^ 2) 0 := by
    have h := hZs.rpow_const (p := ((3 : ℝ) / 2)) (Or.inl (by norm_num : (1 : ℝ) + 0 * epss ^ 2 ≠ 0))
    convert h using 1
    norm_num; ring
  have hprod :
      HasDerivAt (fun lam : ℝ => (1 + lam * eps0 ^ 2) * (1 + lam * epss ^ 2) ^ ((3 : ℝ) / 2))
        (eps0 ^ 2 + ((3 : ℝ) / 2) * epss ^ 2) 0 := by
    have h := hZ.mul hZs_pow
    convert h using 1
    norm_num
  have hinv := hprod.inv (by norm_num : (1 + (0 : ℝ) * eps0 ^ 2) * (1 + 0 * epss ^ 2) ^ ((3 : ℝ) / 2) ≠ 0)
  convert hinv using 1
  norm_num
  ring

/-- Exact first-order derivative at λ = 0 of (Γ/M_eff)/(Γ_0/M_0) = (Z^{1/2} Z_s^{3/2})⁻¹,
    proving the O(λ) coefficient -(ε_0² + 3 ε_s²)/2 in Eq. (10.11). -/
theorem decay_width_dimless_first_order_deriv (eps0 epss : ℝ) :
    HasDerivAt
      (fun lam : ℝ =>
        ((1 + lam * eps0 ^ 2) ^ ((1 : ℝ) / 2) * (1 + lam * epss ^ 2) ^ ((3 : ℝ) / 2))⁻¹)
      (-(1 / 2 : ℝ) * (eps0 ^ 2 + 3 * epss ^ 2)) 0 := by
  have hZ : HasDerivAt (fun lam : ℝ => 1 + lam * eps0 ^ 2) (eps0 ^ 2) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const (eps0 ^ 2) |>.const_add 1
  have hZs : HasDerivAt (fun lam : ℝ => 1 + lam * epss ^ 2) (epss ^ 2) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const (epss ^ 2) |>.const_add 1
  have hZ_pow :
      HasDerivAt (fun lam : ℝ => (1 + lam * eps0 ^ 2) ^ ((1 : ℝ) / 2))
        (((1 : ℝ) / 2) * eps0 ^ 2) 0 := by
    have h := hZ.rpow_const (p := ((1 : ℝ) / 2)) (Or.inl (by norm_num : (1 : ℝ) + 0 * eps0 ^ 2 ≠ 0))
    convert h using 1
    norm_num; ring
  have hZs_pow :
      HasDerivAt (fun lam : ℝ => (1 + lam * epss ^ 2) ^ ((3 : ℝ) / 2))
        (((3 : ℝ) / 2) * epss ^ 2) 0 := by
    have h := hZs.rpow_const (p := ((3 : ℝ) / 2)) (Or.inl (by norm_num : (1 : ℝ) + 0 * epss ^ 2 ≠ 0))
    convert h using 1
    norm_num; ring
  have hprod :
      HasDerivAt
        (fun lam : ℝ => (1 + lam * eps0 ^ 2) ^ ((1 : ℝ) / 2) * (1 + lam * epss ^ 2) ^ ((3 : ℝ) / 2))
        (((1 : ℝ) / 2) * eps0 ^ 2 + ((3 : ℝ) / 2) * epss ^ 2) 0 := by
    have h := hZ_pow.mul hZs_pow
    convert h using 1
    norm_num
  have hinv := hprod.inv (by norm_num :
    (1 + (0 : ℝ) * eps0 ^ 2) ^ ((1 : ℝ) / 2) * (1 + 0 * epss ^ 2) ^ ((3 : ℝ) / 2) ≠ 0)
  convert hinv using 1
  norm_num
  ring

/-- Strict suppression: for λ > 0 and any nonzero mismatch (ε_0 ≠ 0 ∨ ε_s ≠ 0),
    both (Γ_0 / Γ)² > 1 and ((Γ_0/M_0)/(Γ/M_eff))² > 1. -/
theorem decay_width_strict_suppression
    (lam eps0 epss : ℝ) (hlam : 0 < lam) (hne : eps0 ≠ 0 ∨ epss ≠ 0) :
    1 < (Z lam eps0) ^ 2 * (Zs lam epss) ^ 3 ∧ 1 < (Z lam eps0) * (Zs lam epss) ^ 3 := by
  have hZ1 : 1 ≤ Z lam eps0 := by unfold Z; nlinarith [sq_nonneg eps0]
  have hZs1 : 1 ≤ Zs lam epss := by unfold Zs; nlinarith [sq_nonneg epss]
  have hZ2 : 1 ≤ (Z lam eps0) ^ 2 := one_le_pow₀ hZ1
  rcases hne with h0 | hs
  · have hZgt : 1 < Z lam eps0 := by unfold Z; nlinarith [sq_pos_of_ne_zero h0]
    have hZs3 : 1 ≤ (Zs lam epss) ^ 3 := one_le_pow₀ hZs1
    constructor <;> nlinarith
  · have hZsgt : 1 < Zs lam epss := by unfold Zs; nlinarith [sq_pos_of_ne_zero hs]
    have hZs3 : 1 < (Zs lam epss) ^ 3 := one_lt_pow₀ hZsgt (by norm_num)
    constructor <;> nlinarith

end GravityVerification.DecayWidth
