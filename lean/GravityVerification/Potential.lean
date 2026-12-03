import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Tier 1 Formal Verification: Stabilized Scalar Potential V(Φ, χ) (Eq. 10.3)

Formalizes and proves:
1. Exact completion-of-the-square identity for V(Φ, χ).
2. Global boundedness below for ALL λ_Φ > 0, λ_χ > 0 (regardless of μ, M_0, m_0).
3. Exact sufficient condition 3 μ² ≤ λ_χ M_0² for (0, 0) to be the UNIQUE global minimum.
4. Sharper sufficient condition incorporating λ_Φ and m_0 when 3 μ² > λ_χ M_0².
5. Adversarial counterexample proving that λ_Φ > 0, λ_χ > 0, M_0 > 2 m_0 > 0 alone
   do NOT guarantee that (0, 0) is the global minimum (false vacuum instability).
-/

namespace GravityVerification.Potential

/-- Scalar potential V(Φ, χ) from Eq. (10.3) of Gravity_Revised.pdf. -/
noncomputable def scalarPotential (M0 m0 mu lamPhi lamChi Phi chi : ℝ) : ℝ :=
  (1 / 2 : ℝ) * M0 ^ 2 * Phi ^ 2
  + (1 / 2 : ℝ) * m0 ^ 2 * chi ^ 2
  + (mu / 2 : ℝ) * Phi * chi ^ 2
  + (lamPhi / 24 : ℝ) * Phi ^ 4
  + (lamChi / 24 : ℝ) * chi ^ 4

@[simp]
theorem scalarPotential_zero (M0 m0 mu lamPhi lamChi : ℝ) :
    scalarPotential M0 m0 mu lamPhi lamChi 0 0 = 0 := by
  unfold scalarPotential
  ring

/-- Exact completion-of-the-square identity separating the χ²-coupled term from Φ. -/
theorem potential_completion_of_square
    (M0 m0 mu lamPhi lamChi Phi chi : ℝ) (hchi : lamChi ≠ 0) :
    scalarPotential M0 m0 mu lamPhi lamChi Phi chi =
      (lamChi / 24 : ℝ) * (chi ^ 2 + (6 * mu / lamChi) * Phi) ^ 2
      + (1 / 2 : ℝ) * m0 ^ 2 * chi ^ 2
      + (lamPhi / 24 : ℝ) * Phi ^ 4
      + (1 / 2 : ℝ) * (M0 ^ 2 - 3 * mu ^ 2 / lamChi) * Phi ^ 2 := by
  unfold scalarPotential
  field_simp [hchi]
  ring

/-- Global boundedness below for ANY positive quartic couplings λ_Φ > 0, λ_χ > 0,
    with an explicit closed-form lower bound. -/
theorem potential_bounded_below
    (M0 m0 mu lamPhi lamChi : ℝ) (hPhi : 0 < lamPhi) (hChi : 0 < lamChi) :
    ∃ B : ℝ, ∀ Phi chi : ℝ, B ≤ scalarPotential M0 m0 mu lamPhi lamChi Phi chi := by
  refine ⟨-(3 / (2 * lamPhi)) * (3 * mu ^ 2 / lamChi - M0 ^ 2) ^ 2, fun Phi chi => ?_⟩
  rw [potential_completion_of_square M0 m0 mu lamPhi lamChi Phi chi (ne_of_gt hChi)]
  have h1 : 0 ≤ (lamChi / 24 : ℝ) * (chi ^ 2 + 6 * mu / lamChi * Phi) ^ 2 := by positivity
  have h2 : 0 ≤ (1 / 2 : ℝ) * m0 ^ 2 * chi ^ 2 := by positivity
  -- Complete the square in Φ²:
  -- (lamPhi/24) Φ⁴ + (1/2)(M0² - 3 μ²/lamChi) Φ² + (3/(2 lamPhi))(3 μ²/lamChi - M0²)²
  --   = (lamPhi/24) * (Φ² - (6/lamPhi)(3 μ²/lamChi - M0²))² ≥ 0
  have hsq :
      (lamPhi / 24 : ℝ) * Phi ^ 4
      + (1 / 2 : ℝ) * (M0 ^ 2 - 3 * mu ^ 2 / lamChi) * Phi ^ 2
      + (3 / (2 * lamPhi)) * (3 * mu ^ 2 / lamChi - M0 ^ 2) ^ 2
      = (lamPhi / 24 : ℝ) * (Phi ^ 2 - (6 / lamPhi) * (3 * mu ^ 2 / lamChi - M0 ^ 2)) ^ 2 := by
    field_simp [ne_of_gt hPhi, ne_of_gt hChi]
    ring
  have h3 : 0 ≤ (lamPhi / 24 : ℝ) * (Phi ^ 2 - (6 / lamPhi) * (3 * mu ^ 2 / lamChi - M0 ^ 2)) ^ 2 := by
    positivity
  linarith

/-- Nonnegativity under the exact sufficient condition 3 μ² ≤ λ_χ M_0². -/
theorem potential_nonneg_of_sufficient
    (M0 m0 mu lamPhi lamChi Phi chi : ℝ)
    (hPhi : 0 < lamPhi) (hChi : 0 < lamChi)
    (hcond : 3 * mu ^ 2 ≤ lamChi * M0 ^ 2) :
    0 ≤ scalarPotential M0 m0 mu lamPhi lamChi Phi chi := by
  rw [potential_completion_of_square M0 m0 mu lamPhi lamChi Phi chi (ne_of_gt hChi)]
  have hM : 0 ≤ M0 ^ 2 - 3 * mu ^ 2 / lamChi := by
    rw [sub_nonneg, div_le_iff₀ hChi]
    linarith
  have h1 : 0 ≤ (lamChi / 24 : ℝ) * (chi ^ 2 + 6 * mu / lamChi * Phi) ^ 2 := by positivity
  have h2 : 0 ≤ (1 / 2 : ℝ) * m0 ^ 2 * chi ^ 2 := by positivity
  have h3 : 0 ≤ (lamPhi / 24 : ℝ) * Phi ^ 4 := by positivity
  have h4 : 0 ≤ (1 / 2 : ℝ) * (M0 ^ 2 - 3 * mu ^ 2 / lamChi) * Phi ^ 2 := by positivity
  linarith

/-- Exact sufficient condition for (0, 0) to be the UNIQUE global minimum of V(Φ, χ):
    if m_0 ≠ 0, λ_Φ > 0, λ_χ > 0, and 3 μ² ≤ λ_χ M_0², then V(Φ, χ) ≥ 0 everywhere
    and V(Φ, χ) = 0 ↔ Φ = 0 ∧ χ = 0 (strictly positive away from the origin). -/
theorem potential_unique_global_min_sufficient
    (M0 m0 mu lamPhi lamChi : ℝ)
    (hm0 : m0 ≠ 0) (hPhi : 0 < lamPhi) (hChi : 0 < lamChi)
    (hcond : 3 * mu ^ 2 ≤ lamChi * M0 ^ 2) :
    (∀ Phi chi : ℝ, 0 ≤ scalarPotential M0 m0 mu lamPhi lamChi Phi chi) ∧
    (∀ Phi chi : ℝ, scalarPotential M0 m0 mu lamPhi lamChi Phi chi = 0 ↔ Phi = 0 ∧ chi = 0) := by
  refine ⟨fun Phi chi => potential_nonneg_of_sufficient M0 m0 mu lamPhi lamChi Phi chi hPhi hChi hcond, ?_⟩
  intro Phi chi
  constructor
  · intro hV
    rw [potential_completion_of_square M0 m0 mu lamPhi lamChi Phi chi (ne_of_gt hChi)] at hV
    have hM : 0 ≤ M0 ^ 2 - 3 * mu ^ 2 / lamChi := by
      rw [sub_nonneg, div_le_iff₀ hChi]
      linarith
    have h1 : 0 ≤ (lamChi / 24 : ℝ) * (chi ^ 2 + 6 * mu / lamChi * Phi) ^ 2 := by positivity
    have h2 : 0 ≤ (1 / 2 : ℝ) * m0 ^ 2 * chi ^ 2 := by positivity
    have h3 : 0 ≤ (lamPhi / 24 : ℝ) * Phi ^ 4 := by positivity
    have h4 : 0 ≤ (1 / 2 : ℝ) * (M0 ^ 2 - 3 * mu ^ 2 / lamChi) * Phi ^ 2 := by positivity
    have hPhi4 : (lamPhi / 24 : ℝ) * Phi ^ 4 = 0 := by linarith
    have hChi2 : (1 / 2 : ℝ) * m0 ^ 2 * chi ^ 2 = 0 := by linarith
    have hP0 : Phi = 0 := by
      have : Phi ^ 4 = 0 := by nlinarith
      exact eq_zero_of_pow_eq_zero this
    have hC0 : chi = 0 := by
      have hm2 : 0 < m0 ^ 2 := sq_pos_of_ne_zero hm0
      have : chi ^ 2 = 0 := by nlinarith
      exact eq_zero_of_pow_eq_zero this
    exact ⟨hP0, hC0⟩
  · rintro ⟨rfl, rfl⟩
    exact scalarPotential_zero M0 m0 mu lamPhi lamChi

/-- Sharper sufficient condition for (0, 0) to be the UNIQUE global minimum even when
    3 μ² > λ_χ M_0², exploiting the mass term m_0² χ²/2 and quartic λ_Φ Φ⁴/24:
    if (3 μ² - λ_χ M_0²)² ≤ λ_Φ λ_χ m_0⁴ (with M_0 > 0, m_0 > 0, λ_Φ > 0, λ_χ > 0),
    then V(Φ, χ) > 0 for every (Φ, χ) ≠ (0, 0). -/
theorem potential_unique_global_min_sharper
    (M0 m0 mu lamPhi lamChi Phi chi : ℝ)
    (hM0 : 0 < M0) (hm0 : 0 < m0) (hPhi : 0 < lamPhi) (hChi : 0 < lamChi)
    (hsharp : (3 * mu ^ 2 - lamChi * M0 ^ 2) ^ 2 ≤ lamPhi * lamChi * m0 ^ 4)
    (hne : Phi ≠ 0 ∨ chi ≠ 0) :
    0 < scalarPotential M0 m0 mu lamPhi lamChi Phi chi := by
  by_cases hcase : |mu| * |Phi| ≤ m0 ^ 2
  · -- Case 1: |μ| |Φ| ≤ m_0², so the cubic term is dominated directly by (1/2) m_0² χ²!
    have hcub : -(mu / 2) * Phi * chi ^ 2 ≤ (1 / 2) * m0 ^ 2 * chi ^ 2 := by
      have habs : -(mu * Phi) ≤ |mu| * |Phi| := by
        calc -(mu * Phi) ≤ |mu * Phi| := neg_le_abs _
          _ = |mu| * |Phi| := abs_mul mu Phi
      have hchi2 : 0 ≤ chi ^ 2 := sq_nonneg chi
      nlinarith
    unfold scalarPotential
    rcases hne with hP | hC
    · have hP2 : 0 < M0 ^ 2 * Phi ^ 2 := mul_pos (sq_pos_of_pos hM0) (sq_pos_of_ne_zero hP)
      have hP4 : 0 ≤ (lamPhi / 24 : ℝ) * Phi ^ 4 := by positivity
      have hC4 : 0 ≤ (lamChi / 24 : ℝ) * chi ^ 4 := by positivity
      linarith
    · have hC4 : 0 < (lamChi / 24 : ℝ) * chi ^ 4 := mul_pos (by positivity) (by positivity)
      have hP2 : 0 ≤ (1 / 2 : ℝ) * M0 ^ 2 * Phi ^ 2 := by positivity
      have hP4 : 0 ≤ (lamPhi / 24 : ℝ) * Phi ^ 4 := by positivity
      linarith
  · -- Case 2: |μ| |Φ| > m_0²; complete square in χ² retaining m_0²:
    push Not at hcase
    -- Identity:
    -- (lamChi/24) χ⁴ + (1/2)(m_0² - |μ||Φ|) χ²
    --   = (lamChi/24) (χ² - (6/lamChi)(|μ||Φ| - m_0²))² - (3/(2 lamChi)) (|μ||Φ| - m_0²)²
    have hV_ge :
        scalarPotential M0 m0 mu lamPhi lamChi Phi chi ≥
          (1 / 2 : ℝ) * M0 ^ 2 * Phi ^ 2
          + (lamPhi / 24 : ℝ) * Phi ^ 4
          - (3 / (2 * lamChi)) * (|mu| * |Phi| - m0 ^ 2) ^ 2 := by
      unfold scalarPotential
      have hcub : (mu / 2 : ℝ) * Phi * chi ^ 2 ≥ -((|mu| * |Phi|) / 2) * chi ^ 2 := by
        have habs : -(|mu| * |Phi|) ≤ mu * Phi := by
          rw [← abs_mul]
          exact neg_abs_le (mu * Phi)
        have hchi2 : 0 ≤ chi ^ 2 := sq_nonneg chi
        nlinarith
      have hsq_chi :
          (lamChi / 24 : ℝ) * chi ^ 4
          + (1 / 2 : ℝ) * (m0 ^ 2 - |mu| * |Phi|) * chi ^ 2
          + (3 / (2 * lamChi)) * (|mu| * |Phi| - m0 ^ 2) ^ 2
          = (lamChi / 24 : ℝ) * (chi ^ 2 - (6 / lamChi) * (|mu| * |Phi| - m0 ^ 2)) ^ 2 := by
        field_simp [ne_of_gt hChi]
        ring
      have hsq_nonneg :
          0 ≤ (lamChi / 24 : ℝ) * (chi ^ 2 - (6 / lamChi) * (|mu| * |Phi| - m0 ^ 2)) ^ 2 := by
        positivity
      linarith
    -- Since |μ||Φ| > m_0² > 0:
    -- (3/lamChi) |μ||Φ| m_0² - (3/(2 lamChi)) m_0⁴ > (3/(2 lamChi)) m_0⁴
    have hlin : (3 / (2 * lamChi)) * m0 ^ 4 <
        (3 / lamChi) * (|mu| * |Phi|) * m0 ^ 2 - (3 / (2 * lamChi)) * m0 ^ 4 := by
      have hm2 : 0 < m0 ^ 2 := sq_pos_of_pos hm0
      have h1 : 0 < (3 / lamChi) * m0 ^ 2 := by positivity
      have hlt : (3 / lamChi) * m0 ^ 2 * m0 ^ 2 < (3 / lamChi) * m0 ^ 2 * (|mu| * |Phi|) :=
        mul_lt_mul_of_pos_left hcase h1
      have hhalf : (3 / (2 * lamChi)) * m0 ^ 4 + (3 / (2 * lamChi)) * m0 ^ 4 =
          (3 / lamChi) * m0 ^ 2 * m0 ^ 2 := by ring
      have hcomm : (3 / lamChi) * m0 ^ 2 * (|mu| * |Phi|) =
          (3 / lamChi) * (|mu| * |Phi|) * m0 ^ 2 := by ring
      linarith
    have hexpand :
        (1 / 2 : ℝ) * M0 ^ 2 * Phi ^ 2
        + (lamPhi / 24 : ℝ) * Phi ^ 4
        - (3 / (2 * lamChi)) * (|mu| * |Phi| - m0 ^ 2) ^ 2
        = (lamPhi / 24 : ℝ) * (Phi ^ 2 - (6 / lamPhi) * (3 * mu ^ 2 / lamChi - M0 ^ 2)) ^ 2
          - (3 / (2 * lamPhi)) * (3 * mu ^ 2 / lamChi - M0 ^ 2) ^ 2
          + ((3 / lamChi) * (|mu| * |Phi|) * m0 ^ 2 - (3 / (2 * lamChi)) * m0 ^ 4) := by
      have hsq_abs : (|mu| * |Phi|) ^ 2 = mu ^ 2 * Phi ^ 2 := by
        rw [mul_pow, sq_abs, sq_abs]
      calc
        (1 / 2 : ℝ) * M0 ^ 2 * Phi ^ 2 + (lamPhi / 24 : ℝ) * Phi ^ 4
            - (3 / (2 * lamChi)) * (|mu| * |Phi| - m0 ^ 2) ^ 2
          = (1 / 2 : ℝ) * M0 ^ 2 * Phi ^ 2 + (lamPhi / 24 : ℝ) * Phi ^ 4
            - (3 / (2 * lamChi)) * (mu ^ 2 * Phi ^ 2 - 2 * (|mu| * |Phi|) * m0 ^ 2 + m0 ^ 4) := by
              rw [sub_sq, hsq_abs]; ring
        _ = (lamPhi / 24 : ℝ) * (Phi ^ 2 - (6 / lamPhi) * (3 * mu ^ 2 / lamChi - M0 ^ 2)) ^ 2
            - (3 / (2 * lamPhi)) * (3 * mu ^ 2 / lamChi - M0 ^ 2) ^ 2
            + ((3 / lamChi) * (|mu| * |Phi|) * m0 ^ 2 - (3 / (2 * lamChi)) * m0 ^ 4) := by
              field_simp [ne_of_gt hPhi, ne_of_gt hChi]
              ring
    have hbound :
        (3 / (2 * lamPhi)) * (3 * mu ^ 2 / lamChi - M0 ^ 2) ^ 2 ≤ (3 / (2 * lamChi)) * m0 ^ 4 := by
      have hden : 0 < 2 * lamPhi * lamChi ^ 2 := by positivity
      have hrewrite :
          (3 / (2 * lamPhi)) * (3 * mu ^ 2 / lamChi - M0 ^ 2) ^ 2
          = 3 * (3 * mu ^ 2 - lamChi * M0 ^ 2) ^ 2 / (2 * lamPhi * lamChi ^ 2) := by
        field_simp [ne_of_gt hPhi, ne_of_gt hChi]
      have hrewrite2 :
          (3 / (2 * lamChi)) * m0 ^ 4
          = 3 * (lamPhi * lamChi * m0 ^ 4) / (2 * lamPhi * lamChi ^ 2) := by
        field_simp [ne_of_gt hPhi, ne_of_gt hChi]
      rw [hrewrite, hrewrite2]
      exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hden)
    have hsqP : 0 ≤ (lamPhi / 24 : ℝ) * (Phi ^ 2 - (6 / lamPhi) * (3 * mu ^ 2 / lamChi - M0 ^ 2)) ^ 2 := by
      positivity
    linarith

/-- Sharpness of the global-minimum condition (Section 10.1): mere positivity λ_Φ > 0, λ_χ > 0
    (with M_0 > 2 m_0 > 0) guarantees boundedness below, but outside the stability bounds
    3 μ² ≤ λ_χ M_0² and (3 μ² - λ_χ M_0²)² ≤ λ_Φ λ_χ m_0⁴ the origin (0, 0) is only a
    metastable local minimum and a deeper negative-energy vacuum V(Φ, χ) < 0 = V(0, 0) exists. -/
theorem potential_false_vacuum_counterexample :
    ∃ M0 m0 mu lamPhi lamChi Phi chi : ℝ,
      0 < m0 ∧ 2 * m0 < M0 ∧ 0 < lamPhi ∧ 0 < lamChi ∧
      scalarPotential M0 m0 mu lamPhi lamChi Phi chi < scalarPotential M0 m0 mu lamPhi lamChi 0 0 := by
  refine ⟨3, 1, 10, 1, 1, -10, 10, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (try unfold scalarPotential) <;> norm_num

end GravityVerification.Potential
