import Mathlib.Basic.Real.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic

/-!
# Tier 1 Formal Verification: Diagonal Ghost-Freedom & Causality, General 4×4 Symmetric
# Operator-Norm Signature Bound, Off-Diagonal Degeneracy Threshold, and Causality Obstruction
(Revised Eqs. 10.1, 10.8, Section 10.2)

Formalizes and proves:
1. Diagonal sector (Section 10.2, Eq. 10.8):
   - Ghost-freedom & spatial positivity for ALL λ ≥ 0: g̃^{00} = -Z < 0, g̃^{ii} = Z_s > 0.
   - Causality equivalence for λ > 0: c_eff² ≤ 1 ↔ ε_s² ≤ ε_0².
   - Conformal limit: ε_s² = ε_0² → c_eff² = 1.
2. General 4×4 symmetric Δ_{μν}:
   - Symmetry / Hermiticity of M^{μν} = (η Δ η Δ η)^{μν} and g̃^{μν} = η^{μν} + λ M^{μν}.
   - Quadratic form bound: if ‖Δ‖_op ≤ C then |vᵀ M v| ≤ C² ‖v‖₂² for all v ∈ ℝ⁴.
   - Main Spectral Signature & Hyperbolicity Theorem:
     if Δ.IsSymm, λ ≥ 0, C ≥ 0, ‖Δ‖_op ≤ C, and λ C² < 1, then:
       (a) Ghost-freedom: g̃^{00} < 0,
       (b) Spatial positive-definiteness: ∀ v ≠ 0 with v 0 = 0, vᵀ g̃⁻¹ v > 0,
       (c) Exact Lorentzian (-,+,+,+) signature of the real eigenvalues of g̃⁻¹:
           EXACTLY 1 strictly negative eigenvalue and 3 strictly positive eigenvalues!
       (d) Non-degeneracy: det(g̃⁻¹) < 0.
3. Off-diagonal degeneracy / ghost-flip threshold (sharpness of λ ‖Δ‖_op² < 1):
   - Explicit pure off-diagonal Δ_{01} = Δ_{10} = v has exact operator norm |v|,
   - At λ v² = 1: det(g̃⁻¹) = 0 (exact rank collapse from 4 to 2),
   - For λ v² > 1: g̃^{00} > 0 (ghost in t) and g̃^{11} < 0 (time-space flip).
4. Adversarial causality counterexample inside λ ‖Δ‖_op² < 1:
   - For ANY λ > 0 and v ≠ 0 with λ v² < 1, the g-null covector k = ![-1, 0, 1, 0]
     obeys kᵀ η k = 0 yet kᵀ g̃⁻¹ k = λ v² > 0 (transverse superluminality).
-/

namespace GravityVerification.CausalityAndSpectrum

open Matrix

/-- 4×4 Minkowski metric η = diag(-1, 1, 1, 1) in (-,+,+,+) signature. -/
def eta : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.diagonal ![(-1 : ℝ), 1, 1, 1]

/-- Quadratic mismatch tensor M^{μν} = (η Δ η Δ η)^{μν} (Eq. 10.1 in a local inertial frame). -/
def M_tensor (D : Matrix (Fin 4) (Fin 4) ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  eta * D * eta * D * eta

/-- Effective inverse metric g̃^{μν} = η^{μν} + λ M^{μν} (Section 10.1–10.2). -/
def g_tilde_inv (lam : ℝ) (D : Matrix (Fin 4) (Fin 4) ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  eta + lam • M_tensor D

/-- Euclidean operator-norm bound ‖D‖_op ≤ C: ∀ v ∈ ℝ⁴, ∑_i (D v)_i² ≤ C² ∑_i v_i². -/
def OpNormBound (D : Matrix (Fin 4) (Fin 4) ℝ) (C : ℝ) : Prop :=
  0 ≤ C ∧ ∀ v : Fin 4 → ℝ, ∑ i : Fin 4, (D.mulVec v i) ^ 2 ≤ C ^ 2 * ∑ i : Fin 4, (v i) ^ 2

/-! ### Part 1: Static Spatially Isotropic Diagonal Sector (Eq. 10.8) -/

noncomputable def c_eff_sq (lam eps0 epss : ℝ) : ℝ :=
  (1 + lam * epss ^ 2) / (1 + lam * eps0 ^ 2)

/-- Diagonal ghost-freedom and spatial positivity for ALL λ ≥ 0. -/
theorem diag_ghost_freedom (lam eps0 epss : ℝ) (hlam : 0 ≤ lam) :
    let D : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![-eps0, epss, epss, epss]
    (g_tilde_inv lam D) 0 0 = -(1 + lam * eps0 ^ 2) ∧
    (g_tilde_inv lam D) 0 0 < 0 ∧
    (∀ i : Fin 4, i ≠ 0 → (g_tilde_inv lam D) i i = 1 + lam * epss ^ 2 ∧ 0 < (g_tilde_inv lam D) i i) := by
  have hZ : 0 < 1 + lam * eps0 ^ 2 := by nlinarith [sq_nonneg eps0]
  have hZs : 0 < 1 + lam * epss ^ 2 := by nlinarith [sq_nonneg epss]
  refine ⟨?_, ?_, ?_⟩
  · simp [g_tilde_inv, M_tensor, eta, -mul_eq_mul_left_iff]
    ring
  · have h0 : (g_tilde_inv lam (Matrix.diagonal ![-eps0, epss, epss, epss])) 0 0 =
        -(1 + lam * eps0 ^ 2) := by
      simp [g_tilde_inv, M_tensor, eta, -mul_eq_mul_left_iff]; ring
    linarith
  · intro i hi
    have hval : (g_tilde_inv lam (Matrix.diagonal ![-eps0, epss, epss, epss])) i i =
        1 + lam * epss ^ 2 := by
      fin_cases i
      · contradiction
      all_goals
        simp [g_tilde_inv, M_tensor, eta, -mul_eq_mul_left_iff]; ring
    exact ⟨hval, by linarith⟩

/-- Diagonal causality equivalence (Eq. 10.8): for λ > 0, c_eff² ≤ 1 ↔ ε_s² ≤ ε_0². -/
theorem diag_causality_iff (lam eps0 epss : ℝ) (hlam : 0 < lam) :
    c_eff_sq lam eps0 epss ≤ 1 ↔ epss ^ 2 ≤ eps0 ^ 2 := by
  unfold c_eff_sq
  have hZ : 0 < 1 + lam * eps0 ^ 2 := by nlinarith [sq_nonneg eps0]
  rw [div_le_one hZ]
  constructor <;> intro h <;> nlinarith

/-- Diagonal conformal limit: ε_s² = ε_0² and λ ≥ 0 implies c_eff² = 1 identically. -/
theorem diag_conformal_unit_speed (lam eps0 epss : ℝ) (hlam : 0 ≤ lam) (hconf : epss ^ 2 = eps0 ^ 2) :
    c_eff_sq lam eps0 epss = 1 := by
  unfold c_eff_sq
  rw [hconf]
  have hZ : 0 < 1 + lam * eps0 ^ 2 := by nlinarith [sq_nonneg eps0]
  exact div_self (ne_of_gt hZ)

/-! ### Part 2: General 4×4 Symmetric Δ_{μν} and Operator-Norm Signature Bound -/

theorem eta_isSymm : eta.IsSymm := by
  unfold eta
  exact Matrix.isSymm_diagonal _

theorem eta_mul_eta : eta * eta = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [eta, Matrix.mul_apply, Fin.sum_univ_four]

theorem M_tensor_isHermitian {D : Matrix (Fin 4) (Fin 4) ℝ} (hD : D.IsSymm) :
    (M_tensor D).IsHermitian := by
  rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
  unfold M_tensor
  simp [Matrix.transpose_mul, eta_isSymm.eq, hD.eq, Matrix.mul_assoc]

theorem g_tilde_inv_isHermitian (lam : ℝ) {D : Matrix (Fin 4) (Fin 4) ℝ} (hD : D.IsSymm) :
    (g_tilde_inv lam D).IsHermitian := by
  rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
  unfold g_tilde_inv
  have hM : (M_tensor D)ᵀ = M_tensor D := by
    have := M_tensor_isHermitian hD
    rwa [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial] at this
  simp [Matrix.transpose_add, Matrix.transpose_smul, eta_isSymm.eq, hM]

/-- Exact quadratic-form representation: vᵀ M v = uᵀ η u where u = D (η v). -/
theorem M_tensor_quad_eq {D : Matrix (Fin 4) (Fin 4) ℝ} (hD : D.IsSymm) (v : Fin 4 → ℝ) :
    dotProduct v ((M_tensor D).mulVec v) =
      dotProduct (D.mulVec (eta.mulVec v)) (eta.mulVec (D.mulVec (eta.mulVec v))) := by
  unfold M_tensor
  calc
    dotProduct v ((eta * D * eta * D * eta).mulVec v)
      = dotProduct v (eta.mulVec (D.mulVec (eta.mulVec (D.mulVec (eta.mulVec v))))) := by
          simp [Matrix.mulVec_mulVec, Matrix.mul_assoc]
    _ = dotProduct (etaᵀ.mulVec v) (D.mulVec (eta.mulVec (D.mulVec (eta.mulVec v)))) := by
          rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    _ = dotProduct (eta.mulVec v) (D.mulVec (eta.mulVec (D.mulVec (eta.mulVec v)))) := by
          rw [eta_isSymm.eq]
    _ = dotProduct (Dᵀ.mulVec (eta.mulVec v)) (eta.mulVec (D.mulVec (eta.mulVec v))) := by
          rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    _ = dotProduct (D.mulVec (eta.mulVec v)) (eta.mulVec (D.mulVec (eta.mulVec v))) := by
          rw [hD.eq]

/-- Euclidean quadratic-form bound: if Δ is symmetric with ‖Δ‖_op ≤ C, then
    |vᵀ M v| ≤ C² ∑_i v_i² for every v ∈ ℝ⁴. -/
theorem M_tensor_quad_bound {D : Matrix (Fin 4) (Fin 4) ℝ} {C : ℝ}
    (hD : D.IsSymm) (hC : OpNormBound D C) (v : Fin 4 → ℝ) :
    |dotProduct v ((M_tensor D).mulVec v)| ≤ C ^ 2 * ∑ i : Fin 4, (v i) ^ 2 := by
  rw [M_tensor_quad_eq hD]
  set u : Fin 4 → ℝ := D.mulVec (eta.mulVec v)
  have h1 : |dotProduct u (eta.mulVec u)| ≤ ∑ i : Fin 4, (u i) ^ 2 := by
    have hdot : dotProduct u (eta.mulVec u) =
        -(u 0) ^ 2 + (u 1) ^ 2 + (u 2) ^ 2 + (u 3) ^ 2 := by
      simp [dotProduct, eta, Matrix.mulVec_diagonal, Fin.sum_univ_four]
      ring
    have hsum : ∑ i : Fin 4, (u i) ^ 2 = (u 0) ^ 2 + (u 1) ^ 2 + (u 2) ^ 2 + (u 3) ^ 2 := by
      simp [Fin.sum_univ_four]
    rw [hdot, hsum, abs_le]
    constructor <;> nlinarith [sq_nonneg (u 0), sq_nonneg (u 1), sq_nonneg (u 2), sq_nonneg (u 3)]
  have h2 : ∑ i : Fin 4, (u i) ^ 2 ≤ C ^ 2 * ∑ i : Fin 4, (eta.mulVec v i) ^ 2 :=
    hC.2 (eta.mulVec v)
  have h3 : ∑ i : Fin 4, (eta.mulVec v i) ^ 2 = ∑ i : Fin 4, (v i) ^ 2 := by
    simp [eta, Matrix.mulVec_diagonal, Fin.sum_univ_four]
  rw [h3] at h2
  linarith

/-- Ghost-freedom and spatial positive-definiteness under λ ‖Δ‖_op² < 1:
    (a) g̃^{00} < 0,
    (b) for every nonzero spatial vector v (v 0 = 0), vᵀ g̃⁻¹ v > 0. -/
theorem op_norm_bound_ghost_free_and_spatial_pd
    {D : Matrix (Fin 4) (Fin 4) ℝ} {lam C : ℝ}
    (hD : D.IsSymm) (hlam : 0 ≤ lam) (hC : OpNormBound D C) (hbound : lam * C ^ 2 < 1) :
    (g_tilde_inv lam D) 0 0 < 0 ∧
    (∀ v : Fin 4 → ℝ, v 0 = 0 → v ≠ 0 → 0 < dotProduct v ((g_tilde_inv lam D).mulVec v)) := by
  constructor
  · -- Evaluate on e0 = ![1, 0, 0, 0]
    let e0 : Fin 4 → ℝ := ![1, 0, 0, 0]
    have he0_quad : dotProduct e0 ((g_tilde_inv lam D).mulVec e0) = (g_tilde_inv lam D) 0 0 := by
      simp [e0, dotProduct, Matrix.mulVec, Fin.sum_univ_four]
    have he0_eta : dotProduct e0 (eta.mulVec e0) = -1 := by
      simp [e0, dotProduct, eta, Matrix.mulVec_diagonal, Fin.sum_univ_four]
    have he0_norm : ∑ i : Fin 4, (e0 i) ^ 2 = 1 := by
      simp [e0, Fin.sum_univ_four]
    have hM := M_tensor_quad_bound hD hC e0
    rw [he0_norm, mul_one] at hM
    have hM_le : dotProduct e0 ((M_tensor D).mulVec e0) ≤ C ^ 2 := (abs_le.mp hM).2
    have hsplit : dotProduct e0 ((g_tilde_inv lam D).mulVec e0) =
        dotProduct e0 (eta.mulVec e0) + lam * dotProduct e0 ((M_tensor D).mulVec e0) := by
      unfold g_tilde_inv
      simp [Matrix.add_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul]
    rw [← he0_quad, hsplit, he0_eta]
    nlinarith
  · intro v hv0 hvne
    have hv_norm_pos : 0 < ∑ i : Fin 4, (v i) ^ 2 := by
      have hne_exists : ∃ i : Fin 4, v i ≠ 0 := by
        by_contra hall
        push Not at hall
        exact hvne (funext hall)
      rcases hne_exists with ⟨i0, hi0⟩
      exact Finset.sum_pos' (fun i _ => sq_nonneg (v i)) ⟨i0, Finset.mem_univ i0, sq_pos_of_ne_zero hi0⟩
    have hv_eta : dotProduct v (eta.mulVec v) = ∑ i : Fin 4, (v i) ^ 2 := by
      simp [dotProduct, eta, Matrix.mulVec_diagonal, Fin.sum_univ_four, hv0]
      ring
    have hM := M_tensor_quad_bound hD hC v
    have hM_ge : -(C ^ 2 * ∑ i : Fin 4, (v i) ^ 2) ≤ dotProduct v ((M_tensor D).mulVec v) :=
      (abs_le.mp hM).1
    have hsplit : dotProduct v ((g_tilde_inv lam D).mulVec v) =
        dotProduct v (eta.mulVec v) + lam * dotProduct v ((M_tensor D).mulVec v) := by
      unfold g_tilde_inv
      simp [Matrix.add_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul]
    rw [hsplit, hv_eta]
    have : lam * (-(C ^ 2 * ∑ i : Fin 4, (v i) ^ 2)) ≤ lam * dotProduct v ((M_tensor D).mulVec v) :=
      mul_le_mul_of_nonneg_left hM_ge hlam
    nlinarith

/-- Main Spectral Signature Theorem (Section 10.2):
    For any real symmetric 4×4 mismatch tensor Δ with λ ≥ 0 and λ ‖Δ‖_op² < 1,
    the real symmetric effective inverse metric G = η + λ M has EXACT Lorentzian
    signature (-,+,+,+):
      - Exactly 1 strictly negative eigenvalue,
      - Exactly 3 strictly positive eigenvalues,
      - Strictly negative determinant det(G) < 0 (non-degenerate). -/
theorem op_norm_bound_preserves_lorentzian_signature
    {D : Matrix (Fin 4) (Fin 4) ℝ} {lam C : ℝ}
    (hD : D.IsSymm) (hlam : 0 ≤ lam) (hC : OpNormBound D C) (hbound : lam * C ^ 2 < 1) :
    let hG : (g_tilde_inv lam D).IsHermitian := g_tilde_inv_isHermitian lam hD
    (Finset.univ.filter (fun i : Fin 4 => hG.eigenvalues i < 0)).card = 1 ∧
    (Finset.univ.filter (fun i : Fin 4 => 0 < hG.eigenvalues i)).card = 3 ∧
    (g_tilde_inv lam D).det < 0 := by
  intro hG
  have ⟨hG00, hspatial⟩ := op_norm_bound_ghost_free_and_spatial_pd hD hlam hC hbound
  -- Helper: orthonormal eigenvector basis properties
  let u : Fin 4 → (Fin 4 → ℝ) := fun i => (hG.eigenvectorBasis i).ofLp
  have hu_eig : ∀ i : Fin 4, (g_tilde_inv lam D).mulVec (u i) = (hG.eigenvalues i) • u i := by
    intro i
    exact hG.mulVec_eigenvectorBasis i
  have hu_dot : ∀ i j : Fin 4, dotProduct (u i) (u j) = if i = j then 1 else 0 := by
    intro i j
    have horth := hG.eigenvectorBasis.orthonormal
    have hinner : @inner ℝ _ _ (hG.eigenvectorBasis i) (hG.eigenvectorBasis j) =
        if i = j then 1 else 0 := by
      by_cases hij : i = j
      · subst hij
        simp [inner_self_eq_norm_sq_to_K, horth.1 i]
      · simp [hij, horth.2 hij]
    rw [← hinner, EuclideanSpace.inner_eq_star_dotProduct]
    simp [u, dotProduct_comm]
  -- Step 1: At most ONE eigenvalue can be ≤ 0 (by spatial positive-definiteness on {v | v 0 = 0})!
  have hat_most_one : ∀ i j : Fin 4,
      hG.eigenvalues i ≤ 0 → hG.eigenvalues j ≤ 0 → i = j := by
    intro i j hi hj
    by_contra hij
    -- Construct a nonzero spatial linear combination w = (u j 0) • u i - (u i 0) • u j
    -- (or simply u i if u i 0 = 0, u j if u j 0 = 0!)
    by_cases hui0 : u i 0 = 0
    · have hne : u i ≠ 0 := by
        intro h0
        have := hu_dot i i
        simp [h0] at this
      have hpos := hspatial (u i) hui0 hne
      rw [hu_eig i, dotProduct_smul, hu_dot i i] at hpos
      simp at hpos
      linarith
    · -- Since u i 0 ≠ 0, w = (u j 0) • u i - (u i 0) • u j is nonzero and has w 0 = 0!
      let a : ℝ := u j 0
      let b : ℝ := -(u i 0)
      let w : Fin 4 → ℝ := a • u i + b • u j
      have hw0 : w 0 = 0 := by
        simp [w, a, b]
        ring
      have hdot_ww : dotProduct w w = a ^ 2 + b ^ 2 := by
        simp only [w, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul]
        rw [hu_dot i i, hu_dot j j, hu_dot i j, hu_dot j i]
        simp [hij, Ne.symm hij]
        ring
      have hwne : w ≠ 0 := by
        intro h0
        have hsum0 : a ^ 2 + b ^ 2 = 0 := by
          rw [← hdot_ww, h0]
          simp
        have hb2 : 0 < b ^ 2 := sq_pos_of_ne_zero (neg_ne_zero.mpr hui0)
        nlinarith [sq_nonneg a]
      have hpos := hspatial w hw0 hwne
      have hquad : dotProduct w ((g_tilde_inv lam D).mulVec w) =
          a ^ 2 * hG.eigenvalues i + b ^ 2 * hG.eigenvalues j := by
        have hGw : (g_tilde_inv lam D).mulVec w =
            (a * hG.eigenvalues i) • u i + (b * hG.eigenvalues j) • u j := by
          simp only [w, Matrix.mulVec_add, Matrix.mulVec_smul, hu_eig, smul_smul]
        rw [hGw]
        simp only [w, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul]
        rw [hu_dot i i, hu_dot j j, hu_dot i j, hu_dot j i]
        simp [hij, Ne.symm hij]
        ring
      rw [hquad] at hpos
      nlinarith [sq_nonneg a, sq_nonneg b]
  -- Step 2: At least ONE eigenvalue is strictly negative (from g̃^{00} < 0)!
  have hexists_neg : ∃ i : Fin 4, hG.eigenvalues i < 0 := by
    by_contra hall
    push Not at hall
    -- Expand e0 in the orthonormal eigenvector basis: e0 = ∑_i c_i • u_i, so e0ᵀ G e0 = ∑_i c_i² λ_i ≥ 0!
    let e0E : EuclideanSpace ℝ (Fin 4) := WithLp.toLp 2 (![1, 0, 0, 0] : Fin 4 → ℝ)
    let c : Fin 4 → ℝ := fun i => hG.eigenvectorBasis.repr e0E i
    have he0_eq : (![1, 0, 0, 0] : Fin 4 → ℝ) = ∑ i : Fin 4, c i • u i := by
      have hsum := hG.eigenvectorBasis.sum_repr e0E
      ext k
      have hk := congr_fun (congr_arg WithLp.ofLp hsum) k
      simpa [e0E, c, u] using hk.symm
    have hGe0 : (g_tilde_inv lam D).mulVec (![1, 0, 0, 0]) =
        ∑ i : Fin 4, (c i * hG.eigenvalues i) • u i := by
      rw [he0_eq, Matrix.mulVec_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Matrix.mulVec_smul, hu_eig i, smul_smul]
    have hquad_nonneg : 0 ≤ dotProduct (![1, 0, 0, 0]) ((g_tilde_inv lam D).mulVec (![1, 0, 0, 0])) := by
      rw [hGe0, he0_eq]
      have hsum_dot :
          dotProduct (∑ i : Fin 4, c i • u i) (∑ j : Fin 4, (c j * hG.eigenvalues j) • u j) =
            ∑ i : Fin 4, ∑ j : Fin 4, dotProduct (c i • u i) ((c j * hG.eigenvalues j) • u j) := by
        simp only [dotProduct, Finset.sum_apply]
        calc
          ∑ k : Fin 4, (∑ i : Fin 4, (c i • u i) k) * (∑ j : Fin 4, ((c j * hG.eigenvalues j) • u j) k)
            = ∑ k : Fin 4, ∑ i : Fin 4, (c i • u i) k * (∑ j : Fin 4, ((c j * hG.eigenvalues j) • u j) k) := by
                refine Finset.sum_congr rfl fun k _ => Finset.sum_mul ..
          _ = ∑ i : Fin 4, ∑ k : Fin 4, (c i • u i) k * (∑ j : Fin 4, ((c j * hG.eigenvalues j) • u j) k) :=
                Finset.sum_comm
          _ = ∑ i : Fin 4, ∑ k : Fin 4, ∑ j : Fin 4, (c i • u i) k * ((c j * hG.eigenvalues j) • u j) k := by
                refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => Finset.mul_sum ..
          _ = ∑ i : Fin 4, ∑ j : Fin 4, ∑ k : Fin 4, (c i • u i) k * ((c j * hG.eigenvalues j) • u j) k := by
                refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
      rw [hsum_dot]
      refine Finset.sum_nonneg fun i _ => ?_
      have hterm : ∑ j : Fin 4, dotProduct (c i • u i) ((c j * hG.eigenvalues j) • u j) =
          (c i) ^ 2 * hG.eigenvalues i := by
        have hstep : ∀ j : Fin 4,
            dotProduct (c i • u i) ((c j * hG.eigenvalues j) • u j) =
              if i = j then (c i) ^ 2 * hG.eigenvalues i else 0 := by
          intro j
          rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, hu_dot i j]
          by_cases hij : i = j
          · subst hij; simp; ring
          · simp [hij]
        simp_rw [hstep]
        simp
      rw [hterm]
      exact mul_nonneg (sq_nonneg (c i)) (hall i)
    have hquad_eq : dotProduct (![1, 0, 0, 0]) ((g_tilde_inv lam D).mulVec (![1, 0, 0, 0])) =
        (g_tilde_inv lam D) 0 0 := by
      simp [dotProduct, Matrix.mulVec, Fin.sum_univ_four]
    linarith
  -- Step 3: Conclude exact cardinalities (1 negative, 3 positive) and det < 0!
  rcases hexists_neg with ⟨i0, hi0⟩
  have hneg_eq : Finset.univ.filter (fun i : Fin 4 => hG.eigenvalues i < 0) = {i0} := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
    constructor
    · intro hi
      exact hat_most_one i i0 (le_of_lt hi) (le_of_lt hi0)
    · rintro rfl
      exact hi0
  have hpos_eq : Finset.univ.filter (fun i : Fin 4 => 0 < hG.eigenvalues i) = Finset.univ.erase i0 := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase, and_true]
    constructor
    · intro hpos hEq
      subst hEq
      linarith
    · intro hne
      by_contra hle
      push Not at hle
      exact hne (hat_most_one i i0 hle (le_of_lt hi0))
  have hcard_neg : (Finset.univ.filter (fun i : Fin 4 => hG.eigenvalues i < 0)).card = 1 := by
    rw [hneg_eq, Finset.card_singleton]
  have hcard_pos : (Finset.univ.filter (fun i : Fin 4 => 0 < hG.eigenvalues i)).card = 3 := by
    rw [hpos_eq, Finset.card_erase_of_mem (Finset.mem_univ i0)]
    simp
  have hdet_neg : (g_tilde_inv lam D).det < 0 := by
    have hdet_eq : (g_tilde_inv lam D).det = ∏ i : Fin 4, hG.eigenvalues i := by
      simpa using hG.det_eq_prod_eigenvalues
    rw [hdet_eq]
    rw [← Finset.mul_prod_erase Finset.univ hG.eigenvalues (Finset.mem_univ i0)]
    have hprod_pos : 0 < ∏ i ∈ Finset.univ.erase i0, hG.eigenvalues i := by
      refine Finset.prod_pos fun i hi => ?_
      have hi_mem : i ∈ Finset.univ.filter (fun j : Fin 4 => 0 < hG.eigenvalues j) := by
        rw [hpos_eq]; exact hi
      exact (Finset.mem_filter.mp hi_mem).2
    exact mul_neg_of_neg_of_pos hi0 hprod_pos
  exact ⟨hcard_neg, hcard_pos, hdet_neg⟩

/-! ### Part 3: Off-Diagonal Degeneracy Threshold & Adversarial Causality Counterexample -/

/-- Pure off-diagonal symmetric mismatch tensor Δ_{01} = Δ_{10} = v (all other entries 0). -/
def Delta_off (v : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of ![![0, v, 0, 0], ![v, 0, 0, 0], ![0, 0, 0, 0], ![0, 0, 0, 0]]

theorem Delta_off_isSymm (v : ℝ) : (Delta_off v).IsSymm := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Delta_off]

/-- Exact Euclidean operator norm of Delta_off v is |v| (both upper bound and saturation). -/
theorem Delta_off_opNorm (v : ℝ) :
    OpNormBound (Delta_off v) |v| ∧
    ∃ w : Fin 4 → ℝ, w ≠ 0 ∧ ∑ i : Fin 4, ((Delta_off v).mulVec w i) ^ 2 = |v| ^ 2 * ∑ i : Fin 4, (w i) ^ 2 := by
  constructor
  · refine ⟨abs_nonneg v, fun w => ?_⟩
    have hmv0 : (Delta_off v).mulVec w 0 = v * w 1 := by
      simp [Delta_off, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
    have hmv1 : (Delta_off v).mulVec w 1 = v * w 0 := by
      simp [Delta_off, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
    have hmv2 : (Delta_off v).mulVec w 2 = 0 := by
      simp [Delta_off, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
    have hmv3 : (Delta_off v).mulVec w 3 = 0 := by
      simp [Delta_off, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
    rw [Fin.sum_univ_four, Fin.sum_univ_four, hmv0, hmv1, hmv2, hmv3, sq_abs]
    nlinarith [sq_nonneg v, sq_nonneg (w 2), sq_nonneg (w 3)]
  · refine ⟨![1, 0, 0, 0], ?_, ?_⟩
    · intro h
      have h0 := congr_fun h 0
      norm_num at h0
    · have hmv0 : (Delta_off v).mulVec ![1, 0, 0, 0] 0 = 0 := by
        simp [Delta_off, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
      have hmv1 : (Delta_off v).mulVec ![1, 0, 0, 0] 1 = v := by
        simp [Delta_off, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
      have hmv2 : (Delta_off v).mulVec ![1, 0, 0, 0] 2 = 0 := by
        simp [Delta_off, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
      have hmv3 : (Delta_off v).mulVec ![1, 0, 0, 0] 3 = 0 := by
        simp [Delta_off, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
      rw [Fin.sum_univ_four, Fin.sum_univ_four, hmv0, hmv1, hmv2, hmv3, sq_abs]
      norm_num

/-- Exact effective inverse metric for Delta_off v:
    g̃⁻¹ = diag(-(1 - λ v²), 1 - λ v², 1, 1). -/
theorem g_tilde_inv_Delta_off (lam v : ℝ) :
    g_tilde_inv lam (Delta_off v) = Matrix.diagonal ![-(1 - lam * v ^ 2), 1 - lam * v ^ 2, 1, 1] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [g_tilde_inv, M_tensor, eta, Delta_off, Matrix.mul_apply, Fin.sum_univ_four, -mul_eq_mul_left_iff] <;> ring

/-- Sharpness of the threshold λ ‖Δ‖_op² = 1:
    (a) At λ v² = 1, det(g̃⁻¹) = 0 (exact degeneracy / rank collapse).
    (b) For λ v² > 1, g̃^{00} > 0 (ghost in t-foliation) and g̃^{11} < 0 (time-space flip). -/
theorem off_diagonal_threshold_degeneracy_and_flip (lam v : ℝ) :
    (lam * v ^ 2 = 1 → (g_tilde_inv lam (Delta_off v)).det = 0) ∧
    (1 < lam * v ^ 2 → (g_tilde_inv lam (Delta_off v)) 0 0 > 0 ∧ (g_tilde_inv lam (Delta_off v)) 1 1 < 0) := by
  rw [g_tilde_inv_Delta_off]
  constructor
  · intro h1
    rw [Matrix.det_diagonal]
    simp [Fin.prod_univ_four, h1]
  · intro hgt
    simp only [Matrix.diagonal_apply_eq, Matrix.cons_val_zero, Matrix.cons_val_one]
    constructor <;> linarith

/-- Adversarial Causality Counterexample INSIDE λ ‖Δ‖_op² < 1:
    For ANY λ > 0 and ANY nonzero v with λ v² < 1 (arbitrarily small!),
    the g-null covector k = ![-1, 0, 1, 0] obeys kᵀ η k = 0 yet
    kᵀ g̃⁻¹ k = +λ v² > 0 (strictly superluminal transverse wave propagation!). -/
theorem off_diagonal_superluminal_inside_bound (lam v : ℝ)
    (hlam : 0 < lam) (hv : v ≠ 0) (hbound : lam * v ^ 2 < 1) :
    let k : Fin 4 → ℝ := ![-1, 0, 1, 0]
    OpNormBound (Delta_off v) |v| ∧
    lam * |v| ^ 2 < 1 ∧
    dotProduct k (eta.mulVec k) = 0 ∧
    0 < dotProduct k ((g_tilde_inv lam (Delta_off v)).mulVec k) := by
  refine ⟨(Delta_off_opNorm v).1, ?_, ?_, ?_⟩
  · simpa [sq_abs] using hbound
  · simp [dotProduct, eta, Matrix.mulVec_diagonal, Fin.sum_univ_four]
  · rw [g_tilde_inv_Delta_off]
    simp [dotProduct, Matrix.mulVec_diagonal, Fin.sum_univ_four]
    exact mul_pos hlam (sq_pos_of_ne_zero hv)

/-- General light-cone inclusion criterion (Section 10.2):
    for any λ > 0 and any g-null covector k (kᵀ η k = 0),
    the effective light cone contains no superluminal ray along k
    (kᵀ g̃⁻¹ k ≤ 0) if and only if kᵀ M k ≤ 0. -/
theorem g_tilde_null_cone_iff
    (lam : ℝ) (D : Matrix (Fin 4) (Fin 4) ℝ) (k : Fin 4 → ℝ)
    (hlam : 0 < lam) (hnull : dotProduct k (eta.mulVec k) = 0) :
    dotProduct k ((g_tilde_inv lam D).mulVec k) ≤ 0 ↔
      dotProduct k ((M_tensor D).mulVec k) ≤ 0 := by
  have hsplit : dotProduct k ((g_tilde_inv lam D).mulVec k) =
      lam * dotProduct k ((M_tensor D).mulVec k) := by
    unfold g_tilde_inv
    simp [Matrix.add_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul, hnull]
  rw [hsplit]
  constructor <;> intro h <;> nlinarith

/-- Diagonal-gap stabilization of off-diagonal mismatch (Section 10.2):
    for Δ = diag(-ε_0, ε_s, ε_s, ε_s) + Δ_off(v) with λ > 0, the transverse g-null
    covector k = ![-1, 0, 1, 0] obeys kᵀ M k = v² - (ε_0² - ε_s²), so transverse
    subluminality holds iff the diagonal gap satisfies v² ≤ ε_0² - ε_s². -/
theorem diag_plus_off_transverse_causality_iff (lam eps0 epss v : ℝ) (hlam : 0 < lam) :
    let D : Matrix (Fin 4) (Fin 4) ℝ :=
      Matrix.diagonal ![-eps0, epss, epss, epss] + Delta_off v
    let k : Fin 4 → ℝ := ![-1, 0, 1, 0]
    dotProduct k (eta.mulVec k) = 0 ∧
    dotProduct k ((M_tensor D).mulVec k) = v ^ 2 - (eps0 ^ 2 - epss ^ 2) ∧
    (dotProduct k ((g_tilde_inv lam D).mulVec k) ≤ 0 ↔ v ^ 2 ≤ eps0 ^ 2 - epss ^ 2) := by
  intro D k
  have hD : D.IsSymm := (Matrix.isSymm_diagonal _).add (Delta_off_isSymm v)
  have hnull : dotProduct k (eta.mulVec k) = 0 := by
    simp [k, dotProduct, eta, Matrix.mulVec_diagonal, Fin.sum_univ_four]
  have hetak : eta.mulVec k = ![1, 0, 1, 0] := by
    ext i; fin_cases i <;> simp [k, eta, Matrix.mulVec_diagonal]
  have hDetak : D.mulVec (eta.mulVec k) = ![-eps0, v, epss, 0] := by
    rw [hetak]
    ext i
    fin_cases i <;>
      simp [D, Delta_off, Matrix.add_mulVec, Matrix.mulVec_diagonal, Matrix.mulVec, dotProduct,
        Fin.sum_univ_four]
  have hM : dotProduct k ((M_tensor D).mulVec k) = v ^ 2 - (eps0 ^ 2 - epss ^ 2) := by
    rw [M_tensor_quad_eq hD, hDetak]
    simp [dotProduct, eta, Matrix.mulVec_diagonal, Fin.sum_univ_four]
    ring
  refine ⟨hnull, hM, ?_⟩
  rw [g_tilde_null_cone_iff lam D k hlam hnull, hM]
  constructor <;> intro h <;> linarith

end GravityVerification.CausalityAndSpectrum
