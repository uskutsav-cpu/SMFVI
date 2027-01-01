/-!
# Three-Tier Identifiability Hierarchy Separation Theorems

Core Lean 4.15 (zero imports, zero `sorry`, zero warnings, standard axioms only).

Formally proves strict separation between the three tiers of spatial multi-omics
identifiability and certification:
  - Tier 1 (Decoder Gauge Identifiability): Reference-bank centering (C2-NL) fixes a
    unique neutral readout relative to the chosen reference weights on supported pairs,
    but does NOT uniquely identify biological ground truth under alternative reference
    weights or off-support extrapolation.
  - Tier 2 (Measurement-Operator & Source-Feasibility Identifiability): Even a strictly
    gauge-fixed decoder (zero technical residual) cannot resolve missing measurement
    modes when `ker A ⊈ ker T_target`; and an operator-certified linear inverse is
    invalidated whenever observed source data `y` fails source feasibility
    `min_{‖x‖ ≤ R} ‖Ax - y‖ > ε`.
  - Tier 3 (External & Clinical Transfer): Passing both Tier 1 and Tier 2 on a source
    domain leaves external target-domain outcomes unconstrained under domain or
    endpoint shift.
-/

namespace SMFVI.HierarchySeparation

/-! ## Section 1: Self-Contained Weighted Reference Bank Primitives -/

/-- General non-additive decoder decomposition `F(z, h) = B(z) + T(z, h)`. -/
structure Decoder (Zb H : Type) where
  bio : Zb → Int
  tech : Zb → H → Int

/-- Observational prediction `F(z, h) = B(z) + T(z, h)`. -/
def Decoder.obs {Zb H : Type} (m : Decoder Zb H) (z : Zb) (h : H) : Int :=
  m.bio z + m.tech z h

/-- Weighted sum over a finite reference condition list. -/
def sumWeighted {H : Type} (w : H → Int) (f : H → Int) : List H → Int
  | [] => 0
  | h :: hs => w h * f h + sumWeighted w f hs

/-- Total reference mass `W_tot = ∑_{h ∈ H_ref} w(h)`. -/
def totalWeight {H : Type} (w : H → Int) : List H → Int
  | [] => 0
  | h :: hs => w h + totalWeight w hs

/-- Pointwise weighted C2-NL condition at biological state `z`. -/
def SatisfiesC2NL {Zb H : Type} (H_ref : List H) (w : H → Int)
    (m : Decoder Zb H) (z : Zb) : Prop :=
  sumWeighted w (m.tech z) H_ref = 0

/-- All reference weights are strictly positive on `H_ref`. -/
def AdmissibleWeights {H : Type} (H_ref : List H) (w : H → Int) : Prop :=
  (∀ h ∈ H_ref, 0 < w h) ∧ 0 < totalWeight w H_ref

theorem sumWeighted_add {H : Type} (w f g : H → Int) : ∀ xs : List H,
    sumWeighted w (fun h => f h + g h) xs = sumWeighted w f xs + sumWeighted w g xs
  | [] => by simp [sumWeighted]
  | h :: hs => by
    simp only [sumWeighted, sumWeighted_add w f g hs]
    have hmul : w h * (f h + g h) = w h * f h + w h * g h := Int.mul_add (w h) (f h) (g h)
    omega

theorem sumWeighted_const {H : Type} (w : H → Int) (c : Int) : ∀ xs : List H,
    sumWeighted w (fun _ => c) xs = totalWeight w xs * c
  | [] => by simp [sumWeighted, totalWeight]
  | h :: hs => by
    simp only [sumWeighted, totalWeight, sumWeighted_const w c hs]
    have hmul : (w h + totalWeight w hs) * c = w h * c + totalWeight w hs * c :=
      Int.add_mul (w h) (totalWeight w hs) c
    omega

/-! ## Section 2: Tier 1 ⇏ Biological Ground Truth (Reference Dependence & Extrapolation) -/

/-- **Theorem HS-1 (Reference-Weight Dependence of Tier 1 C2-NL Readouts):**
    Even for the EXACT SAME observational decoder `F(z, h)` on EVERY pair `(z, h)`
    (full product support, zero observational discrepancy), there exist two admissible
    positive reference weightings `w₁, w₂` and two distinct biological fields `B₁ ≠ B₂`
    such that BOTH decompositions satisfy exact pointwise C2-NL under their respective
    reference weights while generating identical observations everywhere.
    Thus Tier 1 uniqueness is strictly relative to the investigator's choice of reference bank. -/
theorem tier1_reference_weight_dependence :
    ∃ (H_ref : List Bool) (w₁ w₂ : Bool → Int) (m₁ m₂ : Decoder Int Bool),
      AdmissibleWeights H_ref w₁ ∧
      AdmissibleWeights H_ref w₂ ∧
      (∀ z h, m₁.obs z h = m₂.obs z h) ∧
      (∀ z, SatisfiesC2NL H_ref w₁ m₁ z) ∧
      (∀ z, SatisfiesC2NL H_ref w₂ m₂ z) ∧
      (∀ z, m₁.bio z ≠ m₂.bio z) := by
  let H_ref : List Bool := [false, true]
  let w₁ : Bool → Int := fun b => if b then 1 else 1
  let w₂ : Bool → Int := fun b => if b then 3 else 1
  -- Common observational map: F(z, false) = 2*z - 2, F(z, true) = 2*z + 2
  -- Under w₁ = (1, 1): B₁(z) = 2*z,      T₁(z, false) = -2, T₁(z, true) = +2
  -- Under w₂ = (1, 3): B₂(z) = 2*z + 1,  T₂(z, false) = -3, T₂(z, true) = +1
  let m₁ : Decoder Int Bool := ⟨fun z => 2 * z, fun _ b => if b then 2 else -2⟩
  let m₂ : Decoder Int Bool := ⟨fun z => 2 * z + 1, fun _ b => if b then 1 else -3⟩
  refine ⟨H_ref, w₁, w₂, m₁, m₂, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · constructor
    · intro h _
      cases h <;> simp [w₁]
    · simp [totalWeight, H_ref, w₁]
  · constructor
    · intro h _
      cases h <;> simp [w₂]
    · simp [totalWeight, H_ref, w₂]
  · intro z h
    cases h <;> simp [Decoder.obs, m₁, m₂] <;> omega
  · intro z
    simp [SatisfiesC2NL, sumWeighted, H_ref, w₁, m₁]
  · intro z
    simp [SatisfiesC2NL, sumWeighted, H_ref, w₂, m₂]
  · intro z
    simp [m₁, m₂]
    omega

/-- **Theorem HS-2 (Off-Support Extrapolation Non-Identifiability under Fixed Weights):**
    Even when the reference bank `H_ref` and admissible weights `w` are FIXED identically
    across both models, if observed data covers only a partial support `S(z, h)` (e.g.
    each biological state is observed in only one of two technical conditions), then for
    ANY prescribed biological discrepancy `Δ ≠ 0` there exist two decoders `m₁, m₂` that:
      1. Agree identically on EVERY supported observed pair `(z, h)` with `S(z, h)`,
      2. Both satisfy exact pointwise C2-NL under the SAME reference weights `w` at every `z`,
      3. Yet disagree on their biological readout by `Δ ≠ 0` at every state `z`. -/
theorem tier1_off_support_nonidentifiability (Δ : Int) (hΔ : Δ ≠ 0) :
    ∃ (H_ref : List Bool) (w : Bool → Int) (supported : Bool → Bool → Prop)
      (m₁ m₂ : Decoder Bool Bool),
      AdmissibleWeights H_ref w ∧
      (∀ z, ∃ h ∈ H_ref, supported z h) ∧
      (∀ z h, supported z h → m₁.obs z h = m₂.obs z h) ∧
      (∀ z, SatisfiesC2NL H_ref w m₁ z) ∧
      (∀ z, SatisfiesC2NL H_ref w m₂ z) ∧
      (∀ z, m₁.bio z ≠ m₂.bio z) := by
  let H_ref : List Bool := [false, true]
  let w : Bool → Int := fun _ => 1
  -- Confounded support: state `false` observed only in condition `false`;
  -- state `true` observed only in condition `true`.
  let supported : Bool → Bool → Prop := fun z h => z = h
  -- Both models match on supported pairs: F(false, false) = 0, F(true, true) = 0
  -- m₁ assigns B₁(z) = 0, T₁(z, h) = 0 everywhere
  -- m₂ assigns B₂(false) = Δ, T₂(false, false) = -Δ, T₂(false, true) = +Δ
  --            B₂(true)  = -Δ, T₂(true, false) = -Δ, T₂(true, true) = +Δ
  let m₁ : Decoder Bool Bool := ⟨fun _ => 0, fun _ _ => 0⟩
  let m₂ : Decoder Bool Bool :=
    ⟨fun z => if z then -Δ else Δ, fun _ h => if h then Δ else -Δ⟩
  refine ⟨H_ref, w, supported, m₁, m₂, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · constructor
    · intro _ _; simp [w]
    · simp [totalWeight, H_ref, w]
  · intro z
    cases z
    · exact ⟨false, by simp [H_ref], rfl⟩
    · exact ⟨true, by simp [H_ref], rfl⟩
  · intro z h hsup
    subst hsup
    cases z <;> simp [Decoder.obs, m₁, m₂] <;> omega
  · intro z
    simp [SatisfiesC2NL, sumWeighted, H_ref, w, m₁]
  · intro z
    simp [SatisfiesC2NL, sumWeighted, H_ref, w, m₂]
    omega
  · intro z
    cases z <;> simp [m₁, m₂] <;> omega

/-! ## Section 3: Tier 1 ⇏ Tier 2 (Gauge Fixing Does Not Cure Measurement Non-Identifiability) -/

/-- A strictly gauge-fixed decoder has identically zero technical residual (`T ≡ 0`),
    hence satisfies pointwise C2-NL for EVERY reference bank and weighting. -/
def StrictlyGaugeFixed {Obs H : Type} (m : Decoder Obs H) : Prop :=
  ∀ o h, m.tech o h = 0

theorem strictly_gauge_fixed_satisfies_all_c2nl
    {Obs H : Type} (m : Decoder Obs H) (hgf : StrictlyGaugeFixed m)
    (H_ref : List H) (w : H → Int) (o : Obs) :
    SatisfiesC2NL H_ref w m o := by
  unfold SatisfiesC2NL
  induction H_ref with
  | nil => rfl
  | cons h hs ih =>
    simp only [sumWeighted, hgf o h, Int.mul_zero, Int.zero_add]
    exact ih

/-- **Theorem HS-3 (Tier 1 ⇏ Tier 2: Kernel Obstruction Persists Under Exact Gauge Fixing):**
    Let `A : X → Obs` and `T_target : X → Target` be additive maps satisfying
    `ker A ⊈ ker T_target` (there exists `h` with `A h = 0` and `T_target h ≠ 0`).
    Then:
      1. For every state `x`, the shifted state `x' = x + h` satisfies `x' ≠ x`,
         `A x' = A x`, and `T_target x' ≠ T_target x`.
      2. Even for ANY strictly gauge-fixed decoder `m` (satisfying C2-NL everywhere with
         zero technical residual `T ≡ 0`) reading only `A x`, `m.bio (A x)` cannot equal
         `T_target` on both `x` and `x'`. -/
theorem tier1_does_not_imply_tier2
    {X Obs H : Type} [Add X] [Zero X] [Add Obs] [Zero Obs]
    (add_zero_X : ∀ x : X, x + 0 = x)
    (add_left_cancel_X : ∀ a b c : X, a + b = a + c → b = c)
    (add_zero_Obs : ∀ o : Obs, o + 0 = o)
    (A : X → Obs) (T_target : X → Int)
    (A_add : ∀ x y, A (x + y) = A x + A y)
    (T_add : ∀ x y, T_target (x + y) = T_target x + T_target y)
    (T_zero : T_target 0 = 0)
    (h : X) (h_kerA : A h = 0) (h_nkerT : T_target h ≠ 0)
    (x : X) :
    let x' := x + h
    (x' ≠ x) ∧
    (A x' = A x) ∧
    (T_target x' ≠ T_target x) ∧
    (∀ (m : Decoder Obs H), StrictlyGaugeFixed m →
      m.bio (A x) ≠ T_target x ∨ m.bio (A x') ≠ T_target x') := by
  intro x'
  have h_ne_zero : h ≠ 0 := by
    intro h0
    rw [h0] at h_nkerT
    exact h_nkerT T_zero
  have hx_ne : x' ≠ x := by
    intro heq
    have h1 : x + h = x + 0 := heq.trans (add_zero_X x).symm
    exact h_ne_zero (add_left_cancel_X x h 0 h1)
  have hA : A x' = A x := by
    change A (x + h) = A x
    rw [A_add, h_kerA, add_zero_Obs]
  have hT : T_target x' ≠ T_target x := by
    change T_target (x + h) ≠ T_target x
    rw [T_add]
    omega
  refine ⟨hx_ne, hA, hT, ?_⟩
  intro m _
  by_cases hgood : m.bio (A x) = T_target x
  · refine Or.inr ?_
    rw [hA, hgood]
    exact Ne.symm hT
  · exact Or.inl hgood

/-- **Theorem HS-4 (Nonlinear Fiber Version of Tier 1 ⇏ Tier 2):**
    Without any linearity assumption on `A` or `T_target`, if two states `x₁, x₂` lie in
    the same measurement fiber (`A x₁ = A x₂`) with distinct targets (`T_target x₁ ≠ T_target x₂`),
    no strictly gauge-fixed decoder reading `A x` can recover `T_target` on both states. -/
theorem gauge_fixed_postprocessing_cannot_cure_fiber_ambiguity
    {X Obs Target H : Type}
    (A : X → Obs) (T_target : X → Target)
    (x₁ x₂ : X) (hfiber : A x₁ = A x₂) (hdiff : T_target x₁ ≠ T_target x₂)
    (bio : Obs → Target) (tech : Obs → H → Int) (_hgf : ∀ o h, tech o h = 0) :
    bio (A x₁) ≠ T_target x₁ ∨ bio (A x₂) ≠ T_target x₂ := by
  by_cases h1 : bio (A x₁) = T_target x₁
  · refine Or.inr ?_
    intro h2
    apply hdiff
    rw [← h1, hfiber, h2]
  · exact Or.inl h1

/-! ## Section 4: Necessity of Source Feasibility for the Tier 2 Linear Certificate -/

/-- **Theorem HS-5 (Necessity of Source Feasibility for the Stipulated `(R, ε)` Model Class):**
    Let `nx` and `ny` be norms on state and observation spaces, with `A : X → Obs` and
    observed source data `y : Obs`. If every state `x` in the radius ball `nx x ≤ R`
    incurs residual strictly above `ε` (i.e. `¬ (ny (y - A x) ≤ ε)`), then NO pair
    `(x, e)` in the stipulated `(R, ε)` generative class (`y = A x + e`, `nx x ≤ R`,
    `ny e ≤ ε`) can explain `y`, falsifying the premise of the conditional linear error bound. -/
theorem source_feasibility_necessary_for_model_class
    {X Obs RVal : Type} [LE RVal] [Add Obs] [Sub Obs]
    (add_sub_cancel_left : ∀ u v : Obs, (u + v) - u = v)
    (nx : X → RVal) (ny : Obs → RVal)
    (A : X → Obs) (y : Obs) (R ε : RVal)
    (h_infeasible : ∀ x : X, nx x ≤ R → ¬ (ny (y - A x) ≤ ε)) :
    ¬ ∃ (x : X) (e : Obs), y = A x + e ∧ nx x ≤ R ∧ ny e ≤ ε := by
  rintro ⟨x, e, hy, hxR, heEps⟩
  have heq : y - A x = e := by
    rw [hy, add_sub_cancel_left]
  apply h_infeasible x hxR
  rw [heq]
  exact heEps

/-- **Theorem HS-6 (Operator-Only Certification Fails When Source Data Violate `(R, ε)`):**
    Provides an exact concrete witness where the linear measurement operator `A = id`
    is perfectly invertible (`L = id`, defect `‖L A - T‖ = 0`, inverse gain `‖L‖ = 1`,
    nominal bound `0·R + 1·ε = ε ≤ tol`), yet observed source data `y` satisfies
    `min_{|x| ≤ R} |A x - y| > ε`, ruling out every `(x, e)` in the `(R, ε)` class and
    showing that an operator-only pass cannot certify observed data without checking
    source feasibility. -/
theorem operator_certificate_without_source_feasibility_insufficient
    (R ε y : Int) (hy : R + ε < y) :
    -- Operator A = id, Target T = id, Inverse L = id: exact zero defect & unit gain
    (∀ x : Int, x - x = 0) ∧
    -- Yet NO state |x| ≤ R with noise |e| ≤ ε can generate y = x + e
    (¬ ∃ x e : Int, y = x + e ∧ -R ≤ x ∧ x ≤ R ∧ -ε ≤ e ∧ e ≤ ε) ∧
    -- And the minimum source residual over |x| ≤ R is strictly greater than ε
    (∀ x : Int, -R ≤ x → x ≤ R → ε < y - x) := by
  refine ⟨fun _ => by omega, ?_, ?_⟩
  · rintro ⟨x, e, heq, _, hxR, _, heEps⟩
    omega
  · intro x _ hxR
    omega

/-! ## Section 5: Tier 1 + Tier 2 on Source Domain ⇏ Tier 3 External Transfer -/

/-- **Theorem HS-7 (External Transfer Non-Implication Under Domain/Endpoint Shift):**
    Even when a model is strictly gauge-fixed (Tier 1) AND achieves exact zero-error
    linear/measurement recovery on every state in a source domain `D_src` (Tier 2),
    for any external target shift `δ ≠ 0` on an external domain `D_ext` disjoint from
    `D_src`, there exist two underlying data-generating worlds agreeing identically on
    every source observation and target in `D_src` whose external target outcomes on
    `D_ext` differ by `δ ≠ 0`. -/
theorem tier1_and_tier2_do_not_imply_tier3_transfer
    {Dom : Type} [DecidableEq Dom] (D_src D_ext : Dom → Prop)
    (hdisjoint : ∀ s, D_src s → ¬ D_ext s)
    (s_ext : Dom) (hs_ext : D_ext s_ext)
    (δ : Int) (hδ : δ ≠ 0) :
    ∃ (Y₁ Y₂ : Dom → Int) (m : Decoder Dom Bool),
      StrictlyGaugeFixed m ∧
      -- Exact Tier 2 recovery on entire source domain D_src for both worlds
      (∀ s, D_src s → m.bio s = Y₁ s ∧ m.bio s = Y₂ s) ∧
      -- External target outcomes diverge by δ ≠ 0 at s_ext ∈ D_ext
      (Y₂ s_ext - Y₁ s_ext = δ) ∧
      (m.bio s_ext ≠ Y₁ s_ext ∨ m.bio s_ext ≠ Y₂ s_ext) := by
  let Y₁ : Dom → Int := fun _ => 0
  let Y₂ : Dom → Int := fun s => if s = s_ext then δ else 0
  let m : Decoder Dom Bool := ⟨fun _ => 0, fun _ _ => 0⟩
  refine ⟨Y₁, Y₂, m, ?_, ?_, ?_, ?_⟩
  · intro _ _; rfl
  · intro s hs
    have hne : s ≠ s_ext := fun heq => hdisjoint s hs (heq ▸ hs_ext)
    simp [m, Y₁, Y₂, hne]
  · simp [Y₁, Y₂]
  · right
    simp [m, Y₂]
    omega

/-- **Theorem HS-8 (Master Three-Tier Hierarchy Strict Separation Theorem):**
    Bundles all three strict non-implications into a single verified certificate:
      1. Tier 1 (C2-NL) does not determine biological truth without fixing reference weights;
      2. Tier 1 (even `T ≡ 0`) does not resolve Tier 2 measurement-kernel ambiguity;
      3. Tier 2 operator invertibility without source feasibility does not certify observed data. -/
theorem three_tier_hierarchy_strict_separation :
    (∃ (H_ref : List Bool) (w₁ w₂ : Bool → Int) (m₁ m₂ : Decoder Int Bool),
      AdmissibleWeights H_ref w₁ ∧ AdmissibleWeights H_ref w₂ ∧
      (∀ z h, m₁.obs z h = m₂.obs z h) ∧
      (∀ z, SatisfiesC2NL H_ref w₁ m₁ z) ∧
      (∀ z, SatisfiesC2NL H_ref w₂ m₂ z) ∧
      (∀ z, m₁.bio z ≠ m₂.bio z)) ∧
    (∃ (A T_target : Int × Int → Int) (x₁ x₂ : Int × Int),
      x₁ ≠ x₂ ∧ A x₁ = A x₂ ∧ T_target x₁ ≠ T_target x₂ ∧
      ∀ (m : Decoder Int Bool), StrictlyGaugeFixed m →
        m.bio (A x₁) ≠ T_target x₁ ∨ m.bio (A x₂) ≠ T_target x₂) ∧
    (∀ R ε y : Int, R + ε < y →
      ¬ ∃ x e : Int, y = x + e ∧ -R ≤ x ∧ x ≤ R ∧ -ε ≤ e ∧ e ≤ ε) := by
  refine ⟨tier1_reference_weight_dependence, ?_, ?_⟩
  · refine ⟨fun p => p.1 + p.2, fun p => p.1 - p.2, (1, 0), (0, 1), by decide, by decide, by decide, ?_⟩
    intro m hgf
    exact gauge_fixed_postprocessing_cannot_cure_fiber_ambiguity
      (fun p : Int × Int => p.1 + p.2) (fun p : Int × Int => p.1 - p.2)
      (1, 0) (0, 1) (by decide) (by decide) m.bio m.tech hgf
  · intro R ε y hy
    exact (operator_certificate_without_source_feasibility_insufficient R ε y hy).2.1

end SMFVI.HierarchySeparation

#print axioms SMFVI.HierarchySeparation.tier1_reference_weight_dependence
#print axioms SMFVI.HierarchySeparation.tier1_off_support_nonidentifiability
#print axioms SMFVI.HierarchySeparation.strictly_gauge_fixed_satisfies_all_c2nl
#print axioms SMFVI.HierarchySeparation.tier1_does_not_imply_tier2
#print axioms SMFVI.HierarchySeparation.gauge_fixed_postprocessing_cannot_cure_fiber_ambiguity
#print axioms SMFVI.HierarchySeparation.source_feasibility_necessary_for_model_class
#print axioms SMFVI.HierarchySeparation.operator_certificate_without_source_feasibility_insufficient
#print axioms SMFVI.HierarchySeparation.tier1_and_tier2_do_not_imply_tier3_transfer
#print axioms SMFVI.HierarchySeparation.three_tier_hierarchy_strict_separation
