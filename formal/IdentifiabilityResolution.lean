/-!
# M5. Identifiability at a requested resolution

Core Lean 4.15. A state may contain an entire field or the coefficients of
a shared readout. An observation contains only allowed data. In particular
the fine query genes are part of the target, never the observation.

The first results hold for arbitrary maps. The numerical certificate uses
the difference-preserving specialization. The counting law at the end
requires independent ordered modes, not merely a panel with m gene names.
-/

namespace SMFVI.Resolution

variable {State Obs Target : Type}

/-- Two states with the same observation must agree on the requested field. -/
def Identifiable (observe : State → Obs) (target : State → Target) : Prop :=
  ∀ x y, observe x = observe y → target x = target y

/-- A well-defined decoder on attainable observations exists exactly on the
    identifiable side. No assumptions on a neural architecture are needed. -/
theorem decoder_iff_identifiable (observe : State → Obs) (target : State → Target) :
    (∃ f : {z : Obs // ∃ s, observe s = z} → Target,
      ∀ x, f ⟨observe x, x, rfl⟩ = target x) ↔ Identifiable observe target := by
  constructor
  · rintro ⟨f, hf⟩ x y h
    rw [← hf x, ← hf y]
    exact congrArg f (Subtype.ext h)
  · intro h
    refine ⟨fun z => target (Classical.choose z.property), ?_⟩
    intro x
    exact h _ x (Classical.choose_spec (show ∃ s, observe s = observe x from ⟨x, rfl⟩))

/-- The coarse and overlap maps can be arbitrary, including a nonlinear panel
    projection. Every unresolved direction must be invisible to the target. -/
theorem joint_observation_iff {A B : Type} (coarse : State → A) (panel : State → B)
    (target : State → Target) :
    Identifiable (fun x => (coarse x, panel x)) target ↔
      ∀ x y, coarse x = coarse y → panel x = panel y → target x = target y := by
  constructor
  · intro h x y ha hb
    exact h x y (Prod.ext ha hb)
  · intro h x y he
    exact h x y (congrArg Prod.fst he) (congrArg Prod.snd he)

/-- Under actual information refinement, a larger panel and a less demanding
    target cannot break identification. Changing the model need not have this property. -/
theorem refinement_monotone {Rich Low : Type}
    (observe : State → Obs) (rich : State → Rich)
    (target : State → Target) (low : State → Low)
    (ho : ∀ x y, rich x = rich y → observe x = observe y)
    (ht : ∀ x y, target x = target y → low x = low y)
    (h : Identifiable observe target) : Identifiable rich low := by
  intro x y he
  exact ht x y (h x y (ho x y he))

/-- A graph, embedding or predictor computed from the observation alone
    cannot restore an unidentifiable direction. A random seed can be fixed. -/
theorem postprocessing_preserves_ambiguity {Features : Type}
    (o : State → Obs) (t : State → Target) (extract : Obs → Features)
    (h : ¬ Identifiable o t) :
    ¬ Identifiable (fun x => extract (o x)) t := by
  intro post
  exact h (fun x y e => post x y (congrArg extract e))

/-- A nested sequence of actual observations has an exact first resolving
    budget whenever any finite budget resolves. The observation type (such
    as the number of measured channels) can depend on the budget. -/
theorem nested_threshold_exists {ObsAt : Nat → Type}
    (o : (m : Nat) → State → ObsAt m) (t : State → Target)
    (nested : ∀ i j, i ≤ j → ∀ x y, o j x = o j y → o i x = o i y)
    (upper : Nat) (resolves : Identifiable (o upper) t) :
    ∃ k, k ≤ upper ∧ ∀ m, Identifiable (o m) t ↔ k ≤ m := by
  have up : ∀ i j, i ≤ j → Identifiable (o i) t → Identifiable (o j) t := by
    intro i j h r x y e
    exact r x y (nested i j h x y e)
  induction upper with
  | zero =>
    exact ⟨0, Nat.le_refl _, fun m => ⟨fun _ => Nat.zero_le m, fun h => up 0 m h resolves⟩⟩
  | succ u ih =>
    by_cases prev : Identifiable (o u) t
    · obtain ⟨k, bound, law⟩ := ih prev
      exact ⟨k, by omega, law⟩
    · refine ⟨u + 1, Nat.le_refl _, ?_⟩
      intro m
      constructor
      · intro h
        by_cases le : m ≤ u
        · exact False.elim (prev (up m u le h))
        · omega
      · intro le
        exact up _ _ le resolves

/-- Finer target requests cannot have a lower critical budget when the
    observation family is fixed. Equal requests give uniqueness by symmetry. -/
theorem critical_budget_monotone {ObsAt : Nat → Type} {Coarse : Type}
    (o : (m : Nat) → State → ObsAt m)
    (fine : State → Target) (coarse : State → Coarse)
    (refines : ∀ x y, fine x = fine y → coarse x = coarse y)
    (kFine kCoarse : Nat)
    (hf : ∀ m, Identifiable (o m) fine ↔ kFine ≤ m)
    (hc : ∀ m, Identifiable (o m) coarse ↔ kCoarse ≤ m) :
    kCoarse ≤ kFine := by
  apply (hc kFine).mp
  intro x y e
  exact refines x y ((hf kFine).mpr (Nat.le_refl _) x y e)

/-- For linear observations A and requested readout T, this is ker A ⊆ ker T.
    The assumptions are the separate zero and subtraction laws, so this applies
    to rectangular matrices over real vector spaces without any rank restriction. -/
theorem kernel_criterion [Zero State] [Sub State] [Zero Obs] [Sub Obs]
    [Zero Target] [Sub Target] (a : State → Obs) (t : State → Target)
    (a0 : a 0 = 0) (t0 : t 0 = 0)
    (asub : ∀ x y, a (x - y) = a x - a y)
    (tsub : ∀ x y, t (x - y) = t x - t y)
    (osub : ∀ u v : Obs, u - v = 0 ↔ u = v)
    (ysub : ∀ u v : Target, u - v = 0 ↔ u = v) :
    Identifiable a t ↔ ∀ h, a h = 0 → t h = 0 := by
  constructor
  · intro he h hz
    exact (he h 0 (hz.trans a0.symm)).trans t0
  · intro hk x y heq
    have h : a (x - y) = 0 := (asub x y).trans ((osub _ _).mpr heq)
    exact (ysub _ _).mp ((tsub x y).symm.trans (hk _ h))

/-- The zero-residual test used by the certificate. For an inner inverse P
    with A P A = A, identifiability is equivalent to T P A = T. An exact
    Moore–Penrose inverse is one possible P. Truncation need not obey this. -/
theorem inner_inverse_residual_iff (a : State → Obs) (t : State → Target)
    (p : Obs → State) (inner : ∀ x, a (p (a x)) = a x) :
    Identifiable a t ↔ ∀ x, t (p (a x)) = t x := by
  constructor
  · intro h x
    exact h _ _ (inner x)
  · intro zero x y eq
    exact (zero x).symm.trans ((congrArg (fun z => t (p z)) eq).trans (zero y))

/-- Every requested band must be identifiable, including bands whose
    contribution to global energy is small. This does not assume disjointness. -/
theorem multiband_iff {Band : Type} (a : State → Obs) (t : Band → State → Target) :
    Identifiable a (fun x i => t i x) ↔ ∀ i, Identifiable a (t i) := by
  constructor
  · intro h i x y e
    exact congrFun (h x y e) i
  · intro h x y e
    funext i
    exact h i x y e

/-- A single-site perturbation on a fixed background. -/
def pulse {Site V : Type} [DecidableEq Site] (site : Site) (base value : V) : Site → V :=
  fun j => if j = site then value else base

/-- In a model with independently variable latent vectors at each site, a
    fixed spatial band has the same obstruction as the one-site gene map
    if that filter detects a pulse at some site. For a linear filter applied
    to each gene, any nonzero column suffices. A smoothness constraint
    coupling the latent states would change the model class. -/
theorem spatial_band_iff {Site Band : Type} [DecidableEq Site]
    (site : Site) (background : State)
    (o : State → Obs) (t : State → Target) (filter : (Site → Target) → Band)
    (detect : ∀ a b, filter (pulse site (t background) a) =
      filter (pulse site (t background) b) → a = b) :
    Identifiable (fun x : Site → State => fun i => o (x i))
      (fun x => filter (fun i => t (x i))) ↔ Identifiable o t := by
  have applyPulse : ∀ x, (fun i => t (pulse site background x i)) =
      pulse site (t background) (t x) := by
    intro x
    funext i
    unfold pulse
    split <;> rfl
  constructor
  · intro whole x y h
    have e : (fun i => o (pulse site background x i)) =
        (fun i => o (pulse site background y i)) := by
      funext i
      unfold pulse
      split
      · exact h
      · rfl
    have result := whole (pulse site background x) (pulse site background y) e
    change filter (fun i => t (pulse site background x i)) =
      filter (fun i => t (pulse site background y i)) at result
    rw [applyPulse, applyPulse] at result
    exact detect _ _ result
  · intro point x y h
    apply congrArg filter
    funext i
    exact point (x i) (y i) (congrFun h i)

/-- No predictor can be exact in both indistinguishable worlds. -/
theorem blind_direction_no_decoder (observe : State → Obs) (target : State → Target)
    (x y : State) (he : observe x = observe y) (hne : target x ≠ target y)
    (f : Obs → Target) :
    f (observe x) ≠ target x ∨ f (observe y) ≠ target y := by
  by_cases h : f (observe x) = target x
  · exact Or.inr (fun h' => hne (h.symm.trans ((congrArg f he).trans h')))
  · exact Or.inl h

/-- A quantitative lower bound in any metric. At least one error must
    exceed r if the target separation exceeds 2r. -/
theorem two_world_lower_bound {R : Type} [LE R] [Add R]
    (d : Target → Target → R) (symm : ∀ u v, d u v = d v u)
    (tri : ∀ u v w, d u w ≤ d u v + d v w)
    (trans : ∀ u v w : R, u ≤ v → v ≤ w → u ≤ w)
    (mono : ∀ a b c e : R, a ≤ c → b ≤ e → a + b ≤ c + e)
    (observe : State → Obs) (target : State → Target)
    (x y : State) (he : observe x = observe y)
    (r : R) (sep : ¬ d (target x) (target y) ≤ r + r) (f : Obs → Target) :
    ¬ (d (f (observe x)) (target x) ≤ r ∧ d (f (observe y)) (target y) ≤ r) := by
  rintro ⟨hx, hy⟩
  rw [symm, he] at hx
  exact sep (trans _ _ _ (tri _ (f (observe y)) _) (mono _ _ _ _ hx hy))

/-- Exact worst-case noise threshold for full-field recovery in a ball.

    In Euclidean space let s be the least singular value (zero for a
    nontrivial kernel), inv a least-squares inverse, and hard a corresponding
    right singular vector scaled to b. The two saturation clauses express
    b = min(radius, noise / s), taking b = radius at s = 0. The inequality
    for inv holds for rectangular operators as well. Here the singular
    direction and inverse estimate are explicit inputs to the metric proof. -/
theorem sharp_noisy_block_threshold {R : Type} [LE R] [Add R] [Mul R]
    [Zero State] [Neg State] [Zero Obs]
    (dist : State → State → R) (obsDist : Obs → Obs → R)
    (symm : ∀ x y, dist x y = dist y x)
    (tri : ∀ x y z, dist x z ≤ dist x y + dist y z)
    (trans : ∀ u v w : R, u ≤ v → v ≤ w → u ≤ w)
    (mono : ∀ a b c e : R, a ≤ c → b ≤ e → a + b ≤ c + e)
    (cancel : ∀ a b : R, a + a ≤ b + b → a ≤ b)
    (a : State → Obs) (inv : Obs → State)
    (negDist : ∀ x, dist 0 (-x) = dist 0 x)
    (negObs : ∀ x, obsDist 0 (a (-x)) = obsDist 0 (a x))
    (diam : ∀ x, dist x (-x) = dist 0 x + dist 0 x)
    (s radius noise b tolerance : R)
    (stable : ∀ x y, s * dist (inv y) x ≤ obsDist y (a x))
    (hard : State) (size : dist 0 hard = b) (seen : obsDist 0 (a hard) = s * b)
    (cap : b ≤ radius) (fits : s * b ≤ noise)
    (sat : b = radius ∨ (noise ≤ s * b ∧ (∀ u v : R, s * u ≤ s * v → u ≤ v))) :
    (∃ f : Obs → State, ∀ x y, dist 0 x ≤ radius → obsDist y (a x) ≤ noise →
      dist (f y) x ≤ tolerance) ↔ b ≤ tolerance := by
  constructor
  · rintro ⟨f, good⟩
    have pos := good hard 0 (size.symm ▸ cap) (seen.symm ▸ fits)
    have neg := good (-hard) 0 (by rw [negDist, size]; exact cap)
      (by rw [negObs, seen]; exact fits)
    have h := tri hard (f 0) (-hard)
    rw [diam, size, symm hard (f 0)] at h
    exact cancel _ _ (trans _ _ _ h (mono _ _ _ _ pos neg))
  · intro ok
    rcases sat with eq | ⟨tight, reflect⟩
    · rw [eq] at ok
      exact ⟨fun _ => 0, fun _ _ hx _ => trans _ _ _ hx ok⟩
    · refine ⟨inv, ?_⟩
      intro x y _ hy
      have h := trans _ _ _ (stable x y) (trans _ _ _ hy tight)
      exact trans _ _ _ (reflect _ _ h) ok

/-- Error budget for a fixed pre-training reconstruction D. The three terms
    cover propagation of data noise, truncation/aliasing and target drift.
    In the matrix specialization D = T A⁺, the two gains are operator norms
    of D and T - D A. The norm estimates are inputs, not numerical SVD proofs. -/
theorem transfer_stability {R : Type} [LE R] [Add R] [Mul R]
    (d : Target → Target → R)
    (tri : ∀ u v w, d u w ≤ d u v + d v w)
    (trans : ∀ u v w : R, u ≤ v → v ≤ w → u ≤ w)
    (mono : ∀ a b c e : R, a ≤ c → b ≤ e → a + b ≤ c + e)
    (a : State → Obs) (t : State → Target) (decode : Obs → Target)
    (x : State) (y : Obs) (truth : Target) (gain noise defect radius drift : R)
    (hnoise : d (decode y) (decode (a x)) ≤ gain * noise)
    (hbias : d (decode (a x)) (t x) ≤ defect * radius)
    (hshift : d (t x) truth ≤ drift) :
    d (decode y) truth ≤ gain * noise + defect * radius + drift := by
  have h := trans _ _ _ (tri _ (decode (a x)) _) (mono _ _ _ _ hnoise hbias)
  exact trans _ _ _ (tri _ (t x) _) (mono _ _ _ _ h hshift)

/-- Operator form of the stability budget. The gain and defect bound all
    vectors, independently of the unknown state. Subtraction linearity of
    the decoder converts observation perturbations to a prediction bound.
    The scalar assumptions hold for nonnegative real operator norms. -/
theorem linear_operator_error_budget {R : Type} [LE R] [Add R] [Mul R]
    [Sub Obs] [Sub Target]
    (nx : State → R) (ny : Obs → R) (nz : Target → R)
    (tri : ∀ u v w, nz (u - w) ≤ nz (u - v) + nz (v - w))
    (trans : ∀ u v w : R, u ≤ v → v ≤ w → u ≤ w)
    (mono : ∀ a b c e : R, a ≤ c → b ≤ e → a + b ≤ c + e)
    (a : State → Obs) (t : State → Target) (d : Obs → Target)
    (dsub : ∀ u v, d (u - v) = d u - d v)
    (gain defect : R)
    (gm : ∀ u v : R, u ≤ v → gain * u ≤ gain * v)
    (bm : ∀ u v : R, u ≤ v → defect * u ≤ defect * v)
    (gd : ∀ u, nz (d u) ≤ gain * ny u)
    (bd : ∀ v, nz (d (a v) - t v) ≤ defect * nx v)
    (x : State) (y : Obs) (truth : Target) (noise radius drift : R)
    (hy : ny (y - a x) ≤ noise) (hx : nx x ≤ radius)
    (hz : nz (t x - truth) ≤ drift) :
    nz (d y - truth) ≤ gain * noise + defect * radius + drift := by
  refine transfer_stability (fun u v => nz (u - v)) tri trans mono a t d x y truth
    gain noise defect radius drift ?_ ?_ hz
  · change nz (d y - d (a x)) ≤ gain * noise
    rw [← dsub]
    exact trans _ _ _ (gd _) (gm _ _ hy)
  · exact trans _ _ _ (bd _) (bm _ _ hx)

/-! ## A dimension obstruction for arbitrary linear measurements

This argument does not assume that the observations read basis coefficients.
Each of m arbitrary scalar observations eliminates at most one independently
variable target coordinate. The proof performs elimination, keeping the other
target coordinates in Kronecker form. Only the displayed field laws are used. -/
section Dimensions

variable {R I : Type} [Zero R] [OfNat R 1] [Sub R] [Mul R] [Div R]

/-- A scalar observation is linear on x - a • y. -/
def Respects {J : Type} (mix : State → State → R → State) (readout : State → J → R) :=
  ∀ x y a j, readout (mix x y a) j = readout x j - a * readout y j

private theorem eliminate
    (one_ne : (1 : R) ≠ 0)
    (mul_zero : ∀ a : R, a * 0 = 0) (sub_zero : ∀ a : R, a - 0 = a)
    (pivot : ∀ x y : R, y ≠ 0 → x - x / y * y = 0)
    (mix : State → State → R → State) (o : State → Nat → R) (t : State → I → R)
    (lo : Respects mix o) (ltar : Respects mix t)
    (m : Nat) (good : State → Prop) (closed : ∀ x y a, good x → good y → good (mix x y a))
    (v : Nat → State) (index : Nat → I) (hv : ∀ i, i ≤ m → good (v i))
    (unit : ∀ i j, i ≤ m → j ≤ m → t (v i) (index j) = if j = i then 1 else 0) :
    ∃ x, good x ∧ (∀ j, j < m → o x j = 0) ∧ ∃ k, t x k ≠ 0 := by
  induction m generalizing good v index with
  | zero =>
    refine ⟨v 0, hv 0 (by omega), fun j hj => by omega, index 0, ?_⟩
    rw [unit 0 0 (by omega) (by omega), if_pos rfl]
    exact one_ne
  | succ m ih =>
    let keep := fun x => good x ∧ o x m = 0
    have stable : ∀ x y a, keep x → keep y → keep (mix x y a) := by
      intro x y a hx hy
      refine ⟨closed _ _ _ hx.1 hy.1, ?_⟩
      rw [lo, hx.2, hy.2, mul_zero, sub_zero]
    suffices step : ∃ x, keep x ∧ (∀ j, j < m → o x j = 0) ∧ ∃ k, t x k ≠ 0 by
      obtain ⟨x, ⟨hx, last⟩, ho, ht⟩ := step
      refine ⟨x, hx, ?_, ht⟩
      intro j hj
      by_cases h : j = m
      · exact h.symm ▸ last
      · exact ho j (by omega)
    by_cases has : ∃ p, p ≤ m+1 ∧ o (v p) m ≠ 0
    · obtain ⟨p, hp, nonzero⟩ := has
      let skip := fun i => if i < p then i else i + 1
      have bound : ∀ i, i ≤ m → skip i ≤ m+1 := by
        intro i hi
        unfold skip
        split <;> omega
      have ne : ∀ i, skip i ≠ p := by
        intro i
        unfold skip
        split <;> omega
      have inj : ∀ i j, skip j = skip i ↔ j = i := by
        intro i j
        unfold skip
        split <;> split <;> omega
      let a := fun i => o (v (skip i)) m / o (v p) m
      refine ih keep stable (fun i => mix (v (skip i)) (v p) (a i))
        (fun j => index (skip j)) ?_ ?_
      · intro i hi
        refine ⟨closed _ _ _ (hv _ (bound i hi)) (hv _ hp), ?_⟩
        rw [lo]
        exact pivot _ _ nonzero
      · intro i j hi hj
        rw [ltar, unit _ _ (bound i hi) (bound j hj), unit _ _ hp (bound j hj),
            if_neg (ne j), mul_zero, sub_zero]
        simp only [inj]
    · refine ih keep stable v index ?_ ?_
      · intro i hi
        refine ⟨hv i (by omega), Classical.byContradiction ?_⟩
        exact fun h => has ⟨i, by omega, h⟩
      · intro i j hi hj
        exact unit i j (by omega) (by omega)

/-- If r independent target coordinates can vary and we have fewer than r
    scalar linear observations, there is a nonzero target in their joint kernel.
    This covers dependent or arbitrarily mixed coarse and overlap measurements. -/
theorem linear_dimension_obstruction [Zero State]
    (one_ne : (1 : R) ≠ 0)
    (mul_zero : ∀ a : R, a * 0 = 0) (sub_zero : ∀ a : R, a - 0 = a)
    (pivot : ∀ x y : R, y ≠ 0 → x - x / y * y = 0)
    (mix : State → State → R → State) (o : State → Nat → R) (t : State → I → R)
    (lo : Respects mix o) (ltar : Respects mix t)
    (o0 : ∀ j, o 0 j = 0) (t0 : ∀ j, t 0 j = 0)
    (m r : Nat) (few : m < r) (v : Nat → State) (index : Nat → I)
    (unit : ∀ i j, i < r → j < r → t (v i) (index j) = if j = i then 1 else 0) :
    ¬ Identifiable (fun x (j : Fin m) => o x j.val) t := by
  intro identified
  obtain ⟨x, _, vanish, k, seen⟩ := eliminate one_ne mul_zero sub_zero pivot mix o t lo ltar m
    (fun _ => True) (by intros; trivial) v index (by intros; trivial)
    (fun i j hi hj => unit i j (by omega) (by omega))
  have same : (fun j : Fin m => o x j.val) = (fun j : Fin m => o 0 j.val) := by
    funext j
    exact (vanish _ j.isLt).trans (o0 _).symm
  exact seen ((congrFun (identified x 0 same) k).trans (t0 k))

end Dimensions

section Modes

variable {Mode Value : Type}

/-- Reading a subset of independent coefficients. -/
def restrictTo (p : Mode → Prop) (x : Mode → Value) := fun i : {j // p j} => x i.val

/-- Exact set-valued law. A requested coefficient missed by both operators
    gives an explicit zero-versus-unit-pulse pair with the same data. -/
theorem resolution_coverage_iff (lo hi : Value) (different : hi ≠ lo)
    (coarse panel request : Mode → Prop) :
    Identifiable (fun x : Mode → Value => (restrictTo coarse x, restrictTo panel x))
      (restrictTo request) ↔ ∀ i, request i → coarse i ∨ panel i := by
  classical
  rw [joint_observation_iff]
  constructor
  · intro h i required
    apply Classical.byContradiction
    intro miss
    let spike := fun j => if j = i then hi else lo
    let zero := fun _ : Mode => lo
    have ha : restrictTo coarse spike = restrictTo coarse zero := by
      funext j
      have ne : j.val ≠ i := fun e => miss (Or.inl (e ▸ j.property))
      exact if_neg ne
    have hb : restrictTo panel spike = restrictTo panel zero := by
      funext j
      have ne : j.val ≠ i := fun e => miss (Or.inr (e ▸ j.property))
      exact if_neg ne
    have bad := congrFun (h spike zero ha hb) ⟨i, required⟩
    apply different
    simpa [restrictTo, spike, zero] using bad
  · intro covered x y ha hb
    funext i
    rcases covered i.val i.property with h | h
    · exact congrFun ha ⟨i.val, h⟩
    · exact congrFun hb ⟨i.val, h⟩

/-- Ideal nested case. The coarse sensor supplies c independent modes.
    The overlap supplies the next m *independent* modes. Resolution r asks
    for the first r. This counts effective dimensions, not gene labels. -/
def Resolved (V : Type) (c m r : Nat) : Prop :=
  Identifiable (fun x : Nat → V => (restrictTo (fun i : Nat => i < c) x,
                          restrictTo (fun i : Nat => c ≤ i ∧ i < c + m) x))
    (restrictTo (fun i : Nat => i < r))

theorem identifiability_resolution_phase_transition (lo hi : Value) (different : hi ≠ lo)
    (c m r : Nat) : Resolved Value c m r ↔ r - c ≤ m := by
  unfold Resolved
  rw [resolution_coverage_iff lo hi different]
  constructor
  · intro h
    by_cases eq : c + m < r
    · have bad := h (c + m) eq
      omega
    · omega
  · intro h i hi
    omega

/-- Sharpness includes equality at the boundary and every smaller budget. -/
theorem sharp_critical_overlap (lo hi : Value) (different : hi ≠ lo) (c r : Nat) :
    Resolved Value c (r - c) r ∧ ∀ m, m < r - c → ¬ Resolved Value c m r := by
  have law := identifiability_resolution_phase_transition lo hi different
  constructor
  · exact (law ..).mpr (Nat.le_refl _)
  · intro m hsmall hr
    exact Nat.not_le_of_gt hsmall ((law ..).mp hr)

/-- For a q-by-q block with one measured aggregate and an invertible
    mean/contrast basis, recovering all coordinates needs q² - 1 contrasts. -/
theorem square_block_threshold (lo hi : Value) (different : hi ≠ lo) (q m : Nat) :
    Resolved Value 1 m (q * q) ↔ q * q - 1 ≤ m :=
  identifiability_resolution_phase_transition lo hi different 1 m (q * q)

/-- Adding any number of replicas of the coarse measurement cannot identify
    a missing contrast. This rules out a threshold in raw panel width alone. -/
theorem redundant_overlap_fails (m : Nat) :
    ¬ Identifiable (fun x : Int × Int => (x.1 + x.2, fun _ : Fin m => x.1 + x.2))
      (fun x => x.1 - x.2) := by
  intro h
  have impossible := h (1, 0) (0, 1) (by simp)
  simp at impossible

end Modes
end SMFVI.Resolution

#print axioms SMFVI.Resolution.decoder_iff_identifiable
#print axioms SMFVI.Resolution.joint_observation_iff
#print axioms SMFVI.Resolution.refinement_monotone
#print axioms SMFVI.Resolution.postprocessing_preserves_ambiguity
#print axioms SMFVI.Resolution.nested_threshold_exists
#print axioms SMFVI.Resolution.critical_budget_monotone
#print axioms SMFVI.Resolution.kernel_criterion
#print axioms SMFVI.Resolution.inner_inverse_residual_iff
#print axioms SMFVI.Resolution.multiband_iff
#print axioms SMFVI.Resolution.spatial_band_iff
#print axioms SMFVI.Resolution.blind_direction_no_decoder
#print axioms SMFVI.Resolution.two_world_lower_bound
#print axioms SMFVI.Resolution.sharp_noisy_block_threshold
#print axioms SMFVI.Resolution.transfer_stability
#print axioms SMFVI.Resolution.linear_operator_error_budget
#print axioms SMFVI.Resolution.resolution_coverage_iff
#print axioms SMFVI.Resolution.identifiability_resolution_phase_transition
#print axioms SMFVI.Resolution.sharp_critical_overlap
#print axioms SMFVI.Resolution.square_block_threshold
#print axioms SMFVI.Resolution.redundant_overlap_fails
#print axioms SMFVI.Resolution.linear_dimension_obstruction
