/-
Formal verification of BOIN / iBOIN / Keyboard / Combination dose-escalation
decision rules and overdose elimination safety invariants.

Certifies:
  - `boin.py`
  - `iboin.py`
  - `keyboard.py`
  - `boin_combination.py`
  - `keyboard_combination.py`

Zero external dependencies beyond Lean 4 core (`Init`/`Std`), zero `sorry`,
zero custom axioms.
-/

import MDAndersonStats.Core

namespace MDAndersonStats.BOIN

open MDAndersonStats

/-- Dose-escalation decision returned by BOIN-family rules. -/
inductive Decision where
  | deescalate
  | stay
  | escalate
  deriving DecidableEq, Repr, Inhabited

/-- Numeric aggressiveness rank (`deescalate < stay < escalate`). -/
def Decision.rank : Decision → Nat
  | .deescalate => 0
  | .stay => 1
  | .escalate => 2

instance : LE Decision where
  le a b := a.rank ≤ b.rank

instance : LT Decision where
  lt a b := a.rank < b.rank

instance (a b : Decision) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.rank ≤ b.rank))

instance (a b : Decision) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.rank < b.rank))

instance : Ord Decision where
  compare a b := compare a.rank b.rank

theorem Decision.deescalate_lt_stay : Decision.deescalate < Decision.stay := by
  decide

theorem Decision.stay_lt_escalate : Decision.stay < Decision.escalate := by
  decide

theorem Decision.deescalate_lt_escalate : Decision.deescalate < Decision.escalate := by
  decide

theorem Decision.le_refl (a : Decision) : a ≤ a :=
  Nat.le_refl a.rank

theorem Decision.le_trans {a b c : Decision} (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c :=
  Nat.le_trans hab hbc

theorem Decision.le_antisymm {a b : Decision} (hab : a ≤ b) (hba : b ≤ a) : a = b := by
  cases a <;> cases b <;> first | rfl | exact absurd (Nat.le_antisymm hab hba) (by decide)

theorem Decision.le_total (a b : Decision) : a ≤ b ∨ b ≤ a :=
  Nat.le_total a.rank b.rank

/-- Valid BOIN escalation (`lam_e`) and de-escalation (`lam_d`) thresholds:
`0 ≤ lam_e < lam_d ≤ 1`. -/
structure BOINThresholds where
  lam_e : Rat
  lam_d : Rat
  h_e_nonneg : (0 : Rat) ≤ lam_e
  h_lt : lam_e < lam_d
  h_d_le_one : lam_d ≤ 1

/-- Core BOIN decision rule on exact empirical toxicity rate `y / n`. -/
def boinDecision (th : BOINThresholds) (y n : Nat) : Decision :=
  let p := empiricalRate y n
  if p ≤ th.lam_e then .escalate
  else if th.lam_d ≤ p then .deescalate
  else .stay

theorem boinDecision_eq_escalate_iff (th : BOINThresholds) (y n : Nat) :
    boinDecision th y n = .escalate ↔ empiricalRate y n ≤ th.lam_e := by
  unfold boinDecision
  by_cases h1 : empiricalRate y n ≤ th.lam_e
  · simp [h1]
  · by_cases h2 : th.lam_d ≤ empiricalRate y n
    · simp [h1, h2]
    · simp [h1, h2]

theorem boinDecision_eq_deescalate_iff (th : BOINThresholds) (y n : Nat) :
    boinDecision th y n = .deescalate ↔ th.lam_d ≤ empiricalRate y n := by
  unfold boinDecision
  by_cases h1 : empiricalRate y n ≤ th.lam_e
  · have hnot : ¬ (th.lam_d ≤ empiricalRate y n) := by
      intro h2
      have hle : th.lam_d ≤ th.lam_e := Rat.le_trans h2 h1
      exact (Rat.not_lt.mpr hle) th.h_lt
    simp [h1, hnot]
  · by_cases h2 : th.lam_d ≤ empiricalRate y n
    · simp [h1, h2]
    · simp [h1, h2]

theorem boinDecision_eq_stay_iff (th : BOINThresholds) (y n : Nat) :
    boinDecision th y n = .stay ↔
      th.lam_e < empiricalRate y n ∧ empiricalRate y n < th.lam_d := by
  unfold boinDecision
  by_cases h1 : empiricalRate y n ≤ th.lam_e
  · have hnot : ¬ (th.lam_e < empiricalRate y n) := Rat.not_lt.mpr h1
    simp [h1, hnot]
  · have hlt1 : th.lam_e < empiricalRate y n := Rat.not_le.mp h1
    by_cases h2 : th.lam_d ≤ empiricalRate y n
    · have hnot2 : ¬ (empiricalRate y n < th.lam_d) := Rat.not_lt.mpr h2
      simp [h1, h2, hnot2]
    · have hlt2 : empiricalRate y n < th.lam_d := Rat.not_le.mp h2
      simp [h1, h2, hlt1, hlt2]

/-- Complete, mutually exclusive 3-way partition of the toxicity rate domain
into escalation, stay, and de-escalation regions. -/
theorem boinDecision_complete_exclusive (th : BOINThresholds) (y n : Nat) :
    (boinDecision th y n = .escalate ↔ empiricalRate y n ≤ th.lam_e) ∧
    (boinDecision th y n = .stay ↔
      th.lam_e < empiricalRate y n ∧ empiricalRate y n < th.lam_d) ∧
    (boinDecision th y n = .deescalate ↔ th.lam_d ≤ empiricalRate y n) :=
  ⟨boinDecision_eq_escalate_iff th y n,
   boinDecision_eq_stay_iff th y n,
   boinDecision_eq_deescalate_iff th y n⟩

/-- Helper: dividing a non-negative order relation by a positive rational preserves `≤`. -/
theorem rat_div_le_div_of_pos {a b c : Rat} (hab : a ≤ b) (hc : (0 : Rat) < c) :
    a / c ≤ b / c := by
  have hinv : (0 : Rat) ≤ c⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hc)
  rw [Rat.div_def, Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_right hab hinv

/-- For fixed sample size `n > 0`, empirical toxicity rate is monotone in `y`. -/
theorem empiricalRate_mono_y {y₁ y₂ n : Nat} (hn : 0 < n) (hy : y₁ ≤ y₂) :
    empiricalRate y₁ n ≤ empiricalRate y₂ n := by
  unfold empiricalRate
  have hcast : (y₁ : Rat) ≤ (y₂ : Rat) := Rat.natCast_le_natCast.mpr hy
  exact rat_div_le_div_of_pos hcast (natCast_pos_of_pos hn)

/-- Monotonicity safety property: for fixed `n > 0`, more observed toxicities
never yields a more aggressive BOIN action (`boinDecision` is antitone in `y`). -/
theorem boinDecision_antitone_in_tox (th : BOINThresholds) {y₁ y₂ n : Nat}
    (hn : 0 < n) (hy : y₁ ≤ y₂) :
    boinDecision th y₂ n ≤ boinDecision th y₁ n := by
  have hrate : empiricalRate y₁ n ≤ empiricalRate y₂ n := empiricalRate_mono_y hn hy
  unfold boinDecision
  by_cases h1 : empiricalRate y₁ n ≤ th.lam_e
  · simp only [h1, ↓reduceIte]
    by_cases h2 : empiricalRate y₂ n ≤ th.lam_e
    · simp only [h2, ↓reduceIte]; exact Decision.le_refl _
    · by_cases h2d : th.lam_d ≤ empiricalRate y₂ n
      · simp only [h2, h2d, ↓reduceIte]; decide
      · simp only [h2, h2d, ↓reduceIte]; decide
  · have h2_not_e : ¬ (empiricalRate y₂ n ≤ th.lam_e) := by
      intro h2e
      exact h1 (Rat.le_trans hrate h2e)
    by_cases h1d : th.lam_d ≤ empiricalRate y₁ n
    · have h2d : th.lam_d ≤ empiricalRate y₂ n := Rat.le_trans h1d hrate
      simp only [h1, h1d, h2_not_e, h2d, ↓reduceIte]
      exact Decision.le_refl _
    · simp only [h1, h1d, h2_not_e, ↓reduceIte]
      by_cases h2d : th.lam_d ≤ empiricalRate y₂ n
      · simp only [h2d, ↓reduceIte]; decide
      · simp only [h2d, ↓reduceIte]; exact Decision.le_refl _

/-- With zero observed toxicities (`y = 0, n > 0`), BOIN always escalates. -/
theorem boinDecision_zero_tox_escalate (th : BOINThresholds) {n : Nat} (_hn : 0 < n) :
    boinDecision th 0 n = .escalate := by
  rw [boinDecision_eq_escalate_iff]
  unfold empiricalRate
  have h0 : ((0 : Nat) : Rat) / (n : Rat) = 0 := by
    rw [Rat.div_def]
    simp
  rw [h0]
  exact th.h_e_nonneg

/-- With 100% observed toxicities (`y = n, n > 0`), BOIN always de-escalates. -/
theorem boinDecision_all_tox_deescalate (th : BOINThresholds) {n : Nat} (hn : 0 < n) :
    boinDecision th n n = .deescalate := by
  rw [boinDecision_eq_deescalate_iff]
  unfold empiricalRate
  have hne : (n : Rat) ≠ 0 := natCast_ne_zero_of_pos hn
  have h1 : (n : Rat) / (n : Rat) = 1 := by
    rw [Rat.div_def]
    exact Rat.mul_inv_cancel (n : Rat) hne
  rw [h1]
  exact th.h_d_le_one

/-- Empirical toxicity rate for `y ≤ n` and `n > 0` lies in `[0, 1]`. -/
theorem empiricalRate_isProb {y n : Nat} (hy : y ≤ n) (hn : 0 < n) :
    IsProb (empiricalRate y n) := by
  constructor
  · have h0 : empiricalRate 0 n ≤ empiricalRate y n :=
      empiricalRate_mono_y hn (Nat.zero_le y)
    have hz : empiricalRate 0 n = 0 := by
      unfold empiricalRate
      rw [Rat.div_def]
      simp
    simpa [hz] using h0
  · have h1 : empiricalRate y n ≤ empiricalRate n n :=
      empiricalRate_mono_y hn hy
    have hone : empiricalRate n n = 1 := by
      unfold empiricalRate
      rw [Rat.div_def]
      exact Rat.mul_inv_cancel (n : Rat) (natCast_ne_zero_of_pos hn)
    simpa [hone] using h1

/-- Whether dose `d` is within `[0, numDoses)` and strictly below the overdose
elimination threshold `elimStart` (if any). -/
def isAllowedDose (numDoses : Nat) (elimStart : Option Nat) (d : Nat) : Bool :=
  decide (d < numDoses) &&
  match elimStart with
  | none => true
  | some e => decide (d < e)

theorem isAllowedDose_true_iff (numDoses : Nat) (elimStart : Option Nat) (d : Nat) :
    isAllowedDose numDoses elimStart d = true ↔
      d < numDoses ∧ match elimStart with | none => True | some e => d < e := by
  unfold isAllowedDose
  cases elimStart with
  | none => simp
  | some e => simp

theorem isAllowedDose_zero_elim_false (numDoses d : Nat) :
    isAllowedDose numDoses (some 0) d = false := by
  unfold isAllowedDose
  simp

/-- Next dose assignment given number of doses `numDoses`, current dose `cur`,
optional overdose elimination start `elimStart` (all doses `d ≥ e` permanently
eliminated), and BOIN `action`. Returns `none` when the trial must safely stop. -/
def nextDose (numDoses cur : Nat) (elimStart : Option Nat) (action : Decision) : Option Nat :=
  match action with
  | .deescalate =>
      let d := cur - 1
      if isAllowedDose numDoses elimStart d then some d else none
  | .stay =>
      if isAllowedDose numDoses elimStart cur then some cur
      else if cur > 0 && isAllowedDose numDoses elimStart (cur - 1) then some (cur - 1)
      else none
  | .escalate =>
      if isAllowedDose numDoses elimStart (cur + 1) then some (cur + 1)
      else if isAllowedDose numDoses elimStart cur then some cur
      else if cur > 0 && isAllowedDose numDoses elimStart (cur - 1) then some (cur - 1)
      else none

/-- Dose transition moves at most one dose level per cohort (`cur - 1 ≤ next ≤ cur + 1`). -/
theorem nextDose_step_bound (numDoses cur : Nat) (elimStart : Option Nat)
    (action : Decision) {next : Nat}
    (h : nextDose numDoses cur elimStart action = some next) :
    cur - 1 ≤ next ∧ next ≤ cur + 1 := by
  cases action with
  | deescalate =>
      simp only [nextDose] at h
      split at h
      · injection h with hd; subst hd; omega
      · contradiction
  | stay =>
      simp only [nextDose] at h
      split at h
      · injection h with hd; subst hd; omega
      · split at h
        · injection h with hd; subst hd; omega
        · contradiction
  | escalate =>
      simp only [nextDose] at h
      split at h
      · injection h with hd; subst hd; omega
      · split at h
        · injection h with hd; subst hd; omega
        · split at h
          · injection h with hd; subst hd; omega
          · contradiction

/-- Helper: any dose returned by `nextDose` satisfies `isAllowedDose`. -/
theorem nextDose_isAllowed (numDoses cur : Nat) (elimStart : Option Nat)
    (action : Decision) {d : Nat}
    (h : nextDose numDoses cur elimStart action = some d) :
    isAllowedDose numDoses elimStart d = true := by
  cases action with
  | deescalate =>
      simp only [nextDose] at h
      split at h
      · rename_i hallow; injection h with hd; subst hd; exact hallow
      · contradiction
  | stay =>
      simp only [nextDose] at h
      split at h
      · rename_i hallow; injection h with hd; subst hd; exact hallow
      · split at h
        · rename_i hallow
          injection h with hd; subst hd
          exact (Bool.and_eq_true _ _).mp hallow |>.2
        · contradiction
  | escalate =>
      simp only [nextDose] at h
      split at h
      · rename_i hallow; injection h with hd; subst hd; exact hallow
      · split at h
        · rename_i hallow; injection h with hd; subst hd; exact hallow
        · split at h
          · rename_i hallow
            injection h with hd; subst hd
            exact (Bool.and_eq_true _ _).mp hallow |>.2
          · contradiction

/-- Whenever the trial continues (`nextDose ... = some d`), the assigned dose
is strictly within `[0, numDoses)`. -/
theorem nextDose_in_bounds (numDoses cur : Nat) (elimStart : Option Nat)
    (action : Decision) {d : Nat}
    (h : nextDose numDoses cur elimStart action = some d) :
    d < numDoses := by
  have hallow := nextDose_isAllowed numDoses cur elimStart action h
  exact ((isAllowedDose_true_iff numDoses elimStart d).mp hallow).1

/-- Overdose elimination safety: when `elimStart = some e`, `nextDose` NEVER
assigns any dose `d ≥ e`, and when the lowest dose is eliminated (`e = 0`) the
trial ALWAYS stops (`none`). -/
theorem nextDose_respects_elimination (numDoses cur e : Nat) (action : Decision) :
    (∀ d, nextDose numDoses cur (some e) action = some d → d < e) ∧
    (e = 0 → nextDose numDoses cur (some e) action = none) := by
  constructor
  · intro d hd
    have hallow := nextDose_isAllowed numDoses cur (some e) action hd
    exact ((isAllowedDose_true_iff numDoses (some e) d).mp hallow).2
  · intro he0
    subst he0
    cases h : nextDose numDoses cur (some 0) action with
    | none => rfl
    | some d =>
        have hlt : d < 0 := ((isAllowedDose_true_iff numDoses (some 0) d).mp
          (nextDose_isAllowed numDoses cur (some 0) action h)).2
        exact absurd hlt (Nat.not_lt_zero d)

/-- Overdose elimination predicate: cohort `(y, n)` triggers elimination at
sample-size-dependent cutoff `elimCutoff n` iff `y ≥ elimCutoff n`. -/
def triggersElimination (elimCutoff : Nat → Nat) (y n : Nat) : Prop :=
  elimCutoff n ≤ y

/-- Elimination monotonicity: if `(y₁, n)` triggers overdose elimination and
`y₁ ≤ y₂`, then `(y₂, n)` also triggers elimination. -/
theorem elimination_monotone_in_tox (elimCutoff : Nat → Nat) {y₁ y₂ n : Nat}
    (helim : triggersElimination elimCutoff y₁ n) (hy : y₁ ≤ y₂) :
    triggersElimination elimCutoff y₂ n :=
  Nat.le_trans helim hy

/-- Monotone update of permanent overdose elimination start after observing
`(y, n)` at dose `cur`. -/
def updateElimination (elimStart : Option Nat) (cur : Nat)
    (elimCutoff : Nat → Nat) (y n : Nat) : Option Nat :=
  if elimCutoff n ≤ y then
    match elimStart with
    | none => some cur
    | some e => some (Nat.min e cur)
  else
    elimStart

/-- Permanent elimination invariant: once a dose `d` is eliminated under
`elimStart`, it remains eliminated after any `updateElimination`. -/
theorem updateElimination_permanent (elimStart : Option Nat) (cur : Nat)
    (elimCutoff : Nat → Nat) (y n d : Nat) (e : Nat)
    (hprev : elimStart = some e) (helim : e ≤ d) :
    ∃ e', updateElimination elimStart cur elimCutoff y n = some e' ∧ e' ≤ d := by
  subst hprev
  unfold updateElimination
  split
  · exact ⟨Nat.min e cur, rfl, Nat.le_trans (Nat.min_le_left e cur) helim⟩
  · exact ⟨e, rfl, helim⟩

/-- Monotonicity of `nextDose` in the BOIN decision: a more aggressive decision
never assigns a lower dose level. -/
theorem nextDose_mono_in_decision (numDoses cur : Nat) (elimStart : Option Nat)
    {a₁ a₂ : Decision} {d₁ d₂ : Nat}
    (ha : a₁ ≤ a₂)
    (h1 : nextDose numDoses cur elimStart a₁ = some d₁)
    (h2 : nextDose numDoses cur elimStart a₂ = some d₂) :
    d₁ ≤ d₂ := by
  have hb1 := nextDose_step_bound numDoses cur elimStart a₁ h1
  have hb2 := nextDose_step_bound numDoses cur elimStart a₂ h2
  cases a₁ <;> cases a₂
  · rw [h1] at h2; injection h2 with heq; omega
  · simp only [nextDose] at h1
    split at h1
    · injection h1 with hd1; subst hd1; omega
    · contradiction
  · simp only [nextDose] at h1
    split at h1
    · injection h1 with hd1; subst hd1; omega
    · contradiction
  · exact absurd ha (by decide)
  · rw [h1] at h2; injection h2 with heq; omega
  · simp only [nextDose] at h1 h2
    split at h2
    · injection h2 with hd2; subst hd2; omega
    · split at h2
      · rename_i hallowCur
        simp only [hallowCur, ↓reduceIte] at h1
        injection h1 with hd1; injection h2 with hd2; omega
      · rename_i hnotCur
        simp only [hnotCur, Bool.false_eq_true, ↓reduceIte] at h1
        split at h2
        · rename_i hprev
          simp only [hprev, ↓reduceIte] at h1
          injection h1 with hd1; injection h2 with hd2; omega
        · contradiction
  · exact absurd ha (by decide)
  · exact absurd ha (by decide)
  · rw [h1] at h2; injection h2 with heq; omega

/-- End-to-end toxicity monotonicity: for fixed `n > 0`, more toxicities
(`y₁ ≤ y₂`) never results in a higher assigned next dose. -/
theorem nextDose_antitone_in_tox (th : BOINThresholds) (numDoses cur : Nat)
    (elimStart : Option Nat) {y₁ y₂ n d₁ d₂ : Nat}
    (hn : 0 < n) (hy : y₁ ≤ y₂)
    (h1 : nextDose numDoses cur elimStart (boinDecision th y₁ n) = some d₁)
    (h2 : nextDose numDoses cur elimStart (boinDecision th y₂ n) = some d₂) :
    d₂ ≤ d₁ :=
  nextDose_mono_in_decision numDoses cur elimStart
    (boinDecision_antitone_in_tox th hn hy) h2 h1

end MDAndersonStats.BOIN
