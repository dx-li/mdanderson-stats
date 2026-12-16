/-
Formal verification of randomized two-arm BOP2 and Bayesian sequential
monitoring (RBOP2 / BOP2 / BFMonitor) invariants.

Certifies core decision-rule, open-support boundary, simplex conservation,
one-sided complement-efficacy, cutoff-monotonicity, and arm-allocation
properties implemented in:
  - `src/mdanderson_stats/rbop2_binary.py`
  - `src/mdanderson_stats/rbop2_parametric.py`
  - `src/mdanderson_stats/rbop2_paired.py`
  - `src/mdanderson_stats/bop2_binary.py`
  - `src/mdanderson_stats/bfmonitor_report.py`

Zero external dependencies beyond Lean 4 core (`Init`/`Std`), zero `sorry`,
zero custom axioms.
-/

import MDAndersonStats.Core

namespace MDAndersonStats.RBOP2

/-- Stopping decision at a single interim or final look. -/
inductive StoppingOutcome where
  | futility
  | superiority
  | continue
  deriving DecidableEq, Repr

/-- Valid ordered stopping cutoffs satisfying `0 ≤ pL ≤ pU ≤ 1`. -/
def ValidCutoffs (pL pU : Rat) : Prop :=
  (0 : Rat) ≤ pL ∧ pL ≤ pU ∧ pU ≤ 1

/-- Strictly separated stopping cutoffs satisfying `0 ≤ pL < pU ≤ 1`. -/
def StrictCutoffs (pL pU : Rat) : Prop :=
  (0 : Rat) ≤ pL ∧ pL < pU ∧ pU ≤ 1

/-- Futility stopping predicate (`p ≤ pL`). -/
def triggersFutility (pL p : Rat) : Prop :=
  p ≤ pL

/-- Superiority stopping predicate (`p ≥ pU`). -/
def triggersSuperiority (pU p : Rat) : Prop :=
  pU ≤ p

/-- Strict superiority stopping predicate (`p > pU`). -/
def triggersStrictSuperiority (pU p : Rat) : Prop :=
  pU < p

/-- Decision rule at a single look given cutoffs `(pL, pU)` and posterior `p`. -/
def decideLook (pL pU p : Rat) : StoppingOutcome :=
  if p ≤ pL then
    StoppingOutcome.futility
  else if pU ≤ p then
    StoppingOutcome.superiority
  else
    StoppingOutcome.continue

/-- Evaluate a sequential list of looks `(pL, pU, p)`, stopping at the first
non-continue outcome. -/
def evalSequentialLooks : List (Rat × Rat × Rat) → StoppingOutcome
  | [] => StoppingOutcome.continue
  | (pL, pU, p) :: rest =>
      match decideLook pL pU p with
      | StoppingOutcome.continue => evalSequentialLooks rest
      | outcome => outcome

/-- Sequential absorption: once an interim look produces a stopping decision
(`futility` or `superiority`), no subsequent looks can alter the outcome. -/
theorem evalSequentialLooks_early_stop_absorbs (pL pU p : Rat)
    (rest : List (Rat × Rat × Rat))
    (hstop : decideLook pL pU p ≠ StoppingOutcome.continue) :
    evalSequentialLooks ((pL, pU, p) :: rest) = decideLook pL pU p := by
  unfold evalSequentialLooks
  cases h : decideLook pL pU p with
  | futility => rfl
  | superiority => rfl
  | «continue» => exact absurd h hstop

/-- Open-support upper endpoint invariant (`rbop2_binary.py`): when `pU = 1`
and posterior `p < 1`, neither `p ≥ pU` nor `p > pU` can hold. -/
theorem upper_one_never_triggers_superiority {pU p : Rat}
    (hU : pU = 1) (hp : p < 1) :
    ¬ triggersSuperiority pU p ∧ ¬ triggersStrictSuperiority pU p := by
  subst hU
  constructor
  · intro h
    exact Rat.not_lt.mpr h hp
  · intro h
    exact Rat.not_lt.mpr (Rat.le_of_lt h) hp

/-- Open-support lower endpoint invariant (`rbop2_binary.py`): when `pL = 0`
and posterior `p > 0`, futility (`p ≤ pL`) can never trigger. -/
theorem lower_zero_never_triggers_futility {pL p : Rat}
    (hL : pL = 0) (hp : (0 : Rat) < p) :
    ¬ triggersFutility pL p := by
  subst hL
  intro h
  exact Rat.not_lt.mpr h hp

/-- Under open-support posteriors `0 < p < 1`, setting `pL = 0` and `pU = 1`
always yields `continue`. -/
theorem open_support_unit_cutoffs_continue {p : Rat} (hp : IsStrictProb p) :
    decideLook 0 1 p = StoppingOutcome.continue := by
  have hL : ¬ (p ≤ (0 : Rat)) := lower_zero_never_triggers_futility rfl hp.1
  have hU : ¬ ((1 : Rat) ≤ p) := (upper_one_never_triggers_superiority rfl hp.2).1
  unfold decideLook
  simp [hL, hU]

/-- Exclusivity: under strictly separated cutoffs `pL < pU`, no single
posterior value `p` can simultaneously trigger futility (`p ≤ pL`) and
superiority (`p ≥ pU`). -/
theorem futility_superiority_exclusive {pL pU p : Rat}
    (hsep : pL < pU) :
    ¬ (triggersFutility pL p ∧ triggersSuperiority pU p) := by
  rintro ⟨hf, hs⟩
  have hle : pU ≤ pL := Rat.le_trans hs hf
  exact Rat.not_lt.mpr hle hsep

/-- A posterior strictly between `pL` and `pU` results in `continue`. -/
theorem decideLook_continue_between {pL pU p : Rat}
    (hlow : pL < p) (hhigh : p < pU) :
    decideLook pL pU p = StoppingOutcome.continue := by
  have h1 : ¬ (p ≤ pL) := Rat.not_le.mpr hlow
  have h2 : ¬ (pU ≤ p) := Rat.not_le.mpr hhigh
  unfold decideLook
  simp [h1, h2]

/-- Monotone cutoff tightening for futility: raising `pL₁ ≤ pL₂` expands the
futility stopping region. -/
theorem futility_cutoff_monotone {pL₁ pL₂ p : Rat}
    (hcut : pL₁ ≤ pL₂) (hf : triggersFutility pL₁ p) :
    triggersFutility pL₂ p :=
  Rat.le_trans hf hcut

/-- Monotone cutoff tightening for superiority: lowering `pU₂ ≤ pU₁` expands
the superiority stopping region. -/
theorem superiority_cutoff_antitone {pU₁ pU₂ p : Rat}
    (hcut : pU₂ ≤ pU₁) (hs : triggersSuperiority pU₁ p) :
    triggersSuperiority pU₂ p :=
  Rat.le_trans hcut hs

/-- Three-outcome stopping probability distribution `(pFut, pSup, pInc)` across
any sequential stopping tree. -/
structure StoppingDistribution where
  pFut : Rat
  pSup : Rat
  pInc : Rat
  hFut : (0 : Rat) ≤ pFut
  hSup : (0 : Rat) ≤ pSup
  hInc : (0 : Rat) ≤ pInc
  hSum : pFut + pSup + pInc = 1

/-- Helper: adding a non-negative rational on the right cannot decrease a value. -/
private theorem le_add_of_nonneg_right {x y : Rat} (hy : (0 : Rat) ≤ y) :
    x ≤ x + y := by
  have h : x + 0 ≤ x + y := Rat.add_le_add_left.mpr hy
  simpa [Rat.add_zero] using h

/-- Helper: adding a non-negative rational on the left cannot decrease a value. -/
private theorem le_add_of_nonneg_left {x y : Rat} (hx : (0 : Rat) ≤ x) :
    y ≤ x + y := by
  have h : 0 + y ≤ x + y := Rat.add_le_add_right.mpr hx
  simpa [Rat.zero_add] using h

/-- Simplex conservation: `[pFut, pSup, pInc]` forms a valid probability
simplex. -/
theorem stoppingDistribution_isSimplex (d : StoppingDistribution) :
    IsSimplex [d.pFut, d.pSup, d.pInc] := by
  constructor
  · intro q hq
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with rfl | rfl | rfl
    · exact d.hFut
    · exact d.hSup
    · exact d.hInc
  · simp [List.sum_cons, List.sum_nil, Rat.add_zero]
    have hcomm : d.pFut + (d.pSup + d.pInc) = d.pFut + d.pSup + d.pInc :=
      (Rat.add_assoc d.pFut d.pSup d.pInc).symm
    rw [hcomm, d.hSum]

/-- Early-stop probability `pFut + pSup` never exceeds `1`, and inconclusive
probability lies in `[0, 1]`. -/
theorem stoppingDistribution_bounds (d : StoppingDistribution) :
    d.pFut + d.pSup ≤ 1 ∧ IsProb d.pInc := by
  have hEarlyLe : d.pFut + d.pSup ≤ d.pFut + d.pSup + d.pInc :=
    le_add_of_nonneg_right d.hInc
  rw [d.hSum] at hEarlyLe
  have hNonnegEarly : (0 : Rat) ≤ d.pFut + d.pSup :=
    Rat.le_trans d.hFut (le_add_of_nonneg_right d.hSup)
  have hIncLe : d.pInc ≤ d.pFut + d.pSup + d.pInc :=
    le_add_of_nonneg_left hNonnegEarly
  rw [d.hSum] at hIncLe
  exact ⟨hEarlyLe, ⟨d.hInc, hIncLe⟩⟩

/-- One-sided `futility_only` policy identity (`bfmonitor_report.py`):
when superiority monitoring is disabled (`pSup = 0`), the complement-efficacy
probability `1 - pFut` equals the inconclusive probability `pInc` identically. -/
theorem futility_only_complement_efficacy (d : StoppingDistribution)
    (hNoSup : d.pSup = 0) :
    1 - d.pFut = d.pInc := by
  have hsum : d.pFut + d.pInc = 1 := by
    have h := d.hSum
    rw [hNoSup, Rat.add_zero] at h
    exact h
  rw [← hsum]
  rw [Rat.add_comm d.pFut d.pInc]
  rw [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]

/-- One-sided `superiority_only` policy identity (`bfmonitor_report.py`):
when futility monitoring is disabled (`pFut = 0`), `1 - pSup = pInc`. -/
theorem superiority_only_complement_inconclusive (d : StoppingDistribution)
    (hNoFut : d.pFut = 0) :
    1 - d.pSup = d.pInc := by
  have hsum : d.pSup + d.pInc = 1 := by
    have h := d.hSum
    rw [hNoFut, Rat.zero_add] at h
    exact h
  rw [← hsum]
  rw [Rat.add_comm d.pSup d.pInc]
  rw [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]

/-- Allocation-ratio experimental arm size for integer ratio `r : 1` and total
sample size `n`. -/
def experimentalArmSize (r n : Nat) : Nat :=
  (r * n) / (r + 1)

/-- Allocation-ratio control arm size `n - nE`. -/
def controlArmSize (r n : Nat) : Nat :=
  n - experimentalArmSize r n

/-- Experimental arm size under integer allocation ratio `r : 1` never exceeds
total sample size `n`. -/
theorem armSplit_experimental_le (r n : Nat) :
    experimentalArmSize r n ≤ n := by
  unfold experimentalArmSize
  have hle : r * n ≤ (r + 1) * n := Nat.mul_le_mul_right n (Nat.le_succ r)
  exact Nat.div_le_of_le_mul hle

/-- Allocation-ratio arm splitting conserves total sample size:
`nE + nC = n` and `nE ≤ n`. -/
theorem armSplit_conservation (r n : Nat) :
    experimentalArmSize r n + controlArmSize r n = n ∧
    experimentalArmSize r n ≤ n := by
  have hle : experimentalArmSize r n ≤ n := armSplit_experimental_le r n
  exact ⟨Nat.add_sub_of_le hle, hle⟩

end MDAndersonStats.RBOP2
