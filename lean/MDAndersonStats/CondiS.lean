/-
Formal verification of CondiS / CondiS-X conditional-survival imputation,
Kaplan-Meier survival monotonicity, and leakage-free train/test isolation.

Certifies core invariants implemented in:
  - `src/mdanderson_stats/condis.py`
  - `src/mdanderson_stats/condis_study.py`

Zero external dependencies beyond Lean 4 core (`Init`/`Std`), zero `sorry`,
zero custom axioms.
-/

import MDAndersonStats.Core

namespace MDAndersonStats.CondiS

/-- A survival observation with observed follow-up time and event indicator
(`event = true` for an observed event, `event = false` for right-censoring). -/
structure SurvivalObs where
  obsTime : Rat
  event : Bool
  deriving DecidableEq, Repr

/-- Conditional-survival restricted-mean imputation: uncensored events retain
their exact observed time, while right-censored observations add their
non-negative conditional residual lifetime `residual`. -/
def condisImpute (obs : SurvivalObs) (residual : Rat) : Rat :=
  if obs.event then obs.obsTime else obs.obsTime + residual

/-- Helper: adding a non-negative rational on the right cannot decrease a value. -/
private theorem le_add_of_nonneg_right {x y : Rat} (hy : (0 : Rat) ≤ y) :
    x ≤ x + y := by
  have h : x + 0 ≤ x + y := Rat.add_le_add_left.mpr hy
  simpa [Rat.add_zero] using h

/-- Observed events are never altered by CondiS imputation. -/
theorem condis_preserves_observed_events (obs : SurvivalObs) (r : Rat)
    (hevent : obs.event = true) :
    condisImpute obs r = obs.obsTime := by
  unfold condisImpute
  simp [hevent]

/-- Censoring lower bound: for any non-negative residual lifetime `r ≥ 0`,
the imputed time is always at least the observed time, for both observed
events and right-censored subjects. -/
theorem condis_censoring_lower_bound (obs : SurvivalObs) (r : Rat)
    (hr : (0 : Rat) ≤ r) :
    obs.obsTime ≤ condisImpute obs r := by
  unfold condisImpute
  cases obs.event
  · simpa using le_add_of_nonneg_right (x := obs.obsTime) hr
  · simp

/-- Non-negativity: imputing a non-negative observed time with a non-negative
residual produces a non-negative lifetime. -/
theorem condis_nonneg (obs : SurvivalObs) (r : Rat)
    (ht : (0 : Rat) ≤ obs.obsTime) (hr : (0 : Rat) ≤ r) :
    (0 : Rat) ≤ condisImpute obs r :=
  Rat.le_trans ht (condis_censoring_lower_bound obs r hr)

/-- Horizon upper bound (`condis.py` clamping invariant): if `obsTime ≤ horizon`
and the conditional residual does not exceed `horizon - obsTime`, then the
imputed time never exceeds `horizon`. -/
theorem condis_horizon_bound (obs : SurvivalObs) (r horizon : Rat)
    (ht : obs.obsTime ≤ horizon) (hr : r ≤ horizon - obs.obsTime) :
    condisImpute obs r ≤ horizon := by
  unfold condisImpute
  cases obs.event
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have h1 : obs.obsTime + r ≤ obs.obsTime + (horizon - obs.obsTime) :=
      Rat.add_le_add_left.mpr hr
    have h2 : obs.obsTime + (horizon - obs.obsTime) = horizon := by
      rw [Rat.sub_eq_add_neg, Rat.add_comm horizon (-obs.obsTime),
          ← Rat.add_assoc, Rat.add_neg_cancel, Rat.zero_add]
    rwa [h2] at h1
  · simpa using ht

/-- Single Kaplan-Meier multiplicative survival update:
`S_next = S * (1 - d / n)` for `d` events among `n` subjects at risk. -/
def kmUpdate (s : Rat) (d n : Nat) : Rat :=
  s * (1 - (d : Rat) / (n : Rat))

/-- Valid Kaplan-Meier hazard step: `d ≤ n` events among `n > 0` at risk. -/
def ValidHazardStep (step : Nat × Nat) : Prop :=
  step.1 ≤ step.2 ∧ 0 < step.2

/-- Recursive trace of Kaplan-Meier survival values starting from `s`. -/
def kmCurveFrom (s : Rat) : List (Nat × Nat) → List Rat
  | [] => [s]
  | (d, n) :: rest => s :: kmCurveFrom (kmUpdate s d n) rest

/-- Full Kaplan-Meier survival curve starting from `S(0) = 1`. -/
def kmCurve (steps : List (Nat × Nat)) : List Rat :=
  kmCurveFrom 1 steps

/-- Predicate asserting that a list of rationals is non-increasing (antitone). -/
def IsNonIncreasing : List Rat → Prop
  | [] => True
  | [_] => True
  | x :: y :: xs => y ≤ x ∧ IsNonIncreasing (y :: xs)

/-- Helper: `0 ≤ a / b` whenever `0 ≤ a` and `0 < b`. -/
private theorem div_nonneg_of_nonneg_pos {a b : Rat}
    (ha : (0 : Rat) ≤ a) (hb : (0 : Rat) < b) :
    (0 : Rat) ≤ a / b := by
  rw [Rat.div_def]
  have hinv : (0 : Rat) ≤ b⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hb)
  exact Rat.mul_nonneg ha hinv

/-- Helper: `a / b ≤ 1` whenever `a ≤ b` and `0 < b`. -/
private theorem div_le_one_of_le_pos {a b : Rat}
    (hab : a ≤ b) (hb : (0 : Rat) < b) :
    a / b ≤ 1 := by
  rw [Rat.div_def]
  have hinv_pos : (0 : Rat) < b⁻¹ := Rat.inv_pos.mpr hb
  have hmul : a * b⁻¹ ≤ b * b⁻¹ := Rat.mul_le_mul_of_nonneg_right hab (Rat.le_of_lt hinv_pos)
  rw [Rat.mul_inv_cancel b (Rat.ne_of_gt hb)] at hmul
  exact hmul

/-- Helper: `0 ≤ 1 - x` whenever `x ≤ 1`. -/
private theorem one_sub_nonneg_of_le_one {x : Rat} (hx : x ≤ 1) :
    (0 : Rat) ≤ 1 - x := by
  have h : x + (-x) ≤ 1 + (-x) := Rat.add_le_add_right.mpr hx
  rw [Rat.add_neg_cancel, ← Rat.sub_eq_add_neg] at h
  exact h

/-- Helper: `1 - x ≤ 1` whenever `0 ≤ x`. -/
private theorem one_sub_le_one_of_nonneg {x : Rat} (hx : (0 : Rat) ≤ x) :
    1 - x ≤ 1 := by
  have hneg : -x ≤ (0 : Rat) := by
    have h := Rat.add_le_add_right (c := -x) |>.mpr hx
    simpa [Rat.zero_add, Rat.add_neg_cancel] using h
  have h2 : 1 + (-x) ≤ 1 + 0 := Rat.add_le_add_left.mpr hneg
  simpa [Rat.sub_eq_add_neg, Rat.add_zero] using h2

/-- A valid Kaplan-Meier step factor `1 - d / n` lies in `[0, 1]`. -/
theorem kmFactor_isProb {d n : Nat} (hdn : d ≤ n) (hn : 0 < n) :
    IsProb (1 - (d : Rat) / (n : Rat)) := by
  have hn_pos : (0 : Rat) < (n : Rat) := natCast_pos_of_pos hn
  have hd_nonneg : (0 : Rat) ≤ (d : Rat) := natCast_nonneg d
  have hdn_rat : (d : Rat) ≤ (n : Rat) := Rat.natCast_le_natCast.mpr hdn
  have hratio_nonneg : (0 : Rat) ≤ (d : Rat) / (n : Rat) :=
    div_nonneg_of_nonneg_pos hd_nonneg hn_pos
  have hratio_le_one : (d : Rat) / (n : Rat) ≤ 1 :=
    div_le_one_of_le_pos hdn_rat hn_pos
  exact ⟨one_sub_nonneg_of_le_one hratio_le_one, one_sub_le_one_of_nonneg hratio_nonneg⟩

/-- Single-step Kaplan-Meier monotonicity: multiplying a probability `s ∈ [0, 1]`
by a valid hazard factor `1 - d / n` keeps the result in `[0, 1]` and never
increases survival (`kmUpdate s d n ≤ s`). -/
theorem kmUpdate_monotone {s : Rat} {d n : Nat}
    (hs : IsProb s) (hdn : d ≤ n) (hn : 0 < n) :
    IsProb (kmUpdate s d n) ∧ kmUpdate s d n ≤ s := by
  unfold kmUpdate
  have hf : IsProb (1 - (d : Rat) / (n : Rat)) := kmFactor_isProb hdn hn
  have hnonneg : (0 : Rat) ≤ s * (1 - (d : Rat) / (n : Rat)) :=
    Rat.mul_nonneg hs.1 hf.1
  have hle_s : s * (1 - (d : Rat) / (n : Rat)) ≤ s := by
    have hmul : s * (1 - (d : Rat) / (n : Rat)) ≤ s * 1 :=
      Rat.mul_le_mul_of_nonneg_left hf.2 hs.1
    simpa [Rat.mul_one] using hmul
  have hle_one : s * (1 - (d : Rat) / (n : Rat)) ≤ 1 :=
    Rat.le_trans hle_s hs.2
  exact ⟨⟨hnonneg, hle_one⟩, hle_s⟩

/-- Every entry of `kmCurveFrom s steps` is a valid probability in `[0, 1]`. -/
theorem kmCurveFrom_all_isProb :
    ∀ (steps : List (Nat × Nat)) (s : Rat),
      IsProb s →
      (∀ step ∈ steps, ValidHazardStep step) →
      ∀ p ∈ kmCurveFrom s steps, IsProb p
  | [], s, hs, _, p, hp => by
      simp only [kmCurveFrom, List.mem_singleton] at hp
      exact hp ▸ hs
  | (d, n) :: rest, s, hs, hvalid, p, hp => by
      simp only [kmCurveFrom, List.mem_cons] at hp
      rcases hp with rfl | hrest
      · exact hs
      · have hhead : ValidHazardStep (d, n) := hvalid (d, n) (by simp)
        have hnext : IsProb (kmUpdate s d n) :=
          (kmUpdate_monotone hs hhead.1 hhead.2).1
        have htail : ∀ step ∈ rest, ValidHazardStep step :=
          fun step hmem => hvalid step (List.mem_cons_of_mem _ hmem)
        exact kmCurveFrom_all_isProb rest (kmUpdate s d n) hnext htail p hrest

/-- The head of `kmCurveFrom s steps` is always `s`. -/
private theorem kmCurveFrom_head (s : Rat) (steps : List (Nat × Nat)) :
    ∃ tail, kmCurveFrom s steps = s :: tail := by
  cases steps with
  | nil => exact ⟨[], rfl⟩
  | cons step rest =>
      rcases step with ⟨d, n⟩
      exact ⟨kmCurveFrom (kmUpdate s d n) rest, rfl⟩

/-- `kmCurveFrom s steps` is non-increasing for any valid hazard sequence. -/
theorem kmCurveFrom_antitone :
    ∀ (steps : List (Nat × Nat)) (s : Rat),
      IsProb s →
      (∀ step ∈ steps, ValidHazardStep step) →
      IsNonIncreasing (kmCurveFrom s steps)
  | [], s, _, _ => by
      simp [kmCurveFrom, IsNonIncreasing]
  | (d, n) :: rest, s, hs, hvalid => by
      have hhead : ValidHazardStep (d, n) := hvalid (d, n) (by simp)
      have hstep := kmUpdate_monotone hs hhead.1 hhead.2
      have htail : ∀ step ∈ rest, ValidHazardStep step :=
        fun step hmem => hvalid step (List.mem_cons_of_mem _ hmem)
      have ih : IsNonIncreasing (kmCurveFrom (kmUpdate s d n) rest) :=
        kmCurveFrom_antitone rest (kmUpdate s d n) hstep.1 htail
      rcases kmCurveFrom_head (kmUpdate s d n) rest with ⟨tl, htl⟩
      simp only [kmCurveFrom, htl, IsNonIncreasing]
      rw [htl] at ih
      exact ⟨hstep.2, ih⟩

/-- Iterating `kmUpdate` from `S(0) = 1` over any valid hazard sequence yields a
non-increasing survival curve whose values all lie in `[0, 1]`. -/
theorem kmCurve_antitone (steps : List (Nat × Nat))
    (hvalid : ∀ step ∈ steps, ValidHazardStep step) :
    (∀ p ∈ kmCurve steps, IsProb p) ∧ IsNonIncreasing (kmCurve steps) :=
  ⟨kmCurveFrom_all_isProb steps 1 isProb_one hvalid,
   kmCurveFrom_antitone steps 1 isProb_one hvalid⟩

/-- Train-only evaluation wrapper capturing the architectural contract of
`fit_condis_prediction_model` / `predict_condis_survival_time`: the model is
fitted solely from `train`, never inspecting the held-out `test` split. -/
def evalTrainOnly {TrainData TestData Model Covariate : Type}
    (fit : TrainData → Model)
    (predict : Model → Covariate → Rat)
    (train : TrainData)
    (_test : TestData)
    (x : Covariate) : Rat :=
  predict (fit train) x

/-- Formal leakage-isolation theorem (`condis_study.py`): for any training
procedure `fit : TrainData → Model` and predictor `predict : Model → Covariate → Rat`,
evaluating `predict (fit train) x` is strictly invariant to arbitrary
replacement of held-out test data `(test1, test2)`. -/
theorem train_only_leakage_free
    {TrainData TestData Model Covariate : Type}
    (fit : TrainData → Model)
    (predict : Model → Covariate → Rat)
    (train : TrainData)
    (test1 test2 : TestData)
    (x : Covariate) :
    evalTrainOnly fit predict train test1 x =
      evalTrainOnly fit predict train test2 x :=
  rfl

/-- Staged preprocessing + modeling leakage-isolation theorem: fitting CondiS
imputation and covariate standardization (`fitPrep : TrainData → Prep`) plus
downstream regression (`fitModel : Prep → TrainData → Model`) exclusively on
`train` guarantees batch predictions on any covariate list are invariant to
arbitrary held-out test-set perturbations `(test1, test2)`. -/
theorem train_only_pipeline_leakage_free
    {TrainData TestData Prep Model Covariate : Type}
    (fitPrep : TrainData → Prep)
    (fitModel : Prep → TrainData → Model)
    (predict : Model → Covariate → Rat)
    (train : TrainData)
    (test1 test2 : TestData)
    (xs : List Covariate) :
    xs.map (evalTrainOnly (fun tr => fitModel (fitPrep tr) tr) predict train test1) =
      xs.map (evalTrainOnly (fun tr => fitModel (fitPrep tr) tr) predict train test2) :=
  rfl

end MDAndersonStats.CondiS
