/-
Formal verification of conjugate Beta-Binomial and Dirichlet-Multinomial
effective sample size (ESS), posterior-mean shrinkage, monotonicity, and
simplex conservation invariants.

Certifies core properties implemented in:
  - `src/mdanderson_stats/conjugate_ess.py`
  - `src/mdanderson_stats/bayes_ess_study.py`
  - `src/mdanderson_stats/beta_binomial.py`
  - `src/mdanderson_stats/boin12.py`
  - `src/mdanderson_stats/uboin.py`

Zero external dependencies beyond Lean 4 core (`Init`/`Std`), zero `sorry`,
zero custom axioms.
-/

import MDAndersonStats.Core

namespace MDAndersonStats.ConjugateESS

/-- Prior or posterior mean of a `Beta(a, b)` distribution: `a / (a + b)`. -/
def betaMean (a b : Rat) : Rat :=
  a / (a + b)

/-- Prior or posterior effective sample size (ESS) of `Beta(a, b)`: `a + b`. -/
def betaESS (a b : Rat) : Rat :=
  a + b

/-- Dirichlet-Multinomial prior/posterior effective sample size: `∑ α_k`. -/
def dirichletESS (alphas : List Rat) : Rat :=
  alphas.sum

/-- Dirichlet-Multinomial mean vector `[α_1 / ∑ α, …, α_K / ∑ α]`. -/
def dirichletMeans (alphas : List Rat) : List Rat :=
  let total := alphas.sum
  alphas.map (fun α => α / total)

/-- Helper: `a < c` from `a < b` and `b ≤ c`. -/
private theorem rat_lt_of_lt_of_le {a b c : Rat} (hab : a < b) (hbc : b ≤ c) :
    a < c :=
  Rat.not_le.mp (fun hca => Rat.not_lt.mpr (Rat.le_trans hbc hca) hab)

/-- Helper: `a < c` from `a < b` and `b < c`. -/
private theorem rat_lt_trans {a b c : Rat} (hab : a < b) (hbc : b < c) :
    a < c :=
  rat_lt_of_lt_of_le hab (Rat.le_of_lt hbc)

/-- Helper: sum of two strictly positive rationals is strictly positive. -/
private theorem add_pos_of_pos {x y : Rat} (hx : (0 : Rat) < x) (hy : (0 : Rat) < y) :
    (0 : Rat) < x + y := by
  have h1 : x + 0 < x + y := Rat.add_lt_add_left.mpr hy
  rw [Rat.add_zero] at h1
  exact rat_lt_trans hx h1

/-- Helper: adding a non-negative rational on the right preserves positivity. -/
private theorem add_pos_of_pos_nonneg {x y : Rat}
    (hx : (0 : Rat) < x) (hy : (0 : Rat) ≤ y) :
    (0 : Rat) < x + y := by
  have h1 : x + 0 ≤ x + y := Rat.add_le_add_left.mpr hy
  rw [Rat.add_zero] at h1
  exact rat_lt_of_lt_of_le hx h1

/-- Helper: `0 < x / y` whenever `0 < x` and `0 < y`. -/
private theorem div_pos_of_pos {x y : Rat} (hx : (0 : Rat) < x) (hy : (0 : Rat) < y) :
    (0 : Rat) < x / y := by
  rw [Rat.div_def]
  exact Rat.mul_pos hx (Rat.inv_pos.mpr hy)

/-- Helper: `x / y < 1` whenever `x < y` and `0 < y`. -/
private theorem div_lt_one_of_lt_pos {x y : Rat} (hxy : x < y) (hy : (0 : Rat) < y) :
    x / y < 1 := by
  rw [Rat.div_def]
  have hinv : (0 : Rat) < y⁻¹ := Rat.inv_pos.mpr hy
  have hmul : x * y⁻¹ < y * y⁻¹ := Rat.mul_lt_mul_of_pos_right hxy hinv
  rwa [Rat.mul_inv_cancel y (Rat.ne_of_gt hy)] at hmul

/-- Helper: `(a + b) / c = a / c + b / c`. -/
private theorem add_div_eq (a b c : Rat) :
    (a + b) / c = a / c + b / c := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.add_mul]

/-- Helper: `(a / c) * (b / d)` cancellation when `c = b ≠ 0`:
`(x / d) * (y / x) = y / d` for `x ≠ 0`. -/
private theorem div_mul_div_cancel_left {x y d : Rat} (hx : x ≠ 0) :
    (x / d) * (y / x) = y / d := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def]
  calc
    (x * d⁻¹) * (y * x⁻¹) = (x * x⁻¹) * (y * d⁻¹) := by
      rw [Rat.mul_comm y x⁻¹, ← Rat.mul_assoc, Rat.mul_assoc x d⁻¹ x⁻¹,
          Rat.mul_comm d⁻¹ x⁻¹, ← Rat.mul_assoc, Rat.mul_assoc (x * x⁻¹) d⁻¹ y,
          Rat.mul_comm d⁻¹ y]
    _ = 1 * (y * d⁻¹) := by rw [Rat.mul_inv_cancel x hx]
    _ = y * d⁻¹ := Rat.one_mul _

/-- Helper: for `y ≤ n`, `(y : Rat) + ((n - y : Nat) : Rat) = (n : Rat)`. -/
private theorem natCast_add_sub_eq {y n : Nat} (hyn : y ≤ n) :
    (y : Rat) + ((n - y : Nat) : Rat) = (n : Rat) := by
  have hnat : y + (n - y) = n := Nat.add_sub_of_le hyn
  rw [← Rat.natCast_add, hnat]

/-- The mean of any `Beta(a, b)` distribution with `a > 0, b > 0` lies strictly
in `(0, 1)`. -/
theorem betaMean_is_strict_prob {a b : Rat}
    (ha : (0 : Rat) < a) (hb : (0 : Rat) < b) :
    IsStrictProb (betaMean a b) := by
  unfold betaMean
  have hab : (0 : Rat) < a + b := add_pos_of_pos ha hb
  have halt : a < a + b := by
    have h : a + 0 < a + b := Rat.add_lt_add_left.mpr hb
    simpa [Rat.add_zero] using h
  exact ⟨div_pos_of_pos ha hab, div_lt_one_of_lt_pos halt hab⟩

/-- Prior ESS `a + b` is strictly positive whenever `a > 0, b > 0`. -/
theorem betaESS_pos {a b : Rat} (ha : (0 : Rat) < a) (hb : (0 : Rat) < b) :
    (0 : Rat) < betaESS a b :=
  add_pos_of_pos ha hb

/-- Conjugate ESS additivity: updating `Beta(a, b)` with `y` successes out of
`n` Bernoulli trials (`y ≤ n`) increases effective sample size by exactly `n`. -/
theorem betaESS_additive (a b : Rat) {y n : Nat} (hyn : y ≤ n) :
    betaESS (a + (y : Rat)) (b + ((n - y : Nat) : Rat)) =
      betaESS a b + (n : Rat) := by
  unfold betaESS
  calc
    (a + (y : Rat)) + (b + ((n - y : Nat) : Rat))
      = (a + b) + ((y : Rat) + ((n - y : Nat) : Rat)) := by
          rw [Rat.add_assoc a (y : Rat), ← Rat.add_assoc (y : Rat) b,
              Rat.add_comm (y : Rat) b, Rat.add_assoc b (y : Rat),
              ← Rat.add_assoc a b]
    _ = (a + b) + (n : Rat) := by rw [natCast_add_sub_eq hyn]

/-- Posterior Beta mean remains strictly in `(0, 1)` after observing any
`y ≤ n` binomial counts. -/
theorem betaPosteriorMean_is_strict_prob {a b : Rat} {y n : Nat}
    (ha : (0 : Rat) < a) (hb : (0 : Rat) < b) :
    IsStrictProb (betaMean (a + (y : Rat)) (b + ((n - y : Nat) : Rat))) :=
  betaMean_is_strict_prob
    (add_pos_of_pos_nonneg ha (natCast_nonneg y))
    (add_pos_of_pos_nonneg hb (natCast_nonneg (n - y)))

/-- Conjugate shrinkage identity: the `Beta(a + y, b + n - y)` posterior mean
is an exact convex combination of the prior mean `betaMean a b` (weighted by
`ESS / (ESS + n)`) and the empirical rate `y / n` (weighted by `n / (ESS + n)`). -/
theorem betaPosteriorMean_convex_combination {a b : Rat} {y n : Nat}
    (ha : (0 : Rat) < a) (hb : (0 : Rat) < b) (hn : 0 < n) (hyn : y ≤ n) :
    betaMean (a + (y : Rat)) (b + ((n - y : Nat) : Rat)) =
      (betaESS a b / (betaESS a b + (n : Rat))) * betaMean a b +
        ((n : Rat) / (betaESS a b + (n : Rat))) * empiricalRate y n := by
  have hess_pos : (0 : Rat) < betaESS a b := betaESS_pos ha hb
  have hess_ne : betaESS a b ≠ 0 := Rat.ne_of_gt hess_pos
  have hn_ne : (n : Rat) ≠ 0 := natCast_ne_zero_of_pos hn
  have hdenom :
      (a + (y : Rat)) + (b + ((n - y : Nat) : Rat)) = betaESS a b + (n : Rat) :=
    betaESS_additive a b hyn
  unfold betaMean empiricalRate
  rw [hdenom, add_div_eq]
  have h1 : (betaESS a b / (betaESS a b + (n : Rat))) * (a / (a + b)) =
      a / (betaESS a b + (n : Rat)) := by
    change (betaESS a b / (betaESS a b + (n : Rat))) * (a / betaESS a b) =
      a / (betaESS a b + (n : Rat))
    exact div_mul_div_cancel_left hess_ne
  have h2 : ((n : Rat) / (betaESS a b + (n : Rat))) * ((y : Rat) / (n : Rat)) =
      (y : Rat) / (betaESS a b + (n : Rat)) :=
    div_mul_div_cancel_left hn_ne
  rw [h1, h2]

/-- Strict monotonicity of the conjugate posterior mean in the observed success
count `y` for fixed sample size `n`. -/
theorem betaPosteriorMean_strict_monotone_in_successes {a b : Rat} {y₁ y₂ n : Nat}
    (ha : (0 : Rat) < a) (hb : (0 : Rat) < b) (hlt : y₁ < y₂) (hy₂ : y₂ ≤ n) :
    betaMean (a + (y₁ : Rat)) (b + ((n - y₁ : Nat) : Rat)) <
      betaMean (a + (y₂ : Rat)) (b + ((n - y₂ : Nat) : Rat)) := by
  have hy₁ : y₁ ≤ n := Nat.le_trans (Nat.le_of_lt hlt) hy₂
  have hden₁ :
      (a + (y₁ : Rat)) + (b + ((n - y₁ : Nat) : Rat)) = betaESS a b + (n : Rat) :=
    betaESS_additive a b hy₁
  have hden₂ :
      (a + (y₂ : Rat)) + (b + ((n - y₂ : Nat) : Rat)) = betaESS a b + (n : Rat) :=
    betaESS_additive a b hy₂
  have hden_pos : (0 : Rat) < betaESS a b + (n : Rat) :=
    add_pos_of_pos_nonneg (betaESS_pos ha hb) (natCast_nonneg n)
  have hnum_lt : a + (y₁ : Rat) < a + (y₂ : Rat) :=
    Rat.add_lt_add_left.mpr (Rat.natCast_lt_natCast.mpr hlt)
  unfold betaMean
  rw [hden₁, hden₂, Rat.div_def, Rat.div_def]
  exact Rat.mul_lt_mul_of_pos_right hnum_lt (Rat.inv_pos.mpr hden_pos)

/-- Weak monotonicity of the conjugate posterior mean in observed successes `y`. -/
theorem betaPosteriorMean_monotone_in_successes {a b : Rat} {y₁ y₂ n : Nat}
    (ha : (0 : Rat) < a) (hb : (0 : Rat) < b) (hle : y₁ ≤ y₂) (hy₂ : y₂ ≤ n) :
    betaMean (a + (y₁ : Rat)) (b + ((n - y₁ : Nat) : Rat)) ≤
      betaMean (a + (y₂ : Rat)) (b + ((n - y₂ : Nat) : Rat)) := by
  rcases Nat.eq_or_lt_of_le hle with rfl | hlt
  · exact Rat.le_refl
  · exact Rat.le_of_lt (betaPosteriorMean_strict_monotone_in_successes ha hb hlt hy₂)

/-- Helper: convex combination of two rationals lies between their `min` and `max`. -/
private theorem convex_combination_bounds {w₁ w₂ x y : Rat}
    (hw₁ : (0 : Rat) ≤ w₁) (hw₂ : (0 : Rat) ≤ w₂) (hsum : w₁ + w₂ = 1) :
    min x y ≤ w₁ * x + w₂ * y ∧ w₁ * x + w₂ * y ≤ max x y := by
  have hmin_x : min x y ≤ x := by
    change (if x ≤ y then x else y) ≤ x
    split
    · exact Rat.le_refl
    · rename_i h
      exact Rat.le_of_lt (Rat.not_le.mp h)
  have hmin_y : min x y ≤ y := by
    change (if x ≤ y then x else y) ≤ y
    split
    · assumption
    · exact Rat.le_refl
  have hmax_x : x ≤ max x y := by
    change x ≤ (if x ≤ y then y else x)
    split
    · assumption
    · exact Rat.le_refl
  have hmax_y : y ≤ max x y := by
    change y ≤ (if x ≤ y then y else x)
    split
    · exact Rat.le_refl
    · rename_i h
      exact Rat.le_of_lt (Rat.not_le.mp h)
  have hlow₁ : w₁ * min x y ≤ w₁ * x := Rat.mul_le_mul_of_nonneg_left hmin_x hw₁
  have hlow₂ : w₂ * min x y ≤ w₂ * y := Rat.mul_le_mul_of_nonneg_left hmin_y hw₂
  have hhigh₁ : w₁ * x ≤ w₁ * max x y := Rat.mul_le_mul_of_nonneg_left hmax_x hw₁
  have hhigh₂ : w₂ * y ≤ w₂ * max x y := Rat.mul_le_mul_of_nonneg_left hmax_y hw₂
  have hlow_sum : w₁ * min x y + w₂ * min x y ≤ w₁ * x + w₂ * y :=
    Rat.le_trans (Rat.add_le_add_right.mpr hlow₁) (Rat.add_le_add_left.mpr hlow₂)
  have hhigh_sum : w₁ * x + w₂ * y ≤ w₁ * max x y + w₂ * max x y :=
    Rat.le_trans (Rat.add_le_add_right.mpr hhigh₁) (Rat.add_le_add_left.mpr hhigh₂)
  rw [← Rat.add_mul, hsum, Rat.one_mul] at hlow_sum hhigh_sum
  exact ⟨hlow_sum, hhigh_sum⟩

/-- Shrinkage bounds: the `Beta(a + y, b + n - y)` posterior mean always lies
between `min(betaMean a b, empiricalRate y n)` and
`max(betaMean a b, empiricalRate y n)`. -/
theorem betaPosteriorMean_bounds {a b : Rat} {y n : Nat}
    (ha : (0 : Rat) < a) (hb : (0 : Rat) < b) (hn : 0 < n) (hyn : y ≤ n) :
    min (betaMean a b) (empiricalRate y n) ≤
        betaMean (a + (y : Rat)) (b + ((n - y : Nat) : Rat)) ∧
      betaMean (a + (y : Rat)) (b + ((n - y : Nat) : Rat)) ≤
        max (betaMean a b) (empiricalRate y n) := by
  rw [betaPosteriorMean_convex_combination ha hb hn hyn]
  have hess_pos : (0 : Rat) < betaESS a b := betaESS_pos ha hb
  have hn_pos : (0 : Rat) < (n : Rat) := natCast_pos_of_pos hn
  have htot_pos : (0 : Rat) < betaESS a b + (n : Rat) :=
    add_pos_of_pos hess_pos hn_pos
  have hw₁ : (0 : Rat) ≤ betaESS a b / (betaESS a b + (n : Rat)) :=
    Rat.le_of_lt (div_pos_of_pos hess_pos htot_pos)
  have hw₂ : (0 : Rat) ≤ (n : Rat) / (betaESS a b + (n : Rat)) :=
    Rat.le_of_lt (div_pos_of_pos hn_pos htot_pos)
  have hsum :
      betaESS a b / (betaESS a b + (n : Rat)) +
        (n : Rat) / (betaESS a b + (n : Rat)) = 1 := by
    rw [← add_div_eq, Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt htot_pos)]
  exact convex_combination_bounds hw₁ hw₂ hsum

/-- Helper: dividing every element of a list by `total` scales the sum by `total`. -/
private theorem list_map_div_sum (xs : List Rat) (total : Rat) :
    (xs.map (fun x => x / total)).sum = xs.sum / total := by
  induction xs with
  | nil =>
      simp [Rat.div_def, Rat.zero_mul]
  | cons x rest ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      rw [← add_div_eq]

/-- Helper: a non-empty list of strictly positive rationals has strictly positive sum. -/
theorem dirichletESS_pos :
    ∀ (alphas : List Rat),
      alphas ≠ [] →
      (∀ α ∈ alphas, (0 : Rat) < α) →
      (0 : Rat) < dirichletESS alphas
  | [], hne, _ => absurd rfl hne
  | [α], _, hpos => by
      unfold dirichletESS
      have hα : (0 : Rat) < α := hpos α (by simp)
      simpa [List.sum_cons, List.sum_nil, Rat.add_zero] using hα
  | α :: β :: rest, _, hpos => by
      unfold dirichletESS
      have hα : (0 : Rat) < α := hpos α (by simp)
      have htail : (0 : Rat) < dirichletESS (β :: rest) :=
        dirichletESS_pos (β :: rest) (by simp) (fun x hx => hpos x (List.mem_cons_of_mem _ hx))
      simpa [dirichletESS, List.sum_cons] using add_pos_of_pos hα htail

/-- Dirichlet-Multinomial simplex conservation: for any positive concentration
vector `alphas` with `alphas.sum > 0`, every posterior mean coordinate is
strictly positive and the coordinates sum to `1` (forming a valid probability
simplex). -/
theorem dirichletMeans_isSimplex {alphas : List Rat}
    (hsum_pos : (0 : Rat) < alphas.sum)
    (hpos : ∀ α ∈ alphas, (0 : Rat) < α) :
    (∀ p ∈ dirichletMeans alphas, (0 : Rat) < p) ∧
      IsSimplex (dirichletMeans alphas) := by
  have hcoord_pos : ∀ p ∈ dirichletMeans alphas, (0 : Rat) < p := by
    intro p hp
    unfold dirichletMeans at hp
    rcases List.mem_map.mp hp with ⟨α, hmem, rfl⟩
    exact div_pos_of_pos (hpos α hmem) hsum_pos
  have hsum_one : (dirichletMeans alphas).sum = 1 := by
    unfold dirichletMeans
    rw [list_map_div_sum, Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt hsum_pos)]
  refine ⟨hcoord_pos, ?_, hsum_one⟩
  intro p hp
  exact Rat.le_of_lt (hcoord_pos p hp)

/-- Dirichlet-Multinomial ESS additivity: adding observation count vector `ys`
elementwise to prior concentrations `alphas` of matching length adds their
total masses (`dirichletESS (alphas + ys) = dirichletESS alphas + ys.sum`). -/
theorem dirichletESS_additive :
    ∀ (alphas ys : List Rat),
      alphas.length = ys.length →
      dirichletESS (List.zipWith (· + ·) alphas ys) =
        dirichletESS alphas + ys.sum
  | [], [], _ => by
      simp [dirichletESS, Rat.add_zero]
  | α :: as, y :: ys, hlen => by
      have htail_len : as.length = ys.length := Nat.succ.inj hlen
      have ih := dirichletESS_additive as ys htail_len
      unfold dirichletESS at ih ⊢
      simp only [List.zipWith_cons_cons, List.sum_cons, ih]
      calc
        (α + y) + (as.sum + ys.sum)
          = (α + as.sum) + (y + ys.sum) := by
              rw [Rat.add_assoc α y, ← Rat.add_assoc y as.sum,
                  Rat.add_comm y as.sum, Rat.add_assoc as.sum y,
                  ← Rat.add_assoc α as.sum]
  | [], _ :: _, hlen => by cases hlen
  | _ :: _, [], hlen => by cases hlen

end MDAndersonStats.ConjugateESS
