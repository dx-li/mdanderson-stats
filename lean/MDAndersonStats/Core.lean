/-
Core exact-rational and probability helpers for formal verification of
MD Anderson biostatistical trial-design and inference invariants.

Zero external dependencies beyond Lean 4 core (`Init`/`Std`), zero `sorry`,
zero custom axioms.
-/

namespace MDAndersonStats

/-- A rational number `p` is a valid probability: `0 ≤ p ≤ 1`. -/
def IsProb (p : Rat) : Prop :=
  (0 : Rat) ≤ p ∧ p ≤ 1

/-- A rational number `p` is strictly interior to `(0, 1)`. -/
def IsStrictProb (p : Rat) : Prop :=
  (0 : Rat) < p ∧ p < 1

/-- A list of rationals forms a probability simplex (all non-negative, sum to 1). -/
def IsSimplex (ps : List Rat) : Prop :=
  (∀ p ∈ ps, (0 : Rat) ≤ p) ∧ ps.sum = 1

theorem isProb_of_strict {p : Rat} (h : IsStrictProb p) : IsProb p :=
  ⟨Rat.le_of_lt h.1, Rat.le_of_lt h.2⟩

theorem isProb_zero : IsProb 0 := by
  exact ⟨Rat.le_refl, by decide⟩

theorem isProb_one : IsProb 1 := by
  exact ⟨by decide, Rat.le_refl⟩

/-- Exact empirical proportion `y / n` for integer counts `0 ≤ y ≤ n`, `n > 0`. -/
def empiricalRate (y n : Nat) : Rat :=
  (y : Rat) / (n : Rat)

theorem natCast_pos_of_pos {n : Nat} (hn : 0 < n) : (0 : Rat) < (n : Rat) := by
  have : ((0 : Nat) : Rat) < (n : Rat) := Rat.natCast_lt_natCast.mpr hn
  simpa using this

theorem natCast_nonneg (n : Nat) : (0 : Rat) ≤ (n : Rat) := by
  have : ((0 : Nat) : Rat) ≤ (n : Rat) := Rat.natCast_le_natCast.mpr (Nat.zero_le n)
  simpa using this

theorem natCast_ne_zero_of_pos {n : Nat} (hn : 0 < n) : (n : Rat) ≠ 0 :=
  Rat.ne_of_gt (natCast_pos_of_pos hn)

end MDAndersonStats
