/-
Formal verification of the Pool-Adjacent-Violators Algorithm (PAVA) for
weighted isotonic regression over exact rationals.

Certifies PAVA isotonic regression in:
  - `boin.py`
  - `iboin.py`
  - `mtpi.py`
  - `merit.py`
  - `uboin.py`
  - `tite_boin.py`

Zero external dependencies beyond Lean 4 core (`Init`/`Std`), zero `sorry`,
zero custom axioms.
-/

import MDAndersonStats.Core

namespace MDAndersonStats.Isotonic

open MDAndersonStats

/-! ### Exact-rational arithmetic helpers -/

theorem rat_add_pos {a b : Rat} (ha : (0 : Rat) < a) (hb : (0 : Rat) < b) :
    (0 : Rat) < a + b := by
  have h1 : (0 : Rat) + (0 : Rat) < a + (0 : Rat) :=
    Rat.add_lt_add_right.mpr ha
  have h2 : a + (0 : Rat) < a + b :=
    Rat.add_lt_add_left.mpr hb
  have hle : (0 : Rat) ≤ a + (0 : Rat) := by
    rw [Rat.add_zero]
    exact Rat.le_of_lt ha
  have hlt : (0 : Rat) < a + b := by
    rw [Rat.add_zero] at h2
    have hle2 : (0 : Rat) ≤ a + b := Rat.le_trans (Rat.le_of_lt ha) (Rat.le_of_lt h2)
    have hne : (0 : Rat) ≠ a + b := by
      intro heq
      rw [← heq] at h2
      have hge : a ≤ 0 := Rat.le_of_lt h2
      exact (Rat.not_lt.mpr hge) ha
    exact Rat.lt_of_le_of_ne hle2 hne
  exact hlt

theorem rat_lt_trans {a b c : Rat} (hab : a < b) (hbc : b < c) : a < c := by
  have hle : a ≤ c := Rat.le_trans (Rat.le_of_lt hab) (Rat.le_of_lt hbc)
  have hne : a ≠ c := by
    intro heq
    subst heq
    exact (Rat.not_lt.mpr (Rat.le_of_lt hbc)) hab
  exact Rat.lt_of_le_of_ne hle hne

theorem rat_mul_zero (a : Rat) : a * 0 = 0 := by
  have h : a * (0 + 0) = a * 0 + a * 0 := Rat.mul_add a 0 0
  rw [Rat.add_zero] at h
  have h2 : a * 0 + 0 = a * 0 + a * 0 := by
    rw [Rat.add_zero]
    exact h
  exact (Rat.add_left_cancel (a * 0) h2).symm

theorem rat_zero_mul (a : Rat) : 0 * a = 0 := by
  rw [Rat.mul_comm]
  exact rat_mul_zero a

theorem rat_mul_one (a : Rat) : a * 1 = a := by
  simp

theorem rat_one_mul (a : Rat) : 1 * a = a := by
  simp

theorem rat_sub_mul (a b c : Rat) : (a - b) * c = a * c - b * c := by
  rw [Rat.sub_eq_add_neg, Rat.add_mul, Rat.neg_mul, ← Rat.sub_eq_add_neg]

theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

theorem rat_div_le_iff {a b c : Rat} (hb : (0 : Rat) < b) :
    a / b ≤ c ↔ a ≤ c * b := by
  constructor
  · intro h
    have hmul : (a / b) * b ≤ c * b :=
      Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt hb)
    rwa [Rat.div_mul_cancel (Rat.ne_of_gt hb)] at hmul
  · intro h
    have hinv : (0 : Rat) ≤ b⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hb)
    have hmul : a * b⁻¹ ≤ (c * b) * b⁻¹ :=
      Rat.mul_le_mul_of_nonneg_right h hinv
    rw [← Rat.div_def, ← Rat.div_def, Rat.mul_div_cancel (Rat.ne_of_gt hb)] at hmul
    exact hmul

theorem rat_le_div_iff {a b c : Rat} (hc : (0 : Rat) < c) :
    a ≤ b / c ↔ a * c ≤ b := by
  constructor
  · intro h
    have hmul : a * c ≤ (b / c) * c :=
      Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt hc)
    rwa [Rat.div_mul_cancel (Rat.ne_of_gt hc)] at hmul
  · intro h
    have hinv : (0 : Rat) ≤ c⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr hc)
    have hmul : (a * c) * c⁻¹ ≤ b * c⁻¹ :=
      Rat.mul_le_mul_of_nonneg_right h hinv
    rw [← Rat.div_def, ← Rat.div_def, Rat.mul_div_cancel (Rat.ne_of_gt hc)] at hmul
    exact hmul

theorem rat_mul_div_cancel_left {a b : Rat} (hb : b ≠ 0) :
    b * (a / b) = a := by
  rw [Rat.mul_comm]
  exact Rat.div_mul_cancel hb

theorem rat_mul_div_left {a b : Rat} (ha : a ≠ 0) :
    (a * b) / a = b := by
  rw [Rat.mul_comm]
  exact Rat.mul_div_cancel ha

theorem rat_sq_nonneg (x : Rat) : (0 : Rat) ≤ x * x := by
  rcases Rat.le_total (a := 0) (b := x) with hx | hx
  · exact Rat.mul_nonneg hx hx
  · have hneg : (0 : Rat) ≤ -x := by
      have := Rat.neg_le_neg hx
      simpa using this
    have hmul : (0 : Rat) ≤ (-x) * (-x) := Rat.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := by
      rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg]
    rwa [heq] at hmul

theorem rat_sq_eq_zero_iff (x : Rat) : x * x = 0 ↔ x = 0 := by
  rw [Rat.mul_eq_zero]
  simp

theorem rat_add_le_add {a b c d : Rat} (hab : a ≤ b) (hcd : c ≤ d) :
    a + c ≤ b + d := by
  exact Rat.le_trans (Rat.add_le_add_right.mpr hab) (Rat.add_le_add_left.mpr hcd)

theorem rat_le_add_of_nonneg_left {a b : Rat} (ha : (0 : Rat) ≤ a) :
    b ≤ a + b := by
  have := Rat.add_le_add_right (c := b).mpr ha
  rwa [Rat.zero_add] at this

/-! ### Weighted blocks and merging -/

/-- A pooled block in weighted isotonic regression, tracking exact weighted sum
`sumWY = ∑ w_i * y_i`, total weight `sumW = ∑ w_i`, and block length `len`. -/
structure Block where
  sumWY : Rat
  sumW : Rat
  len : Nat
  deriving DecidableEq, Repr

/-- Create a singleton weighted block for observation `(y, w)`. -/
def mkBlock (y w : Rat) : Block :=
  { sumWY := w * y, sumW := w, len := 1 }

/-- Exact weighted average `sumWY / sumW` of a block. -/
def blockAvg (b : Block) : Rat :=
  b.sumWY / b.sumW

/-- Merge two adjacent blocks by summing their weighted sums, weights, and lengths. -/
def mergeBlocks (b1 b2 : Block) : Block :=
  { sumWY := b1.sumWY + b2.sumWY
    sumW := b1.sumW + b2.sumW
    len := b1.len + b2.len }

theorem blockAvg_mkBlock {y w : Rat} (hw : (0 : Rat) < w) :
    blockAvg (mkBlock y w) = y := by
  unfold blockAvg mkBlock
  exact rat_mul_div_left (Rat.ne_of_gt hw)

/-- Merging two positive-weight blocks preserves positive total weight. -/
theorem mergeBlocks_sumW_pos {b1 b2 : Block}
    (h1 : (0 : Rat) < b1.sumW) (h2 : (0 : Rat) < b2.sumW) :
    (0 : Rat) < (mergeBlocks b1 b2).sumW :=
  rat_add_pos h1 h2

/-- Merging two blocks conserves exact weighted sum. -/
theorem mergeBlocks_weighted_sum_conserved (b1 b2 : Block) :
    (mergeBlocks b1 b2).sumWY = b1.sumWY + b2.sumWY :=
  rfl

/-- Merging two positive-weight blocks preserves any `[lo, hi]` interval bound
on block averages. -/
theorem mergeBlocks_avg_bounds {b1 b2 : Block} {lo hi : Rat}
    (h1 : (0 : Rat) < b1.sumW) (h2 : (0 : Rat) < b2.sumW)
    (hb1 : lo ≤ blockAvg b1 ∧ blockAvg b1 ≤ hi)
    (hb2 : lo ≤ blockAvg b2 ∧ blockAvg b2 ≤ hi) :
    lo ≤ blockAvg (mergeBlocks b1 b2) ∧ blockAvg (mergeBlocks b1 b2) ≤ hi := by
  have h12 : (0 : Rat) < b1.sumW + b2.sumW := rat_add_pos h1 h2
  have hlo1 : lo * b1.sumW ≤ b1.sumWY := (rat_le_div_iff h1).mp hb1.1
  have hlo2 : lo * b2.sumW ≤ b2.sumWY := (rat_le_div_iff h2).mp hb2.1
  have hhi1 : b1.sumWY ≤ hi * b1.sumW := (rat_div_le_iff h1).mp hb1.2
  have hhi2 : b2.sumWY ≤ hi * b2.sumW := (rat_div_le_iff h2).mp hb2.2
  unfold blockAvg mergeBlocks
  constructor
  · rw [rat_le_div_iff h12, Rat.mul_add]
    exact rat_add_le_add hlo1 hlo2
  · rw [rat_div_le_iff h12, Rat.mul_add]
    exact rat_add_le_add hhi1 hhi2

/-- When `blockAvg b1 ≤ blockAvg b2`, the merged average lies between them. -/
theorem mergeBlocks_avg_between_le {b1 b2 : Block}
    (h1 : (0 : Rat) < b1.sumW) (h2 : (0 : Rat) < b2.sumW)
    (hle : blockAvg b1 ≤ blockAvg b2) :
    blockAvg b1 ≤ blockAvg (mergeBlocks b1 b2) ∧
    blockAvg (mergeBlocks b1 b2) ≤ blockAvg b2 :=
  mergeBlocks_avg_bounds h1 h2 ⟨Rat.le_refl, hle⟩ ⟨hle, Rat.le_refl⟩

/-- When `blockAvg b2 ≤ blockAvg b1` (adjacent violator case), the merged
average lies between `blockAvg b2` and `blockAvg b1`. -/
theorem mergeBlocks_avg_between_ge {b1 b2 : Block}
    (h1 : (0 : Rat) < b1.sumW) (h2 : (0 : Rat) < b2.sumW)
    (hle : blockAvg b2 ≤ blockAvg b1) :
    blockAvg b2 ≤ blockAvg (mergeBlocks b1 b2) ∧
    blockAvg (mergeBlocks b1 b2) ≤ blockAvg b1 :=
  mergeBlocks_avg_bounds h1 h2 ⟨hle, Rat.le_refl⟩ ⟨Rat.le_refl, hle⟩

/-- For any two positive-weight blocks, the merged average lies between
`min (blockAvg b1) (blockAvg b2)` and `max (blockAvg b1) (blockAvg b2)`. -/
theorem mergeBlocks_avg_between {b1 b2 : Block}
    (h1 : (0 : Rat) < b1.sumW) (h2 : (0 : Rat) < b2.sumW) :
    min (blockAvg b1) (blockAvg b2) ≤ blockAvg (mergeBlocks b1 b2) ∧
    blockAvg (mergeBlocks b1 b2) ≤ max (blockAvg b1) (blockAvg b2) := by
  rcases Rat.le_total (a := blockAvg b1) (b := blockAvg b2) with hle | hge
  · have hmin : min (blockAvg b1) (blockAvg b2) = blockAvg b1 := by
      simp [min, hle]
    have hmax : max (blockAvg b1) (blockAvg b2) = blockAvg b2 := by
      simp [max, hle]
    rw [hmin, hmax]
    exact mergeBlocks_avg_between_le h1 h2 hle
  · have hmin : min (blockAvg b1) (blockAvg b2) = blockAvg b2 := by
      by_cases heq : blockAvg b1 ≤ blockAvg b2
      · have := Rat.le_antisymm heq hge; simp [min, this]
      · simp [min, heq]
    have hmax : max (blockAvg b1) (blockAvg b2) = blockAvg b1 := by
      by_cases heq : blockAvg b1 ≤ blockAvg b2
      · have := Rat.le_antisymm heq hge; simp [max, this]
      · simp [max, heq]
    rw [hmin, hmax]
    exact mergeBlocks_avg_between_ge h1 h2 hge

/-! ### Weighted least-squares optimality of block merging -/

/-- Weighted squared error objective for pooling two values `(a1, a2)` with
weights `(w1, w2)` at candidate level `x`. -/
def wlsObj (w1 a1 w2 a2 x : Rat) : Rat :=
  w1 * (x - a1) * (x - a1) + w2 * (x - a2) * (x - a2)

private theorem expand_sq_shift (w d c : Rat) :
    w * (d + c) * (d + c) =
      w * d * d + (d + d) * (w * c) + w * c * c := by
  have h1 : (d + c) * (d + c) = d * d + (d + d) * c + c * c := by
    rw [Rat.add_mul, Rat.mul_add, Rat.mul_add]
    rw [Rat.mul_comm c d]
    rw [Rat.add_mul]
    rw [Rat.add_assoc (d * d), ← Rat.add_assoc (d * c) (d * c)]
    rw [← Rat.add_assoc]
  rw [Rat.mul_assoc, h1, Rat.mul_add, Rat.mul_add]
  have hmid : w * ((d + d) * c) = (d + d) * (w * c) := by
    rw [← Rat.mul_assoc, Rat.mul_comm w (d + d), Rat.mul_assoc]
  rw [hmid, ← Rat.mul_assoc w d d, ← Rat.mul_assoc w c c]

private theorem sub_split (x xStar a : Rat) :
    x - a = (x - xStar) + (xStar - a) := by
  rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg]
  rw [Rat.add_assoc, ← Rat.add_assoc (-xStar) xStar (-a), Rat.neg_add_cancel, Rat.zero_add]

/-- Exact bias-variance algebraic decomposition of weighted squared error around
the pooled weighted mean `x* = (w1 * a1 + w2 * a2) / (w1 + w2)`. -/
theorem wls_decomp (w1 a1 w2 a2 x : Rat)
    (h1 : (0 : Rat) < w1) (h2 : (0 : Rat) < w2) :
    let xStar := (w1 * a1 + w2 * a2) / (w1 + w2)
    wlsObj w1 a1 w2 a2 x =
      (w1 + w2) * (x - xStar) * (x - xStar) + wlsObj w1 a1 w2 a2 xStar := by
  intro xStar
  have h12 : (0 : Rat) < w1 + w2 := rat_add_pos h1 h2
  have hne : w1 + w2 ≠ 0 := Rat.ne_of_gt h12
  let d := x - xStar
  let c1 := xStar - a1
  let c2 := xStar - a2
  have hcross : w1 * c1 + w2 * c2 = 0 := by
    change w1 * (xStar - a1) + w2 * (xStar - a2) = 0
    rw [rat_mul_sub, rat_mul_sub]
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg]
    have hrearr : w1 * xStar + -(w1 * a1) + (w2 * xStar + -(w2 * a2)) =
        (w1 + w2) * xStar + -(w1 * a1 + w2 * a2) := by
      rw [Rat.add_mul, Rat.neg_add]
      rw [Rat.add_assoc, Rat.add_left_comm (-(w1 * a1)) (w2 * xStar), ← Rat.add_assoc]
    rw [hrearr]
    have hmul : (w1 + w2) * xStar = w1 * a1 + w2 * a2 := by
      exact rat_mul_div_cancel_left hne
    rw [hmul, Rat.add_neg_cancel]
  unfold wlsObj
  rw [sub_split x xStar a1, sub_split x xStar a2]
  change w1 * (d + c1) * (d + c1) + w2 * (d + c2) * (d + c2) =
    (w1 + w2) * d * d + (w1 * c1 * c1 + w2 * c2 * c2)
  rw [expand_sq_shift w1 d c1, expand_sq_shift w2 d c2]
  have hgroup :
      (w1 * d * d + (d + d) * (w1 * c1) + w1 * c1 * c1) +
      (w2 * d * d + (d + d) * (w2 * c2) + w2 * c2 * c2) =
      (w1 + w2) * d * d + (d + d) * (w1 * c1 + w2 * c2) +
      (w1 * c1 * c1 + w2 * c2 * c2) := by
    rw [Rat.add_mul w1 w2 d, Rat.add_mul (w1 * d) (w2 * d) d, Rat.mul_add (d + d)]
    have hA : ∀ u1 v1 z1 u2 v2 z2 : Rat,
        (u1 + v1 + z1) + (u2 + v2 + z2) = (u1 + u2) + (v1 + v2) + (z1 + z2) := by
      intro u1 v1 z1 u2 v2 z2
      rw [Rat.add_assoc u1 v1 z1, Rat.add_assoc u2 v2 z2]
      rw [Rat.add_assoc u1 (v1 + z1), Rat.add_left_comm (v1 + z1) u2]
      rw [← Rat.add_assoc u1 u2, Rat.add_assoc (u1 + u2)]
      rw [Rat.add_assoc v1 z1 (v2 + z2), Rat.add_left_comm z1 v2]
      rw [← Rat.add_assoc v1 v2, ← Rat.add_assoc (u1 + u2)]
    exact hA _ _ _ _ _ _
  rw [hgroup, hcross, rat_mul_zero, Rat.add_zero]

/-- Weighted least-squares optimality and uniqueness: for any positive weights
`w1, w2 > 0`, `w1 * (x - a1)^2 + w2 * (x - a2)^2` is uniquely minimized at
`x* = (w1 * a1 + w2 * a2) / (w1 + w2)`. -/
theorem mergeBlocks_wls_optimal (w1 a1 w2 a2 x : Rat)
    (h1 : (0 : Rat) < w1) (h2 : (0 : Rat) < w2) :
    let xStar := (w1 * a1 + w2 * a2) / (w1 + w2)
    wlsObj w1 a1 w2 a2 xStar ≤ wlsObj w1 a1 w2 a2 x ∧
    (wlsObj w1 a1 w2 a2 x = wlsObj w1 a1 w2 a2 xStar ↔ x = xStar) := by
  intro xStar
  have hdecomp := wls_decomp w1 a1 w2 a2 x h1 h2
  have h12 : (0 : Rat) < w1 + w2 := rat_add_pos h1 h2
  have hquad_nonneg : (0 : Rat) ≤ (w1 + w2) * (x - xStar) * (x - xStar) := by
    rw [Rat.mul_assoc]
    exact Rat.mul_nonneg (Rat.le_of_lt h12) (rat_sq_nonneg (x - xStar))
  constructor
  · rw [hdecomp]
    exact rat_le_add_of_nonneg_left hquad_nonneg
  · constructor
    · intro heq
      rw [hdecomp] at heq
      have hzero : (w1 + w2) * (x - xStar) * (x - xStar) = 0 := by
        have h' : (w1 + w2) * (x - xStar) * (x - xStar) + wlsObj w1 a1 w2 a2 xStar =
            0 + wlsObj w1 a1 w2 a2 xStar := by
          rw [Rat.zero_add]; exact heq
        exact Rat.add_right_cancel _ h'
      rw [Rat.mul_assoc, Rat.mul_eq_zero] at hzero
      rcases hzero with hw0 | hsq0
      · exact absurd hw0 (Rat.ne_of_gt h12)
      · have hdiff : x - xStar = 0 := (rat_sq_eq_zero_iff (x - xStar)).mp hsq0
        have hadd := congrArg (· + xStar) hdiff
        simpa [Rat.sub_add_cancel, Rat.zero_add] using hadd
    · intro hx
      rw [hx]

/-- Block-level corollary: `blockAvg (mergeBlocks b1 b2)` uniquely minimizes
weighted squared error against `(b1, b2)`. -/
theorem mergeBlocks_avg_wls_optimal (b1 b2 : Block) (x : Rat)
    (h1 : (0 : Rat) < b1.sumW) (h2 : (0 : Rat) < b2.sumW) :
    wlsObj b1.sumW (blockAvg b1) b2.sumW (blockAvg b2) (blockAvg (mergeBlocks b1 b2)) ≤
      wlsObj b1.sumW (blockAvg b1) b2.sumW (blockAvg b2) x ∧
    (wlsObj b1.sumW (blockAvg b1) b2.sumW (blockAvg b2) x =
      wlsObj b1.sumW (blockAvg b1) b2.sumW (blockAvg b2) (blockAvg (mergeBlocks b1 b2)) ↔
      x = blockAvg (mergeBlocks b1 b2)) := by
  have havg : blockAvg (mergeBlocks b1 b2) =
      (b1.sumW * blockAvg b1 + b2.sumW * blockAvg b2) / (b1.sumW + b2.sumW) := by
    unfold blockAvg mergeBlocks
    rw [rat_mul_div_cancel_left (Rat.ne_of_gt h1),
        rat_mul_div_cancel_left (Rat.ne_of_gt h2)]
  rw [havg]
  exact mergeBlocks_wls_optimal b1.sumW (blockAvg b1) b2.sumW (blockAvg b2) x h1 h2

/-! ### Executable Stack-Based Pool-Adjacent-Violators Algorithm (PAVA) -/

/-- Push a new block onto the reverse-ordered PAVA stack, repeatedly merging
with the top block whenever an adjacent violation (`blockAvg cur < blockAvg top`)
occurs. Terminates structurally on `stk`. -/
def pushBlock (stk : List Block) (cur : Block) : List Block :=
  match stk with
  | [] => [cur]
  | top :: rest =>
      if blockAvg cur < blockAvg top then
        pushBlock rest (mergeBlocks top cur)
      else
        cur :: top :: rest

/-- Left-to-right PAVA sweep accumulating the reverse-ordered block stack. -/
def pavaStackAux (stk : List Block) : List (Rat × Rat) → List Block
  | [] => stk
  | (y, w) :: rest => pavaStackAux (pushBlock stk (mkBlock y w)) rest

/-- Executable PAVA returning the ordered list of pooled blocks. -/
def pavaBlocks (xs : List (Rat × Rat)) : List Block :=
  (pavaStackAux [] xs).reverse

/-- Expand a list of blocks into the full sequence of fitted values by repeating
each block's average `b.len` times. -/
def expandBlocks (bs : List Block) : List Rat :=
  bs.flatMap (fun b => List.replicate b.len (blockAvg b))

/-- Executable PAVA returning the isotonic fitted values aligned with input `xs`. -/
def pavaValues (xs : List (Rat × Rat)) : List Rat :=
  expandBlocks (pavaBlocks xs)

/-- Non-decreasing sortedness predicate on rational sequences. -/
def IsSorted : List Rat → Prop
  | [] => True
  | [_] => True
  | x :: y :: rest => x ≤ y ∧ IsSorted (y :: rest)

/-- Weighted sum `∑ w_i * y_i` of a list of `(value, weight)` pairs. -/
def weightedSum (xs : List (Rat × Rat)) : Rat :=
  (xs.map (fun p => p.2 * p.1)).sum

/-- Total weighted sum across a list of blocks. -/
def blocksSumWY (bs : List Block) : Rat :=
  (bs.map (·.sumWY)).sum

/-- Total length across a list of blocks. -/
def blocksLen (bs : List Block) : Nat :=
  (bs.map (·.len)).sum

/-! ### 1. Monotonicity (`pava_monotone`) -/

/-- Stack invariant: block averages are non-increasing from stack top to bottom
(equivalently, non-decreasing in left-to-right trial order). -/
private def StackDesc : List Block → Prop
  | [] => True
  | [_] => True
  | top :: next :: rest => blockAvg next ≤ blockAvg top ∧ StackDesc (next :: rest)

private theorem stackDesc_tail {b : Block} {bs : List Block}
    (h : StackDesc (b :: bs)) : StackDesc bs := by
  cases bs with
  | nil => trivial
  | cons _ _ => exact h.2

private theorem pushBlock_stackDesc (stk : List Block) (cur : Block)
    (hstk : StackDesc stk) : StackDesc (pushBlock stk cur) := by
  induction stk generalizing cur with
  | nil =>
      simp [pushBlock, StackDesc]
  | cons top rest ih =>
      unfold pushBlock
      split
      · exact ih (mergeBlocks top cur) (stackDesc_tail hstk)
      · rename_i hnot
        have hle : blockAvg top ≤ blockAvg cur := Rat.not_lt.mp hnot
        exact ⟨hle, hstk⟩

private theorem pavaStackAux_stackDesc (stk : List Block) (xs : List (Rat × Rat))
    (hstk : StackDesc stk) : StackDesc (pavaStackAux stk xs) := by
  induction xs generalizing stk with
  | nil => exact hstk
  | cons p rest ih =>
      exact ih (pushBlock stk (mkBlock p.1 p.2)) (pushBlock_stackDesc stk _ hstk)

private theorem stackDesc_pairwise (stk : List Block) (h : StackDesc stk) :
    stk.Pairwise (fun b1 b2 => blockAvg b2 ≤ blockAvg b1) := by
  induction stk with
  | nil => exact List.Pairwise.nil
  | cons b rest ih =>
      cases rest with
      | nil => exact List.pairwise_singleton _ _
      | cons b2 tl =>
          have hih := ih h.2
          refine List.Pairwise.cons ?_ hih
          intro b' hb'
          rcases List.mem_cons.mp hb' with rfl | hmem
          · exact h.1
          · have h2 := (List.pairwise_cons.mp hih).1 b' hmem
            exact Rat.le_trans h2 h.1

private theorem pairwise_reverse_ge {α : Type} {R : α → α → Prop} (l : List α)
    (h : l.Pairwise (fun a b => R b a)) : l.reverse.Pairwise R := by
  rw [List.pairwise_reverse]
  exact h

private theorem pairwise_replicate_le (n : Nat) (v : Rat) :
    (List.replicate n v).Pairwise (· ≤ ·) := by
  induction n with
  | zero => exact List.Pairwise.nil
  | succ k ih =>
      simp only [List.replicate_succ]
      refine List.Pairwise.cons ?_ ih
      intro x hx
      rw [List.mem_replicate] at hx
      rw [hx.2]
      exact Rat.le_refl

private theorem pairwise_expandBlocks (bs : List Block)
    (h : bs.Pairwise (fun b1 b2 => blockAvg b1 ≤ blockAvg b2)) :
    (expandBlocks bs).Pairwise (· ≤ ·) := by
  induction bs with
  | nil =>
      simp [expandBlocks]
  | cons b rest ih =>
      have ⟨hrel, hrest⟩ := List.pairwise_cons.mp h
      simp only [expandBlocks, List.flatMap_cons]
      rw [List.pairwise_append]
      refine ⟨pairwise_replicate_le b.len (blockAvg b), ih hrest, ?_⟩
      intro x hx y hy
      rw [List.mem_replicate] at hx
      rw [hx.2]
      rw [List.mem_flatMap] at hy
      rcases hy with ⟨b', hb', hy'⟩
      rw [List.mem_replicate] at hy'
      rw [hy'.2]
      exact hrel b' hb'

private theorem pairwise_imp_isSorted (l : List Rat) (h : l.Pairwise (· ≤ ·)) :
    IsSorted l := by
  induction l with
  | nil => trivial
  | cons x rest ih =>
      cases rest with
      | nil => trivial
      | cons y tl =>
          have ⟨hrel, hrest⟩ := List.pairwise_cons.mp h
          exact ⟨hrel y List.mem_cons_self, ih hrest⟩

/-- Monotonicity theorem: the expanded output sequence of PAVA is always
sorted non-decreasing. -/
theorem pava_monotone (xs : List (Rat × Rat)) : IsSorted (pavaValues xs) := by
  have hdesc : StackDesc (pavaStackAux [] xs) :=
    pavaStackAux_stackDesc [] xs trivial
  have hpw_rev : (pavaStackAux [] xs).Pairwise (fun b1 b2 => blockAvg b2 ≤ blockAvg b1) :=
    stackDesc_pairwise _ hdesc
  have hpw : (pavaBlocks xs).Pairwise (fun b1 b2 => blockAvg b1 ≤ blockAvg b2) :=
    pairwise_reverse_ge _ hpw_rev
  exact pairwise_imp_isSorted _ (pairwise_expandBlocks _ hpw)

/-! ### 2. Positive weights & length invariants -/

private def AllPosW (bs : List Block) : Prop :=
  ∀ b ∈ bs, (0 : Rat) < b.sumW

private theorem pushBlock_allPosW (stk : List Block) (cur : Block)
    (hstk : AllPosW stk) (hcur : (0 : Rat) < cur.sumW) :
    AllPosW (pushBlock stk cur) := by
  induction stk generalizing cur with
  | nil =>
      intro b hb
      simp [pushBlock] at hb
      subst hb
      exact hcur
  | cons top rest ih =>
      have htop : (0 : Rat) < top.sumW := hstk top List.mem_cons_self
      have hrest : AllPosW rest := fun b hb => hstk b (List.mem_cons_of_mem top hb)
      unfold pushBlock
      split
      · exact ih (mergeBlocks top cur) hrest (mergeBlocks_sumW_pos htop hcur)
      · intro b hb
        rcases List.mem_cons.mp hb with rfl | hb'
        · exact hcur
        · exact hstk b hb'

private theorem pavaStackAux_allPosW (stk : List Block) (xs : List (Rat × Rat))
    (hstk : AllPosW stk) (hw : ∀ p ∈ xs, (0 : Rat) < p.2) :
    AllPosW (pavaStackAux stk xs) := by
  induction xs generalizing stk with
  | nil => exact hstk
  | cons p rest ih =>
      have hp : (0 : Rat) < p.2 := hw p List.mem_cons_self
      have hrest : ∀ q ∈ rest, (0 : Rat) < q.2 :=
        fun q hq => hw q (List.mem_cons_of_mem p hq)
      exact ih (pushBlock stk (mkBlock p.1 p.2))
        (pushBlock_allPosW stk (mkBlock p.1 p.2) hstk hp) hrest

theorem pavaBlocks_allPosW (xs : List (Rat × Rat))
    (hw : ∀ p ∈ xs, (0 : Rat) < p.2) :
    AllPosW (pavaBlocks xs) := by
  intro b hb
  have hb' : b ∈ pavaStackAux [] xs := List.mem_reverse.mp hb
  exact pavaStackAux_allPosW [] xs (fun _ h => nomatch h) hw b hb'

private theorem pushBlock_len (stk : List Block) (cur : Block) :
    blocksLen (pushBlock stk cur) = blocksLen stk + cur.len := by
  induction stk generalizing cur with
  | nil =>
      simp [pushBlock, blocksLen]
  | cons top rest ih =>
      unfold pushBlock
      split
      · rw [ih (mergeBlocks top cur)]
        simp [blocksLen, mergeBlocks]
        omega
      · simp [blocksLen]
        omega

private theorem pavaStackAux_len (stk : List Block) (xs : List (Rat × Rat)) :
    blocksLen (pavaStackAux stk xs) = blocksLen stk + xs.length := by
  induction xs generalizing stk with
  | nil =>
      simp [pavaStackAux]
  | cons p rest ih =>
      simp only [pavaStackAux]
      rw [ih, pushBlock_len]
      simp [mkBlock]
      omega

private theorem list_sum_nat_reverse (l : List Nat) : l.reverse.sum = l.sum := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
      simp [List.reverse_cons, List.sum_append, ih, Nat.add_comm]

private theorem expandBlocks_length (bs : List Block) :
    (expandBlocks bs).length = blocksLen bs := by
  induction bs with
  | nil => simp [expandBlocks, blocksLen]
  | cons b rest _ =>
      simp [expandBlocks, blocksLen, List.flatMap_cons]

/-- Length preservation: `pavaValues xs` always has the exact same length as `xs`. -/
theorem pava_length (xs : List (Rat × Rat)) : (pavaValues xs).length = xs.length := by
  unfold pavaValues pavaBlocks
  rw [expandBlocks_length]
  unfold blocksLen
  rw [List.map_reverse, list_sum_nat_reverse]
  have h := pavaStackAux_len [] xs
  simpa [blocksLen] using h

/-! ### 3. Exact Weighted-Sum Conservation (`pava_weighted_sum_conserved`) -/

private theorem rat_list_sum_append (l1 l2 : List Rat) :
    (l1 ++ l2).sum = l1.sum + l2.sum := by
  induction l1 with
  | nil => simp [Rat.zero_add]
  | cons x xs ih =>
      simp [List.cons_append, ih, Rat.add_assoc]

private theorem rat_list_sum_reverse (l : List Rat) : l.reverse.sum = l.sum := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
      rw [List.reverse_cons, rat_list_sum_append, ih]
      simp [Rat.add_zero, Rat.add_comm]

private theorem pushBlock_sumWY (stk : List Block) (cur : Block) :
    blocksSumWY (pushBlock stk cur) = blocksSumWY stk + cur.sumWY := by
  induction stk generalizing cur with
  | nil =>
      simp [pushBlock, blocksSumWY, Rat.add_zero, Rat.zero_add]
  | cons top rest ih =>
      unfold pushBlock
      split
      · rw [ih (mergeBlocks top cur)]
        simp only [blocksSumWY, List.map_cons, List.sum_cons, mergeBlocks]
        rw [← Rat.add_assoc, Rat.add_comm (List.map (fun x => x.sumWY) rest).sum top.sumWY]
      · simp only [blocksSumWY, List.map_cons, List.sum_cons]
        rw [Rat.add_comm cur.sumWY]

private theorem pavaStackAux_sumWY (stk : List Block) (xs : List (Rat × Rat)) :
    blocksSumWY (pavaStackAux stk xs) = blocksSumWY stk + weightedSum xs := by
  induction xs generalizing stk with
  | nil =>
      simp [pavaStackAux, weightedSum, Rat.add_zero]
  | cons p rest ih =>
      simp only [pavaStackAux]
      rw [ih, pushBlock_sumWY]
      simp only [weightedSum, List.map_cons, List.sum_cons, mkBlock]
      rw [Rat.add_assoc]

/-- Block-level weighted sum conservation: the sum of `sumWY` over all PAVA
blocks equals the input weighted sum `∑ w_i * y_i`. -/
theorem pavaBlocks_weighted_sum_conserved (xs : List (Rat × Rat)) :
    blocksSumWY (pavaBlocks xs) = weightedSum xs := by
  unfold pavaBlocks blocksSumWY
  rw [List.map_reverse, rat_list_sum_reverse]
  have h := pavaStackAux_sumWY [] xs
  simpa [blocksSumWY, Rat.zero_add] using h

/-- Inductive partition relation connecting a list of blocks to the exact
contiguous slices of weights absorbed into each block. -/
private inductive BlocksMatchWeights : List Block → List Rat → Prop where
  | nil : BlocksMatchWeights [] []
  | cons {b : Block} {bs : List Block} {wsChunk wsRest : List Rat} :
      wsChunk.length = b.len →
      wsChunk.sum = b.sumW →
      BlocksMatchWeights bs wsRest →
      BlocksMatchWeights (b :: bs) (wsChunk ++ wsRest)

private theorem blocksMatchWeights_append {bs1 bs2 : List Block} {ws1 ws2 : List Rat}
    (h1 : BlocksMatchWeights bs1 ws1) (h2 : BlocksMatchWeights bs2 ws2) :
    BlocksMatchWeights (bs1 ++ bs2) (ws1 ++ ws2) := by
  induction h1 with
  | nil => simpa using h2
  | cons hlen hsum _ ih =>
      rw [List.cons_append, List.append_assoc]
      exact BlocksMatchWeights.cons hlen hsum ih

private theorem blocksMatchWeights_reverse {bs : List Block} {ws : List Rat}
    (h : BlocksMatchWeights bs ws) :
    BlocksMatchWeights bs.reverse ws.reverse := by
  induction h with
  | nil => exact BlocksMatchWeights.nil
  | @cons b _ wsChunk _ hlen hsum _ ih =>
      rw [List.reverse_cons, List.reverse_append]
      have hsingle : BlocksMatchWeights [b] wsChunk.reverse := by
        have hlen' : wsChunk.reverse.length = b.len := by
          rw [List.length_reverse]; exact hlen
        have hsum' : wsChunk.reverse.sum = b.sumW := by
          rw [rat_list_sum_reverse]; exact hsum
        simpa using BlocksMatchWeights.cons hlen' hsum' BlocksMatchWeights.nil
      exact blocksMatchWeights_append ih hsingle

private theorem pushBlock_matchWeights (stk : List Block) (cur : Block)
    (wsStk wsCur : List Rat)
    (hstk : BlocksMatchWeights stk wsStk)
    (hlen : wsCur.length = cur.len) (hsum : wsCur.sum = cur.sumW) :
    BlocksMatchWeights (pushBlock stk cur) (wsCur ++ wsStk) := by
  induction hstk generalizing cur wsCur with
  | nil =>
      simp only [pushBlock, List.append_nil]
      simpa using BlocksMatchWeights.cons hlen hsum BlocksMatchWeights.nil
  | cons hlenTop hsumTop hrest ih =>
      rename_i top rest wsTop wsRest
      unfold pushBlock
      split
      · have hlenM : (wsCur ++ wsTop).length = (mergeBlocks top cur).len := by
          simp [mergeBlocks, hlen, hlenTop, Nat.add_comm]
        have hsumM : (wsCur ++ wsTop).sum = (mergeBlocks top cur).sumW := by
          rw [rat_list_sum_append, hsum, hsumTop]
          simp [mergeBlocks, Rat.add_comm]
        have hrec := ih (mergeBlocks top cur) (wsCur ++ wsTop) hlenM hsumM
        rwa [List.append_assoc] at hrec
      · exact BlocksMatchWeights.cons hlen hsum
          (BlocksMatchWeights.cons hlenTop hsumTop hrest)

private theorem pavaStackAux_matchWeights (stk : List Block) (xs : List (Rat × Rat))
    (wsStk : List Rat) (hstk : BlocksMatchWeights stk wsStk) :
    BlocksMatchWeights (pavaStackAux stk xs) ((xs.map Prod.snd).reverse ++ wsStk) := by
  induction xs generalizing stk wsStk with
  | nil =>
      simpa [pavaStackAux] using hstk
  | cons p rest ih =>
      simp only [pavaStackAux, List.map_cons, List.reverse_cons, List.append_assoc]
      have hlen1 : ([p.2] : List Rat).length = (mkBlock p.1 p.2).len := rfl
      have hsum1 : ([p.2] : List Rat).sum = (mkBlock p.1 p.2).sumW := by
        simp [mkBlock, Rat.add_zero]
      have hpush := pushBlock_matchWeights stk (mkBlock p.1 p.2) wsStk [p.2] hstk hlen1 hsum1
      simpa [List.singleton_append] using ih (pushBlock stk (mkBlock p.1 p.2)) (p.2 :: wsStk) hpush

private theorem weightedSum_append (l1 l2 : List (Rat × Rat)) :
    weightedSum (l1 ++ l2) = weightedSum l1 + weightedSum l2 := by
  unfold weightedSum
  rw [List.map_append, rat_list_sum_append]

private theorem weightedSum_zip_replicate (v : Rat) (ws : List Rat) :
    weightedSum (List.zip (List.replicate ws.length v) ws) = ws.sum * v := by
  induction ws with
  | nil =>
      simp [weightedSum]
  | cons w ws ih =>
      simp only [List.length_cons, List.replicate_succ, List.zip_cons_cons,
                 weightedSum, List.map_cons, List.sum_cons] at ih ⊢
      rw [ih, Rat.add_mul]

private theorem weightedSum_expandBlocks_zip {bs : List Block} {ws : List Rat}
    (hm : BlocksMatchWeights bs ws) (hpos : AllPosW bs) :
    weightedSum (List.zip (expandBlocks bs) ws) = blocksSumWY bs := by
  induction hm with
  | nil =>
      simp [expandBlocks, weightedSum, blocksSumWY]
  | cons hlen hsum hrest ih =>
      rename_i b bs' wsChunk wsRest
      have hbPos : (0 : Rat) < b.sumW := hpos b List.mem_cons_self
      have hrestPos : AllPosW bs' := fun b' hb' => hpos b' (List.mem_cons_of_mem b hb')
      simp only [expandBlocks, List.flatMap_cons]
      have hlenEq : (List.replicate b.len (blockAvg b)).length = wsChunk.length := by
        simp [hlen]
      rw [List.zip_append hlenEq, weightedSum_append]
      have hchunk : weightedSum (List.zip (List.replicate b.len (blockAvg b)) wsChunk) = b.sumWY := by
        rw [← hlen, weightedSum_zip_replicate, hsum]
        unfold blockAvg
        exact rat_mul_div_cancel_left (Rat.ne_of_gt hbPos)
      have hih : weightedSum (List.zip (List.flatMap (fun b => List.replicate b.len (blockAvg b)) bs') wsRest) = blocksSumWY bs' :=
        ih hrestPos
      rw [hchunk, hih]
      simp [blocksSumWY]

/-- Exact element-wise weighted sum conservation: zipping the PAVA output
values with the original input weights yields the exact same weighted sum
`∑ w_i * ŷ_i = ∑ w_i * y_i`. -/
theorem pava_weighted_sum_conserved (xs : List (Rat × Rat))
    (hw : ∀ p ∈ xs, (0 : Rat) < p.2) :
    weightedSum (List.zip (pavaValues xs) (xs.map Prod.snd)) = weightedSum xs := by
  have hmStack : BlocksMatchWeights (pavaStackAux [] xs) (xs.map Prod.snd).reverse := by
    simpa using pavaStackAux_matchWeights [] xs [] BlocksMatchWeights.nil
  have hmBlocks : BlocksMatchWeights (pavaBlocks xs) (xs.map Prod.snd) := by
    have hrev := blocksMatchWeights_reverse hmStack
    simpa [pavaBlocks, List.reverse_reverse] using hrev
  have hpos := pavaBlocks_allPosW xs hw
  unfold pavaValues
  rw [weightedSum_expandBlocks_zip hmBlocks hpos]
  exact pavaBlocks_weighted_sum_conserved xs

/-! ### 4. Bounds Preservation (`pava_bounds_preserved`) -/

private def AllBounded (lo hi : Rat) (bs : List Block) : Prop :=
  ∀ b ∈ bs, lo ≤ blockAvg b ∧ blockAvg b ≤ hi

private theorem pushBlock_bounds {lo hi : Rat} (stk : List Block) (cur : Block)
    (hpos : AllPosW stk) (hcurPos : (0 : Rat) < cur.sumW)
    (hbStk : AllBounded lo hi stk)
    (hbCur : lo ≤ blockAvg cur ∧ blockAvg cur ≤ hi) :
    AllBounded lo hi (pushBlock stk cur) := by
  induction stk generalizing cur with
  | nil =>
      intro b hb
      simp [pushBlock] at hb
      subst hb
      exact hbCur
  | cons top rest ih =>
      have htopPos : (0 : Rat) < top.sumW := hpos top List.mem_cons_self
      have hrestPos : AllPosW rest := fun b hb => hpos b (List.mem_cons_of_mem top hb)
      have htopB := hbStk top List.mem_cons_self
      have hrestB : AllBounded lo hi rest :=
        fun b hb => hbStk b (List.mem_cons_of_mem top hb)
      unfold pushBlock
      split
      · exact ih (mergeBlocks top cur) hrestPos (mergeBlocks_sumW_pos htopPos hcurPos)
          hrestB (mergeBlocks_avg_bounds htopPos hcurPos htopB hbCur)
      · intro b hb
        rcases List.mem_cons.mp hb with rfl | hb'
        · exact hbCur
        · exact hbStk b hb'

private theorem pavaStackAux_bounds {lo hi : Rat} (stk : List Block) (xs : List (Rat × Rat))
    (hpos : AllPosW stk) (hbStk : AllBounded lo hi stk)
    (hw : ∀ p ∈ xs, (0 : Rat) < p.2)
    (hb : ∀ p ∈ xs, lo ≤ p.1 ∧ p.1 ≤ hi) :
    AllBounded lo hi (pavaStackAux stk xs) := by
  induction xs generalizing stk with
  | nil => exact hbStk
  | cons p rest ih =>
      have hpPos : (0 : Rat) < p.2 := hw p List.mem_cons_self
      have hpB : lo ≤ p.1 ∧ p.1 ≤ hi := hb p List.mem_cons_self
      have hblkB : lo ≤ blockAvg (mkBlock p.1 p.2) ∧ blockAvg (mkBlock p.1 p.2) ≤ hi := by
        rw [blockAvg_mkBlock hpPos]; exact hpB
      have hrestW : ∀ q ∈ rest, (0 : Rat) < q.2 :=
        fun q hq => hw q (List.mem_cons_of_mem p hq)
      have hrestB : ∀ q ∈ rest, lo ≤ q.1 ∧ q.1 ≤ hi :=
        fun q hq => hb q (List.mem_cons_of_mem p hq)
      exact ih (pushBlock stk (mkBlock p.1 p.2))
        (pushBlock_allPosW stk _ hpos hpPos)
        (pushBlock_bounds stk _ hpos hpPos hbStk hblkB)
        hrestW hrestB

/-- Bounds preservation: if every input value satisfies `lo ≤ y_i ≤ hi` with
positive weight `0 < w_i`, then every output value of PAVA satisfies
`lo ≤ out_j ≤ hi`. -/
theorem pava_bounds_preserved (xs : List (Rat × Rat)) {lo hi : Rat}
    (hw : ∀ p ∈ xs, (0 : Rat) < p.2)
    (hb : ∀ p ∈ xs, lo ≤ p.1 ∧ p.1 ≤ hi) :
    ∀ v ∈ pavaValues xs, lo ≤ v ∧ v ≤ hi := by
  have hall : AllBounded lo hi (pavaStackAux [] xs) :=
    pavaStackAux_bounds [] xs (fun _ h => nomatch h) (fun _ h => nomatch h) hw hb
  intro v hv
  unfold pavaValues expandBlocks pavaBlocks at hv
  rw [List.mem_flatMap] at hv
  rcases hv with ⟨b, hbMem, hvRep⟩
  rw [List.mem_replicate] at hvRep
  rw [hvRep.2]
  exact hall b (List.mem_reverse.mp hbMem)

/-- Probability-range corollary: PAVA maps valid probabilities in `[0, 1]` with
positive weights into valid probabilities in `[0, 1]`. -/
theorem pava_prob_preserved (xs : List (Rat × Rat))
    (hw : ∀ p ∈ xs, (0 : Rat) < p.2)
    (hp : ∀ p ∈ xs, IsProb p.1) :
    ∀ v ∈ pavaValues xs, IsProb v :=
  pava_bounds_preserved xs hw hp

/-! ### 5. Idempotency on Already-Sorted Inputs (`pava_idempotent_on_sorted`) -/

private theorem pushBlock_no_merge (top : Block) (rest : List Block) (cur : Block)
    (hle : blockAvg top ≤ blockAvg cur) :
    pushBlock (top :: rest) cur = cur :: top :: rest := by
  unfold pushBlock
  have hnot : ¬ (blockAvg cur < blockAvg top) := Rat.not_lt.mpr hle
  simp [hnot]

private theorem pavaStackAux_sorted (stk : List Block) (xs : List (Rat × Rat))
    (hw : ∀ p ∈ xs, (0 : Rat) < p.2)
    (hs : IsSorted (xs.map Prod.fst))
    (hhead : ∀ top rest p tl, stk = top :: rest → xs = p :: tl →
      blockAvg top ≤ p.1) :
    pavaStackAux stk xs = (xs.map (fun p => mkBlock p.1 p.2)).reverse ++ stk := by
  induction xs generalizing stk with
  | nil =>
      simp [pavaStackAux]
  | cons p rest ih =>
      have hpPos : (0 : Rat) < p.2 := hw p List.mem_cons_self
      have hrestW : ∀ q ∈ rest, (0 : Rat) < q.2 :=
        fun q hq => hw q (List.mem_cons_of_mem p hq)
      have hrestS : IsSorted (rest.map Prod.fst) := by
        cases rest with
        | nil => trivial
        | cons q tl => exact hs.2
      have hpush : pushBlock stk (mkBlock p.1 p.2) = mkBlock p.1 p.2 :: stk := by
        cases stk with
        | nil => rfl
        | cons top restStk =>
            have hle : blockAvg top ≤ blockAvg (mkBlock p.1 p.2) := by
              rw [blockAvg_mkBlock hpPos]
              exact hhead top restStk p rest rfl rfl
            exact pushBlock_no_merge top restStk (mkBlock p.1 p.2) hle
      simp only [pavaStackAux, hpush]
      have hnextHead : ∀ top' rest' q tl',
          mkBlock p.1 p.2 :: stk = top' :: rest' → rest = q :: tl' →
          blockAvg top' ≤ q.1 := by
        intro top' rest' q tl' hstkEq hrestEq
        injection hstkEq with htopEq _
        subst htopEq
        rw [blockAvg_mkBlock hpPos]
        subst hrestEq
        exact hs.1
      rw [ih (mkBlock p.1 p.2 :: stk) hrestW hrestS hnextHead]
      simp [List.reverse_cons, List.append_assoc]

private theorem expandBlocks_mkBlocks (xs : List (Rat × Rat))
    (hw : ∀ p ∈ xs, (0 : Rat) < p.2) :
    expandBlocks (xs.map (fun p => mkBlock p.1 p.2)) = xs.map Prod.fst := by
  induction xs with
  | nil =>
      simp [expandBlocks]
  | cons p rest ih =>
      have hpPos : (0 : Rat) < p.2 := hw p List.mem_cons_self
      have hrestW : ∀ q ∈ rest, (0 : Rat) < q.2 :=
        fun q hq => hw q (List.mem_cons_of_mem p hq)
      simp only [List.map_cons, expandBlocks, List.flatMap_cons, mkBlock,
                 List.replicate_succ, List.replicate_zero, List.singleton_append]
      have havg : blockAvg { sumWY := p.2 * p.1, sumW := p.2, len := 1 } = p.1 :=
        blockAvg_mkBlock hpPos
      rw [havg]
      exact congrArg (p.1 :: ·) (ih hrestW)

/-- Idempotency on sorted inputs: if the input values are already non-decreasing
with positive weights, PAVA returns the exact input values unchanged. -/
theorem pava_idempotent_on_sorted (xs : List (Rat × Rat))
    (hw : ∀ p ∈ xs, (0 : Rat) < p.2)
    (hs : IsSorted (xs.map Prod.fst)) :
    pavaValues xs = xs.map Prod.fst := by
  unfold pavaValues pavaBlocks
  have hstk := pavaStackAux_sorted [] xs hw hs (fun _ _ _ _ h _ => nomatch h)
  rw [hstk]
  simp only [List.append_nil, List.reverse_reverse]
  exact expandBlocks_mkBlocks xs hw

end MDAndersonStats.Isotonic
