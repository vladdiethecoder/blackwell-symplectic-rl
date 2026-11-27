/-!
# Störmer–Verlet: time reversibility and symplecticity

This file uses core Lean 4 only (no Mathlib). All scalars are in an arbitrary
commutative ring `R` (`Lean.Grind.CommRing R`). The arithmetic is exact.

## Contents

1. `SVStep`: one step of the generalized Störmer–Verlet scheme for a
   Hamiltonian with two degrees of freedom. For a non-separable `H`, such as
   the Acrobot `H`, the scheme is implicit, so the file states it as a
   relation between the start point, the half-step momentum and the end
   point. `sv_reversible`: a step with half step `k` from `z` to `z'` is a
   step with half step `-k` from `z'` to `z`.
2. The separable case `H = T(p) + V(q)`. The explicit kick-drift-kick map
   `kdk` solves the relation (`kdk_solves`), and
   `kdk (-k) (kdk k z) = z` (`kdk_reversible`).
3. `TanStep`: the linearized step. `sv_symplectic`: the linearized step keeps
   the symplectic form `ω(δ, ε) = δq · εp - δp · εq`. With one degree of
   freedom, `ω` is the determinant of the tangent map, so the result is
   `det(DΦ) = 1`. With two degrees of freedom, `ω` preservation is the
   definition of a symplectic map.
4. The harmonic oscillator `H = (q² + p²) / 2`. Störmer–Verlet keeps a
   modified energy exactly for every step count (`verlet_modEnergy_iter`).
   The energy error is `k² (q_n² - q_0²)`, so it does not grow
   (`verlet_energy_iter`). Explicit Euler multiplies the energy by `1 + h²`
   at each step (`euler_energy_iter`). A concrete instance uses `h = 1/50`
   (`k = 1/100`) and 1000 steps.

## Assumptions and limits

* The time step is `h = 2k`. All statements use the half step `k`, so no
  division is necessary.
* The gradient functions in `Grad` are arbitrary. The reversibility proof does
  not use that they come from one `H`.
* `TanStep` takes the Hessian blocks `A = H_qq`, `B = H_qp`, `C = H_pp` at the
  two evaluation points as data, with `A` and `C` symmetric. Core Lean has no
  real analysis, so the file does not derive `TanStep` from `SVStep` by
  differentiation. The equations of `TanStep` are the derivative of the
  equations of `SVStep` by the chain rule.
* Nothing here is about floating-point arithmetic or about the CUDA code.
  The CUDA kernel solves `SVStep` approximately (closed-form quadratic root and
  a fixed number of Newton steps). The Rust tests measure the residual.
-/

namespace Symplectic

variable {R : Type} [Lean.Grind.CommRing R]

/-! ## 1. The generalized Störmer–Verlet step as a relation -/

/-- A point of the phase space with two degrees of freedom. -/
structure Pt (R : Type) where
  q1 : R
  q2 : R
  p1 : R
  p2 : R

/-- The gradient of a Hamiltonian with two degrees of freedom:
`hqi q1 q2 p1 p2 = ∂H/∂qᵢ` and `hpi q1 q2 p1 p2 = ∂H/∂pᵢ`. -/
structure Grad (R : Type) where
  hq1 : R → R → R → R → R
  hq2 : R → R → R → R → R
  hp1 : R → R → R → R → R
  hp2 : R → R → R → R → R

/-- One generalized Störmer–Verlet step with half step `k` (time step `2k`)
from `z` to `z'`. `(m1, m2)` is the momentum at the half step. This is
equation (3.4) in Hairer, Lubich and Wanner, *Geometric Numerical
Integration*, chapter VI:

  m   = p  - k ∇_q H(q, m)
  q'  = q  + k (∇_p H(q, m) + ∇_p H(q', m))
  p'  = m  - k ∇_q H(q', m) -/
def SVStep (g : Grad R) (k : R) (z z' : Pt R) (m1 m2 : R) : Prop :=
  m1 = z.p1 - k * g.hq1 z.q1 z.q2 m1 m2 ∧
  m2 = z.p2 - k * g.hq2 z.q1 z.q2 m1 m2 ∧
  z'.q1 = z.q1 + k * (g.hp1 z.q1 z.q2 m1 m2 + g.hp1 z'.q1 z'.q2 m1 m2) ∧
  z'.q2 = z.q2 + k * (g.hp2 z.q1 z.q2 m1 m2 + g.hp2 z'.q1 z'.q2 m1 m2) ∧
  z'.p1 = m1 - k * g.hq1 z'.q1 z'.q2 m1 m2 ∧
  z'.p2 = m2 - k * g.hq2 z'.q1 z'.q2 m1 m2

/-- Time reversibility: a step from `z` to `z'` with half step `k` is a step
from `z'` to `z` with half step `-k`, with the same half-step momentum. -/
theorem sv_reversible (g : Grad R) (k : R) (z z' : Pt R) (m1 m2 : R) :
    SVStep g k z z' m1 m2 → SVStep g (-k) z' z m1 m2 := by
  intro ⟨h1, h2, h3, h4, h5, h6⟩
  exact ⟨by grind, by grind, by grind, by grind, by grind, by grind⟩

/-! ## 2. The separable case: explicit kick-drift-kick -/

/-- A separable Hamiltonian `H = T(p) + V(q)`: `vqi q1 q2 = ∂V/∂qᵢ` and
`tpi p1 p2 = ∂T/∂pᵢ`. -/
structure SepGrad (R : Type) where
  vq1 : R → R → R
  vq2 : R → R → R
  tp1 : R → R → R
  tp2 : R → R → R

/-- The gradient of a separable Hamiltonian, in the form of `Grad`. -/
def SepGrad.toGrad (s : SepGrad R) : Grad R where
  hq1 q1 q2 _ _ := s.vq1 q1 q2
  hq2 q1 q2 _ _ := s.vq2 q1 q2
  hp1 _ _ p1 p2 := s.tp1 p1 p2
  hp2 _ _ p1 p2 := s.tp2 p1 p2

/-- The half-step momentum of kick-drift-kick. -/
def kick (s : SepGrad R) (k : R) (z : Pt R) : R × R :=
  (z.p1 - k * s.vq1 z.q1 z.q2, z.p2 - k * s.vq2 z.q1 z.q2)

/-- The explicit kick-drift-kick (velocity Verlet) map. -/
def kdk (s : SepGrad R) (k : R) (z : Pt R) : Pt R :=
  let m := kick s k z
  let q1 := z.q1 + (k + k) * s.tp1 m.1 m.2
  let q2 := z.q2 + (k + k) * s.tp2 m.1 m.2
  ⟨q1, q2, m.1 - k * s.vq1 q1 q2, m.2 - k * s.vq2 q1 q2⟩

/-- For a separable `H`, kick-drift-kick is a solution of the relation. -/
theorem kdk_solves (s : SepGrad R) (k : R) (z : Pt R) :
    SVStep s.toGrad k z (kdk s k z) (kick s k z).1 (kick s k z).2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp only [SepGrad.toGrad, kdk, kick] <;> grind

/-- Time reversibility of the explicit map: `Φ_{-h} (Φ_h z) = z`. -/
theorem kdk_reversible (s : SepGrad R) (k : R) (z : Pt R) :
    kdk s (-k) (kdk s k z) = z := by
  cases z with
  | mk q1 q2 p1 p2 =>
    simp only [kdk, kick]
    generalize hm1 : p1 - k * s.vq1 q1 q2 = m1
    generalize hm2 : p2 - k * s.vq2 q1 q2 = m2
    generalize hQ1 : q1 + (k + k) * s.tp1 m1 m2 = Q1
    generalize hQ2 : q2 + (k + k) * s.tp2 m1 m2 = Q2
    have e1 : m1 - k * s.vq1 Q1 Q2 - -k * s.vq1 Q1 Q2 = m1 := by grind
    have e2 : m2 - k * s.vq2 Q1 Q2 - -k * s.vq2 Q1 Q2 = m2 := by grind
    rw [e1, e2]
    have f1 : Q1 + (-k + -k) * s.tp1 m1 m2 = q1 := by grind
    have f2 : Q2 + (-k + -k) * s.tp2 m1 m2 = q2 := by grind
    rw [f1, f2]
    simp only [Pt.mk.injEq]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-! ## 3. The linearized step keeps the symplectic form -/

/-- A vector with two components. -/
structure V2 (R : Type) where
  x : R
  y : R

/-- A symmetric 2 × 2 matrix `[[xx, xy], [xy, yy]]`. -/
structure Sym2 (R : Type) where
  xx : R
  xy : R
  yy : R

/-- A general 2 × 2 matrix `[[xx, xy], [yx, yy]]` (row, column). -/
structure M2 (R : Type) where
  xx : R
  xy : R
  yx : R
  yy : R

def dot (u v : V2 R) : R := u.x * v.x + u.y * v.y
def V2.add (u v : V2 R) : V2 R := ⟨u.x + v.x, u.y + v.y⟩
def V2.sub (u v : V2 R) : V2 R := ⟨u.x - v.x, u.y - v.y⟩
def V2.smul (k : R) (u : V2 R) : V2 R := ⟨k * u.x, k * u.y⟩
def Sym2.app (a : Sym2 R) (v : V2 R) : V2 R := ⟨a.xx * v.x + a.xy * v.y, a.xy * v.x + a.yy * v.y⟩
def M2.app (b : M2 R) (v : V2 R) : V2 R := ⟨b.xx * v.x + b.xy * v.y, b.yx * v.x + b.yy * v.y⟩
/-- `bᵀ v`. -/
def M2.appT (b : M2 R) (v : V2 R) : V2 R := ⟨b.xx * v.x + b.yx * v.y, b.xy * v.x + b.yy * v.y⟩

/-- The Hessian blocks of `H` at one point: `A = H_qq`, `B = H_qp` (entry
`(i, j)` is `∂²H/∂qᵢ∂pⱼ`), `C = H_pp`. -/
structure Hess (R : Type) where
  A : Sym2 R
  B : M2 R
  C : Sym2 R

/-- A tangent vector along one step: start `(dq, dp)`, half-step momentum
`dm`, end `(dq', dp')`. -/
structure Tan (R : Type) where
  dq : V2 R
  dp : V2 R
  dm : V2 R
  dq' : V2 R
  dp' : V2 R

/-- The linearized generalized Störmer–Verlet step. `h0` holds the Hessian
blocks at `(q, m)`, `h1` at `(q', m)`. The three equations are the chain-rule
derivative of the three equations of `SVStep`. -/
def TanStep (k : R) (h0 h1 : Hess R) (t : Tan R) : Prop :=
  t.dm = t.dp.sub (V2.smul k ((h0.A.app t.dq).add (h0.B.app t.dm))) ∧
  t.dq' = t.dq.add (V2.smul k ((h0.B.appT t.dq).add ((h0.C.app t.dm).add
            ((h1.B.appT t.dq').add (h1.C.app t.dm))))) ∧
  t.dp' = t.dm.sub (V2.smul k ((h1.A.app t.dq').add (h1.B.app t.dm)))

/-- The symplectic form at the start of the step. -/
def omegaIn (t u : Tan R) : R := dot t.dq u.dp - dot t.dp u.dq
/-- The symplectic form at the end of the step. -/
def omegaOut (t u : Tan R) : R := dot t.dq' u.dp' - dot t.dp' u.dq'

/-- The residual (left side minus right side) of the half-step equation of `TanStep`. -/
def resM (k : R) (h0 : Hess R) (t : Tan R) : V2 R :=
  t.dm.sub (t.dp.sub (V2.smul k ((h0.A.app t.dq).add (h0.B.app t.dm))))

/-- The residual of the position equation of `TanStep`. -/
def resQ (k : R) (h0 h1 : Hess R) (t : Tan R) : V2 R :=
  t.dq'.sub (t.dq.add (V2.smul k ((h0.B.appT t.dq).add ((h0.C.app t.dm).add
    ((h1.B.appT t.dq').add (h1.C.app t.dm))))))

/-- The residual of the end-momentum equation of `TanStep`. -/
def resP (k : R) (h1 : Hess R) (t : Tan R) : V2 R :=
  t.dp'.sub (t.dm.sub (V2.smul k ((h1.A.app t.dq').add (h1.B.app t.dm))))

/-- A polynomial identity: the change of `ω` over one linearized step is a
sum of residuals of `TanStep`, each paired with a tangent vector. The
symmetry of `A` and `C` is necessary. -/
theorem omega_defect (k : R) (h0 h1 : Hess R) (t u : Tan R) :
    omegaOut t u - omegaIn t u =
      (dot t.dq' (resP k h1 u) - dot (resP k h1 t) u.dq') +
      (dot (resQ k h0 h1 t) u.dm - dot t.dm (resQ k h0 h1 u)) +
      (dot t.dq (resM k h0 u) - dot (resM k h0 t) u.dq) := by
  obtain ⟨⟨_, _, _⟩, ⟨_, _, _, _⟩, ⟨_, _, _⟩⟩ := h0
  obtain ⟨⟨_, _, _⟩, ⟨_, _, _, _⟩, ⟨_, _, _⟩⟩ := h1
  obtain ⟨⟨_, _⟩, ⟨_, _⟩, ⟨_, _⟩, ⟨_, _⟩, ⟨_, _⟩⟩ := t
  obtain ⟨⟨_, _⟩, ⟨_, _⟩, ⟨_, _⟩, ⟨_, _⟩, ⟨_, _⟩⟩ := u
  simp only [omegaOut, omegaIn, resM, resQ, resP, dot, V2.add, V2.sub, V2.smul,
    Sym2.app, M2.app, M2.appT]
  grind

theorem V2.sub_of_eq {u v : V2 R} (h : u = v) : u.sub v = ⟨0, 0⟩ := by
  subst h
  simp only [V2.sub, V2.mk.injEq]
  exact ⟨by grind, by grind⟩

/-- The linearized step keeps the symplectic form, for every half step `k`,
all Hessian blocks (with `A` and `C` symmetric) and every pair of tangent
vectors. -/
theorem sv_symplectic (k : R) (h0 h1 : Hess R) (t u : Tan R)
    (ht : TanStep k h0 h1 t) (hu : TanStep k h0 h1 u) :
    omegaOut t u = omegaIn t u := by
  have d := omega_defect k h0 h1 t u
  have mt : resM k h0 t = ⟨0, 0⟩ := V2.sub_of_eq ht.1
  have mu : resM k h0 u = ⟨0, 0⟩ := V2.sub_of_eq hu.1
  have qt : resQ k h0 h1 t = ⟨0, 0⟩ := V2.sub_of_eq ht.2.1
  have qu : resQ k h0 h1 u = ⟨0, 0⟩ := V2.sub_of_eq hu.2.1
  have pt : resP k h1 t = ⟨0, 0⟩ := V2.sub_of_eq ht.2.2
  have pu : resP k h1 u = ⟨0, 0⟩ := V2.sub_of_eq hu.2.2
  rw [mt, mu, qt, qu, pt, pu] at d
  simp only [dot] at d
  grind

/-! ## 4. The harmonic oscillator: Störmer–Verlet against explicit Euler -/

/-- `n` applications of `f`. -/
def iter {α : Type} (f : α → α) : Nat → α → α
  | 0, a => a
  | n + 1, a => f (iter f n a)

/-- Störmer–Verlet for `H = (q² + p²) / 2` with half step `k`; the state is `(q, p)`. -/
def verletHO (k : R) (z : R × R) : R × R :=
  let m := z.2 - k * z.1
  let q := z.1 + (k + k) * m
  (q, m - k * q)

/-- Explicit Euler for `H = (q² + p²) / 2` with time step `h`. -/
def eulerHO (h : R) (z : R × R) : R × R :=
  (z.1 + h * z.2, z.2 - h * z.1)

/-- Twice the energy: `q² + p²`. -/
def energy (z : R × R) : R := z.1 * z.1 + z.2 * z.2

/-- The modified energy of Störmer–Verlet: `p² + (1 - k²) q²`. -/
def modEnergy (k : R) (z : R × R) : R := z.2 * z.2 + (1 - k * k) * (z.1 * z.1)

theorem verlet_modEnergy_step (k : R) (z : R × R) :
    modEnergy k (verletHO k z) = modEnergy k z := by
  simp only [modEnergy, verletHO]
  grind

theorem euler_energy_step (h : R) (z : R × R) :
    energy (eulerHO h z) = (1 + h * h) * energy z := by
  simp only [energy, eulerHO]
  grind

/-- Störmer–Verlet keeps the modified energy exactly, for every step count. -/
theorem verlet_modEnergy_iter (k : R) (z : R × R) (n : Nat) :
    modEnergy k (iter (verletHO k) n z) = modEnergy k z := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [iter]; rw [verlet_modEnergy_step, ih]

/-- The energy error of Störmer–Verlet after `n` steps is `k² (q_n² - q_0²)`.
It depends only on the current position, so it does not grow with `n`. -/
theorem verlet_energy_iter (k : R) (z : R × R) (n : Nat) :
    energy (iter (verletHO k) n z) - energy z =
      k * k * ((iter (verletHO k) n z).1 * (iter (verletHO k) n z).1 - z.1 * z.1) := by
  have hm := verlet_modEnergy_iter k z n
  simp only [modEnergy, energy] at *
  grind

/-- Explicit Euler multiplies the energy by `1 + h²` at each step. -/
theorem euler_energy_iter (h : R) (z : R × R) (n : Nat) :
    energy (iter (eulerHO h) n z) = (1 + h * h) ^ n * energy z := by
  induction n with
  | zero => simp only [iter]; grind
  | succ n ih => simp only [iter]; rw [euler_energy_step, ih]; grind

/-! ### Concrete instance: `h = 1/50`, 1000 steps, start `(q, p) = (1, 0)` -/

/-- Störmer–Verlet, `h = 1/50`: the modified energy after 1000 steps equals
the start value. -/
theorem verlet_1000 :
    modEnergy (1 / 100 : Rat) (iter (verletHO (1 / 100)) 1000 (1, 0)) =
      modEnergy (1 / 100 : Rat) (1, 0) :=
  verlet_modEnergy_iter _ _ _

/-- Explicit Euler, `h = 1/50`: the energy after 1000 steps is
`(2501/2500)^1000` times the start value. -/
theorem euler_1000 :
    energy (iter (eulerHO (1 / 50 : Rat)) 1000 (1, 0)) =
      (1 + 1 / 50 * (1 / 50)) ^ 1000 * energy ((1, 0) : Rat × Rat) :=
  euler_energy_iter _ _ _

/-- The Euler growth factor `(2501/2500)^1000` is larger than `1.49`
(checked by the kernel on natural numbers). -/
theorem euler_1000_factor : 149 * Nat.pow 2500 1000 < 100 * Nat.pow 2501 1000 := by
  decide +kernel

end Symplectic
