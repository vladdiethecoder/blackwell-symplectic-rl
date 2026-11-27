import Symplectic
open Symplectic

#print axioms sv_reversible
#print axioms kdk_solves
#print axioms kdk_reversible
#print axioms omega_defect
#print axioms sv_symplectic
#print axioms verlet_modEnergy_iter
#print axioms verlet_energy_iter
#print axioms euler_energy_iter
#print axioms verlet_1000
#print axioms euler_1000
#print axioms euler_1000_factor
#check @sv_reversible
#check @sv_symplectic

-- Exact rational trajectories of the harmonic oscillator, h = 1/50, start
-- (q, p) = (1, 0). Each list gives floor(10^6 * (q² + p²)) at the steps
-- 0, 100, ..., 1000. The exact start value is 10^6.
def scaled (x : Rat) : Int := (x * 1000000).floor
#eval (List.range 11).map fun j =>
  scaled (energy (iter (verletHO (1 / 100 : Rat)) (100 * j) (1, 0)))
#eval (List.range 11).map fun j =>
  scaled (energy (iter (eulerHO (1 / 50 : Rat)) (100 * j) (1, 0)))
