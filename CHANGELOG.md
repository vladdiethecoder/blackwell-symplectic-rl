# Changelog

## v0.1.0: physics kernel and Lean proof

Code commit: `f75c982`. The receipts in `docs/results/v0.1.0/` come from a
clean clone of that commit (`tools/receipts.sh f75c982`).

### Added

- `cuda/symplectic_env.cuh`: the Acrobot Hamiltonian with the constants of
  Gymnasium `Acrobot-v1`, the generalized Störmer–Verlet step and the
  explicit Euler step, for `float` and `double`.

- `cuda/env_kernels.cu`: open-loop rollout kernels. Each thread records the
  energy-balance error `H(z_n) - H(z_0) - W_n`.

- `build.rs`: compiles a cubin for `sm_120a` and fails on a ptxas spill.

- `src/`: a CUDA driver API binding with no crate dependencies, the f64 CPU
  reference, and the `bsrl` command line (`info`, `drift`).

- `tests/stage1.rs`: eight checks. Each check prints the value that it tests.

- `lean/Symplectic.lean`: time reversibility of the generalized
  Störmer–Verlet relation, preservation of the symplectic form by the
  linearized step, and the harmonic-oscillator energy theorems.

- `tools/receipts.sh`: receipts from a clean clone, with one Lean mutation and
  one CUDA mutation.

### Changes to the plan

- The plan named Störmer–Verlet for the Acrobot. The Acrobot `H` is not
  separable, so the explicit kick-drift-kick map is not symplectic for it.
  The kernel uses the generalized (implicit) Störmer–Verlet scheme. The Lean
  file states it as a relation.

- The plan named `det(DΦ) = 1`. The Lean file proves that the linearized step
  keeps the symplectic form. With one degree of freedom this is
  `det(DΦ) = 1`. With two degrees of freedom it is the definition of a
  symplectic map.

- Under a torque, `|H(z_t) - H(z_0)|` includes the work of the torque. The
  kernels record the energy-balance error, which removes the work.

### Test thresholds

- `energy_error_stays_bounded_with_stormer_verlet_and_grows_with_euler`: the
  first version required an Euler growth above 10. That value had no
  derivation, and the first run measured 4.475. The test now requires an
  Euler growth above 3 and a Störmer–Verlet growth below 1.5 (measured 1.000).

- `gpu_f64_matches_cpu_reference`: the first version compared absolute
  differences. Euler states grow, and the first run measured 5.2e-10 for
  Euler against the limit 1e-9. The test now divides the difference by
  `max(1, abs(state))`. The limit 1e-9 did not change.

- `constant_torque_energy_balance`: the second version also runs Euler and
  requires its median error to be more than 100 times the Störmer–Verlet
  median. The Störmer–Verlet limit 1e-2 did not change.

- The other thresholds are the values of the first version.
