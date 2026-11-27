# blackwell-symplectic-rl

Acrobot physics in CUDA for consumer Blackwell (`sm_120a`, RTX 5090), with a
symplectic and a non-symplectic integrator, a core Lean 4 proof of the
integrator properties, and receipts for each release. Later stages add GRPO
training in a fused kernel (v0.2.0), a baseline comparison (v0.3.0) and a web
page (v0.4.0).

## Status

| Stage | Version | State |
|---|---|---|
| 1. Physics kernel and Lean proof | v0.1.0 | Done. Receipts in `docs/results/v0.1.0/`. |
| 2. Fused rollout and GRPO kernel | v0.2.0 | Not started. |
| 3. Nsight Compute and baseline comparison | v0.3.0 | Not started. |
| 4. Web page | v0.4.0 | Not started. |

## Layout

| Path | Content |
|---|---|
| `cuda/symplectic_env.cuh` | Acrobot Hamiltonian, generalized Störmer–Verlet step, explicit Euler step. `float` and `double`, host and device. |
| `cuda/env_kernels.cu` | Open-loop rollout kernels, one thread for each trajectory. Each thread records the energy-balance error. |
| `build.rs` | Compiles the kernels to a cubin with `nvcc -arch=sm_120a -Xptxas -v`. The build fails if ptxas reports a register spill. |
| `src/cuda.rs` | A CUDA driver API binding (`libcuda.so`). The crate has no dependencies. |
| `src/acrobot.rs` | The f64 CPU reference of the header, with the same operations in the same order. |
| `src/rollout.rs`, `src/main.rs` | The host side of the kernels and the `bsrl` command line. |
| `tests/stage1.rs` | The v0.1.0 checks. |
| `lean/Symplectic.lean` | The proofs (core Lean 4.36.0, no Mathlib). |
| `tools/receipts.sh` | Receipts for one commit, from a clean clone. |

## The integrator

The state is `(q1, q2, p1, p2)`. `q1` is the angle of link 1 from the
downward vertical, `q2` is the angle of link 2 relative to link 1, and
`p = M(q2) q̇` is the canonical momentum. The constants are the constants of
Gymnasium `Acrobot-v1`.

    H(q, p) = 1/2 pᵀ M(q2)⁻¹ p + V(q)

The mass matrix `M` depends on `q2`, so `H` is not separable. The explicit
kick-drift-kick (velocity Verlet) map is symplectic only for a separable `H`.
For this `H` it is not symplectic. This repository uses the generalized
Störmer–Verlet scheme (Hairer, Lubich and Wanner, *Geometric Numerical
Integration*, chapter VI, equation 3.4), with half step `k = h/2`:

    m  = p - k ∇q H(q, m)
    q' = q + k (∇p H(q, m) + ∇p H(q', m))
    p' = m - k ∇q H(q', m)

The scheme is implicit. For the Acrobot, the kernel solves it without a
general nonlinear solver:

- `∂H/∂q1` does not depend on `p`, so `m1` is explicit.

- `∂H/∂q2` is quadratic in `p`, so `m2` is the stable root of a scalar
  quadratic.

- `∇p H` depends on `q` only through `q2`. Three Newton steps solve one scalar
  equation for `q2'`. Then `q1'` is explicit.

A torque `tau` on joint 2 that is constant over a step is the potential
`-tau q2`. Thus the controlled step is the same scheme for `H - tau q2`, and
it stays symplectic.

The energy error with a torque is not a drift, because the torque does work.
The kernels record the energy-balance error `H(z_n) - H(z_0) - W_n`, where
`W_n` is the sum of `tau (q2_{j+1} - q2_j)`. With `tau = 0`, this error is the
energy drift.

## Results of v0.1.0

Source: `docs/results/v0.1.0/`, from a clean clone of `f75c982` on an RTX 5090
(driver 615.78.08, CUDA 13.1). The relative energy error is
`|H(z_n) - H(z_0)| / (H(z_0) - V_min)`, where `V_min` is the potential with
both links down.

| Check | Störmer–Verlet | Explicit Euler |
|---|---|---|
| Energy drift, f32, 4096 trajectories, 10,000 steps of 0.02 s: largest relative error in the run, median and max | 5.85e-4, 1.56e-3 | 13.4, 3.07e4 |
| Growth of the energy error: largest error in the last tenth of the run divided by the largest error in the first tenth, median of 1024 trajectories | 1.000 | 4.475 |
| 50 steps with `h`, then 50 steps with `-h`, f64: largest state error | 3.9e-14 | 1.29 |
| `max abs(JᵀΩJ - Ω)` for 10 steps, central differences, f64 | 1.5e-9 | 3.1e-2 |
| Residual of `SVStep`, CPU f64 | 1.8e-15 | not applicable |
| GPU f64 against CPU f64, divided by `max(1, abs(state))` | 1.5e-14 or less | 1.5e-11 or less |
| Constant torque 0.5: energy-balance error, median and max | 4.2e-4, 7.7e-3 | 2.19, 35.9 |

Other results:

- ptxas: no spills. The kernels use 40 registers (Störmer–Verlet f32),
  33 (Euler f32), 56 (Störmer–Verlet f64) and 46 (Euler f64).

- Two f32 runs of 4096 trajectories give bitwise equal results.

- Lean: `lake build` passes. All theorems use only `propext`,
  `Classical.choice` and `Quot.sound`. The source has no `sorry`.

- Mutations: a sign error in `SVStep` makes the Lean build fail. Zero Newton
  steps in the kernel make `gpu_f64_matches_cpu_reference` fail.

- `drift.json` records 0.0101 s for 4096 × 10,000 Störmer–Verlet f32 steps.
  That launch has 16 blocks for 170 multiprocessors. It is not a benchmark.
  Stage 3 measures throughput.

## What the Lean file proves

`lean/Symplectic.lean` uses core Lean 4 only. All scalars are in an arbitrary
commutative ring (`Lean.Grind.CommRing R`).

| Theorem | Statement |
|---|---|
| `sv_reversible` | If `SVStep g k z z' m` holds, then `SVStep g (-k) z' z m` holds. `SVStep` is the relation above for two degrees of freedom and arbitrary gradient functions. |
| `kdk_solves`, `kdk_reversible` | For a separable `H`, kick-drift-kick solves `SVStep`, and `kdk (-k) (kdk k z) = z`. |
| `omega_defect`, `sv_symplectic` | The linearized step keeps `ω(δ, ε) = δq · εp - δp · εq` for all Hessian blocks with symmetric `H_qq` and `H_pp`. With one degree of freedom, this is `det(DΦ) = 1`. |
| `verlet_modEnergy_iter`, `verlet_energy_iter` | Harmonic oscillator: Störmer–Verlet keeps `p² + (1 - k²) q²` exactly for every step count. The energy error is `k² (q_n² - q_0²)`, so it does not grow. |
| `euler_energy_iter` | Harmonic oscillator: explicit Euler multiplies `q² + p²` by `1 + h²` at each step. |
| `verlet_1000`, `euler_1000`, `euler_1000_factor` | The instance `h = 1/50`, 1000 steps: the Störmer–Verlet modified energy is unchanged, and the Euler energy grows by `(2501/2500)^1000 > 1.49`. |

The file does not prove these items:

- That `TanStep` is the derivative of `SVStep`. Core Lean has no real
  analysis, so the file takes the linearized equations as a definition.

- That `ω` preservation implies `det(DΦ) = 1` with two degrees of freedom.
  This is a standard fact, but the file does not prove it.

- Anything about floating-point arithmetic or about the CUDA code. The tests
  connect the code to the relation: the CPU reference solves `SVStep` to a
  residual of about 1e-15, and the GPU f64 kernel agrees with the CPU
  reference to about 1e-14.

## Reproduce

Requirements: an `sm_120` GPU, the NVIDIA driver, CUDA 13.1 `nvcc`, GCC 15 or
older for `nvcc`, Rust 1.96 or newer, and elan.

	cargo test --release -- --nocapture
	cargo run --release -- info
	cargo run --release -- drift --out out
	cd lean && lake build && lake env lean PrintAxioms.lean

To make the receipts for a commit from a clean clone:

	tools/receipts.sh <commit>

## Build notes for this host

- CUDA 13.1 `nvcc` rejects GCC 16. `build.rs` uses the first of `g++-15`,
  `g++-14` and `g++-13` on `PATH`. Set `NVCC_CCBIN` to change it.

- `~/.local/bin/nvcc` is a symbolic link into the pip CUDA package. Through
  that link, `nvcc` cannot find `cicc`. `build.rs` uses `$CUDA_HOME/bin/nvcc`,
  then `/usr/local/cuda/bin/nvcc`. Set `NVCC` to change it.

- ptxas reports a stack frame of 32 bytes (f32) and 40 bytes (f64) for each
  kernel and no spills. The stack frame is for the slow path of the `sin` and
  `cos` argument reduction, which runs only for very large angles.
