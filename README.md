# blackwell-symplectic-rl

Acrobot physics in CUDA for consumer Blackwell (`sm_120a`, RTX 5090), with a
symplectic and a non-symplectic integrator, a core Lean 4 proof of the
integrator properties, GRPO training in one fused kernel, and receipts for
each release. The latest benchmark study is on the public `stage3-bench` branch.
A web page (v0.4.0) is planned.

## Quick overview for reviewers

This is an AI-assisted personal research project exploring how numerical
physics fidelity affects reinforcement learning and how GPU kernel fusion can
reduce training overhead. The code, proof, and raw measurement receipts are
available for inspection; these are measured research results, not a
production system or a claim of independent implementation throughout.

- **Stable release (v0.2.0):** [13 passing integration tests](docs/results/v0.2.0/test.log),
  [Lean proof receipt](docs/results/v0.2.0/lean.txt),
  [cross-integrator evaluation](docs/results/v0.2.0/cross_eval.csv).
  Seed 2 with 100 iterations and 43,520 trajectories per iteration reached
  92.05% swing-up success (tip height above 1 m at least once, not upright balancing).
- **Benchmark study (public branch, not a tagged release):**
  [stage3-bench source and full methodology](https://github.com/vladdiethecoder/blackwell-symplectic-rl/tree/4f5ecc54c836bc60ae87c9926ad845ad5f186601),
  [raw throughput summary](https://github.com/vladdiethecoder/blackwell-symplectic-rl/blob/4f5ecc54c836bc60ae87c9926ad845ad5f186601/docs/results/v0.3.0/bench/summary.csv),
  [equivalence-check log](https://github.com/vladdiethecoder/blackwell-symplectic-rl/blob/4f5ecc54c836bc60ae87c9926ad845ad5f186601/docs/results/v0.3.0/bench.log).
  On one RTX 5090, the fused kernel measured 9.69 billion physics steps/s
  versus 430 million with the specified vectorized `torch.compile` baseline
  (22.5×, equal-math test passed; one 10 s measurement each, no CUDA graphs in
  the baseline). This is physics-step throughput, not model tokens/s or a
  general PyTorch speedup. The Lean proof addresses the abstract integrator,
  not the floating-point CUDA implementation.

## Status

| Stage | Version | State |
|---|---|---|
| 1. Physics kernel and Lean proof | v0.1.0 | Done. Receipts in `docs/results/v0.1.0/`. |
| 2. Fused rollout and GRPO kernel | v0.2.0 | Done. Receipts in `docs/results/v0.2.0/`. |
| 3. Nsight Compute and baseline comparison | v0.3.0 candidate | Completed study on [stage3-bench](https://github.com/vladdiethecoder/blackwell-symplectic-rl/tree/4f5ecc54c836bc60ae87c9926ad845ad5f186601); not merged or tagged. |
| 4. Web page | v0.4.0 | Not started. |

## Layout

| Path | Content |
|---|---|
| `cuda/symplectic_env.cuh` | Acrobot Hamiltonian, generalized Störmer–Verlet step, explicit Euler step. `float` and `double`, host and device. |
| `cuda/env_kernels.cu` | Open-loop rollout kernels, one thread for each trajectory. Each thread records the energy-balance error. |
| `cuda/fused_rollout_grpo.cu` | One GRPO iteration in one launch: rollouts, group advantages, gradient, AdamW. |
| `build.rs` | Compiles each `.cu` file to a cubin with `nvcc -arch=sm_120a -Xptxas -v`. The build fails if ptxas reports a register spill. |
| `src/cuda.rs` | A CUDA driver API binding (`libcuda.so`). The crate has no dependencies. |
| `src/acrobot.rs` | The f64 CPU reference of the header, with the same operations in the same order. |
| `src/policy.rs` | The f64 CPU reference of the policy, the random numbers and the GRPO gradient. |
| `src/rollout.rs`, `src/grpo.rs`, `src/main.rs` | The host side of the kernels and the `bsrl` command line. |
| `tests/stage1.rs`, `tests/stage2.rs` | The v0.1.0 and v0.2.0 checks. |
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

## The GRPO kernel

`cuda/fused_rollout_grpo.cu` does one training iteration in one launch. The
host enqueues the launches and does not wait between iterations.

- One warp is one GRPO group: 32 trajectories from one start state. The
  start state is uniform in [-0.1, 0.1) for all four values, as in Gymnasium
  `Acrobot-v1`. Each lane simulates one trajectory.

- The policy is a 6-32-32-3 tanh network (1379 parameters). The input is
  `cos q1, sin q1, cos q2, sin q2, q̇1 / 4π, q̇2 / 9π`. The output is a
  softmax over the torques -1, 0 and +1 N·m. The weights are in shared
  memory, and the activations are in registers. Each lane computes the
  softmax over its 3 logits with a max shift.

- An episode has 200 control steps of 0.1 s (5 physics steps of 0.02 s). The
  return is the mean tip height `-cos q1 - cos(q1 + q2)` after each control
  step. Its range is -2 m (hanging still) to 2 m (upright).

- Pass 0 runs the episode. The group mean and standard deviation of the
  return come from warp butterflies, and give the advantage
  `A = (R - mean) / (std + 1e-6)`.

- Pass 1 runs the same episode again, with the same counter-based random
  numbers, and accumulates the gradient of
  `L = 1/(N T) Σ A Σt -log π(a_t | x_t)`. The episode is not stored. Pass 1
  checks that its return is bitwise equal to the return of pass 0.

- The hidden width equals the warp width. Lane `j` owns column `j` of `W1`
  and `W2`, row `j` of `W3`, and the biases of unit `j`. At each step, each
  lane sums over the 32 lanes in lane order. The blocks write partial
  gradients, and the last block to finish sums them in block order and
  applies AdamW. No float atomics are necessary, so the training is bitwise
  reproducible.

The kernel does one update for each batch of rollouts. Then the probability
ratio `π / π_old` is exactly 1, and the PPO clip of the GRPO objective has no
effect. The kernel does not implement the clip. It has no KL term, because
there is no reference policy.

ptxas: 203 registers, 0 spills, a 32-byte stack frame (the `sincosf` slow
path) and 44,049 bytes of static shared memory. Thus 2 blocks of 4 warps fit
on each multiprocessor. The default grid is 340 blocks: 1360 groups, or 43,520
trajectories in each iteration.

## Results of v0.2.0

Source: `docs/results/v0.2.0/`, from a clean clone of `3c84092`. The test
log records each value.

| Check | Result |
|---|---|
| CPU f64 analytic gradient against central differences (step 1e-5), all 1379 parameters | max_rel_err 9.4e-8 (floor 1e-3 × max abs gradient), 1.9e-5 (no floor). Limit: 1e-4. |
| Kernel gradient (f32) against CPU f64, same episodes, kernel advantages | max abs error / Σ abs terms: 1.6e-7. Limit: 1e-6. |
| The same with f64 advantages from the kernel returns | 3.1e-7. Limit: 1e-5. |
| Kernel actions against CPU f64 sampling with the same random numbers, 256 × 50 steps | 0 differences |
| CPU f64 physics replay of the kernel actions | max observation error 6.0e-7 |
| Training, held-out seed 2, 100 iterations | mean return -1.965 → -0.837, success 0 → 0.92, two runs bitwise equal, 0 replay mismatches |
| Mutation: no `1 - h1²` in the kernel backward pass | the kernel gradient test fails (5.2e-2 against 1e-6) |

Success is the fraction of trajectories with a tip height above 1 m at one
or more control steps. Seed 1 was the pilot. It set the learning rate
(1e-2) and the training limits before the run with seed 2.

### Training with each integrator, evaluated with both

`cross_eval.csv`: 300 iterations with each integrator on seeds 2 to 6. Each
run then evaluates its weights for 10 launches without an update, with each
integrator. The values are means over the 5 seeds, with the range in
brackets.

| Trained with | Evaluated with Störmer–Verlet: return | Success | Energy-balance error | Evaluated with Euler: return | Energy-balance error |
|---|---|---|---|---|---|
| Störmer–Verlet | -0.804 [-0.808, -0.802] | 0.959 | 0.066 J | -0.586 | 21.7 J |
| Explicit Euler | -0.908 [-0.953, -0.854] | 0.855 | 0.046 J | -0.540 | 17.7 J |

The energy-balance error is the mean over trajectories of the largest
`abs(H - H0 - W)` at the control steps of the episode.

- Explicit Euler adds energy. In the Euler environment the return is higher
  for both policies, and the energy-balance error is 300 to 400 times larger.

- The Euler-trained policy gets -0.540 in its own environment. With
  Störmer–Verlet it gets -0.908, which is 0.31 to 0.43 lower on each seed.

- With Störmer–Verlet, the Störmer–Verlet-trained policy is better on all 5
  seeds, by 0.05 to 0.15.

- Störmer–Verlet is the reference dynamics here because its energy-balance
  error is small. It is not the exact flow.

- 300 iterations take 1.33 s with Störmer–Verlet and 0.97 s with Euler
  (wall clock of the training launches). These times are not a benchmark.
  Stage 3 measures throughput.

### Limits of v0.2.0

- The return rewards a high mean tip height. The trained policies swing and
  rotate the links. They do not balance upright.

- The evaluation samples from the policy. After training, the entropy is
  about 0.02 nats, so the policy is almost deterministic.

- The kernel uses f32 FMA instructions, not tensor cores.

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
	cargo run --release -- train --iters 300 --method sv --seed 2 --out out/sv
	cd lean && lake build && lake env lean PrintAxioms.lean

To make new receipts for a commit from a clean clone, use a separate output
directory so historical evidence is not overwritten:

	tools/receipts.sh <commit> /tmp/bsrl-receipts-new

## Build notes for this host

- CUDA 13.1 `nvcc` rejects GCC 16. `build.rs` uses the first of `g++-15`,
  `g++-14` and `g++-13` on `PATH`. Set `NVCC_CCBIN` to change it.

- `~/.local/bin/nvcc` is a symbolic link into the pip CUDA package. Through
  that link, `nvcc` cannot find `cicc`. `build.rs` uses `$CUDA_HOME/bin/nvcc`,
  then `/usr/local/cuda/bin/nvcc`. Set `NVCC` to change it.

- ptxas reports a stack frame of 32 bytes (f32) and 40 bytes (f64) for each
  kernel and no spills. The stack frame is for the slow path of the `sin` and
  `cos` argument reduction, which runs only for very large angles.

## License

MIT. See `LICENSE`.
