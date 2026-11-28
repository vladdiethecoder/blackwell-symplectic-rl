# blackwell-symplectic-rl

Acrobot physics in CUDA for consumer Blackwell (`sm_120a`, RTX 5090), with a
symplectic and a non-symplectic integrator, a core Lean 4 proof of the
integrator properties, GRPO training in one fused kernel, a comparison with
PyTorch that uses the same math, and receipts for each release. A later stage
adds a web page (v0.4.0).

## Status

| Stage | Version | State |
|---|---|---|
| 1. Physics kernel and Lean proof | v0.1.0 | Done, with receipts in `docs/results/v0.1.0/`. |
| 2. Fused rollout and GRPO kernel | v0.2.0 | Done, with receipts in `docs/results/v0.2.0/`. |
| 3. Nsight Compute and baseline comparison | v0.3.0 | Done on branch `stage3-bench` (not merged, not tagged). Receipts in `docs/results/v0.3.0/`. |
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
| `benches/vs_pytorch.py` | The PyTorch baseline with the same math, and the benchmark protocol. |
| `benches/bsrl_bench.rs` | The `bsrl-bench` binary: the CUDA side of the benchmark protocol. |
| `benches/ncu.sh` | The Nsight Compute receipts. |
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

## Results of v0.3.0: the fused kernel against PyTorch

Source: `docs/results/v0.3.0/`, from a clean clone of `242e30c`. RTX 5090,
driver 615.78.08, torch 2.14.1+cu130, Triton 3.8.0. An environment step is
one physics step of 0.02 s for one trajectory. One training iteration has
43,520 trajectories × 1000 physics steps, the policy evaluations every 5
physics steps, the gradient and the AdamW update.

### The baseline uses the same math

`benches/vs_pytorch.py` implements the same Störmer–Verlet step (closed-form
`m2`, 3 Newton steps), the same policy, the same GRPO groups of 32 and the
same AdamW update in vectorized PyTorch. It uses the same start weights and
the same counter-based random numbers, so both implementations sample the
same actions. The baseline stores the episodes, and then computes the loss of
all steps in one batched autograd pass. It does not compute the two
diagnostics of the kernel (energy-balance error and entropy), which favours
the baseline.

The equivalence check compares one PyTorch iteration with a kernel launch
(seed 2, 64 groups, 200 control steps):

| Check | Result | Limit |
|---|---|---|
| Start weights | bitwise equal | bitwise equal |
| Random numbers, 352 samples | all equal | all equal |
| Actions, 2048 trajectories × 200 steps | 100 % equal | 99 % or more |
| Observations | max error 5.7e-6 | 1e-3 |
| PyTorch gradient on the kernel episodes | max error / max abs gradient 3.4e-7 | 1e-4 |
| PyTorch gradient on its own episodes | 9.2e-7 | not a gate |

### Throughput, energy and time to threshold

The throughput runs last 10 s after one warm-up iteration. nvidia-smi
samples the board power every 100 ms. On this driver `power.draw` is a 1 s
average, so the energy uses `power.draw.instant`. The receipts record both.
The GPU also drives the desktop: the idle power was 74.9 W before the runs
and 69.2 W after them. No other process held more than 1 GiB of GPU memory.

| Implementation | Environment steps/s | ms per iteration | Board power | Steps/J | Steps/J above idle |
|---|---|---|---|---|---|
| Fused CUDA kernel | 9.69e9 | 4.49 | 528 W | 1.84e7 | 2.14e7 |
| PyTorch, `torch.compile` | 4.30e8 | 101.2 (rollout 29.1, update 72.1) | 249 W | 1.73e6 | 2.47e6 |
| PyTorch, eager | 4.32e7 | 1007.5 (rollout 936.9, update 70.6) | 140.5 W | 3.07e5 | 6.58e5 |

The kernel has 22.5 times the throughput of `torch.compile` and 224 times
the throughput of eager PyTorch. For each joule of board energy, it does 10.6
and 59.7 times as many steps.

Time to threshold: the training stops at the first iteration with a batch
mean return of -0.85 m or more and a success fraction of 0.90 or more. Each
iteration ends with a sync and a read of the statistics. The clock starts
after one warm-up iteration on a separate instance, so it does not include
the compile time. The cold compile of `torch.compile` took 12.1 s.

| Implementation | Iterations to threshold, seeds 2 to 6 | Time, median [min, max] |
|---|---|---|
| Fused CUDA kernel | 56, 59, 61, 54, 65 | 273 ms [243, 317] |
| PyTorch, `torch.compile` | 55, 59, 61, 54, 65 | 5.50 s [5.26, 6.13] |
| PyTorch, eager | 56, 61, 61, 55, 65 | 62.3 s [56.5, 66.2] |

The three implementations need almost the same number of iterations,
because they sample the same actions. The differences come from f32
rounding. The time difference is therefore the throughput difference.

### Nsight Compute: `grpo_sv`

`ncu_summary.json`, one launch (340 blocks × 128 threads), with the clocks
that ncu sets (SM 2.54 GHz):

| Metric | Value |
|---|---|
| Duration | 4.46 ms |
| SM throughput (`sm__throughput.avg.pct_of_peak_sustained_elapsed`) | 53.3 % |
| DRAM throughput (`gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`) | 0.11 % |
| Achieved occupancy (`sm__warps_active.avg.pct_of_peak_sustained_active`) | 16.5 % (theoretical 16.7 %: 8 of 48 warps) |
| Occupancy limit | registers (203 for each thread) and shared memory (44,049 bytes for each block): 2 blocks for each SM |
| Issue active / FMA pipe / shared memory pipe | 55.1 % / 37.8 % / 41.2 % |
| Largest warp stall reasons (cycles for each issued instruction) | `wait` 0.98, `short_scoreboard` 0.55, `not_selected` 0.35, `no_instruction` 0.25, `mio_throttle` 0.20 |

The kernel almost never uses DRAM: the weights are in shared memory, and the
state of each trajectory is in registers. It is latency-bound at 8 warps for
each SM. The register file holds 9 warps of 203 registers (208 after the
allocation rounding), but a block has 4 warps. The full report
(`ncu_full.ncu-repz`, 14 MB) has the roofline and the source counters.

### Limits of v0.3.0

- Board power from nvidia-smi only. The CPU energy is not in the numbers.
  The mean `utilization.gpu` over each power file (which includes 1.5 s
  without load) is 91 % for the kernel, 73 % for `torch.compile` and 51 % for
  eager PyTorch. In eager mode the GPU waits for the host for about half of
  the time, so the GPU energy alone favours eager PyTorch.

- `torch.compile` uses the default mode, without CUDA graphs. A CUDA graph
  baseline or hand-written Triton kernels can be faster.

- One machine and one 10 s run for each throughput number. Earlier runs on
  the same day, without other GPU processes and without receipts, gave 4.38
  to 4.81 ms for each kernel iteration.

- The cubin hashes in `cubins.sha256` identify the binaries of this receipts
  run only. With `-lineinfo`, the cubin contains the source paths and the
  modification times.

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
older for `nvcc`, Rust 1.96 or newer, and elan. The benchmark also needs a
Python with torch (with `sm_120` kernels, for example 2.14.1+cu130) and numpy,
and Nsight Compute.

	cargo test --release -- --nocapture
	cargo run --release -- info
	cargo run --release -- drift --out out
	cargo run --release -- train --iters 300 --method sv --seed 2 --out out/sv
	python benches/vs_pytorch.py all out/bench --bench target/release/bsrl-bench
	benches/ncu.sh target/release/bsrl out/ncu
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

## License

MIT. See `LICENSE`.
