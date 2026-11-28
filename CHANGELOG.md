# Changelog

## v0.3.0: comparison with PyTorch and Nsight Compute receipts

Branch `stage3-bench`, not merged and not tagged. Code commit: `242e30c`. The
receipts in `docs/results/v0.3.0/` come from a clean clone of that commit
(`tools/receipts.sh 242e30c`). The README section "Results of v0.3.0" gives
the numbers.

### Added

- `benches/vs_pytorch.py`: the PyTorch baseline with the same math as the
  kernel, and the benchmark protocol (equivalence check, time to threshold,
  throughput, power samples).

- `benches/bsrl_bench.rs` (binary `bsrl-bench`): the CUDA side of the
  protocol.

- `benches/ncu.sh`: the Nsight Compute receipts.

### Changes to the plan

- The plan expected about 10 warps for each SM. ncu measures 8: the
  registers allow 9 warps, but a block has 4 warps, so 2 blocks fit.

- The energy uses `power.draw.instant`. On this driver `power.draw` is a
  1 s average. The receipts record both.

- The core (`cuda/` and `src/`) did not grow, except for the namespace
  comment. The benchmark code is in `benches/`.

### Changed

- `cuda/fused_rollout_grpo.cu`: a named namespace (`bsrl_grpo`) instead of
  an anonymous namespace. nvcc gives an anonymous namespace a random internal
  name, and `-lineinfo` writes the name into the cubin, so two builds of the
  same source gave different cubins. The machine code is byte-identical to
  v0.2.0.

### Receipts tooling

The first receipts runs found three problems in `tools/receipts.sh`. The
script stopped each time, and no result of these runs is in the repository.

- A mutation check ran `cargo test`, which rebuilt the binaries with the
  mutated kernel. `git checkout` restored the source but did not rebuild,
  and the benchmark ran next. The PyTorch equivalence check found it: the
  episodes agreed, but the gradient differed by 1.8e-3 of max abs gradient.
  The measurements now run before the mutations.

- With `-lineinfo`, nvcc writes the modification time of each source file
  into the cubin. A restore with `git checkout` therefore gave a different
  cubin. The mutations now save and restore the source with `cp -p`.

- One run had Counter-Strike 2 on the GPU (idle power 245 W, CUDA
  throughput 40% lower). The protocol now measures idle power and the other
  GPU processes before and after the measurements. It stops if the idle
  power is 90 W or more, or if another process holds more than 1 GiB of GPU
  memory.

- The first run with this check stopped at the check after the
  measurements: 100 W with no other process. The memory clock was still at
  its maximum (13801 MHz) after the PyTorch load. The check now waits until
  the memory clock is below 2000 MHz (16 s after the PyTorch load, at most
  60 s), and then measures.

## v0.2.0: fused GRPO kernel

Code commit: `3c84092` (merged in pull request #1). The receipts in
`docs/results/v0.2.0/` come from a clean clone of that commit
(`tools/receipts.sh 3c84092`).

### Added

- `cuda/fused_rollout_grpo.cu`: one GRPO iteration in one launch. The README
  section "The GRPO kernel" describes it.

- `src/policy.rs`: the f64 CPU reference of the policy, the random numbers,
  the analytic backward pass and the advantages.

- `src/grpo.rs` and `bsrl train`: the host driver. The command also evaluates
  the trained weights with both integrators.

- `tests/stage2.rs`: five checks.

- `tools/receipts.sh`: training on seeds 2 to 6 with both integrators,
  `cross_eval.csv`, and a mutation of the GRPO backward pass.

### Changed

- `src/cuda.rs`: two modules. `Gpu::launch` does not wait. `Gpu::sync` waits.

- `build.rs`: compiles each `.cu` file. The report files are
  `NAME.ptxas.txt`.

- The core (`cuda/` and `src/`) has 2066 lines, or 1699 lines without blank
  lines and comment lines. The plan gave 1,500 to 2,000 lines.

### License

- `LICENSE`: MIT. The `v0.2.0` tag is on the commit that adds it. That commit
  also adds `license = "MIT"` to `Cargo.toml` and changes nothing else in the
  code.

### Changes to the plan

- The policy has 3 discrete actions. The hidden width is 32, the warp width,
  so the gradient reduction needs no float atomics.

- Each lane computes the softmax over its own 3 logits with a max shift.
  The warp shuffles compute the group statistics of the return, not the
  softmax.

- One update for each batch of rollouts makes the ratio `π / π_old` exactly
  1. The PPO clip then has no effect, so the kernel does not implement it.

- The kernel does not store the episodes. The backward pass runs the episode
  again from the same random numbers.

### Test limits

- `gpu_gradient_matches_cpu_f64_on_the_same_episodes`: the first version
  required a per-component max_rel_err below 1e-4. The first run measured
  8.7e-4 with f64 advantages and 1.09e-4 with the kernel advantages. Within a
  group the advantages sum to zero. For some components, the sum of the
  absolute values of the terms is 7.2e3 times the result. f32 rounding then
  gives a relative error near 4e-4.

- The same test now divides the error by the sum of the absolute values of
  the terms. The limits are 1e-6 (kernel advantages, measured 1.6e-7) and
  1e-5 (f64 advantages, measured 3.1e-7). A mutation of the backward pass
  gives 5.2e-2. The limit 1e-4 for the CPU f64 finite-difference test did not
  change.

- `training_improves_swing_up_return_and_is_bitwise_deterministic`: the
  limits (improvement of 0.5 m or more, success of 0.5 or more) and seed 2
  were set after the pilot with seed 1 and before the first run with seed 2.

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
