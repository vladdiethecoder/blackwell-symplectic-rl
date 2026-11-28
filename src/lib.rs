//! blackwell-symplectic-rl: Acrobot physics and GRPO training on consumer
//! Blackwell (`sm_120a`) with a symplectic and a non-symplectic integrator.
//!
//! - `cuda`: a minimal CUDA driver API binding (no crate dependencies).
//! - `acrobot`: the f64 CPU reference of `cuda/symplectic_env.cuh`.
//! - `rollout`: the host side of the open-loop rollout kernels.
//! - `policy`: the f64 CPU reference of the policy and the GRPO gradient.
//! - `grpo`: the host side of the fused GRPO kernel.

pub mod acrobot;
pub mod cuda;
pub mod grpo;
pub mod policy;
pub mod rollout;
