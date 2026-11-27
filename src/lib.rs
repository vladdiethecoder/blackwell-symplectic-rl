//! blackwell-symplectic-rl: Acrobot physics on consumer Blackwell (`sm_120a`)
//! with a symplectic and a non-symplectic integrator.
//!
//! - `cuda`: a minimal CUDA driver API binding (no crate dependencies).
//! - `acrobot`: the f64 CPU reference of `cuda/symplectic_env.cuh`.
//! - `rollout`: the host side of the open-loop rollout kernels.

pub mod acrobot;
pub mod cuda;
pub mod rollout;
