//! Host side of the `rollout_*` kernels in `cuda/env_kernels.cu`.

use crate::acrobot::State;
use crate::cuda::{DevBuf, Gpu};
use std::ffi::c_void;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    StormerVerlet,
    Euler,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::StormerVerlet => "stormer_verlet",
            Method::Euler => "euler",
        }
    }
    fn kernel(self) -> &'static str {
        match self {
            Method::StormerVerlet => "rollout_sv",
            Method::Euler => "rollout_euler",
        }
    }
}

/// The kernel precision: `f32` or `f64`.
pub trait Real: Copy + Default + PartialEq + std::fmt::Debug + 'static {
    const SUFFIX: &'static str;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Real for f32 {
    const SUFFIX: &'static str = "f32";
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Real for f64 {
    const SUFFIX: &'static str = "f64";
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// The raw results of one launch, in the kernel precision.
#[derive(Clone, Debug, PartialEq)]
pub struct Rollout<T: Real> {
    /// End states, 4 values per trajectory (q1, q2, p1, p2).
    pub end: Vec<T>,
    /// 3 values per trajectory: H0, the largest |energy-balance error|, the
    /// energy-balance error at the end.
    pub stats: Vec<T>,
    /// `trace_n` rows of `steps / trace_stride` energy-balance errors.
    pub trace: Vec<T>,
    /// Wall-clock time of the launch and the synchronization, in seconds.
    pub seconds: f64,
}

impl<T: Real> Rollout<T> {
    pub fn end_state(&self, i: usize) -> State {
        let e = &self.end[4 * i..4 * i + 4];
        State {
            q1: e[0].to_f64(),
            q2: e[1].to_f64(),
            p1: e[2].to_f64(),
            p2: e[3].to_f64(),
        }
    }
    pub fn h0(&self, i: usize) -> f64 {
        self.stats[3 * i].to_f64()
    }
    pub fn max_err(&self, i: usize) -> f64 {
        self.stats[3 * i + 1].to_f64()
    }
    pub fn end_err(&self, i: usize) -> f64 {
        self.stats[3 * i + 2].to_f64()
    }
}

/// Runs `steps` steps from each start state with time step `h` and constant
/// torque `tau`, one GPU thread per trajectory.
#[allow(clippy::too_many_arguments)]
pub fn run<T: Real>(
    gpu: &Gpu,
    method: Method,
    start: &[State],
    steps: usize,
    h: f64,
    tau: f64,
    trace_n: usize,
    trace_stride: usize,
) -> Result<Rollout<T>, String> {
    let n = start.len();
    let samples = steps.checked_div(trace_stride).unwrap_or(0);
    let trace_n = if samples > 0 { trace_n.min(n) } else { 0 };
    let init: Vec<T> = start
        .iter()
        .flat_map(|s| s.to_array())
        .map(T::from_f64)
        .collect();
    let mut d_init = DevBuf::from_slice(gpu, &init)?;
    let mut d_end = DevBuf::<T>::zeros(gpu, 4 * n)?;
    let mut d_stats = DevBuf::<T>::zeros(gpu, 3 * n)?;
    let mut d_trace = DevBuf::<T>::zeros(gpu, trace_n * samples)?;
    let mut n_i = n as i32;
    let mut steps_i = i32::try_from(steps).map_err(|e| e.to_string())?;
    let mut h_t = T::from_f64(h);
    let mut tau_t = T::from_f64(tau);
    let mut trace_n_i = trace_n as i32;
    let mut stride_i = trace_stride.max(1) as i32;
    let mut args: [*mut c_void; 10] = [
        d_init.arg(),
        d_end.arg(),
        d_stats.arg(),
        d_trace.arg(),
        (&mut n_i as *mut i32).cast(),
        (&mut steps_i as *mut i32).cast(),
        (&mut h_t as *mut T).cast(),
        (&mut tau_t as *mut T).cast(),
        (&mut trace_n_i as *mut i32).cast(),
        (&mut stride_i as *mut i32).cast(),
    ];
    let block = 256u32;
    let grid = (n as u32).div_ceil(block).max(1);
    let name = format!("{}_{}", method.kernel(), T::SUFFIX);
    let t = std::time::Instant::now();
    // SAFETY: the argument list matches the kernel signature in env_kernels.cu,
    // and every pointer refers to a value that lives until the call returns.
    unsafe { gpu.launch(&name, grid, block, &mut args)? };
    gpu.sync()?;
    let seconds = t.elapsed().as_secs_f64();
    Ok(Rollout {
        end: d_end.to_vec()?,
        stats: d_stats.to_vec()?,
        trace: d_trace.to_vec()?,
        seconds,
    })
}
