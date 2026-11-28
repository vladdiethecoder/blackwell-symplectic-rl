//! Host side of the `grpo_*` kernels in `cuda/fused_rollout_grpo.cu`.

use crate::cuda::{DevBuf, Gpu};
use crate::policy::{GROUP, PARAMS};
use crate::rollout::Method;
use std::ffi::c_void;

/// Warps (GRPO groups) in one block; the same as `kWarps` in the kernel.
pub const WARPS: usize = 4;
pub const STATS: usize = 8;
pub const STAT_NAMES: [&str; STATS] = [
    "mean_return",
    "success",
    "mean_max_energy_err",
    "max_energy_err",
    "replay_mismatch",
    "entropy",
    "grad_norm",
    "group_std",
];

/// The kernel argument `Args`, field for field.
#[repr(C)]
struct Args {
    params: u64,
    adam_m: u64,
    adam_v: u64,
    partial: u64,
    pstats: u64,
    grad_out: u64,
    stats: u64,
    counter: u64,
    dump_obs: u64,
    dump_act: u64,
    dump_ret: u64,
    dump_adv: u64,
    seed: u64,
    iter: i32,
    steps: i32,
    repeat: i32,
    apply: i32,
    h: f32,
    torque: f32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    bc1: f32,
    bc2: f32,
    inv_count: f32,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub method: Method,
    /// GRPO groups of 32 trajectories; a multiple of `WARPS`.
    pub groups: usize,
    /// Control steps in one episode.
    pub steps: usize,
    /// Physics steps of `h` for each control step.
    pub repeat: usize,
    pub h: f64,
    pub torque: f64,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub wd: f64,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            method: Method::StormerVerlet,
            groups: 1360,
            steps: 200,
            repeat: 5,
            h: 0.02,
            torque: 1.0,
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            wd: 1e-4,
            seed: 1,
        }
    }
}

/// The episodes of one launch, as pass 1 of the kernel saw them.
pub struct Dump {
    /// [trajectory][steps + 1][6]
    pub obs: Vec<f32>,
    /// [trajectory][steps]
    pub act: Vec<i32>,
    pub ret: Vec<f32>,
    pub adv: Vec<f32>,
}

pub struct Trainer<'g> {
    gpu: &'g Gpu,
    pub cfg: Config,
    params: DevBuf<f32>,
    adam_m: DevBuf<f32>,
    adam_v: DevBuf<f32>,
    partial: DevBuf<f32>,
    pstats: DevBuf<f32>,
    grad: DevBuf<f32>,
    stats: DevBuf<f32>,
    counter: DevBuf<u32>,
    capacity: usize,
    /// Launches so far; the index of the next stats row.
    pub iter: usize,
    /// AdamW updates so far.
    pub updates: usize,
}

impl<'g> Trainer<'g> {
    /// `capacity`: the largest number of launches (stats rows).
    pub fn new(gpu: &'g Gpu, cfg: Config, params: &[f32], capacity: usize) -> Result<Self, String> {
        if cfg.groups == 0 || !cfg.groups.is_multiple_of(WARPS) || params.len() != PARAMS {
            return Err(format!(
                "groups must be a positive multiple of {WARPS} and params must have {PARAMS} values"
            ));
        }
        let blocks = cfg.groups / WARPS;
        Ok(Trainer {
            gpu,
            params: DevBuf::from_slice(gpu, params)?,
            adam_m: DevBuf::zeros(gpu, PARAMS)?,
            adam_v: DevBuf::zeros(gpu, PARAMS)?,
            partial: DevBuf::zeros(gpu, blocks * PARAMS)?,
            pstats: DevBuf::zeros(gpu, blocks * STATS)?,
            grad: DevBuf::zeros(gpu, PARAMS)?,
            stats: DevBuf::zeros(gpu, capacity * STATS)?,
            counter: DevBuf::zeros(gpu, 1)?,
            capacity,
            iter: 0,
            updates: 0,
            cfg,
        })
    }

    pub fn trajectories(&self) -> usize {
        self.cfg.groups * GROUP
    }

    fn enqueue(&mut self, apply: bool, dump: Option<[u64; 4]>) -> Result<(), String> {
        if self.iter >= self.capacity {
            return Err("stats capacity exceeded".into());
        }
        let c = &self.cfg;
        let t = (self.updates + 1) as i32;
        let d = dump.unwrap_or([0; 4]);
        let mut args = Args {
            params: self.params.addr(),
            adam_m: self.adam_m.addr(),
            adam_v: self.adam_v.addr(),
            partial: self.partial.addr(),
            pstats: self.pstats.addr(),
            grad_out: self.grad.addr(),
            stats: self.stats.addr(),
            counter: self.counter.addr(),
            dump_obs: d[0],
            dump_act: d[1],
            dump_ret: d[2],
            dump_adv: d[3],
            seed: c.seed,
            iter: self.iter as i32,
            steps: c.steps as i32,
            repeat: c.repeat as i32,
            apply: apply as i32,
            h: c.h as f32,
            torque: c.torque as f32,
            lr: c.lr as f32,
            beta1: c.beta1 as f32,
            beta2: c.beta2 as f32,
            eps: c.eps as f32,
            wd: c.wd as f32,
            bc1: (1.0 - c.beta1.powi(t)) as f32,
            bc2: (1.0 - c.beta2.powi(t)) as f32,
            inv_count: (1.0 / (self.trajectories() * c.steps) as f64) as f32,
        };
        let name = match c.method {
            Method::StormerVerlet => "grpo_sv",
            Method::Euler => "grpo_euler",
        };
        let mut list: [*mut c_void; 1] = [(&mut args as *mut Args).cast()];
        // SAFETY: Args mirrors the kernel's struct; the launch copies it.
        unsafe {
            self.gpu.launch(
                name,
                (c.groups / WARPS) as u32,
                (WARPS * 32) as u32,
                &mut list,
            )?
        };
        self.iter += 1;
        self.updates += apply as usize;
        Ok(())
    }

    /// Enqueues `n` training iterations (rollouts, gradient, AdamW) without
    /// waiting, then waits once.
    pub fn train(&mut self, n: usize) -> Result<(), String> {
        for _ in 0..n {
            self.enqueue(true, None)?;
        }
        self.gpu.sync()
    }

    /// Enqueues `n` launches without the update (evaluation of the current
    /// weights), then waits once.
    pub fn evaluate(&mut self, n: usize) -> Result<(), String> {
        for _ in 0..n {
            self.enqueue(false, None)?;
        }
        self.gpu.sync()
    }

    /// One launch without the update; returns the gradient and the episodes.
    pub fn gradient_with_dump(&mut self) -> Result<(Vec<f32>, Dump), String> {
        let n = self.trajectories();
        let s = self.cfg.steps;
        let obs = DevBuf::<f32>::zeros(self.gpu, n * (s + 1) * 6)?;
        let act = DevBuf::<i32>::zeros(self.gpu, n * s)?;
        let ret = DevBuf::<f32>::zeros(self.gpu, n)?;
        let adv = DevBuf::<f32>::zeros(self.gpu, n)?;
        self.enqueue(
            false,
            Some([obs.addr(), act.addr(), ret.addr(), adv.addr()]),
        )?;
        self.gpu.sync()?;
        let dump = Dump {
            obs: obs.to_vec()?,
            act: act.to_vec()?,
            ret: ret.to_vec()?,
            adv: adv.to_vec()?,
        };
        Ok((self.grad.to_vec()?, dump))
    }

    pub fn params(&self) -> Result<Vec<f32>, String> {
        self.params.to_vec()
    }

    /// `iter` rows of `STATS` values.
    pub fn stats(&self) -> Result<Vec<f32>, String> {
        Ok(self.stats.to_vec()?[..self.iter * STATS].to_vec())
    }
}
