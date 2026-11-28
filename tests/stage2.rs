//! v0.2.0 checks for the fused GRPO kernel `cuda/fused_rollout_grpo.cu`:
//! the build gate, the analytic gradient against central finite differences
//! (CPU f64), the kernel gradient against the CPU f64 gradient on the same
//! episodes, the kernel episodes against the CPU reference, and deterministic
//! improvement of the swing-up return. Every test prints the value it checks.

use bsrl::acrobot::{self, SplitMix64, start_states};
use bsrl::cuda::{GRPO_PTXAS_REPORT, Gpu};
use bsrl::grpo::{Config, Dump, STATS, Trainer};
use bsrl::policy::{self, ACT, GROUP, IN, PARAMS};

fn small_config() -> Config {
    Config {
        groups: 8,
        steps: 50,
        seed: 7,
        ..Config::default()
    }
}

/// max_i |a_i - b_i| / max(|a_i|, |b_i|, floor).
fn max_rel_err(a: &[f64], b: &[f64], floor: f64) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(floor))
        .fold(0.0, f64::max)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

/// The CPU f64 gradient of L = (1 / (N T)) sum_i A_i sum_t -log pi(a_it | x_it)
/// on the episodes of a dump, and the sum of the absolute values of the terms
/// (the scale of the f32 rounding error of the sum).
fn cpu_gradient(w: &[f64], d: &Dump, adv: &[f64], n: usize, steps: usize) -> (Vec<f64>, Vec<f64>) {
    let mut g = vec![0.0; PARAMS];
    let mut g_abs = vec![0.0; PARAMS];
    let coef = 1.0 / (n * steps) as f64;
    for (i, a) in adv.iter().enumerate() {
        for t in 0..steps {
            let x: Vec<f64> = obs(d, steps, i, t).to_vec();
            let mut one = vec![0.0; PARAMS];
            policy::add_neg_logp_grad(w, &x, d.act[i * steps + t] as usize, a * coef, &mut one);
            for p in 0..PARAMS {
                g[p] += one[p];
                g_abs[p] += one[p].abs();
            }
        }
    }
    (g, g_abs)
}

fn obs(d: &Dump, steps: usize, i: usize, t: usize) -> [f64; IN] {
    let o = &d.obs[(i * (steps + 1) + t) * IN..][..IN];
    std::array::from_fn(|k| o[k] as f64)
}

#[test]
fn grpo_ptxas_report_has_two_kernels_no_spills_and_no_local_arrays() {
    let entries = GRPO_PTXAS_REPORT
        .matches("Compiling entry function")
        .count();
    let usage: Vec<&str> = GRPO_PTXAS_REPORT
        .lines()
        .filter(|l| l.contains("registers"))
        .collect();
    let frames: Vec<&str> = GRPO_PTXAS_REPORT
        .lines()
        .filter(|l| l.contains("spill stores"))
        .collect();
    println!("entry functions: {entries}");
    for l in usage.iter().chain(&frames) {
        println!("{}", l.trim());
    }
    assert_eq!(entries, 2);
    assert!(GRPO_PTXAS_REPORT.contains("for 'sm_120a'"));
    assert!(
        frames
            .iter()
            .all(|l| l.contains(" 0 bytes spill stores, 0 bytes spill loads"))
    );
    // The 32-byte frame is the sincosf slow path (see the v0.1.0 README); a
    // larger frame means an array in local memory.
    let frame = |l: &str| l.trim().split(' ').next().unwrap().parse::<u32>().unwrap();
    assert!(frames.iter().all(|l| frame(l) <= 32));
}

#[test]
fn cpu_gradient_matches_central_finite_differences() {
    // Random weights at 3 times the start scale (tanh units well inside their
    // nonlinear range), random states, actions and zero-mean advantages.
    let mut r = SplitMix64(31);
    let w: Vec<f64> = policy::init_params(5)
        .iter()
        .map(|&v| 3.0 * v as f64 + 0.05 * r.uniform(-1.0, 1.0))
        .collect();
    let states = start_states(64, 32, std::f64::consts::PI, 8.0);
    let xs: Vec<[f64; IN]> = states.iter().map(|&z| policy::observe(z)).collect();
    let acts: Vec<usize> = (0..xs.len())
        .map(|_| (r.next_u64() % ACT as u64) as usize)
        .collect();
    let raw: Vec<f64> = (0..xs.len()).map(|_| r.uniform(-1.0, 1.0)).collect();
    let mean = raw.iter().sum::<f64>() / raw.len() as f64;
    let coef: Vec<f64> = raw.iter().map(|a| (a - mean) / xs.len() as f64).collect();
    let loss = |w: &[f64]| -> f64 {
        (0..xs.len())
            .map(|n| coef[n] * policy::neg_logp(w, &xs[n], acts[n]))
            .sum()
    };

    let mut analytic = vec![0.0; PARAMS];
    for n in 0..xs.len() {
        policy::add_neg_logp_grad(&w, &xs[n], acts[n], coef[n], &mut analytic);
    }
    let eps = 1e-5;
    let fd: Vec<f64> = (0..PARAMS)
        .map(|p| {
            let mut a = w.clone();
            let mut b = w.clone();
            a[p] += eps;
            b[p] -= eps;
            (loss(&a) - loss(&b)) / (2.0 * eps)
        })
        .collect();
    let scale = max_abs(&fd);
    let err = max_rel_err(&analytic, &fd, 1e-3 * scale);
    let err_raw = max_rel_err(&analytic, &fd, 1e-30);
    println!(
        "{PARAMS} parameters, max |grad| {scale:.3e}: max_rel_err {err:.3e} (floor 1e-3 max |grad|), {err_raw:.3e} (no floor)"
    );
    assert!(err < 1e-4, "{err}");
}

#[test]
fn gpu_gradient_matches_cpu_f64_on_the_same_episodes() {
    // The kernel sums the gradient in f32. Within a group the advantages sum
    // to zero, so the sum cancels: for some components sum |terms| / |grad| is
    // about 7e3. A per-component relative error is then f32 rounding times
    // that factor (v0.2.0 CHANGELOG). The gate scales the error by sum |terms|,
    // the size of the f32 rounding error of the sum: 1e-6 is about 17 roundings
    // (2^-24 = 6.0e-8). A wrong term gives a ratio near 1.
    let gpu = Gpu::new().unwrap();
    let cfg = small_config();
    let w32 = policy::init_params(3);
    let mut t = Trainer::new(&gpu, cfg.clone(), &w32, 1).unwrap();
    let (g_gpu, d) = t.gradient_with_dump().unwrap();
    let w: Vec<f64> = w32.iter().map(|&v| v as f64).collect();
    let g_gpu: Vec<f64> = g_gpu.iter().map(|&v| v as f64).collect();
    let n = t.trajectories();
    let ret: Vec<f64> = d.ret.iter().map(|&r| r as f64).collect();
    let adv64 = policy::advantages(&ret);
    let adv32: Vec<f64> = d.adv.iter().map(|&a| a as f64).collect();
    let mut scaled = Vec::new();
    // The kernel's own f32 advantages isolate the backward pass. The f64
    // advantages from the dumped returns add the advantage rounding.
    for (label, adv) in [("kernel advantages", &adv32), ("f64 advantages", &adv64)] {
        let (g_cpu, g_abs) = cpu_gradient(&w, &d, adv, n, cfg.steps);
        let scale = max_abs(&g_cpu);
        let err = max_rel_err(&g_gpu, &g_cpu, 1e-3 * scale);
        let linf = g_gpu
            .iter()
            .zip(&g_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
            / scale;
        let cond = (0..PARAMS)
            .map(|p| (g_gpu[p] - g_cpu[p]).abs() / g_abs[p].max(1e-30))
            .fold(0.0, f64::max);
        let kappa = (0..PARAMS)
            .map(|p| g_abs[p] / g_cpu[p].abs().max(1e-3 * scale))
            .fold(0.0, f64::max);
        println!(
            "{n} trajectories x {} steps, {label}: max |error| / sum |terms| {cond:.3e}; max_rel_err {err:.3e} (floor 1e-3 max |grad|); max |error| / max |grad| {linf:.3e}; max sum |terms| / |grad| {kappa:.3e}",
            cfg.steps
        );
        scaled.push(cond);
    }
    assert!(scaled[0] < 1e-6, "kernel advantages {}", scaled[0]);
    assert!(scaled[1] < 1e-5, "f64 advantages {}", scaled[1]);
}

#[test]
fn gpu_episodes_match_cpu_reference() {
    let gpu = Gpu::new().unwrap();
    let cfg = small_config();
    let w32 = policy::init_params(3);
    let w: Vec<f64> = w32.iter().map(|&v| v as f64).collect();
    let mut t = Trainer::new(&gpu, cfg.clone(), &w32, 1).unwrap();
    let (_, d) = t.gradient_with_dump().unwrap();
    let stats = t.stats().unwrap();
    let n = t.trajectories();
    let s = cfg.steps;

    // 1. Actions: the CPU samples from its f64 probabilities with the same
    // random numbers. A different action is allowed only next to a boundary.
    let (mut differ, mut unexplained) = (0, 0);
    // 2. Physics: the CPU replays the GPU actions in f64 from the f64 start state.
    let mut obs_err = 0.0f64;
    // 3. Returns from the dumped observations.
    let mut ret_err = 0.0f64;
    for i in 0..n {
        let mut z = policy::start_state(cfg.seed, 0, (i / GROUP) as u32);
        let mut ret = 0.0;
        for tt in 0..s {
            let x = obs(&d, s, i, tt);
            let p = policy::forward(&w, &x).p;
            let u = policy::uniform(cfg.seed, 0, i as u32, tt as u32);
            let a = d.act[i * s + tt] as usize;
            if policy::sample(&p, u) != a {
                differ += 1;
                if (u - p[0]).abs().min((u - p[0] - p[1]).abs()) > 1e-5 {
                    unexplained += 1;
                }
            }
            let xc = policy::observe(z);
            obs_err = obs_err.max((0..IN).map(|k| (xc[k] - x[k]).abs()).fold(0.0, f64::max));
            let tau = (a as f64 - 1.0) * cfg.torque;
            for _ in 0..cfg.repeat {
                z = acrobot::sv_step(z, cfg.h, tau);
            }
            ret += policy::height_from_obs(&obs(&d, s, i, tt + 1));
        }
        ret_err = ret_err.max((ret / s as f64 - d.ret[i] as f64).abs());
    }
    // 4. Advantages from the dumped returns.
    let ret: Vec<f64> = d.ret.iter().map(|&r| r as f64).collect();
    let adv_err = policy::advantages(&ret)
        .iter()
        .zip(&d.adv)
        .map(|(a, b)| (a - *b as f64).abs())
        .fold(0.0, f64::max);
    let mismatch = stats[4];
    println!(
        "{n} trajectories x {s} steps: actions differ {differ} (not next to a boundary {unexplained}); max obs error {obs_err:.3e}; max return error {ret_err:.3e}; max advantage error {adv_err:.3e}; replay mismatches {mismatch}"
    );
    assert_eq!(unexplained, 0);
    assert!(obs_err < 1e-3, "{obs_err}");
    assert!(ret_err < 1e-5, "{ret_err}");
    assert!(adv_err < 1e-3, "{adv_err}");
    assert_eq!(mismatch, 0.0);
}

#[test]
fn training_improves_swing_up_return_and_is_bitwise_deterministic() {
    // Seed 2 and these limits were fixed after the pilot runs with seed 1
    // (lr 1e-2: return -1.965 -> -0.83, success 0 -> 0.95 in 300 iterations).
    let gpu = Gpu::new().unwrap();
    let cfg = Config {
        seed: 2,
        ..Config::default()
    };
    let iters = 100;
    let mut runs = Vec::new();
    for _ in 0..2 {
        let mut t = Trainer::new(&gpu, cfg.clone(), &policy::init_params(cfg.seed), iters).unwrap();
        t.train(iters).unwrap();
        runs.push((t.params().unwrap(), t.stats().unwrap()));
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let same = bits(&runs[0].0) == bits(&runs[1].0) && bits(&runs[0].1) == bits(&runs[1].1);
    let st = &runs[0].1;
    let col = |k: usize, lo: usize, hi: usize| {
        (lo..hi).map(|i| st[i * STATS + k] as f64).sum::<f64>() / (hi - lo) as f64
    };
    let (r0, r1) = (col(0, 0, 1), col(0, iters - 10, iters));
    let (s0, s1) = (col(1, 0, 1), col(1, iters - 10, iters));
    let mismatches = col(4, 0, iters) * iters as f64;
    println!(
        "seed 2, {iters} iterations x {} trajectories: mean return {r0:.4} (iteration 0) -> {r1:.4} (last 10); success {s0:.4} -> {s1:.4}; replay mismatches {mismatches}; two runs bitwise equal = {same}",
        cfg.groups * GROUP
    );
    assert!(same);
    assert!(r1 - r0 >= 0.5, "improvement {}", r1 - r0);
    assert!(s1 >= 0.5, "success {s1}");
    assert_eq!(mismatches, 0.0);
}
