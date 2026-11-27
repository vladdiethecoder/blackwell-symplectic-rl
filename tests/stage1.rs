//! v0.1.0 checks: the CUDA build gate, GPU against the CPU reference,
//! determinism, the Stormer-Verlet relation of `lean/Symplectic.lean`, time
//! reversibility, symplecticity of the tangent map, and energy behaviour.
//! Every test prints the value that it checks.

use bsrl::acrobot::{self, State, V_MIN, start_states};
use bsrl::cuda::{Gpu, PTXAS_REPORT};
use bsrl::rollout::{Method, Rollout, run};
use std::f64::consts::PI;

const H: f64 = 0.02;

fn cpu_run(method: Method, z: State, steps: usize, h: f64, tau: f64) -> State {
    let step = match method {
        Method::StormerVerlet => acrobot::sv_step,
        Method::Euler => acrobot::euler_step,
    };
    (0..steps).fold(z, |z, _| step(z, h, tau))
}

fn ends<T: bsrl::rollout::Real>(r: &Rollout<T>, n: usize) -> Vec<State> {
    (0..n).map(|i| r.end_state(i)).collect()
}

#[test]
fn ptxas_report_has_four_kernels_and_no_spills() {
    let entries = PTXAS_REPORT.matches("Compiling entry function").count();
    let spill_lines: Vec<&str> = PTXAS_REPORT
        .lines()
        .filter(|l| l.contains("spill stores"))
        .collect();
    println!("entry functions: {entries}");
    for l in &spill_lines {
        println!("{}", l.trim());
    }
    assert_eq!(entries, 4);
    assert!(PTXAS_REPORT.contains("for 'sm_120a'"));
    assert!(
        spill_lines
            .iter()
            .all(|l| l.contains(" 0 bytes spill stores, 0 bytes spill loads"))
    );
}

#[test]
fn gpu_f64_matches_cpu_reference() {
    let gpu = Gpu::new().unwrap();
    // (start states, steps): a low-energy set and a high-energy (chaotic) set.
    // In the chaotic set, rounding differences grow exponentially, so the
    // horizon is short.
    let cases = [
        (start_states(256, 7, 0.3, 0.3), 2000usize),
        (start_states(256, 8, PI, 0.0), 100),
    ];
    for (start, steps) in &cases {
        for m in [Method::StormerVerlet, Method::Euler] {
            let r = run::<f64>(&gpu, m, start, *steps, H, 0.25, 0, 0).unwrap();
            // Euler states grow, so the difference is relative to the state size.
            let worst = ends(&r, start.len())
                .iter()
                .zip(start)
                .map(|(g, z)| {
                    let c = cpu_run(m, *z, *steps, H, 0.25);
                    g.max_abs_diff(c) / c.to_array().iter().fold(1.0f64, |a, x| a.max(x.abs()))
                })
                .fold(0.0, f64::max);
            println!(
                "{} steps={steps}: max |GPU f64 - CPU f64| / max(1, |state|) = {worst:.3e}",
                m.name()
            );
            assert!(worst < 1e-9, "{worst}");
        }
    }
}

#[test]
fn gpu_rollouts_are_bitwise_deterministic() {
    let gpu = Gpu::new().unwrap();
    let start = start_states(4096, 3, PI, 1.0);
    for m in [Method::StormerVerlet, Method::Euler] {
        let a = run::<f32>(&gpu, m, &start, 1000, H, 0.0, 8, 10).unwrap();
        let b = run::<f32>(&gpu, m, &start, 1000, H, 0.0, 8, 10).unwrap();
        let same = a
            .end
            .iter()
            .zip(&b.end)
            .all(|(x, y)| x.to_bits() == y.to_bits())
            && a.stats
                .iter()
                .zip(&b.stats)
                .all(|(x, y)| x.to_bits() == y.to_bits())
            && a.trace
                .iter()
                .zip(&b.trace)
                .all(|(x, y)| x.to_bits() == y.to_bits());
        println!("{}: two f32 runs bitwise equal = {same}", m.name());
        assert!(same);
    }
}

#[test]
fn sv_step_solves_the_lean_relation() {
    // The six equations of `SVStep` (lean/Symplectic.lean) for H - tau q2.
    let mut worst = 0.0f64;
    let mut rng = acrobot::SplitMix64(11);
    for z in start_states(2000, 12, PI, 5.0) {
        let tau = rng.uniform(-1.0, 1.0);
        let (z1, m) = acrobot::sv_step_half(z, H, tau);
        worst = worst.max(acrobot::sv_relation_residual(z, z1, m, H, tau));
    }
    println!(
        "max |SVStep residual| (CPU f64, {} Newton steps) = {worst:.3e}",
        acrobot::NEWTON_ITERS
    );
    assert!(worst < 1e-12, "{worst}");

    // The f32 kernel against the f64 reference for one step.
    let gpu = Gpu::new().unwrap();
    let start = start_states(2000, 12, PI, 5.0);
    let r = run::<f32>(&gpu, Method::StormerVerlet, &start, 1, H, 0.5, 0, 0).unwrap();
    let worst32 = ends(&r, start.len())
        .iter()
        .zip(&start)
        .map(|(g, z)| g.max_abs_diff(acrobot::sv_step(*z, H, 0.5)))
        .fold(0.0, f64::max);
    println!("max |GPU f32 - CPU f64| after one step = {worst32:.3e}");
    assert!(worst32 < 1e-5, "{worst32}");
}

#[test]
fn stormer_verlet_is_time_reversible_and_euler_is_not() {
    let gpu = Gpu::new().unwrap();
    let start = start_states(1024, 5, PI, 0.0);
    let steps = 50;
    let mut back_err = Vec::new();
    for m in [Method::StormerVerlet, Method::Euler] {
        let fwd = run::<f64>(&gpu, m, &start, steps, H, 0.0, 0, 0).unwrap();
        let back = run::<f64>(&gpu, m, &ends(&fwd, start.len()), steps, -H, 0.0, 0, 0).unwrap();
        let gpu_err = ends(&back, start.len())
            .iter()
            .zip(&start)
            .map(|(b, z)| b.max_abs_diff(*z))
            .fold(0.0, f64::max);
        let cpu_err = start
            .iter()
            .map(|z| cpu_run(m, cpu_run(m, *z, steps, H, 0.0), steps, -H, 0.0).max_abs_diff(*z))
            .fold(0.0, f64::max);
        println!(
            "{}: {steps} steps with h then -h, max error GPU f64 {gpu_err:.3e}, CPU f64 {cpu_err:.3e}",
            m.name()
        );
        back_err.push(gpu_err.max(cpu_err));
    }
    assert!(back_err[0] < 1e-9, "Stormer-Verlet {}", back_err[0]);
    assert!(back_err[1] > 1e3 * back_err[0], "Euler {}", back_err[1]);
}

/// max |J^T Omega J - Omega| for the map of `steps` steps, with J from central
/// differences.
fn symplectic_defect(method: Method, z: State, steps: usize) -> f64 {
    let eps = 1e-6;
    let mut j = [[0.0f64; 4]; 4]; // j[col][row]
    for (col, jc) in j.iter_mut().enumerate() {
        let mut a = z.to_array();
        let mut b = z.to_array();
        a[col] += eps;
        b[col] -= eps;
        let fa = cpu_run(method, State::from_array(a), steps, H, 0.0).to_array();
        let fb = cpu_run(method, State::from_array(b), steps, H, 0.0).to_array();
        for row in 0..4 {
            jc[row] = (fa[row] - fb[row]) / (2.0 * eps);
        }
    }
    // omega(u, v) = u_q . v_p - u_p . v_q with the order (q1, q2, p1, p2).
    let omega = |u: &[f64; 4], v: &[f64; 4]| u[0] * v[2] + u[1] * v[3] - u[2] * v[0] - u[3] * v[1];
    let mut worst = 0.0f64;
    for a in 0..4 {
        for b in 0..4 {
            let e = |i: usize| {
                let mut v = [0.0; 4];
                v[i] = 1.0;
                v
            };
            worst = worst.max((omega(&j[a], &j[b]) - omega(&e(a), &e(b))).abs());
        }
    }
    worst
}

#[test]
fn stormer_verlet_tangent_map_is_symplectic_and_euler_is_not() {
    let mut worst = [0.0f64; 2];
    for z in start_states(64, 21, PI, 2.0) {
        for (k, m) in [Method::StormerVerlet, Method::Euler]
            .into_iter()
            .enumerate()
        {
            worst[k] = worst[k].max(symplectic_defect(m, z, 10));
        }
    }
    println!(
        "10 steps, max |J^T Omega J - Omega|: Stormer-Verlet {:.3e}, Euler {:.3e}",
        worst[0], worst[1]
    );
    assert!(worst[0] < 1e-7, "{}", worst[0]);
    assert!(worst[1] > 1e3 * worst[0], "{}", worst[1]);
}

#[test]
fn energy_error_stays_bounded_with_stormer_verlet_and_grows_with_euler() {
    let gpu = Gpu::new().unwrap();
    let n = 1024;
    let steps = 10_000;
    let stride = 10;
    let samples = steps / stride;
    let start = start_states(n, 1, PI, 0.0);
    let mut result = Vec::new();
    for m in [Method::StormerVerlet, Method::Euler] {
        let r = run::<f32>(&gpu, m, &start, steps, H, 0.0, n, stride).unwrap();
        let scale = |i: usize| r.h0(i) - V_MIN;
        let mut max_rel: Vec<f64> = (0..n).map(|i| r.max_err(i) / scale(i)).collect();
        max_rel.sort_by(f64::total_cmp);
        // Growth: the largest |error| in the last tenth of the run over the
        // largest |error| in the first tenth.
        let window = |i: usize, lo: usize, hi: usize| {
            r.trace[i * samples + lo..i * samples + hi]
                .iter()
                .fold(0.0f64, |a, &x| a.max((x as f64).abs()))
        };
        let mut growth: Vec<f64> = (0..n)
            .map(|i| {
                window(i, samples - samples / 10, samples) / window(i, 0, samples / 10).max(1e-30)
            })
            .collect();
        growth.sort_by(f64::total_cmp);
        let (med_rel, max_r, med_growth) = (max_rel[n / 2], max_rel[n - 1], growth[n / 2]);
        println!(
            "{}: max over run of |dH|/(H0 - Vmin): median {med_rel:.3e}, max {max_r:.3e}; median growth (last 10% / first 10%) {med_growth:.3}",
            m.name()
        );
        result.push((med_rel, max_r, med_growth));
    }
    let (sv, eu) = (result[0], result[1]);
    assert!(sv.1 < 1e-2, "Stormer-Verlet max relative error {}", sv.1);
    assert!(sv.2 < 1.5, "Stormer-Verlet growth {}", sv.2);
    assert!(eu.0 > 1.0, "Euler median relative error {}", eu.0);
    assert!(eu.2 > 3.0, "Euler growth {}", eu.2);
}

#[test]
fn constant_torque_energy_balance() {
    // With constant tau, H(z_n) - H0 - W_n = (H - tau q2)(z_n) - (H - tau q2)(z_0).
    // Stormer-Verlet keeps H - tau q2 close to its start value.
    let gpu = Gpu::new().unwrap();
    let start = start_states(256, 9, 1.0, 0.0);
    let n = start.len();
    let tau = 0.5;
    let mut medians = Vec::new();
    for m in [Method::StormerVerlet, Method::Euler] {
        let r = run::<f64>(&gpu, m, &start, 2000, H, tau, 0, 0).unwrap();
        let mut rel = Vec::new();
        let mut works = Vec::new();
        for (i, z) in start.iter().enumerate() {
            let e = r.end_state(i);
            let work = tau * (e.q2 - z.q2);
            let balance = acrobot::energy(e) - acrobot::energy(*z) - work;
            // The kernel sums the work step by step; the sum telescopes.
            assert!((balance - r.end_err(i)).abs() < 1e-9 * (1.0 + balance.abs() + work.abs()));
            rel.push(r.max_err(i) / (r.h0(i) - V_MIN + work.abs()));
            works.push(work.abs());
        }
        rel.sort_by(f64::total_cmp);
        works.sort_by(f64::total_cmp);
        println!(
            "{} tau = {tau}: max over run of |H - H0 - W| / (H0 - Vmin + |W_end|): median {:.3e}, max {:.3e}; |W_end| median {:.3e}",
            m.name(),
            rel[n / 2],
            rel[n - 1],
            works[n / 2]
        );
        medians.push((rel[n / 2], rel[n - 1]));
    }
    assert!(medians[0].1 < 1e-2, "Stormer-Verlet {}", medians[0].1);
    assert!(
        medians[1].0 > 100.0 * medians[0].0,
        "Euler {}",
        medians[1].0
    );
}
