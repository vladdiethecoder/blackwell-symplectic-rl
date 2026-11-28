//! `bsrl`: the command line of blackwell-symplectic-rl.
//!
//!   bsrl info
//!       Device, compute capability and the ptxas report of the build.
//!   bsrl drift [--n N] [--steps S] [--h H] [--seed X] [--f64] [--out DIR]
//!       Passive (tau = 0) Acrobot rollouts with Stormer-Verlet and with
//!       explicit Euler from the same start states (angles uniform in
//!       [-pi, pi), momenta 0). Prints a JSON summary of the energy drift.
//!       With --out, also writes DIR/drift.json and DIR/drift_trace.csv.
//!   bsrl train [--iters N] [--groups G] [--steps T] [--repeat R] [--lr X]
//!              [--seed S] [--method sv|euler] [--out DIR]
//!       GRPO training with the fused kernel. Prints a JSON summary. With
//!       --out, also writes DIR/train.json, DIR/train_curve.csv (one row of
//!       statistics for each iteration) and DIR/policy.json (the weights).

use bsrl::acrobot::{V_MIN, start_states};
use bsrl::cuda::{GRPO_PTXAS_REPORT, Gpu, PTXAS_REPORT};
use bsrl::grpo::{Config, STAT_NAMES, STATS, Trainer};
use bsrl::policy::init_params;
use bsrl::rollout::{Method, Real, Rollout, run};
use std::fmt::Write as _;

struct Opts {
    n: usize,
    steps: usize,
    h: f64,
    seed: u64,
    f64: bool,
    out: Option<String>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        n: 4096,
        steps: 10_000,
        h: 0.02,
        seed: 1,
        f64: false,
        out: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--n" => o.n = val()?.parse().map_err(|e| format!("--n: {e}"))?,
            "--steps" => o.steps = val()?.parse().map_err(|e| format!("--steps: {e}"))?,
            "--h" => o.h = val()?.parse().map_err(|e| format!("--h: {e}"))?,
            "--seed" => o.seed = val()?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--out" => o.out = Some(val()?),
            "--f64" => o.f64 = true,
            _ => return Err(format!("unknown option {a}")),
        }
    }
    Ok(o)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Relative errors |err| / (H0 - V_MIN): the energy error as a fraction of the
/// energy above the rest state.
fn relative<T: Real>(r: &Rollout<T>, n: usize, f: impl Fn(&Rollout<T>, usize) -> f64) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|i| f(r, i).abs() / (r.h0(i) - V_MIN)).collect();
    v.sort_by(f64::total_cmp);
    v
}

fn summary_json<T: Real>(o: &Opts, gpu: &Gpu, runs: &[(Method, Rollout<T>)]) -> String {
    let (major, minor) = gpu.compute_capability();
    let mut s = String::new();
    let _ = write!(
        s,
        "{{\n  \"device\": \"{}\",\n  \"compute_capability\": \"{major}.{minor}\",\n  \"precision\": \"{}\",\n  \"trajectories\": {},\n  \"steps\": {},\n  \"h\": {},\n  \"seed\": {},\n  \"start_states\": \"q1, q2 uniform in [-pi, pi), p1 = p2 = 0, tau = 0\",\n  \"relative_error\": \"|H(z_n) - H(z_0)| / (H(z_0) - V_min)\",\n  \"methods\": {{",
        gpu.name(),
        T::SUFFIX,
        o.n,
        o.steps,
        o.h,
        o.seed
    );
    for (j, (m, r)) in runs.iter().enumerate() {
        let max_rel = relative(r, o.n, |r, i| r.max_err(i));
        let end_rel = relative(r, o.n, |r, i| r.end_err(i));
        let finite = (0..o.n)
            .filter(|&i| r.end_state(i).to_array().iter().all(|x| x.is_finite()))
            .count();
        let _ = write!(
            s,
            "{}\n    \"{}\": {{\n      \"max_over_run\": {{\"median\": {:.6e}, \"p99\": {:.6e}, \"max\": {:.6e}}},\n      \"at_end\": {{\"median\": {:.6e}, \"p99\": {:.6e}, \"max\": {:.6e}}},\n      \"finite_end_states\": {},\n      \"kernel_seconds\": {:.4},\n      \"steps_per_second\": {:.4e}\n    }}",
            if j > 0 { "," } else { "" },
            m.name(),
            quantile(&max_rel, 0.5),
            quantile(&max_rel, 0.99),
            quantile(&max_rel, 1.0),
            quantile(&end_rel, 0.5),
            quantile(&end_rel, 0.99),
            quantile(&end_rel, 1.0),
            finite,
            r.seconds,
            (o.n * o.steps) as f64 / r.seconds
        );
    }
    s.push_str("\n  },\n  \"timing_note\": \"host wall clock around one launch and cuCtxSynchronize, after one warm-up launch; not a benchmark\"\n}\n");
    s
}

fn trace_csv<T: Real>(
    o: &Opts,
    runs: &[(Method, Rollout<T>)],
    rows: usize,
    stride: usize,
) -> String {
    let samples = o.steps / stride;
    let mut s = String::from("method,trajectory,step,t,h0,energy_error\n");
    for (m, r) in runs {
        for i in 0..rows {
            for j in 0..samples {
                let step = (j + 1) * stride;
                let _ = writeln!(
                    s,
                    "{},{i},{step},{:.4},{:.9e},{:.9e}",
                    m.name(),
                    step as f64 * o.h,
                    r.h0(i),
                    r.trace[i * samples + j].to_f64()
                );
            }
        }
    }
    s
}

fn drift<T: Real>(o: &Opts) -> Result<(), String> {
    let gpu = Gpu::new()?;
    let start = start_states(o.n, o.seed, std::f64::consts::PI, 0.0);
    let (rows, stride) = (4, 10);
    // Warm-up launch: module and context setup are not in the timed launches.
    run::<T>(&gpu, Method::StormerVerlet, &start[..1], 1, o.h, 0.0, 0, 0)?;
    let mut runs = Vec::new();
    for m in [Method::StormerVerlet, Method::Euler] {
        runs.push((
            m,
            run::<T>(&gpu, m, &start, o.steps, o.h, 0.0, rows, stride)?,
        ));
    }
    let json = summary_json(o, &gpu, &runs);
    print!("{json}");
    if let Some(dir) = &o.out {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        std::fs::write(format!("{dir}/drift.json"), &json).map_err(|e| e.to_string())?;
        std::fs::write(
            format!("{dir}/drift_trace.csv"),
            trace_csv(o, &runs, rows, stride),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn info() -> Result<(), String> {
    let gpu = Gpu::new()?;
    let (major, minor) = gpu.compute_capability();
    println!("device: {}", gpu.name());
    println!("compute capability: {major}.{minor}");
    println!("multiprocessors: {}", gpu.sm_count());
    println!("cubin bytes: {}", bsrl::cuda::CUBIN.len());
    println!("--- ptxas report: cuda/env_kernels.cu ---");
    print!("{PTXAS_REPORT}");
    println!("--- ptxas report: cuda/fused_rollout_grpo.cu ---");
    print!("{GRPO_PTXAS_REPORT}");
    Ok(())
}

fn train(args: &[String]) -> Result<(), String> {
    let mut c = Config::default();
    let mut iters = 200usize;
    let mut out: Option<String> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let v = it.next().ok_or(format!("{a} needs a value"))?;
        let num = || v.parse::<f64>().map_err(|e| format!("{a}: {e}"));
        match a.as_str() {
            "--iters" => iters = num()? as usize,
            "--groups" => c.groups = num()? as usize,
            "--steps" => c.steps = num()? as usize,
            "--repeat" => c.repeat = num()? as usize,
            "--lr" => c.lr = num()?,
            "--seed" => c.seed = v.parse().map_err(|e| format!("{a}: {e}"))?,
            "--method" => {
                c.method = match v.as_str() {
                    "sv" => Method::StormerVerlet,
                    "euler" => Method::Euler,
                    _ => return Err(format!("unknown method {v}")),
                }
            }
            "--out" => out = Some(v.clone()),
            _ => return Err(format!("unknown option {a}")),
        }
    }
    let gpu = Gpu::new()?;
    let mut t = Trainer::new(&gpu, c.clone(), &init_params(c.seed), iters)?;
    let clock = std::time::Instant::now();
    t.train(iters)?;
    let seconds = clock.elapsed().as_secs_f64();
    let st = t.stats()?;
    let row = |i: usize, k: usize| st[i * STATS + k] as f64;
    let window = |lo: usize, hi: usize, k: usize| {
        (lo..hi).map(|i| row(i, k)).sum::<f64>() / (hi - lo) as f64
    };
    let w = (iters / 10).max(1);
    let physics_steps = (t.trajectories() * c.steps * c.repeat * iters) as f64;
    let mut j = String::new();
    let _ = write!(
        j,
        "{{\n  \"device\": \"{}\",\n  \"method\": \"{}\",\n  \"iterations\": {iters},\n  \"groups\": {},\n  \"trajectories_per_iteration\": {},\n  \"control_steps\": {},\n  \"repeat\": {},\n  \"h\": {},\n  \"torque\": {},\n  \"lr\": {},\n  \"wd\": {},\n  \"seed\": {},\n  \"seconds\": {seconds:.3},\n  \"physics_steps_per_second\": {:.4e},\n  \"window\": {w},\n  \"first_window\": {{",
        gpu.name(),
        c.method.name(),
        c.groups,
        t.trajectories(),
        c.steps,
        c.repeat,
        c.h,
        c.torque,
        c.lr,
        c.wd,
        c.seed,
        physics_steps / seconds
    );
    for (name, (lo, hi)) in [
        ("first_window", (0, w)),
        ("last_window", (iters - w, iters)),
    ] {
        if name == "last_window" {
            j.push_str("},\n  \"last_window\": {");
        }
        for (k, n) in STAT_NAMES.iter().enumerate() {
            let _ = write!(
                j,
                "{}\"{n}\": {:.6e}",
                if k > 0 { ", " } else { "" },
                window(lo, hi, k)
            );
        }
    }
    j.push('}');
    // Evaluate the trained weights with both integrators: 10 launches without
    // updates, with a seed that training did not use.
    let trained = t.params()?;
    j.push_str(",\n  \"evaluation\": {");
    for (n, m) in [Method::StormerVerlet, Method::Euler]
        .into_iter()
        .enumerate()
    {
        let ec = Config {
            method: m,
            seed: c.seed + 1_000_000,
            ..c.clone()
        };
        let mut e = Trainer::new(&gpu, ec, &trained, 10)?;
        e.evaluate(10)?;
        let es = e.stats()?;
        let _ = write!(
            j,
            "{}\n    \"{}\": {{",
            if n > 0 { "," } else { "" },
            m.name()
        );
        for (k, name) in STAT_NAMES.iter().enumerate() {
            let v = (0..10).map(|i| es[i * STATS + k] as f64).sum::<f64>() / 10.0;
            let _ = write!(j, "{}\"{name}\": {v:.6e}", if k > 0 { ", " } else { "" });
        }
        j.push('}');
    }
    j.push_str("\n  }\n}\n");
    print!("{j}");
    if let Some(dir) = out {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let mut csv = format!("iteration,{}\n", STAT_NAMES.join(","));
        for i in 0..iters {
            let vals: Vec<String> = (0..STATS).map(|k| format!("{:.7e}", row(i, k))).collect();
            let _ = writeln!(csv, "{i},{}", vals.join(","));
        }
        let params: Vec<String> = t.params()?.iter().map(|v| format!("{v:e}")).collect();
        std::fs::write(format!("{dir}/train.json"), &j).map_err(|e| e.to_string())?;
        std::fs::write(format!("{dir}/train_curve.csv"), csv).map_err(|e| e.to_string())?;
        std::fs::write(
            format!("{dir}/policy.json"),
            format!("[{}]\n", params.join(",")),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("info") => info(),
        Some("train") => train(&args[1..]),
        Some("drift") => parse(&args[1..]).and_then(|o| if o.f64 { drift::<f64>(&o) } else { drift::<f32>(&o) }),
        _ => Err("usage: bsrl info | bsrl drift [--n N] [--steps S] [--h H] [--seed X] [--f64] [--out DIR] | bsrl train [--iters N] [--groups G] [--steps T] [--repeat R] [--lr X] [--seed S] [--method sv|euler] [--out DIR]".to_string()),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
