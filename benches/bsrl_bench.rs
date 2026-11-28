//! `bsrl-bench`: the CUDA side of the Stage 3 comparison. `benches/vs_pytorch.py`
//! runs it as a subprocess, with the same protocol as the PyTorch baseline.
//!
//!   bsrl-bench throughput [--seconds S] [--seed X]
//!       One warm-up launch on a separate trainer, then training launches in
//!       chunks of 50 until S seconds (default 10) pass. Prints JSON.
//!   bsrl-bench ttt [--seed X] [--max-iters N] [--return R] [--success F]
//!       Time to threshold: one warm-up launch on a separate trainer, then one
//!       training launch, a sync and a read of its statistics in each
//!       iteration, until the batch mean return is R (default -0.85) or more and
//!       the success fraction is F (default 0.9) or more. Prints JSON.
//!   bsrl-bench dump [--groups G] [--steps T] [--seed X] --out DIR
//!       One launch without the update. Writes the episodes, the gradient and
//!       the weights as raw little-endian files for the equivalence check.

use bsrl::cuda::Gpu;
use bsrl::grpo::{Config, STATS, Trainer};
use bsrl::policy::init_params;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn opt(args: &[String], key: &str, default: f64) -> Result<f64, String> {
    match args.iter().position(|a| a == key) {
        Some(i) => args
            .get(i + 1)
            .ok_or(format!("{key} needs a value"))?
            .parse()
            .map_err(|e| format!("{key}: {e}")),
        None => Ok(default),
    }
}

fn env_steps_per_iteration(c: &Config) -> usize {
    c.groups * 32 * c.steps * c.repeat
}

fn warm_up(gpu: &Gpu, c: &Config) -> Result<(), String> {
    let mut w = Trainer::new(gpu, c.clone(), &init_params(c.seed), 1)?;
    w.train(1)
}

fn throughput(gpu: &Gpu, c: Config, seconds: f64) -> Result<String, String> {
    warm_up(gpu, &c)?;
    let mut t = Trainer::new(gpu, c.clone(), &init_params(c.seed), 1_000_000)?;
    let start_unix = now();
    let clock = Instant::now();
    let mut iters = 0;
    while clock.elapsed().as_secs_f64() < seconds {
        t.train(50)?;
        iters += 50;
    }
    let secs = clock.elapsed().as_secs_f64();
    let end_unix = now();
    let steps = (iters * env_steps_per_iteration(&c)) as f64;
    Ok(format!(
        "{{\"impl\": \"cuda_fused\", \"mode\": \"throughput\", \"seed\": {}, \"iterations\": {iters}, \"seconds\": {secs:.6}, \"env_steps\": {steps:.0}, \"env_steps_per_second\": {:.6e}, \"iteration_ms\": {:.6}, \"start_unix\": {start_unix:.3}, \"end_unix\": {end_unix:.3}}}",
        c.seed,
        steps / secs,
        1e3 * secs / iters as f64
    ))
}

fn ttt(gpu: &Gpu, c: Config, max_iters: usize, ret: f64, success: f64) -> Result<String, String> {
    warm_up(gpu, &c)?;
    let mut t = Trainer::new(gpu, c.clone(), &init_params(c.seed), max_iters)?;
    let clock = Instant::now();
    let mut reached = None;
    let mut last = (0.0, 0.0);
    for i in 0..max_iters {
        t.train(1)?;
        let st = t.stats()?;
        last = (st[i * STATS] as f64, st[i * STATS + 1] as f64);
        if last.0 >= ret && last.1 >= success {
            reached = Some(i);
            break;
        }
    }
    let secs = clock.elapsed().as_secs_f64();
    let (iteration, ms) = match reached {
        Some(i) => (format!("{i}"), format!("{:.3}", 1e3 * secs)),
        None => ("null".to_string(), "null".to_string()),
    };
    Ok(format!(
        "{{\"impl\": \"cuda_fused\", \"mode\": \"ttt\", \"seed\": {}, \"threshold_return\": {ret}, \"threshold_success\": {success}, \"reached_at_iteration\": {iteration}, \"iterations_run\": {}, \"ms_to_threshold\": {ms}, \"final_return\": {:.6}, \"final_success\": {:.6}}}",
        c.seed, t.iter, last.0, last.1
    ))
}

fn dump(gpu: &Gpu, c: Config, dir: &str) -> Result<String, String> {
    let w = init_params(c.seed);
    let mut t = Trainer::new(gpu, c.clone(), &w, 1)?;
    let (grad, d) = t.gradient_with_dump()?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let put = |name: &str, bytes: Vec<u8>| {
        std::fs::write(format!("{dir}/{name}"), bytes).map_err(|e| e.to_string())
    };
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    put("params.f32", f32s(&w))?;
    put("grad.f32", f32s(&grad))?;
    put("obs.f32", f32s(&d.obs))?;
    put("ret.f32", f32s(&d.ret))?;
    put("adv.f32", f32s(&d.adv))?;
    put(
        "act.i32",
        d.act.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )?;
    let meta = format!(
        "{{\"groups\": {}, \"steps\": {}, \"repeat\": {}, \"h\": {}, \"torque\": {}, \"seed\": {}, \"iter\": 0}}\n",
        c.groups, c.steps, c.repeat, c.h, c.torque, c.seed
    );
    put("meta.json", meta.clone().into_bytes())?;
    Ok(meta.trim().to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = || -> Result<String, String> {
        let gpu = Gpu::new()?;
        let seed = opt(&args, "--seed", 2.0)? as u64;
        let c = Config {
            seed,
            ..Config::default()
        };
        match args.first().map(String::as_str) {
            Some("throughput") => throughput(&gpu, c, opt(&args, "--seconds", 10.0)?),
            Some("ttt") => ttt(
                &gpu,
                c,
                opt(&args, "--max-iters", 1000.0)? as usize,
                opt(&args, "--return", -0.85)?,
                opt(&args, "--success", 0.9)?,
            ),
            Some("dump") => {
                let c = Config {
                    groups: opt(&args, "--groups", 64.0)? as usize,
                    steps: opt(&args, "--steps", 200.0)? as usize,
                    ..c
                };
                let i = args
                    .iter()
                    .position(|a| a == "--out")
                    .ok_or("dump needs --out DIR")?;
                dump(&gpu, c, args.get(i + 1).ok_or("--out needs a value")?)
            }
            _ => Err("usage: bsrl-bench throughput|ttt|dump [options]".to_string()),
        }
    };
    match run() {
        Ok(json) => println!("{json}"),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
