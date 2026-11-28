//! Compiles `cuda/env_kernels.cu` and `cuda/fused_rollout_grpo.cu` to cubins
//! for `sm_120a` with nvcc and fails the build if ptxas reports a register
//! spill.
//!
//! Environment:
//! - `NVCC`: the nvcc binary. Default: `$CUDA_HOME/bin/nvcc`, then
//!   `/usr/local/cuda/bin/nvcc`, then `nvcc` on `PATH`.
//! - `NVCC_CCBIN`: the host compiler for nvcc. Default: the first of
//!   `g++-15`, `g++-14`, `g++-13` on `PATH`, else the nvcc default. CUDA 13.1
//!   rejects GCC 16.
//! - `BSRL_CUDA_ARCH`: the target. Default: `sm_120a`.
//!
//! Outputs in `OUT_DIR`, for each source `NAME.cu`: `NAME.cubin` and
//! `NAME.ptxas.txt` (the command and the complete `-Xptxas -v` report).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn on_path(name: &str) -> bool {
    env::var_os("PATH")
        .map(|p| env::split_paths(&p).any(|d| d.join(name).is_file()))
        .unwrap_or(false)
}

fn nvcc() -> String {
    if let Ok(v) = env::var("NVCC") {
        return v;
    }
    for root in [
        env::var("CUDA_HOME").ok(),
        Some("/usr/local/cuda".to_string()),
    ]
    .into_iter()
    .flatten()
    {
        let p = Path::new(&root).join("bin/nvcc");
        if p.is_file() {
            return p.to_string_lossy().into_owned();
        }
    }
    "nvcc".to_string()
}

fn ccbin() -> Option<String> {
    if let Ok(v) = env::var("NVCC_CCBIN") {
        return Some(v);
    }
    ["g++-15", "g++-14", "g++-13"]
        .into_iter()
        .find(|c| on_path(c))
        .map(str::to_string)
}

/// Returns (stack frame, spill stores, spill loads) for each line of the form
/// "N bytes stack frame, N bytes spill stores, N bytes spill loads".
fn spill_lines(report: &str) -> Vec<(u64, u64, u64)> {
    report
        .lines()
        .filter(|l| l.contains("spill stores"))
        .map(|l| {
            let n: Vec<u64> = l
                .split(',')
                .map(|part| {
                    part.trim()
                        .split(' ')
                        .next()
                        .unwrap_or("")
                        .parse()
                        .unwrap_or(u64::MAX)
                })
                .collect();
            (n[0], n[1], n[2])
        })
        .collect()
}

fn compile(nvcc: &str, arch: &str, out: &Path, name: &str) {
    let cubin = out.join(format!("{name}.cubin"));
    let mut args: Vec<String> = Vec::new();
    if let Some(cc) = ccbin() {
        args.extend(["-ccbin".to_string(), cc]);
    }
    args.extend(
        [
            "-cubin",
            &format!("-arch={arch}"),
            "-O3",
            "-std=c++17",
            "-lineinfo",
            "-Xptxas",
            "-v",
            "-o",
            cubin.to_str().expect("utf-8 OUT_DIR"),
            &format!("cuda/{name}.cu"),
        ]
        .map(String::from),
    );
    let output = Command::new(nvcc)
        .args(&args)
        .output()
        .unwrap_or_else(|e| panic!("cannot run {nvcc}: {e}"));
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        panic!(
            "nvcc failed ({}):\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            stderr
        );
    }
    let version = Command::new(nvcc)
        .arg("--version")
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .last()
                .unwrap_or("")
                .to_string()
        })
        .unwrap_or_default();
    let report = format!("$ {nvcc} {}\n# {version}\n{stderr}", args.join(" "));
    std::fs::write(out.join(format!("{name}.ptxas.txt")), &report).expect("write ptxas report");

    let lines = spill_lines(&stderr);
    if lines.is_empty() {
        panic!("no ptxas -v report in the nvcc output:\n{stderr}");
    }
    if lines.iter().any(|&(_, st, ld)| st != 0 || ld != 0) {
        panic!("ptxas reports register spills in {name}:\n{stderr}");
    }
}

fn main() {
    for var in ["NVCC", "NVCC_CCBIN", "CUDA_HOME", "BSRL_CUDA_ARCH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=cuda");
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let arch = env::var("BSRL_CUDA_ARCH").unwrap_or_else(|_| "sm_120a".to_string());
    let nvcc = nvcc();
    for name in ["env_kernels", "fused_rollout_grpo"] {
        compile(&nvcc, &arch, &out, name);
    }
    println!("cargo:rustc-link-search=native=/usr/lib64");
    println!("cargo:rustc-link-lib=dylib=cuda");
}
