#!/usr/bin/env bash
# Receipts for one commit, from a clean clone: environment, build with the
# ptxas reports, tests with their measured values, the drift summary, GRPO
# training with both integrators on held-out seeds and the cross-evaluation,
# the Lean build with axioms, three mutation checks, the Stage 3 comparison
# with PyTorch (benches/vs_pytorch.py, with power samples), the Nsight Compute
# receipts (benches/ncu.sh), and SHA256SUMS.
#
# BSRL_PYTHON: a Python with torch and numpy for the benchmark. Default:
# ~/.venvs/bsrl-bench/bin/python.
#
# Usage: tools/receipts.sh [COMMIT] [OUT_DIR]
#   COMMIT   default HEAD
#   OUT_DIR  default docs/results/v<Cargo version>
set -euo pipefail

repo=$(git rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse "${1:-HEAD}")
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/Cargo.toml" | head -1)
out=$(realpath -m "${2:-$repo/docs/results/v$version}")
work=$(mktemp -d "${TMPDIR:-/tmp}/bsrl-receipts.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"

git clone --quiet --no-hardlinks "$repo" "$work/src"
git -C "$work/src" checkout --quiet "$rev"
cd "$work/src"
export CARGO_TARGET_DIR="$work/target"
py=${BSRL_PYTHON:-$HOME/.venvs/bsrl-bench/bin/python}

{
	echo "commit: $rev"
	echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
	echo "kernel: $(uname -sr)"
	nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader
	echo "nvcc: $(/usr/local/cuda/bin/nvcc --version | tail -1)"
	echo "host compiler: $(g++-15 --version 2>/dev/null | head -1)"
	rustc --version
	cargo --version
	(cd lean && lean --version && lake --version)
	ncu --version | tail -1
	echo "benchmark python: $py"
	uv pip freeze --python "$py" 2>/dev/null || true
} >"$out/env.txt" 2>&1

cargo build --release 2>&1 | tee "$out/build.log"
"$CARGO_TARGET_DIR/release/bsrl" info >"$out/info.txt"
cargo test --release -- --nocapture --test-threads=1 2>&1 | tee "$out/test.log"
"$CARGO_TARGET_DIR/release/bsrl" drift --out "$out" >/dev/null

# GRPO: 300 iterations with each integrator on seeds 2 to 6. Seed 1 was the
# pilot that chose the learning rate, so it is not in the table. Each run
# then evaluates its weights with both integrators (10 launches, no update).
for seed in 2 3 4 5 6; do
	for m in sv euler; do
		"$CARGO_TARGET_DIR/release/bsrl" train --iters 300 --method "$m" --seed "$seed" \
			--out "$out/train/${m}_seed$seed" >/dev/null
	done
done
python3 - "$out" <<'PY'
import json, sys
out = sys.argv[1]
rows = ["trained_with,seed,train_return_last30,eval_sv_return,eval_sv_success,eval_sv_energy_err,eval_euler_return,eval_euler_success,eval_euler_energy_err,seconds"]
for m in ["sv", "euler"]:
    for seed in [2, 3, 4, 5, 6]:
        d = json.load(open(f"{out}/train/{m}_seed{seed}/train.json"))
        e = d["evaluation"]
        sv, eu = e["stormer_verlet"], e["euler"]
        rows.append(",".join(str(v) for v in [d["method"], seed, d["last_window"]["mean_return"],
            sv["mean_return"], sv["success"], sv["mean_max_energy_err"],
            eu["mean_return"], eu["success"], eu["mean_max_energy_err"], d["seconds"]]))
open(f"{out}/cross_eval.csv", "w").write("\n".join(rows) + "\n")
PY

(
	cd lean
	{
		echo '$ lake build'
		lake build 2>&1
		echo '$ lake env lean PrintAxioms.lean'
		lake env lean PrintAxioms.lean 2>&1
		echo "\$ grep -nE 'sorry|admit|^axiom' Symplectic.lean"
		grep -nE 'sorry|admit|^axiom' Symplectic.lean || echo '(no matches)'
	} >"$out/lean.txt"
)

# Stage 3: the comparison with PyTorch and the Nsight Compute receipts. They
# run before the mutation checks: a mutation rebuilds the binaries. The
# torch.compile caches start empty, so the recorded compile time is a cold
# compile. The GPU also drives the desktop; bench_env.json lists the other
# GPU processes.
cubins() { find "$CARGO_TARGET_DIR/release/build" -name '*.cubin' -exec sha256sum {} + | sed "s|$CARGO_TARGET_DIR/||" | LC_ALL=C sort; }
cubins >"$out/cubins.sha256"
env -u PYTHONPATH -u PYTHONHOME TORCHINDUCTOR_CACHE_DIR="$work/inductor" TRITON_CACHE_DIR="$work/triton" \
	"$py" benches/vs_pytorch.py all "$out/bench" --bench "$CARGO_TARGET_DIR/release/bsrl-bench" \
	>"$out/bench.log" 2>&1 || { echo "benchmark failed; see $out/bench.log"; exit 1; }
python3 -c "import json,sys; s=json.load(open('$out/bench/summary.json')); sys.exit(0 if s['check_pass'] else 1)" ||
	{ echo "the PyTorch equivalence check failed"; exit 1; }
benches/ncu.sh "$CARGO_TARGET_DIR/release/bsrl" "$out/ncu" >/dev/null
cubins | cmp -s - "$out/cubins.sha256" || { echo "the cubins changed during the measurements"; exit 1; }

# Mutation 1 (Lean): a wrong sign in the end-momentum equation of SVStep.
# The proof of sv_reversible must fail.
cp -r lean "$work/lean-mutant"
rm -rf "$work/lean-mutant/.lake"
sed -i "0,/z'.p1 = m1 - k \* g.hq1/s//z'.p1 = m1 + k * g.hq1/" "$work/lean-mutant/Symplectic.lean"
{
	echo "mutation: SVStep end momentum z'.p1 = m1 - k * ... -> m1 + k * ..."
	grep -n "z'.p1 = m1 + k" "$work/lean-mutant/Symplectic.lean"
	if (cd "$work/lean-mutant" && lake build >"$work/lean-mutant.log" 2>&1); then
		echo "RESULT: build passed (the mutation was NOT detected)"
	else
		echo "RESULT: build failed as required"
		grep -E '^error' "$work/lean-mutant.log" | head -5
	fi
} >"$out/mutation_lean.txt"

# The CUDA mutations save the source with cp -p and restore it the same way:
# with -lineinfo, nvcc writes the modification time of each source file into
# the cubin. touch build.rs makes cargo run nvcc again on the restored file.
restore() {
	cp -p "$work/orig" "$1"
	touch build.rs
	cargo build --release --quiet
	git diff --quiet || { echo "the restore left a change in the tree"; exit 1; }
}

# Mutation 2 (CUDA): no Newton steps for q2'. The kernel then does not solve
# the relation, and the GPU-against-CPU test must fail.
cp -p cuda/symplectic_env.cuh "$work/orig"
sed -i 's/constexpr int kNewtonIters = 3;/constexpr int kNewtonIters = 0;/' cuda/symplectic_env.cuh
{
	echo "mutation: cuda/symplectic_env.cuh kNewtonIters = 3 -> 0 (CPU reference unchanged)"
	grep -n 'kNewtonIters = 0' cuda/symplectic_env.cuh
	if cargo test --release --test stage1 gpu_f64_matches_cpu_reference -- --nocapture >"$work/cuda-mutant.log" 2>&1; then
		echo "RESULT: test passed (the mutation was NOT detected)"
	else
		echo "RESULT: test failed as required"
		grep -E 'max \|GPU|panicked' "$work/cuda-mutant.log" | head -6
	fi
} >"$out/mutation_cuda.txt"
restore cuda/symplectic_env.cuh

# Mutation 3 (CUDA): no tanh derivative (1 - h1^2) in the layer-1 backward
# pass of the GRPO kernel. The GPU-against-CPU gradient test must fail.
cp -p cuda/fused_rollout_grpo.cu "$work/orig"
sed -i 's/sb\[lane\]\[i\] = s \* (1.f - h1\[i\] \* h1\[i\]);/sb[lane][i] = s;/' cuda/fused_rollout_grpo.cu
{
	echo "mutation: cuda/fused_rollout_grpo.cu dz1 = (W2 dz2) * (1 - h1^2) -> W2 dz2 (CPU reference unchanged)"
	grep -n 'sb\[lane\]\[i\] = s;' cuda/fused_rollout_grpo.cu
	if cargo test --release --test stage2 gpu_gradient_matches_cpu_f64_on_the_same_episodes -- --nocapture >"$work/grpo-mutant.log" 2>&1; then
		echo "RESULT: test passed (the mutation was NOT detected)"
	else
		echo "RESULT: test failed as required"
		grep -E 'advantages:|panicked' "$work/grpo-mutant.log" | head -6
	fi
} >"$out/mutation_grpo.txt"
restore cuda/fused_rollout_grpo.cu
# The restored build must give the measured cubins again.
cubins | cmp -s - "$out/cubins.sha256" || { echo "the restored cubins differ from the measured cubins"; exit 1; }

cd "$out"
find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | xargs sha256sum >SHA256SUMS
echo "receipts for $rev in $out"
