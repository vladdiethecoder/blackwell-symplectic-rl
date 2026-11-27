#!/usr/bin/env bash
# Receipts for one commit, from a clean clone: environment, build with the
# ptxas report, tests with their measured values, the drift summary, the Lean
# build with axioms, two mutation checks, and SHA256SUMS.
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
} >"$out/env.txt" 2>&1

cargo build --release 2>&1 | tee "$out/build.log"
"$CARGO_TARGET_DIR/release/bsrl" info >"$out/info.txt"
cargo test --release -- --nocapture --test-threads=1 2>&1 | tee "$out/test.log"
"$CARGO_TARGET_DIR/release/bsrl" drift --out "$out" >/dev/null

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

# Mutation 2 (CUDA): no Newton steps for q2'. The kernel then does not solve
# the relation, and the GPU-against-CPU test must fail.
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
git checkout --quiet -- cuda/symplectic_env.cuh

cd "$out"
sha256sum $(ls | grep -v '^SHA256SUMS$' | sort) >SHA256SUMS
echo "receipts for $rev in $out"
