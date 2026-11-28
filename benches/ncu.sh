#!/usr/bin/env bash
# Nsight Compute receipts for the fused GRPO kernel (grpo_sv).
#
# Usage: benches/ncu.sh BSRL_BINARY OUT_DIR
#
# Profiles the third training launch of `bsrl train --iters 4` (seed 2) twice:
#   1. --section SpeedOfLight --section LaunchStats --section Occupancy
#      --section WarpStateStats  -> ncu_sections.ncu-rep(z), ncu_sections.csv
#   2. --set full                -> ncu_full.ncu-rep(z), ncu_full_details.csv,
#                                   ncu_full_raw.csv
# and writes ncu_summary.json with the named metrics. ncu locks the clocks to
# base (the default --clock-control base), so its durations are not the
# boost-clock durations of the benchmark.
set -euo pipefail

bin=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
ncu=${NCU:-ncu}
common=(--kernel-name grpo_sv --launch-skip 2 --launch-count 1 -f)
app=("$bin" train --iters 4 --seed 2)
# ncu 2026.x writes a compressed .ncu-repz; older versions write .ncu-rep.
rep() { ls "$out/$1".ncu-rep* | head -1; }

"$ncu" --version >"$out/ncu_version.txt"
"$ncu" "${common[@]}" --section SpeedOfLight --section LaunchStats --section Occupancy \
	--section WarpStateStats -o "$out/ncu_sections" "${app[@]}" >"$out/ncu_sections.log" 2>&1
"$ncu" --import "$(rep ncu_sections)" --csv --page details >"$out/ncu_sections.csv"
"$ncu" "${common[@]}" --set full -o "$out/ncu_full" "${app[@]}" >"$out/ncu_full.log" 2>&1
"$ncu" --import "$(rep ncu_full)" --csv --page details >"$out/ncu_full_details.csv"
"$ncu" --import "$(rep ncu_full)" --csv --page raw >"$out/ncu_full_raw.csv"

python3 - "$out" <<'PY'
import csv, json, sys
out = sys.argv[1]
rows = list(csv.reader(open(f"{out}/ncu_full_raw.csv")))
head, units, vals = rows[0], rows[1], rows[2]
raw = dict(zip(head, vals))
unit = dict(zip(head, units))
want = [
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__maximum_warps_per_active_cycle_pct",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_static",
    "launch__grid_size",
    "launch__block_size",
    "launch__occupancy_limit_registers",
    "launch__occupancy_limit_shared_mem",
    "launch__occupancy_limit_warps",
    "launch__occupancy_limit_blocks",
    "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_xu_cycles_active.avg.pct_of_peak_sustained_active",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.pct_of_peak_sustained_elapsed",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "sm__cycles_elapsed.avg.per_second",
]
summary = {k: {"value": raw.get(k), "unit": unit.get(k)} for k in want}
# Warp stall reasons: cycles per issued instruction, largest first.
pre = "smsp__average_warp_latency_issue_stalled_"
stalls = {k[len(pre):].replace(".ratio", ""): float(v) for k, v in raw.items()
          if k.startswith(pre) and k.endswith(".ratio") and v not in ("", "n/a")}
pre2 = "smsp__average_warps_issue_stalled_"
if not stalls:
    stalls = {k[len(pre2):].split("_per_issue_active")[0]: float(v) for k, v in raw.items()
              if k.startswith(pre2) and k.endswith("_per_issue_active.ratio") and v not in ("", "n/a")}
summary["warp_stalls_per_issue_active"] = dict(sorted(stalls.items(), key=lambda kv: -kv[1]))
summary["missing"] = [k for k in want if k not in raw]
json.dump(summary, open(f"{out}/ncu_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
PY
