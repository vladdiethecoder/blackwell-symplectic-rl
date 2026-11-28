#!/usr/bin/env python3
"""Stage 3 comparison: the fused CUDA GRPO kernel against vectorized PyTorch.

The PyTorch baseline uses the same math as cuda/fused_rollout_grpo.cu:

- the generalized Störmer–Verlet step of cuda/symplectic_env.cuh (closed-form
  root for m2, 3 Newton steps for q2'), h = 0.02 s, 5 physics steps for each
  control step, 200 control steps in each episode;
- the 6-32-32-3 tanh policy with a softmax over the torques -1, 0, +1;
- the same start weights, start states and counter-based random numbers (the
  SplitMix64 hash, emulated in int64), so the two implementations sample the
  same actions from the same probabilities;
- GRPO groups of 32 trajectories, 1360 groups, the advantage
  (R - mean) / (std + 1e-6), and AdamW with the same hyperparameters.

The baseline stores the episodes during the rollout (no gradient) and then
computes the loss of all steps in one batched autograd pass. It does not
compute the two diagnostics of the kernel (energy-balance error, entropy).

Subcommands:
  check DUMP_DIR       compare one PyTorch iteration with `bsrl-bench dump`
  ttt --impl I --seed S                     time to threshold (JSON)
  throughput --impl I --seconds S           steady-state throughput (JSON)
  all OUT_DIR --bench PATH                  the full protocol with power samples

I is eager or compile (torch.compile, default mode).
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time

import numpy as np
import torch

# Gymnasium Acrobot-v1 constants, as in cuda/symplectic_env.cuh.
M1, M2, L1, LC1, LC2, I1, I2, G = 1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 9.8
K1 = M1 * LC1 * LC1 + M2 * (L1 * L1 + LC2 * LC2) + I1 + I2
K2 = M2 * L1 * LC2
K3 = M2 * LC2 * LC2 + I2
NEWTON_ITERS = 3

IN, HID, ACT = 6, 32, 3
W1, B1 = 0, 6 * 32
W2, B2 = B1 + 32, B1 + 32 + 32 * 32
W3, B3 = B2 + 32, B2 + 32 + 32 * 3
PARAMS = B3 + 3
GROUP = 32
INIT_STREAM = 0xFFFF0000

CONFIG = dict(groups=1360, steps=200, repeat=5, h=0.02, torque=1.0, lr=1e-2,
              betas=(0.9, 0.999), eps=1e-8, wd=1e-4)
THRESHOLD = dict(ret=-0.85, success=0.9)
# The GPU must be otherwise idle. The desktop alone measured 57 to 62 W and
# its processes hold 641 MiB or less of GPU memory.
IDLE_LIMIT_W = 90.0
OTHER_PROCESS_LIMIT_MIB = 1024
# After a load the driver keeps the memory clock at its maximum (13801 MHz)
# for some seconds. The idle check waits until it is below this value.
IDLE_MEM_CLOCK_MHZ = 2000
COOLDOWN_TIMEOUT_S = 60

MASK64 = (1 << 64) - 1


# --- the counter-based random numbers -------------------------------------

def mix64_int(z):
    z = (z + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def uniform_int(seed, it, idx, t):
    k = mix64_int(mix64_int(mix64_int(seed) ^ it) ^ idx) ^ t
    return (mix64_int(k) >> 40) / 16777216.0


def s64(x):
    """A uint64 value as the int64 with the same bits."""
    x &= MASK64
    return x - (1 << 64) if x >= 1 << 63 else x


C0, C1, C2 = s64(0x9E3779B97F4A7C15), s64(0xBF58476D1CE4E5B9), s64(0x94D049BB133111EB)


def lsr(z, s):
    """Logical right shift of int64 bits."""
    return (z >> s) & ((1 << (64 - s)) - 1)


def mix64(z):
    z = z + C0
    z = (z ^ lsr(z, 30)) * C1
    z = (z ^ lsr(z, 27)) * C2
    return z ^ lsr(z, 31)


def unit(z):
    return lsr(mix64(z), 40).to(torch.float32) * (1.0 / 16777216.0)


def init_params(seed):
    """The start weights of src/policy.rs::init_params, bit for bit."""
    w = np.zeros(PARAMS, dtype=np.float32)
    for i in range(PARAMS):
        u = 2.0 * uniform_int(seed, 0xFFFFFFFF, i, 0) - 1.0
        if i < B1:
            w[i] = np.float32(u / math.sqrt(IN))
        elif W2 <= i < B2:
            w[i] = np.float32(u / math.sqrt(HID))
        elif W3 <= i < B3:
            w[i] = np.float32(0.01 * u)
    return w


# --- physics and policy ---------------------------------------------------

def mass_inv(q2):
    s2, c2 = torch.sin(q2), torch.cos(q2)
    d1 = K1 + 2.0 * K2 * c2
    d2 = K3 + K2 * c2
    d3 = K3
    inv = 1.0 / (d1 * d3 - d2 * d2)
    dd1 = -2.0 * K2 * s2
    dd2 = -K2 * s2
    ddet = dd1 * d3 - 2.0 * d2 * dd2
    a, b, c = d3 * inv, -d2 * inv, d1 * inv
    return a, b, c, -a * ddet * inv, (-dd2 - b * ddet) * inv, (dd1 - c * ddet) * inv


def grad_v(q1, q2):
    v2 = M2 * LC2 * G * torch.sin(q1 + q2)
    return (M1 * LC1 + M2 * L1) * G * torch.sin(q1) + v2, v2


def sv_step(q1, q2, p1, p2, h, tau):
    k = 0.5 * h
    v1, v2 = grad_v(q1, q2)
    a, b, c, da, db, dc = mass_inv(q2)
    m1 = p1 - k * v1
    qa = 0.5 * k * dc
    qb = 1.0 + k * db * m1
    qc = 0.5 * k * da * m1 * m1 + k * (v2 - tau) - p2
    root = torch.sqrt(qb * qb - 4.0 * qa * qc)
    m2 = -2.0 * qc / (qb + torch.copysign(root, qb))
    w01 = a * m1 + b * m2
    w02 = b * m1 + c * m2
    y = q2 + h * w02
    for _ in range(NEWTON_ITERS):
        _, yb, yc, _, ydb, ydc = mass_inv(y)
        f = y - q2 - k * (w02 + yb * m1 + yc * m2)
        df = 1.0 - k * (ydb * m1 + ydc * m2)
        y = y - f / df
    a3, b3, _, da3, db3, dc3 = mass_inv(y)
    nq1 = q1 + k * (w01 + a3 * m1 + b3 * m2)
    v1, v2 = grad_v(nq1, y)
    kin = 0.5 * (da3 * m1 * m1 + 2.0 * db3 * m1 * m2 + dc3 * m2 * m2)
    return nq1, y, m1 - k * v1, m2 - k * (kin + v2 - tau)


def observe(q1, q2, p1, p2):
    a, b, c, _, _, _ = mass_inv(q2)
    return torch.stack([torch.cos(q1), torch.sin(q1), torch.cos(q2), torch.sin(q2),
                        (a * p1 + b * p2) * (1.0 / 12.566370614),
                        (b * p1 + c * p2) * (1.0 / 28.274333882)], dim=-1)


def logits_of(w, x):
    h1 = torch.tanh(x @ w[W1:B1].view(IN, HID) + w[B1:W2])
    h2 = torch.tanh(h1 @ w[W2:B2].view(HID, HID) + w[B2:W3])
    return h2 @ w[W3:B3].view(HID, ACT) + w[B3:PARAMS]


def control_step(w, q1, q2, p1, p2, u, repeat: int, h: float, torque: float):
    x = observe(q1, q2, p1, p2)
    p = torch.softmax(logits_of(w, x), dim=-1)
    a = (u >= p[:, 0]).long() + (u >= p[:, 0] + p[:, 1]).long()
    tau = (a - 1).to(torch.float32) * torque
    for _ in range(repeat):
        q1, q2, p1, p2 = sv_step(q1, q2, p1, p2, h, tau)
    y = -torch.cos(q1) - torch.cos(q1 + q2)
    return q1, q2, p1, p2, x, a, y


def prepare(seed_mix, traj_idx, group_idx, t_idx):
    """Start states and all uniform values of one iteration.
    seed_mix = mix64(mix64(seed) ^ iter) as int64 (a 0-dim tensor)."""
    g = mix64(seed_mix ^ group_idx)
    start = [(-0.1 + 0.2 * unit(g ^ (INIT_STREAM + c))).repeat_interleave(GROUP) for c in range(4)]
    a = mix64(seed_mix ^ traj_idx)
    u = unit(a[None, :] ^ t_idx[:, None])
    return start, u


def loss_fn(w, x, act, adv_rep, scale: float):
    logp = torch.log_softmax(logits_of(w, x), dim=-1).gather(1, act[:, None]).squeeze(1)
    return -(adv_rep * logp).sum() * scale


class Baseline:
    def __init__(self, impl, seed, cfg=CONFIG, device="cuda"):
        self.cfg, self.seed, self.dev = cfg, seed, device
        self.n = cfg["groups"] * GROUP
        self.w = torch.nn.Parameter(torch.from_numpy(init_params(seed)).to(device))
        self.opt = torch.optim.AdamW([self.w], lr=cfg["lr"], betas=cfg["betas"], eps=cfg["eps"],
                                     weight_decay=cfg["wd"])
        self.it = 0
        self.traj_idx = torch.arange(self.n, device=device, dtype=torch.int64)
        self.group_idx = torch.arange(cfg["groups"], device=device, dtype=torch.int64)
        self.t_idx = torch.arange(cfg["steps"], device=device, dtype=torch.int64)
        if impl == "compile":
            self.step = torch.compile(control_step, fullgraph=True, dynamic=False)
            self.prepare = torch.compile(prepare, fullgraph=True, dynamic=False)
            self.loss = torch.compile(loss_fn, fullgraph=True, dynamic=False)
        else:
            self.step, self.prepare, self.loss = control_step, prepare, loss_fn

    def rollout(self):
        c = self.cfg
        seed_mix = torch.tensor(s64(mix64_int(mix64_int(self.seed) ^ self.it)), device=self.dev)
        with torch.no_grad():
            (q1, q2, p1, p2), u = self.prepare(seed_mix, self.traj_idx, self.group_idx, self.t_idx)
            xs = torch.empty(c["steps"], self.n, IN, device=self.dev)
            acts = torch.empty(c["steps"], self.n, dtype=torch.int64, device=self.dev)
            ret = torch.zeros(self.n, device=self.dev)
            success = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            w = self.w.detach()
            for t in range(c["steps"]):
                q1, q2, p1, p2, x, a, y = self.step(w, q1, q2, p1, p2, u[t], c["repeat"], c["h"], c["torque"])
                xs[t] = x
                acts[t] = a
                ret += y
                success |= y > 1.0
            ret /= c["steps"]
            r = ret.view(-1, GROUP)
            mean = r.mean(dim=1, keepdim=True)
            std = torch.sqrt(((r - mean) ** 2).mean(dim=1, keepdim=True))
            adv = ((r - mean) / (std + 1e-6)).reshape(-1)
        return xs, acts, ret, adv, success

    def gradient(self, xs, acts, adv):
        """The gradient of the loss on the given episodes (no update)."""
        steps = xs.shape[0]
        self.w.grad = None
        loss = self.loss(self.w, xs.reshape(-1, IN), acts.reshape(-1), adv.repeat(steps),
                         1.0 / (adv.shape[0] * steps))
        loss.backward()
        assert self.w.grad is not None
        return self.w.grad.detach().clone()

    def iteration(self):
        xs, acts, ret, adv, success = self.rollout()
        self.gradient(xs, acts, adv)
        self.opt.step()
        self.it += 1
        return ret.mean(), success.float().mean()


def env_steps_per_iteration(cfg=CONFIG):
    return cfg["groups"] * GROUP * cfg["steps"] * cfg["repeat"]


def setup_torch():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def warm_up(impl, seed):
    """One iteration on a separate instance (compiles in compile mode)."""
    t0 = time.perf_counter()
    b = Baseline(impl, seed)
    b.iteration()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


# --- subcommands ----------------------------------------------------------

def cmd_check(dump_dir):
    meta = json.load(open(os.path.join(dump_dir, "meta.json")))
    cfg = dict(CONFIG, groups=meta["groups"], steps=meta["steps"])
    seed, steps = meta["seed"], meta["steps"]
    n = meta["groups"] * GROUP
    rd = lambda name, dt: np.fromfile(os.path.join(dump_dir, name), dtype=dt)
    k_params = rd("params.f32", "<f4")
    k_obs = rd("obs.f32", "<f4").reshape(n, steps + 1, IN)
    k_act = rd("act.i32", "<i4").reshape(n, steps)
    k_ret, k_adv, k_grad = rd("ret.f32", "<f4"), rd("adv.f32", "<f4"), rd("grad.f32", "<f4")
    out = {"dump": meta}

    # 1. Start weights and random numbers.
    out["params_bitwise_equal"] = bool(np.array_equal(init_params(seed).view(np.uint32), k_params.view(np.uint32)))
    b = Baseline("eager", seed, cfg)
    seed_mix = torch.tensor(s64(mix64_int(mix64_int(seed) ^ 0)), device="cuda")
    _, u = prepare(seed_mix, b.traj_idx, b.group_idx, b.t_idx)
    probe = [(i, t) for i in range(0, n, 97) for t in range(0, steps, 13)]
    out["uniform_probes"] = len(probe)
    out["uniform_probes_equal"] = int(sum(float(u[t, i]) == uniform_int(seed, 0, i, t) for i, t in probe))

    # 2. One PyTorch rollout against the kernel episodes.
    xs, acts, ret, adv, _ = b.rollout()
    t_act = acts.T.cpu().numpy()
    t_obs = xs.permute(1, 0, 2).cpu().numpy()
    same = (t_act == k_act)
    first_diff = np.where(same.all(axis=1), steps, same.argmin(axis=1))
    out["trajectories"] = n
    out["action_agreement"] = float(same.mean())
    out["trajectories_with_identical_actions"] = int((first_diff == steps).sum())
    agree = np.arange(steps)[None, :] <= np.minimum(first_diff, steps - 1)[:, None]
    out["max_obs_error_while_actions_agree"] = float(np.abs(t_obs - k_obs[:, :steps])[agree].max())
    out["max_return_error"] = float(np.abs(ret.cpu().numpy() - k_ret).max())
    out["max_advantage_error"] = float(np.abs(adv.cpu().numpy() - k_adv).max())

    # 3. PyTorch autograd on the kernel episodes against the kernel gradient.
    kx = torch.from_numpy(np.ascontiguousarray(k_obs[:, :steps].transpose(1, 0, 2))).cuda()
    ka = torch.from_numpy(np.ascontiguousarray(k_act.T)).long().cuda()
    kadv = torch.from_numpy(k_adv).cuda()
    g = b.gradient(kx, ka, kadv).cpu().numpy().astype(np.float64)
    kg = k_grad.astype(np.float64)
    out["grad_max_abs"] = float(np.abs(kg).max())
    out["grad_max_error_over_max_abs"] = float(np.abs(g - kg).max() / np.abs(kg).max())
    # 4. PyTorch gradient on its own episodes.
    g_own = b.gradient(xs, acts, adv).cpu().numpy().astype(np.float64)
    out["own_episodes_grad_max_error_over_max_abs"] = float(np.abs(g_own - kg).max() / np.abs(kg).max())
    gates = {
        "params_bitwise_equal": out["params_bitwise_equal"],
        "uniform_probes_equal": out["uniform_probes_equal"] == out["uniform_probes"],
        "action_agreement >= 0.99": out["action_agreement"] >= 0.99,
        "max_obs_error_while_actions_agree < 1e-3": out["max_obs_error_while_actions_agree"] < 1e-3,
        "grad on kernel episodes: max error / max abs < 1e-4": out["grad_max_error_over_max_abs"] < 1e-4,
    }
    out["gates"] = gates
    out["pass"] = all(gates.values())
    return out


def cmd_ttt(impl, seed, max_iters=1000):
    compile_s = warm_up(impl, seed)
    b = Baseline(impl, seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    reached, r, s = None, float("nan"), float("nan")
    for i in range(max_iters):
        r_t, s_t = b.iteration()
        r, s = float(r_t), float(s_t)  # the sync and read of each iteration
        if r >= THRESHOLD["ret"] and s >= THRESHOLD["success"]:
            reached = i
            break
    secs = time.perf_counter() - t0
    return {"impl": f"torch_{impl}", "mode": "ttt", "seed": seed, "threshold_return": THRESHOLD["ret"],
            "threshold_success": THRESHOLD["success"], "reached_at_iteration": reached, "iterations_run": b.it,
            "ms_to_threshold": 1e3 * secs if reached is not None else None, "final_return": r,
            "final_success": s, "warm_up_seconds": compile_s}


def cmd_throughput(impl, seconds, seed=2):
    compile_s = warm_up(impl, seed)
    b = Baseline(impl, seed)
    torch.cuda.synchronize()
    start_unix, t0 = time.time(), time.perf_counter()
    rollout_s = 0.0
    while time.perf_counter() - t0 < seconds:
        # The same work as Baseline.iteration, with a sync after the rollout
        # to split the time.
        t1 = time.perf_counter()
        xs, acts, _, adv, _ = b.rollout()
        torch.cuda.synchronize()
        rollout_s += time.perf_counter() - t1
        b.gradient(xs, acts, adv)
        b.opt.step()
        b.it += 1
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    end_unix = time.time()
    steps = b.it * env_steps_per_iteration()
    return {"impl": f"torch_{impl}", "mode": "throughput", "seed": seed, "iterations": b.it, "seconds": secs,
            "env_steps": steps, "env_steps_per_second": steps / secs, "iteration_ms": 1e3 * secs / b.it,
            "rollout_ms": 1e3 * rollout_s / b.it, "update_ms": 1e3 * (secs - rollout_s) / b.it,
            "start_unix": start_unix, "end_unix": end_unix, "warm_up_seconds": compile_s,
            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated()}


class PowerSampler:
    """nvidia-smi every 100 ms: power.draw (1 s average on this driver) and
    power.draw.instant, with the host time of each line."""
    FIELDS = "timestamp,power.draw,power.draw.instant,clocks.sm,clocks.mem,utilization.gpu,temperature.gpu"

    def __init__(self):
        self.rows = []
        self.p = subprocess.Popen(["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits",
                                   "-lms", "100"], stdout=subprocess.PIPE, text=True, bufsize=1)
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()

    def _read(self):
        assert self.p.stdout is not None
        for line in self.p.stdout:
            self.rows.append((time.time(), line.strip()))

    def stop(self):
        self.p.terminate()
        self.p.wait()
        self.th.join(timeout=2)
        return self.rows


def power_summary(rows, start, end):
    inst, avg = [], []
    for t, line in rows:
        f = [x.strip() for x in line.split(",")]
        if start <= t <= end and len(f) >= 3:
            try:
                avg.append(float(f[1]))
                inst.append(float(f[2]))
            except ValueError:
                pass
    if not inst:
        return None
    return {"samples": len(inst), "mean_power_instant_w": float(np.mean(inst)),
            "mean_power_draw_w": float(np.mean(avg)), "min_power_instant_w": float(np.min(inst)),
            "max_power_instant_w": float(np.max(inst))}


def with_power(fn, out_dir, name):
    s = PowerSampler()
    time.sleep(1.0)
    res = fn()
    time.sleep(0.5)
    rows = s.stop()
    with open(os.path.join(out_dir, f"power_{name}.csv"), "w") as f:
        f.write("host_unix," + PowerSampler.FIELDS + "\n")
        for t, line in rows:
            f.write(f"{t:.3f},{line}\n")
    if "start_unix" in res:
        # Skip the first second: power.draw is a 1 s average.
        res["power"] = power_summary(rows, res["start_unix"] + 1.0, res["end_unix"])
    return res


def gpu_processes():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = []
    for line in out.strip().splitlines():
        pid, mem, name = [x.strip() for x in line.split(",", 2)]
        rows.append({"pid": int(pid), "used_memory_mib": int(mem), "name": name[:120]})
    return rows


def wait_for_idle_clocks():
    """Seconds until the memory clock is below IDLE_MEM_CLOCK_MHZ, or None."""
    torch.cuda.empty_cache()
    t0 = time.time()
    while time.time() - t0 < COOLDOWN_TIMEOUT_S:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.mem", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        if float(out.splitlines()[0]) < IDLE_MEM_CLOCK_MHZ:
            return time.time() - t0
        time.sleep(1.0)
    return None


def idle_check(out_dir, name, record):
    """The wait for idle clocks, then six seconds of power samples with no
    workload of this benchmark, and the other GPU processes. Returns
    (ok, record)."""
    cooldown = wait_for_idle_clocks()
    s = PowerSampler()
    t0 = time.time()
    time.sleep(6.0)
    rows = s.stop()
    with open(os.path.join(out_dir, f"power_{name}.csv"), "w") as f:
        f.write("host_unix," + PowerSampler.FIELDS + "\n")
        f.writelines(f"{t:.3f},{line}\n" for t, line in rows)
    p = power_summary(rows, t0 + 1.0, time.time()) or {}
    procs = gpu_processes()
    heavy = [r for r in procs if r["used_memory_mib"] > OTHER_PROCESS_LIMIT_MIB and r["pid"] != os.getpid()]
    ok = cooldown is not None and bool(p) and p["mean_power_instant_w"] < IDLE_LIMIT_W and not heavy
    return ok, record({"mode": name, "cooldown_seconds": cooldown, **p, "limit_w": IDLE_LIMIT_W,
                       "heavy_processes": heavy, "ok": ok})


def run_json(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def cmd_all(out_dir, bench, seeds, seconds, impls):
    os.makedirs(out_dir, exist_ok=True)
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "triton": __import__("triton").__version__, "numpy": np.__version__, "platform": platform.platform(),
           "device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
           "config": CONFIG, "threshold": THRESHOLD, "env_steps_per_iteration": env_steps_per_iteration(),
           "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=driver_version,power.limit,clocks.max.sm",
                                         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
           "other_gpu_processes": subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                                  "--format=csv,noheader"], capture_output=True,
                                                 text=True).stdout.strip().splitlines()}
    json.dump(env, open(os.path.join(out_dir, "bench_env.json"), "w"), indent=2)
    log = open(os.path.join(out_dir, "runs.jsonl"), "w")

    def record(res):
        log.write(json.dumps(res) + "\n")
        log.flush()
        print(json.dumps(res), flush=True)
        return res

    # The GPU must be otherwise idle before and after the measurements.
    idle_ok, idle = idle_check(out_dir, "idle", record)
    if not idle_ok:
        json.dump({"gpu_idle_ok": False, "idle": idle}, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
        print("the GPU is not idle: no measurement", file=sys.stderr)
        sys.exit(2)

    dump_dir = os.path.join(out_dir, "dump")
    record({"mode": "dump", **run_json([bench, "dump", "--seed", "2", "--out", dump_dir])})
    check = record({"mode": "check", **cmd_check(dump_dir)})
    for f in os.listdir(dump_dir):  # the raw episodes are large; keep the result only
        if f.endswith((".f32", ".i32")):
            os.remove(os.path.join(dump_dir, f))

    ttt = []
    for seed in seeds:
        ttt.append(record(run_json([bench, "ttt", "--seed", str(seed)])))
        for impl in impls:
            ttt.append(record(cmd_ttt(impl, seed)))

    thr = [record(with_power(lambda: run_json([bench, "throughput", "--seconds", str(seconds)]), out_dir,
                             "cuda_fused"))]
    for impl in impls:
        thr.append(record(with_power(lambda: cmd_throughput(impl, seconds), out_dir, f"torch_{impl}")))
    idle_after_ok, idle_after = idle_check(out_dir, "idle_after", record)
    log.close()

    summary = {"gpu_idle_ok": idle_ok and idle_after_ok, "check_pass": check["pass"],
               "idle_power_instant_w": idle.get("mean_power_instant_w"),
               "idle_after_power_instant_w": idle_after.get("mean_power_instant_w"),
               "throughput": {}, "ttt": {}}
    for r in thr:
        p = r.get("power") or {}
        e = {k: r[k] for k in ("iterations", "seconds", "env_steps_per_second", "iteration_ms")}
        if p:
            e["mean_power_instant_w"] = p["mean_power_instant_w"]
            e["mean_power_draw_w"] = p["mean_power_draw_w"]
            e["env_steps_per_joule"] = r["env_steps_per_second"] / p["mean_power_instant_w"]
            above = p["mean_power_instant_w"] - (idle.get("mean_power_instant_w") or 0.0)
            e["env_steps_per_joule_above_idle"] = r["env_steps_per_second"] / above if above > 0 else None
        summary["throughput"][r["impl"]] = e
    for impl in ["cuda_fused"] + [f"torch_{i}" for i in impls]:
        rs = [r for r in ttt if r["impl"] == impl]
        ms = [r["ms_to_threshold"] for r in rs if r["ms_to_threshold"] is not None]
        summary["ttt"][impl] = {"seeds": [r["seed"] for r in rs],
                                "reached": [r["reached_at_iteration"] for r in rs],
                                "ms": [r["ms_to_threshold"] for r in rs],
                                "median_ms": float(np.median(ms)) if len(ms) == len(rs) else None}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "summary.csv"), "w") as f:
        f.write("impl,env_steps_per_second,iteration_ms,mean_power_instant_w,env_steps_per_joule,"
                "env_steps_per_joule_above_idle,median_ms_to_threshold,iterations_to_threshold\n")
        for impl, e in summary["throughput"].items():
            t = summary["ttt"][impl]
            f.write(",".join(str(v) for v in [impl, e["env_steps_per_second"], e["iteration_ms"],
                                              e.get("mean_power_instant_w"), e.get("env_steps_per_joule"),
                                              e.get("env_steps_per_joule_above_idle"), t["median_ms"],
                                              " ".join(str(x) for x in t["reached"])]) + "\n")
    print(json.dumps(summary, indent=2))
    if not summary["gpu_idle_ok"]:
        print("the GPU was not idle after the measurements", file=sys.stderr)
        sys.exit(2)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("dump_dir")
    t = sub.add_parser("ttt")
    t.add_argument("--impl", choices=["eager", "compile"], default="eager")
    t.add_argument("--seed", type=int, default=2)
    t.add_argument("--max-iters", type=int, default=1000)
    th = sub.add_parser("throughput")
    th.add_argument("--impl", choices=["eager", "compile"], default="eager")
    th.add_argument("--seconds", type=float, default=10.0)
    a = sub.add_parser("all")
    a.add_argument("out_dir")
    a.add_argument("--bench", required=True, help="path of the bsrl-bench binary")
    a.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    a.add_argument("--seconds", type=float, default=10.0)
    a.add_argument("--impls", nargs="+", default=["eager", "compile"])
    args = ap.parse_args()
    setup_torch()
    if args.cmd == "check":
        print(json.dumps(cmd_check(args.dump_dir), indent=2))
    elif args.cmd == "ttt":
        print(json.dumps(cmd_ttt(args.impl, args.seed, args.max_iters)))
    elif args.cmd == "throughput":
        print(json.dumps(cmd_throughput(args.impl, args.seconds)))
    else:
        cmd_all(args.out_dir, args.bench, args.seeds, args.seconds, args.impls)


if __name__ == "__main__":
    main()
