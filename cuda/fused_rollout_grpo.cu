// fused_rollout_grpo.cu - one GRPO iteration in one kernel launch.
//
// Layout: one warp is one GRPO group of G = 32 trajectories from the same
// start state; lane l simulates trajectory l. The policy is a 6-32-32-3 tanh
// MLP with a softmax over the torques {-1, 0, +1} x `torque`. The weights are
// in shared memory; the activations are in registers.
//
// Each launch does, for every group:
//   pass 0: roll out `steps` control steps (each `repeat` physics steps of
//           the integrator M), sample actions, sum the reward (tip height).
//           Group mean and std by warp butterfly -> advantage A of each lane.
//   pass 1: replay the same episode (same start state, same counter-based
//           random numbers, same code), and accumulate the gradient of
//           L = inv_count * sum A * sum_t -log pi(a_t | x_t).
// The episode is not stored: pass 1 recomputes it. Pass 1 checks that its
// return is bitwise equal to the return of pass 0 (stats[4] counts
// mismatches). The pass loop is not unrolled, so both passes run one copy of
// the forward and the physics code.
//
// Gradient reduction without atomics on floats: the hidden width equals the
// warp width, so lane j owns column j of W1 and W2, row j of W3, b1[j], b2[j]
// and (j < 3) b3[j]. At each step the lanes stage their activations and local
// gradients in shared memory, and lane j sums over the 32 lanes in lane order.
// The block sums its warps in order, each block writes a partial gradient,
// and the last block to finish sums the partials in block order and applies
// AdamW. The result is bitwise reproducible.
//
// This is GRPO with one policy update per batch of rollouts. The probability
// ratio pi / pi_old is then exactly 1, so the PPO clip is never active and
// the kernel does not implement it. There is no KL term (no reference policy).

#include <stdint.h>

#include "symplectic_env.cuh"

// A named namespace: nvcc gives an anonymous namespace a random internal
// name, which -lineinfo writes into the cubin, so the cubin would differ
// between two builds of the same source.
namespace bsrl_grpo {

constexpr int kIn = 6, kHid = 32, kAct = 3;
constexpr int kW1 = 0;
constexpr int kB1 = kW1 + kIn * kHid;
constexpr int kW2 = kB1 + kHid;
constexpr int kB2 = kW2 + kHid * kHid;
constexpr int kW3 = kB2 + kHid;
constexpr int kB3 = kW3 + kHid * kAct;
constexpr int kParams = kB3 + kAct;  // 1379
constexpr int kWarps = 4;
constexpr int kThreads = 32 * kWarps;
constexpr int kStats = 8;
constexpr int kPad = kHid + 1;
constexpr uint32_t kInitStream = 0xFFFF0000u;

static_assert(kParams == 1379, "parameter layout");

struct Args {
    float* params;       // [kParams]
    float* adam_m;       // [kParams]
    float* adam_v;       // [kParams]
    float* partial;      // [gridDim.x][kParams]
    float* pstats;       // [gridDim.x][kStats]
    float* grad_out;     // [kParams]: the reduced gradient of this launch
    float* stats;        // [iterations][kStats]
    unsigned* counter;   // 0 before the launch; the last block resets it
    float* dump_obs;     // null, or [trajectories][steps + 1][kIn]
    int* dump_act;       // null, or [trajectories][steps]
    float* dump_ret;     // null, or [trajectories]
    float* dump_adv;     // null, or [trajectories]
    unsigned long long seed;
    int iter, steps, repeat, apply;
    float h, torque, lr, beta1, beta2, eps, wd, bc1, bc2, inv_count;
};

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// A uniform value in [0, 1) with 24 random bits; exact in float and double.
__device__ __forceinline__ float uniform(uint64_t seed, uint32_t iter, uint32_t idx, uint32_t t) {
    const uint64_t k = mix64(mix64(mix64(seed) ^ iter) ^ idx) ^ t;
    return (float)(mix64(k) >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;  // bitwise equal in all lanes (addition commutes)
}

struct Smem {
    __align__(16) float w[kParams];
    union {
        struct {
            float a[kWarps][kHid][kPad];
            float b[kWarps][kHid][kPad];
        } st;
        float red[kWarps][kParams];
    } u;
    float xs[kWarps][kHid][kIn + kAct];  // x and dz3 of each lane
    float wstat[kWarps][kStats];
};

__device__ __forceinline__ void observe(const bsrl::Params<float>& P, const bsrl::State<float>& z, float* x) {
    float s1, c1, s2, c2;
    bsrl::bsincos(z.q1, &s1, &c1);
    bsrl::bsincos(z.q2, &s2, &c2);
    const bsrl::MassInv<float> mi = bsrl::mass_inv(P, z.q2);
    x[0] = c1;
    x[1] = s1;
    x[2] = c2;
    x[3] = s2;
    x[4] = (mi.a * z.p1 + mi.b * z.p2) * (1.0f / 12.566370614f);  // qdot1 / (4 pi)
    x[5] = (mi.b * z.p1 + mi.c * z.p2) * (1.0f / 28.274333882f);  // qdot2 / (9 pi)
}

// Tip height for link lengths 1 and 1: -cos q1 - cos(q1 + q2), in [-2, 2].
__device__ __forceinline__ float height(const bsrl::State<float>& z) {
    float s, c, s12, c12;
    bsrl::bsincos(z.q1, &s, &c);
    bsrl::bsincos(z.q1 + z.q2, &s12, &c12);
    return -c - c12;
}

template <int M>
__device__ void grpo(const Args& g) {
    __shared__ Smem sm;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = blockIdx.x * kWarps + warp;
    const int traj = group * 32 + lane;
    for (int i = threadIdx.x; i < kParams; i += kThreads) sm.w[i] = g.params[i];
    __syncthreads();
    const float* w = sm.w;
    const bsrl::Params<float> P{};

    bsrl::State<float> z0;
    z0.q1 = -0.1f + 0.2f * uniform(g.seed, g.iter, group, kInitStream + 0);
    z0.q2 = -0.1f + 0.2f * uniform(g.seed, g.iter, group, kInitStream + 1);
    z0.p1 = -0.1f + 0.2f * uniform(g.seed, g.iter, group, kInitStream + 2);
    z0.p2 = -0.1f + 0.2f * uniform(g.seed, g.iter, group, kInitStream + 3);
    const float e0 = bsrl::energy(P, z0);

    // Gradient accumulators of lane j (see the header).
    float gw1[kIn], gw2[kHid], gw3[kAct];
    float gb1 = 0.f, gb2 = 0.f, gb3 = 0.f;
#pragma unroll
    for (int i = 0; i < kIn; ++i) gw1[i] = 0.f;
#pragma unroll
    for (int i = 0; i < kHid; ++i) gw2[i] = 0.f;
#pragma unroll
    for (int k = 0; k < kAct; ++k) gw3[k] = 0.f;

    float ret0 = 0.f, adv = 0.f, gstd = 0.f, entropy = 0.f, max_err = 0.f, mismatch = 0.f;
    bool success = false;
    const bool dump = g.dump_obs != nullptr;

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        bsrl::State<float> z = z0;
        float work = 0.f, ret = 0.f;
        const float c = adv * g.inv_count;
#pragma unroll 1
        for (int t = 0; t < g.steps; ++t) {
            float x[kIn];
            observe(P, z, x);
            if (pass == 1 && dump) {
#pragma unroll
                for (int i = 0; i < kIn; ++i) g.dump_obs[((size_t)traj * (g.steps + 1) + t) * kIn + i] = x[i];
            }
            // Forward.
            float h1[kHid], h2[kHid];
#pragma unroll
            for (int j = 0; j < kHid; ++j) {
                float s = w[kB1 + j];
#pragma unroll
                for (int i = 0; i < kIn; ++i) s = fmaf(x[i], w[kW1 + i * kHid + j], s);
                h1[j] = tanhf(s);
            }
#pragma unroll
            for (int j = 0; j < kHid; ++j) {
                float s = w[kB2 + j];
#pragma unroll
                for (int i = 0; i < kHid; ++i) s = fmaf(h1[i], w[kW2 + i * kHid + j], s);
                h2[j] = tanhf(s);
            }
            float lg[kAct];
#pragma unroll
            for (int k = 0; k < kAct; ++k) {
                float s = w[kB3 + k];
#pragma unroll
                for (int j = 0; j < kHid; ++j) s = fmaf(h2[j], w[kW3 + j * kAct + k], s);
                lg[k] = s;
            }
            // Softmax with the max shift, in registers.
            const float mx = fmaxf(lg[0], fmaxf(lg[1], lg[2]));
            float p[kAct];
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < kAct; ++k) {
                p[k] = expf(lg[k] - mx);
                sum += p[k];
            }
            const float inv = 1.0f / sum;
#pragma unroll
            for (int k = 0; k < kAct; ++k) p[k] *= inv;
            const float u = uniform(g.seed, g.iter, traj, t);
            const int a = u < p[0] ? 0 : (u < p[0] + p[1] ? 1 : 2);
            if (pass == 0) {
                const float lse = mx + logf(sum);
#pragma unroll
                for (int k = 0; k < kAct; ++k) entropy -= p[k] * (lg[k] - lse);
            }
            if (pass == 1) {
                if (dump) g.dump_act[(size_t)traj * g.steps + t] = a;
                float (*sa)[kPad] = sm.u.st.a[warp];
                float (*sb)[kPad] = sm.u.st.b[warp];
                float (*sx)[kIn + kAct] = sm.xs[warp];
                float d3[kAct];
#pragma unroll
                for (int k = 0; k < kAct; ++k) d3[k] = c * (p[k] - (k == a ? 1.f : 0.f));
                // Layer 3: stage h2, x and dz3.
#pragma unroll
                for (int j = 0; j < kHid; ++j) sa[lane][j] = h2[j];
#pragma unroll
                for (int i = 0; i < kIn; ++i) sx[lane][i] = x[i];
#pragma unroll
                for (int k = 0; k < kAct; ++k) sx[lane][kIn + k] = d3[k];
                __syncwarp();
#pragma unroll 4
                for (int l = 0; l < 32; ++l) {
                    const float hv = sa[l][lane];
#pragma unroll
                    for (int k = 0; k < kAct; ++k) gw3[k] = fmaf(hv, sx[l][kIn + k], gw3[k]);
                    gb3 += sx[l][kIn + (lane < kAct ? lane : 0)];
                }
                float d2[kHid];
#pragma unroll
                for (int j = 0; j < kHid; ++j) {
                    float s = w[kW3 + j * kAct + 0] * d3[0];
                    s = fmaf(w[kW3 + j * kAct + 1], d3[1], s);
                    s = fmaf(w[kW3 + j * kAct + 2], d3[2], s);
                    d2[j] = s * (1.f - h2[j] * h2[j]);
                }
                __syncwarp();
                // Layer 2: stage h1 and dz2.
#pragma unroll
                for (int i = 0; i < kHid; ++i) sa[lane][i] = h1[i];
#pragma unroll
                for (int j = 0; j < kHid; ++j) sb[lane][j] = d2[j];
                __syncwarp();
#pragma unroll 2
                for (int l = 0; l < 32; ++l) {
                    const float dv = sb[l][lane];
                    gb2 += dv;
#pragma unroll
                    for (int i = 0; i < kHid; ++i) gw2[i] = fmaf(sa[l][i], dv, gw2[i]);
                }
                __syncwarp();
                // Layer 1: dz1 = (W2 dz2) * (1 - h1^2), staged over dz2.
#pragma unroll
                for (int i = 0; i < kHid; ++i) {
                    float s = 0.f;
#pragma unroll
                    for (int j = 0; j < kHid; ++j) s = fmaf(w[kW2 + i * kHid + j], d2[j], s);
                    sb[lane][i] = s * (1.f - h1[i] * h1[i]);
                }
                __syncwarp();
#pragma unroll 4
                for (int l = 0; l < 32; ++l) {
                    const float dv = sb[l][lane];
                    gb1 += dv;
#pragma unroll
                    for (int i = 0; i < kIn; ++i) gw1[i] = fmaf(sx[l][i], dv, gw1[i]);
                }
                __syncwarp();
            }
            // Physics: constant torque over `repeat` steps.
            const float tau = (float)(a - 1) * g.torque;
#pragma unroll 1
            for (int r = 0; r < g.repeat; ++r) {
                const float q2 = z.q2;
                z = (M == bsrl::kStormerVerlet) ? bsrl::sv_step(P, z, g.h, tau) : bsrl::euler_step(P, z, g.h, tau);
                work += tau * (z.q2 - q2);
            }
            const float y = height(z);
            ret += y;
            if (pass == 0) {
                success = success || y > 1.0f;
                max_err = fmaxf(max_err, fabsf(bsrl::energy(P, z) - e0 - work));
            }
        }
        ret /= (float)g.steps;
        if (pass == 0) {
            ret0 = ret;
            const float mean = warp_sum(ret) * (1.0f / 32.0f);
            const float d = ret - mean;
            gstd = sqrtf(warp_sum(d * d) * (1.0f / 32.0f));
            adv = d / (gstd + 1e-6f);
        } else {
            mismatch = (ret == ret0) ? 0.f : 1.f;
            if (dump) {
                float x[kIn];
                observe(P, z, x);
#pragma unroll
                for (int i = 0; i < kIn; ++i)
                    g.dump_obs[((size_t)traj * (g.steps + 1) + g.steps) * kIn + i] = x[i];
                g.dump_ret[traj] = ret0;
                g.dump_adv[traj] = adv;
            }
        }
    }

    // Per-warp statistics (sums over the 32 lanes, max for the energy error).
    float st[kStats] = {ret0, success ? 1.f : 0.f, max_err, max_err, mismatch, entropy / (float)g.steps, 0.f, gstd};
#pragma unroll
    for (int k = 0; k < kStats; ++k) {
        if (k == 3) {
            float v = st[k];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
            st[k] = v;
        } else {
            st[k] = warp_sum(st[k]);
        }
    }
    __syncthreads();  // the staging buffers become the reduction buffer
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < kStats; ++k) sm.wstat[warp][k] = st[k];
    }
    float* red = sm.u.red[warp];
#pragma unroll
    for (int i = 0; i < kIn; ++i) red[kW1 + i * kHid + lane] = gw1[i];
    red[kB1 + lane] = gb1;
#pragma unroll
    for (int i = 0; i < kHid; ++i) red[kW2 + i * kHid + lane] = gw2[i];
    red[kB2 + lane] = gb2;
#pragma unroll
    for (int k = 0; k < kAct; ++k) red[kW3 + lane * kAct + k] = gw3[k];
    if (lane < kAct) red[kB3 + lane] = gb3;
    __syncthreads();
    for (int i = threadIdx.x; i < kParams; i += kThreads) {
        float s = sm.u.red[0][i];
#pragma unroll
        for (int v = 1; v < kWarps; ++v) s += sm.u.red[v][i];
        g.partial[(size_t)blockIdx.x * kParams + i] = s;
    }
    if (threadIdx.x < kStats) {
        const int k = threadIdx.x;
        float s = sm.wstat[0][k];
#pragma unroll
        for (int v = 1; v < kWarps; ++v) s = (k == 3) ? fmaxf(s, sm.wstat[v][k]) : s + sm.wstat[v][k];
        g.pstats[blockIdx.x * kStats + k] = s;
    }

    // The last block reduces the partials in block order and updates.
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(g.counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    float sq = 0.f;
    for (int i = threadIdx.x; i < kParams; i += kThreads) {
        float s = 0.f;
        for (unsigned b = 0; b < gridDim.x; ++b) s += __ldcg(&g.partial[(size_t)b * kParams + i]);
        g.grad_out[i] = s;
        sq = fmaf(s, s, sq);
        if (g.apply) {
            const float m = g.beta1 * g.adam_m[i] + (1.f - g.beta1) * s;
            const float v = g.beta2 * g.adam_v[i] + (1.f - g.beta2) * s * s;
            g.adam_m[i] = m;
            g.adam_v[i] = v;
            const float th = g.params[i];
            g.params[i] = th - g.lr * ((m / g.bc1) / (sqrtf(v / g.bc2) + g.eps) + g.wd * th);
        }
    }
    float* sq_all = sm.u.red[0];
    sq_all[threadIdx.x] = sq;
    __syncthreads();
    if (threadIdx.x < kStats) {
        const int k = threadIdx.x;
        const float n = (float)(gridDim.x * kThreads);
        float s = 0.f;
        for (unsigned b = 0; b < gridDim.x; ++b) {
            const float v = __ldcg(&g.pstats[b * kStats + k]);
            s = (k == 3) ? fmaxf(s, v) : s + v;
        }
        if (k == 6) {
            float q = 0.f;
            for (int i = 0; i < kThreads; ++i) q += sq_all[i];
            s = sqrtf(q);
        } else if (k != 3 && k != 4) {
            s /= n;
        }
        g.stats[(size_t)g.iter * kStats + k] = s;
    }
    if (threadIdx.x == 0) *g.counter = 0u;
}

}  // namespace bsrl_grpo

// stats per iteration: 0 mean return (mean tip height), 1 fraction of
// trajectories with tip height > 1 at a control step, 2 mean and 3 max over
// trajectories of max_t |H - H0 - W|, 4 replay mismatches (must be 0), 5 mean
// policy entropy (nats), 6 gradient L2 norm, 7 mean group std of the return.
extern "C" __global__ void __launch_bounds__(bsrl_grpo::kThreads) grpo_sv(bsrl_grpo::Args g) { bsrl_grpo::grpo<bsrl::kStormerVerlet>(g); }
extern "C" __global__ void __launch_bounds__(bsrl_grpo::kThreads) grpo_euler(bsrl_grpo::Args g) { bsrl_grpo::grpo<bsrl::kEuler>(g); }
