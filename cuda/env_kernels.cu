// env_kernels.cu - open-loop Acrobot rollouts for the v0.1.0 checks.
//
// One thread integrates one trajectory. Each thread reads a start state, runs
// `steps` steps with constant torque `tau`, and writes the end state and three
// numbers: the start energy H0, the largest energy-balance error over the run
// and the energy-balance error at the end. The energy-balance error is
// H(z_n) - H0 - W_n, with W_n = sum of tau (q2_{j+1} - q2_j) the work of the
// torque. With tau = 0 it is the energy drift H(z_n) - H0.
//
// If trace_n > 0, threads i < trace_n also write the energy-balance error
// after every trace_stride steps to trace[i * (steps / trace_stride) + j].

#include "symplectic_env.cuh"

namespace {

template <typename T, int M>
__device__ void rollout(const T* __restrict__ init, T* __restrict__ out, T* __restrict__ stats,
                        T* __restrict__ trace, int n, int steps, T h, T tau, int trace_n,
                        int trace_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const bsrl::Params<T> P{};
    bsrl::State<T> z{init[4 * i + 0], init[4 * i + 1], init[4 * i + 2], init[4 * i + 3]};
    const T h0 = bsrl::energy(P, z);
    const bool traced = i < trace_n;
    const int samples = trace_stride > 0 ? steps / trace_stride : 0;
    T work = T(0);
    T err = T(0);
    T max_err = T(0);
    for (int s = 1; s <= steps; ++s) {
        const T q2_prev = z.q2;
        if (M == bsrl::kStormerVerlet) {
            z = bsrl::sv_step(P, z, h, tau);
        } else {
            z = bsrl::euler_step(P, z, h, tau);
        }
        work += tau * (z.q2 - q2_prev);
        err = bsrl::energy(P, z) - h0 - work;
        max_err = fmax(max_err, fabs(err));
        if (traced && s % trace_stride == 0) trace[i * samples + s / trace_stride - 1] = err;
    }
    out[4 * i + 0] = z.q1;
    out[4 * i + 1] = z.q2;
    out[4 * i + 2] = z.p1;
    out[4 * i + 3] = z.p2;
    stats[3 * i + 0] = h0;
    stats[3 * i + 1] = max_err;
    stats[3 * i + 2] = err;
}

}  // namespace

#define BSRL_ROLLOUT(NAME, T, M)                                                              \
    extern "C" __global__ void __launch_bounds__(256)                                         \
        NAME(const T* init, T* out, T* stats, T* trace, int n, int steps, T h, T tau,        \
             int trace_n, int trace_stride) {                                                \
        rollout<T, M>(init, out, stats, trace, n, steps, h, tau, trace_n, trace_stride);     \
    }

BSRL_ROLLOUT(rollout_sv_f32, float, bsrl::kStormerVerlet)
BSRL_ROLLOUT(rollout_euler_f32, float, bsrl::kEuler)
BSRL_ROLLOUT(rollout_sv_f64, double, bsrl::kStormerVerlet)
BSRL_ROLLOUT(rollout_euler_f64, double, bsrl::kEuler)
