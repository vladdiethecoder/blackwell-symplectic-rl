// symplectic_env.cuh - Acrobot Hamiltonian and two integrators (device and host).
//
// System: the Acrobot (two-link pendulum, torque at the second joint) with the
// constants of Gymnasium Acrobot-v1 ("book" dynamics, Sutton and Barto 1998).
// q1 is the angle of link 1 from the downward vertical. q2 is the angle of
// link 2 relative to link 1. p = M(q2) qdot is the canonical momentum.
//
//   H(q, p) = 1/2 p^T M(q2)^-1 p + V(q)
//   V(q)    = -(m1 lc1 + m2 l1) g cos q1 - m2 lc2 g cos(q1 + q2)
//
// M depends on q2, so H is not separable. Explicit kick-drift-kick is not
// symplectic for this H. The symplectic method here is the generalized
// Stormer-Verlet scheme (Hairer, Lubich, Wanner, GNI VI eq. 3.4), with half
// step k = h/2:
//
//   m  = p - k dH/dq(q, m)                        (implicit in m)
//   q' = q + k (dH/dp(q, m) + dH/dp(q', m))       (implicit in q')
//   p' = m - k dH/dq(q', m)                       (explicit)
//
// lean/Symplectic.lean states this relation as `SVStep`. This file solves it:
//   * dH/dq1 does not depend on p, so m1 is explicit. dH/dq2 is quadratic in
//     p, so m2 is the root of a scalar quadratic (closed form, stable root).
//   * dH/dp depends on q only through q2, so q2' is the root of one scalar
//     equation (kNewtonIters Newton steps from an Euler guess), then q1' is
//     explicit.
// A torque tau on joint 2, constant over the step, is the potential -tau q2,
// so the controlled step is the same scheme for H - tau q2.

#pragma once

#ifdef __CUDACC__
#define BSRL_HD __host__ __device__ __forceinline__
#else
#define BSRL_HD inline
#include <cmath>
#endif

namespace bsrl {

BSRL_HD float bsqrt(float x) { return sqrtf(x); }
BSRL_HD double bsqrt(double x) { return sqrt(x); }
BSRL_HD float bcopysign(float x, float y) { return copysignf(x, y); }
BSRL_HD double bcopysign(double x, double y) { return copysign(x, y); }
BSRL_HD void bsincos(float x, float* s, float* c) {
#ifdef __CUDA_ARCH__
    sincosf(x, s, c);
#else
    *s = std::sin(x);
    *c = std::cos(x);
#endif
}
BSRL_HD void bsincos(double x, double* s, double* c) {
#ifdef __CUDA_ARCH__
    sincos(x, s, c);
#else
    *s = std::sin(x);
    *c = std::cos(x);
#endif
}

// Gymnasium Acrobot-v1 constants. The kernels use the defaults, so the
// compiler folds them.
template <typename T>
struct Params {
    T m1 = T(1), m2 = T(1);
    T l1 = T(1);
    T lc1 = T(0.5), lc2 = T(0.5);
    T i1 = T(1), i2 = T(1);
    T g = T(9.8);
};

template <typename T>
struct State {
    T q1, q2, p1, p2;
};

// M(q2)^-1 = [[a, b], [b, c]] and its derivative with respect to q2.
template <typename T>
struct MassInv {
    T a, b, c;
    T da, db, dc;
};

template <typename T>
BSRL_HD MassInv<T> mass_inv(const Params<T>& P, T q2) {
    T s2, c2;
    bsincos(q2, &s2, &c2);
    const T k1 = P.m1 * P.lc1 * P.lc1 + P.m2 * (P.l1 * P.l1 + P.lc2 * P.lc2) + P.i1 + P.i2;
    const T k2 = P.m2 * P.l1 * P.lc2;
    const T k3 = P.m2 * P.lc2 * P.lc2 + P.i2;
    // M = [[d1, d2], [d2, d3]].
    const T d1 = k1 + T(2) * k2 * c2;
    const T d2 = k3 + k2 * c2;
    const T d3 = k3;
    const T inv = T(1) / (d1 * d3 - d2 * d2);
    const T dd1 = T(-2) * k2 * s2;
    const T dd2 = -k2 * s2;
    const T ddet = dd1 * d3 - T(2) * d2 * dd2;
    MassInv<T> r;
    r.a = d3 * inv;
    r.b = -d2 * inv;
    r.c = d1 * inv;
    r.da = -r.a * ddet * inv;
    r.db = (-dd2 - r.b * ddet) * inv;
    r.dc = (dd1 - r.c * ddet) * inv;
    return r;
}

// dV/dq1 and dV/dq2.
template <typename T>
BSRL_HD void grad_v(const Params<T>& P, T q1, T q2, T* v1, T* v2) {
    T s1, c1, s12, c12;
    bsincos(q1, &s1, &c1);
    bsincos(q1 + q2, &s12, &c12);
    *v2 = P.m2 * P.lc2 * P.g * s12;
    *v1 = (P.m1 * P.lc1 + P.m2 * P.l1) * P.g * s1 + *v2;
}

template <typename T>
BSRL_HD T potential(const Params<T>& P, T q1, T q2) {
    T s1, c1, s12, c12;
    bsincos(q1, &s1, &c1);
    bsincos(q1 + q2, &s12, &c12);
    return -(P.m1 * P.lc1 + P.m2 * P.l1) * P.g * c1 - P.m2 * P.lc2 * P.g * c12;
}

template <typename T>
BSRL_HD T energy(const Params<T>& P, const State<T>& z) {
    const MassInv<T> mi = mass_inv(P, z.q2);
    const T kin = T(0.5) * (mi.a * z.p1 * z.p1 + T(2) * mi.b * z.p1 * z.p2 + mi.c * z.p2 * z.p2);
    return kin + potential(P, z.q1, z.q2);
}

// 1/2 p^T (dM^-1/dq2) p: the kinetic part of dH/dq2.
template <typename T>
BSRL_HD T kin_q2(const MassInv<T>& mi, T p1, T p2) {
    return T(0.5) * (mi.da * p1 * p1 + T(2) * mi.db * p1 * p2 + mi.dc * p2 * p2);
}

constexpr int kNewtonIters = 3;

// One generalized Stormer-Verlet step with time step h and torque tau.
template <typename T>
BSRL_HD State<T> sv_step(const Params<T>& P, const State<T>& z, T h, T tau) {
    const T k = T(0.5) * h;

    // 1. Half-step momentum m.
    T v1, v2;
    grad_v(P, z.q1, z.q2, &v1, &v2);
    const MassInv<T> m0 = mass_inv(P, z.q2);
    const T m1 = z.p1 - k * v1;
    // m2 = p2 - k (1/2 m^T dMinv m + v2 - tau): a2 m2^2 + b m2 + c = 0.
    const T a2 = T(0.5) * k * m0.dc;
    const T b = T(1) + k * m0.db * m1;
    const T c = T(0.5) * k * m0.da * m1 * m1 + k * (v2 - tau) - z.p2;
    const T root = bsqrt(b * b - T(4) * a2 * c);
    const T m2 = T(-2) * c / (b + bcopysign(root, b));

    // 2. Positions. The velocity dH/dp(q, m) = M(q2)^-1 m.
    const T w01 = m0.a * m1 + m0.b * m2;
    const T w02 = m0.b * m1 + m0.c * m2;
    // y = q2': f(y) = y - q2 - k (w02 + b(y) m1 + c(y) m2) = 0.
    T y = z.q2 + h * w02;
    for (int it = 0; it < kNewtonIters; ++it) {
        const MassInv<T> my = mass_inv(P, y);
        const T f = y - z.q2 - k * (w02 + my.b * m1 + my.c * m2);
        const T df = T(1) - k * (my.db * m1 + my.dc * m2);
        y -= f / df;
    }
    const MassInv<T> m3 = mass_inv(P, y);
    State<T> out;
    out.q2 = y;
    out.q1 = z.q1 + k * (w01 + m3.a * m1 + m3.b * m2);

    // 3. End momentum.
    grad_v(P, out.q1, out.q2, &v1, &v2);
    out.p1 = m1 - k * v1;
    out.p2 = m2 - k * (kin_q2(m3, m1, m2) + v2 - tau);
    return out;
}

// One explicit Euler step with time step h and torque tau.
template <typename T>
BSRL_HD State<T> euler_step(const Params<T>& P, const State<T>& z, T h, T tau) {
    T v1, v2;
    grad_v(P, z.q1, z.q2, &v1, &v2);
    const MassInv<T> mi = mass_inv(P, z.q2);
    State<T> out;
    out.q1 = z.q1 + h * (mi.a * z.p1 + mi.b * z.p2);
    out.q2 = z.q2 + h * (mi.b * z.p1 + mi.c * z.p2);
    out.p1 = z.p1 - h * v1;
    out.p2 = z.p2 - h * (kin_q2(mi, z.p1, z.p2) + v2 - tau);
    return out;
}

enum Method : int { kStormerVerlet = 0, kEuler = 1 };

}  // namespace bsrl
