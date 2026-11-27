//! A CPU reference of `cuda/symplectic_env.cuh` in f64, with the same
//! operations in the same order. nvcc contracts `a * b + c` to FMA and the
//! CPU does not, so the GPU f64 results agree with this file to rounding, not
//! bit for bit.

/// Newton steps for q2' (the same as `bsrl::kNewtonIters`).
pub const NEWTON_ITERS: usize = 3;

/// Gymnasium Acrobot-v1 constants.
pub const M1: f64 = 1.0;
pub const M2: f64 = 1.0;
pub const L1: f64 = 1.0;
pub const LC1: f64 = 0.5;
pub const LC2: f64 = 0.5;
pub const I1: f64 = 1.0;
pub const I2: f64 = 1.0;
pub const G: f64 = 9.8;
/// The minimum of the potential (both links down).
pub const V_MIN: f64 = -(M1 * LC1 + M2 * L1 + M2 * LC2) * G;

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct State {
    pub q1: f64,
    pub q2: f64,
    pub p1: f64,
    pub p2: f64,
}

impl State {
    pub fn to_array(self) -> [f64; 4] {
        [self.q1, self.q2, self.p1, self.p2]
    }
    pub fn from_array(a: [f64; 4]) -> State {
        State {
            q1: a[0],
            q2: a[1],
            p1: a[2],
            p2: a[3],
        }
    }
    pub fn max_abs_diff(self, o: State) -> f64 {
        let (a, b) = (self.to_array(), o.to_array());
        (0..4).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max)
    }
}

/// M(q2)^-1 = [[a, b], [b, c]] and its derivative with respect to q2.
#[derive(Clone, Copy, Debug)]
pub struct MassInv {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub da: f64,
    pub db: f64,
    pub dc: f64,
}

pub fn mass_inv(q2: f64) -> MassInv {
    let (s2, c2) = q2.sin_cos();
    let k1 = M1 * LC1 * LC1 + M2 * (L1 * L1 + LC2 * LC2) + I1 + I2;
    let k2 = M2 * L1 * LC2;
    let k3 = M2 * LC2 * LC2 + I2;
    let d1 = k1 + 2.0 * k2 * c2;
    let d2 = k3 + k2 * c2;
    let d3 = k3;
    let inv = 1.0 / (d1 * d3 - d2 * d2);
    let dd1 = -2.0 * k2 * s2;
    let dd2 = -k2 * s2;
    let ddet = dd1 * d3 - 2.0 * d2 * dd2;
    let a = d3 * inv;
    let b = -d2 * inv;
    let c = d1 * inv;
    MassInv {
        a,
        b,
        c,
        da: -a * ddet * inv,
        db: (-dd2 - b * ddet) * inv,
        dc: (dd1 - c * ddet) * inv,
    }
}

/// (dV/dq1, dV/dq2).
pub fn grad_v(q1: f64, q2: f64) -> (f64, f64) {
    let v2 = M2 * LC2 * G * (q1 + q2).sin();
    ((M1 * LC1 + M2 * L1) * G * q1.sin() + v2, v2)
}

pub fn potential(q1: f64, q2: f64) -> f64 {
    -(M1 * LC1 + M2 * L1) * G * q1.cos() - M2 * LC2 * G * (q1 + q2).cos()
}

pub fn energy(z: State) -> f64 {
    let mi = mass_inv(z.q2);
    0.5 * (mi.a * z.p1 * z.p1 + 2.0 * mi.b * z.p1 * z.p2 + mi.c * z.p2 * z.p2)
        + potential(z.q1, z.q2)
}

fn kin_q2(mi: &MassInv, p1: f64, p2: f64) -> f64 {
    0.5 * (mi.da * p1 * p1 + 2.0 * mi.db * p1 * p2 + mi.dc * p2 * p2)
}

/// The gradient of H - tau q2 with respect to q, at (q, p).
pub fn hq(q1: f64, q2: f64, p1: f64, p2: f64, tau: f64) -> (f64, f64) {
    let (v1, v2) = grad_v(q1, q2);
    (v1, kin_q2(&mass_inv(q2), p1, p2) + v2 - tau)
}

/// The gradient of H with respect to p, at (q, p): the velocity M(q2)^-1 p.
pub fn hp(_q1: f64, q2: f64, p1: f64, p2: f64) -> (f64, f64) {
    let mi = mass_inv(q2);
    (mi.a * p1 + mi.b * p2, mi.b * p1 + mi.c * p2)
}

/// One generalized Stormer-Verlet step. Returns the end state and the
/// half-step momentum (m1, m2).
pub fn sv_step_half(z: State, h: f64, tau: f64) -> (State, (f64, f64)) {
    let k = 0.5 * h;
    let (v1, v2) = grad_v(z.q1, z.q2);
    let m0 = mass_inv(z.q2);
    let m1 = z.p1 - k * v1;
    let a2 = 0.5 * k * m0.dc;
    let b = 1.0 + k * m0.db * m1;
    let c = 0.5 * k * m0.da * m1 * m1 + k * (v2 - tau) - z.p2;
    let root = (b * b - 4.0 * a2 * c).sqrt();
    let m2 = -2.0 * c / (b + root.copysign(b));

    let w01 = m0.a * m1 + m0.b * m2;
    let w02 = m0.b * m1 + m0.c * m2;
    let mut y = z.q2 + h * w02;
    for _ in 0..NEWTON_ITERS {
        let my = mass_inv(y);
        let f = y - z.q2 - k * (w02 + my.b * m1 + my.c * m2);
        let df = 1.0 - k * (my.db * m1 + my.dc * m2);
        y -= f / df;
    }
    let m3 = mass_inv(y);
    let q2 = y;
    let q1 = z.q1 + k * (w01 + m3.a * m1 + m3.b * m2);
    let (v1, v2) = grad_v(q1, q2);
    let out = State {
        q1,
        q2,
        p1: m1 - k * v1,
        p2: m2 - k * (kin_q2(&m3, m1, m2) + v2 - tau),
    };
    (out, (m1, m2))
}

pub fn sv_step(z: State, h: f64, tau: f64) -> State {
    sv_step_half(z, h, tau).0
}

pub fn euler_step(z: State, h: f64, tau: f64) -> State {
    let (v1, v2) = grad_v(z.q1, z.q2);
    let mi = mass_inv(z.q2);
    State {
        q1: z.q1 + h * (mi.a * z.p1 + mi.b * z.p2),
        q2: z.q2 + h * (mi.b * z.p1 + mi.c * z.p2),
        p1: z.p1 - h * v1,
        p2: z.p2 - h * (kin_q2(&mi, z.p1, z.p2) + v2 - tau),
    }
}

/// The largest absolute residual of the six equations of `SVStep` in
/// `lean/Symplectic.lean`, for a step from `z` to `z1` with half-step momentum
/// `m`, time step `h` and the gradient of H - tau q2.
pub fn sv_relation_residual(z: State, z1: State, m: (f64, f64), h: f64, tau: f64) -> f64 {
    let k = 0.5 * h;
    let (m1, m2) = m;
    let g0 = hq(z.q1, z.q2, m1, m2, tau);
    let g1 = hq(z1.q1, z1.q2, m1, m2, tau);
    let v0 = hp(z.q1, z.q2, m1, m2);
    let v1 = hp(z1.q1, z1.q2, m1, m2);
    [
        m1 - (z.p1 - k * g0.0),
        m2 - (z.p2 - k * g0.1),
        z1.q1 - (z.q1 + k * (v0.0 + v1.0)),
        z1.q2 - (z.q2 + k * (v0.1 + v1.1)),
        z1.p1 - (m1 - k * g1.0),
        z1.p2 - (m2 - k * g1.1),
    ]
    .iter()
    .fold(0.0, |acc, r| acc.max(r.abs()))
}

/// SplitMix64: a small deterministic generator for start states.
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A uniform value in [lo, hi).
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
    }
}

/// `n` start states with angles uniform in [-angle, angle) and momenta
/// uniform in [-momentum, momentum).
pub fn start_states(n: usize, seed: u64, angle: f64, momentum: f64) -> Vec<State> {
    let mut r = SplitMix64(seed);
    (0..n)
        .map(|_| State {
            q1: r.uniform(-angle, angle),
            q2: r.uniform(-angle, angle),
            p1: r.uniform(-momentum, momentum),
            p2: r.uniform(-momentum, momentum),
        })
        .collect()
}
