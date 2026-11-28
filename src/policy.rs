//! The f64 CPU reference of the policy, the random numbers and the GRPO
//! gradient in `cuda/fused_rollout_grpo.cu`, with the same parameter layout.

use crate::acrobot::{State, mass_inv};

pub const IN: usize = 6;
pub const HID: usize = 32;
pub const ACT: usize = 3;
pub const W1: usize = 0;
pub const B1: usize = W1 + IN * HID;
pub const W2: usize = B1 + HID;
pub const B2: usize = W2 + HID * HID;
pub const W3: usize = B2 + HID;
pub const B3: usize = W3 + HID * ACT;
pub const PARAMS: usize = B3 + ACT;
/// GRPO group size: one warp.
pub const GROUP: usize = 32;
const INIT_STREAM: u32 = 0xFFFF_0000;

pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The kernel's uniform value in [0, 1) with 24 random bits (exact in f32).
pub fn uniform(seed: u64, iter: u32, idx: u32, t: u32) -> f64 {
    let k = mix64(mix64(mix64(seed) ^ iter as u64) ^ idx as u64) ^ t as u64;
    (mix64(k) >> 40) as f64 / 16_777_216.0
}

/// The start state of a group: all four values uniform in [-0.1, 0.1), as
/// in Gymnasium `Acrobot-v1`.
pub fn start_state(seed: u64, iter: u32, group: u32) -> State {
    let f = |c: u32| -0.1 + 0.2 * uniform(seed, iter, group, INIT_STREAM + c);
    State {
        q1: f(0),
        q2: f(1),
        p1: f(2),
        p2: f(3),
    }
}

/// The observation: cos q1, sin q1, cos q2, sin q2, qdot1 / (4 pi), qdot2 / (9 pi).
pub fn observe(z: State) -> [f64; IN] {
    let mi = mass_inv(z.q2);
    let pi = std::f64::consts::PI;
    [
        z.q1.cos(),
        z.q1.sin(),
        z.q2.cos(),
        z.q2.sin(),
        (mi.a * z.p1 + mi.b * z.p2) / (4.0 * pi),
        (mi.b * z.p1 + mi.c * z.p2) / (9.0 * pi),
    ]
}

/// The tip height -cos q1 - cos(q1 + q2), from an observation.
pub fn height_from_obs(x: &[f64]) -> f64 {
    -x[0] - (x[0] * x[2] - x[1] * x[3])
}

pub struct Forward {
    pub h1: [f64; HID],
    pub h2: [f64; HID],
    pub logits: [f64; ACT],
    pub p: [f64; ACT],
}

pub fn forward(w: &[f64], x: &[f64]) -> Forward {
    let mut h1 = [0.0; HID];
    let mut h2 = [0.0; HID];
    let mut logits = [0.0; ACT];
    for j in 0..HID {
        h1[j] = (w[B1 + j] + (0..IN).map(|i| x[i] * w[W1 + i * HID + j]).sum::<f64>()).tanh();
    }
    for j in 0..HID {
        h2[j] = (w[B2 + j] + (0..HID).map(|i| h1[i] * w[W2 + i * HID + j]).sum::<f64>()).tanh();
    }
    for (k, l) in logits.iter_mut().enumerate() {
        *l = w[B3 + k] + (0..HID).map(|j| h2[j] * w[W3 + j * ACT + k]).sum::<f64>();
    }
    let mx = logits.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let e = logits.map(|l| (l - mx).exp());
    let s: f64 = e.iter().sum();
    Forward {
        h1,
        h2,
        logits,
        p: e.map(|v| v / s),
    }
}

/// The action for probabilities `p` and a uniform value `u`, as in the kernel.
pub fn sample(p: &[f64; ACT], u: f64) -> usize {
    if u < p[0] {
        0
    } else if u < p[0] + p[1] {
        1
    } else {
        2
    }
}

/// -log pi(a | x).
pub fn neg_logp(w: &[f64], x: &[f64], a: usize) -> f64 {
    let f = forward(w, x);
    let mx = f.logits.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let lse = mx + f.logits.iter().map(|l| (l - mx).exp()).sum::<f64>().ln();
    lse - f.logits[a]
}

/// grad += coef * d(-log pi(a | x)) / dw: the analytic backward pass.
pub fn add_neg_logp_grad(w: &[f64], x: &[f64], a: usize, coef: f64, grad: &mut [f64]) {
    let f = forward(w, x);
    let d3: [f64; ACT] = std::array::from_fn(|k| coef * (f.p[k] - if k == a { 1.0 } else { 0.0 }));
    let mut d2 = [0.0; HID];
    for j in 0..HID {
        for k in 0..ACT {
            grad[W3 + j * ACT + k] += f.h2[j] * d3[k];
        }
        d2[j] =
            (0..ACT).map(|k| w[W3 + j * ACT + k] * d3[k]).sum::<f64>() * (1.0 - f.h2[j] * f.h2[j]);
    }
    for k in 0..ACT {
        grad[B3 + k] += d3[k];
    }
    for i in 0..HID {
        let d1 =
            (0..HID).map(|j| w[W2 + i * HID + j] * d2[j]).sum::<f64>() * (1.0 - f.h1[i] * f.h1[i]);
        for j in 0..HID {
            grad[W2 + i * HID + j] += f.h1[i] * d2[j];
        }
        for (r, &xv) in x.iter().enumerate().take(IN) {
            grad[W1 + r * HID + i] += xv * d1;
        }
        grad[B1 + i] += d1;
    }
    for j in 0..HID {
        grad[B2 + j] += d2[j];
    }
}

/// GRPO advantages: (r - mean) / (std + 1e-6) in each group of 32 (population std).
pub fn advantages(ret: &[f64]) -> Vec<f64> {
    ret.chunks(GROUP)
        .flat_map(|g| {
            let mean = g.iter().sum::<f64>() / g.len() as f64;
            let std =
                (g.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / g.len() as f64).sqrt();
            g.iter().map(move |r| (r - mean) / (std + 1e-6))
        })
        .collect()
}

/// Start parameters: W1 and W2 uniform in [-1, 1) / sqrt(fan in), W3 uniform
/// in [-0.01, 0.01), biases 0. The policy starts close to uniform.
pub fn init_params(seed: u64) -> Vec<f32> {
    let mut w = vec![0.0f32; PARAMS];
    let u = |i: usize| 2.0 * uniform(seed, u32::MAX, i as u32, 0) - 1.0;
    for (i, v) in w.iter_mut().enumerate() {
        *v = match i {
            _ if i < B1 => u(i) / (IN as f64).sqrt(),
            _ if (W2..B2).contains(&i) => u(i) / (HID as f64).sqrt(),
            _ if (W3..B3).contains(&i) => 0.01 * u(i),
            _ => 0.0,
        } as f32;
    }
    w
}
