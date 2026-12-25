//! SamplePre of pyfe4ai.primitives.lattice.trapdoor.MP12Trapdoor.preimage: the
//! MP12 computational trapdoor A = [I | Ahat | B], B = G - Abar R, a prime
//! q < 2^63, Klein's sampler over the gadget lattice and the convolution
//! perturbation.
//!
//! For a given bit source the preimage is the Python reference's: the same draws
//! in the same order -- p2 (FACCT at sigma_p, nk samples), y (FACCT at 2^32, 2n),
//! p1 (gauss_center at the rounding width, 2n), then the gadget samples of
//! v = u - A p (coordinate 0..n-1, Klein steps k-1 down to 0) -- and the same
//! integers: the fixed-point centres are exact integer sums, divisions are floors.
//! The tables (FACCT, the centre sampler's widths, the Cholesky factor, the
//! Gram-Schmidt coefficients) come from Python.
//!
//! Side channels: the secret values (R, the perturbation, the Klein centres and
//! samples) reach no branch, no address and no division (the centre of p1 is a
//! multiplication by a public constant, the reduction mod q a Barrett reduction
//! with masked corrections; read in the release assembly); the products are
//! fixed-size loops. The samplers' rejection loops branch on their decisions
//! only, and the arbitrary-centre sampler's time depends slightly on the values
//! drawn on an Apple M4 Max (see gauss_center.rs). The public target u and the
//! public matrices are read in full whatever their values.
//!
//! Range: `fits` checks, from the sizes and the bounds of the FACCT samples
//! (|z| < 15 k for FACCT's k: z = k x + y with x <= 14, y < k), that every sum
//! below fits an i128 and every output an i64; the caller uses Python otherwise.

use crate::arith::Word;
use crate::facct::{self, mask128, RandBits};
use crate::gauss_center::{self, Width, CDT_SIZE};
use crate::U256;

/// The gadget lattice of q (trapdoor.GadgetLattice): the digits of q, the
/// coefficients floor(2^64 s~_i[j] / |s~_i|^2) (row i: step i) and the widths.
pub struct Gadget {
    pub k: usize,
    pub digits: Vec<i64>,
    pub coeffs: Vec<i128>,
    pub widths: Vec<Width>,
}

/// A trapdoor and its precomputed perturbation (trapdoor.MP12Trapdoor).
pub struct Trapdoor {
    pub q: u64,
    pub n: usize,
    /// 2n x nk, row-major, entries in {-1, 0, 1}.
    pub r: Vec<i8>,
    /// n x n, entries below q.
    pub a_hat: Vec<u64>,
    /// n x nk, entries below q.
    pub b: Vec<u64>,
    /// The Cholesky factor, row i holding its i + 1 entries (64 fractional bits).
    pub l: Vec<i128>,
    /// kappa = floor(2^128 sigma_G^2 / sigma_p^2) (< 2^128): mu = -sign(R p2) floor(|R p2| kappa / 2^64).
    pub kappa: u128,
    pub round: Width,
    pub gadget: Gadget,
    /// Bounds on |p2| and |y|: 15 k of their FACCT tables.
    pub p2_bound: u128,
    pub y_bound: u128,
    /// The reduction mod q (Barrett::new(q)).
    pub red: Barrett,
}

fn bits(x: u128) -> u32 {
    128 - x.leading_zeros()
}

impl Trapdoor {
    /// Whether the sizes keep every sum of `preimage` within i128 (else the caller uses Python).
    pub fn fits(&self) -> bool {
        let (n, k) = (self.n, self.gadget.k);
        let shapes = self.q < 1 << 63
            && n >= 1
            && (2..=64).contains(&k)
            && n * k <= 1 << 16
            && self.r.len() == 2 * n * n * k
            && self.a_hat.len() == n * n
            && self.b.len() == n * n * k
            && self.l.len() == n * (2 * n + 1)
            && self.gadget.coeffs.len() == k * k
            && self.gadget.digits.len() == k
            && self.gadget.widths.len() == k
            && self.kappa < 1 << 127
            && self.q >= 3
            && self.q & 1 == 1
            && self.red.q == self.q as u128
            && bits(self.p2_bound) <= 40
            && bits(self.y_bound) <= 64;
        if !shapes {
            return false;
        }
        let l_max = self.l.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        let (n2, w) = (2 * n as u128, (n * k) as u128);
        // |R p2| <= nk p2_bound; mu = |R p2| kappa / 2^64 (kappa < 2^127); L y over 2n terms; a centre (64
        // fractional bits) = mu + (L y >> 32); p1 = its integer part plus a sample within 2^7 of it
        let mu_prod_bits = bits(w * self.p2_bound) + 64;
        let mu_bits = mu_prod_bits + 1;
        let ly_bits = bits(l_max) + bits(self.y_bound) + bits(n2);
        let center_bits = mu_bits.max(ly_bits.saturating_sub(32)) + 1;
        let p1_bits = center_bits.saturating_sub(64).max(7) + 1;
        let q_bits = bits(self.q as u128);
        mu_prod_bits <= 126
            && ly_bits <= 126
            && center_bits <= 126
            && p1_bits <= 40
            && q_bits + p1_bits + bits(n as u128) <= 125
            && q_bits + bits(self.p2_bound) + bits(w) <= 125
    }
}

/// Constant-time reduction mod a public odd q < 2^63 of |x| < 2^126 (`fits` bounds the sums of `preimage`),
/// made once with the trapdoor (its divisions are of public values, outside `preimage`).
#[derive(Clone, Copy, Debug)]
pub struct Barrett {
    q: u128,
    /// A multiple of q of at least 2^126: x + offset is in [0, 2^127).
    offset: u128,
    /// floor(2^128 / q).
    m: u128,
}

impl Barrett {
    pub fn new(q: u64) -> Barrett {
        let q = q as u128;
        let offset = (((1u128 << 126) + q - 1) / q) * q;
        // floor(2^128 / q) = floor((2^128 - 1) / q) for q > 1 not dividing 2^128 (q odd)
        Barrett { q, offset, m: u128::MAX / q }
    }
}

/// x mod q for |x| < 2^126, without a division or a branch: y = x + offset < 2^127, the quotient estimate
/// floor(y m / 2^128) is floor(y / q) or up to 2 below it, and two masked subtractions finish.
#[inline(always)]
fn reduce(x: i128, b: &Barrett) -> u64 {
    let y = (x as u128).wrapping_add(b.offset);
    let (est, _) = y.full(b.m);
    let mut r = y.wrapping_sub(est.wrapping_mul(b.q));
    for _ in 0..2 {
        let (d, borrow) = r.overflowing_sub(b.q);
        let keep = mask128(borrow as u64); // all ones if r < q
        r = (r & keep) | (d & !keep);
    }
    r as u64
}

/// x <- D_{Lambda_u^perp(A), s}: `out` gets the 2n + nk entries of x.
#[allow(clippy::too_many_arguments)]
pub fn preimage(t: &Trapdoor, cdt: &[u128; CDT_SIZE], facct_p: &facct::Table, facct_y: &facct::Table,
                exact_p: &dyn Fn(u64, u64) -> U256, exact_y: &dyn Fn(u64, u64) -> U256, u: &[u64],
                bits: &mut dyn RandBits, out: &mut [i64]) {
    let (n, k) = (t.n, t.gadget.k);
    let (n2, w) = (2 * n, n * t.gadget.k);
    // 1. p2, y
    let mut p2 = vec![0i64; w];
    facct::sample(facct_p, &mut p2, bits, exact_p);
    let mut y = vec![0i64; n2];
    facct::sample(facct_y, &mut y, bits, exact_y);
    // 2. p1: centres mu + (L y) >> 32, randomised rounding
    let mut p1 = vec![0i64; n2];
    let mut off = 0;
    for i in 0..n2 {
        let row = &t.r[i * w..(i + 1) * w];
        let rp: i128 = row.iter().zip(&p2).map(|(&a, &b)| a as i128 * b as i128).sum();
        // mu = -sign(rp) floor(|rp| kappa / 2^64), without a division or a branch
        let neg = (rp >> 127) as u128; // all ones if rp < 0
        let mag = ((rp as u128) ^ neg).wrapping_sub(neg);
        let (hi, lo) = mag.full(t.kappa);
        let m = (hi << 64) | (lo >> 64);
        let pos = !neg; // all ones if rp >= 0: negate
        let mu = ((m ^ pos).wrapping_sub(pos)) as i128;
        let ly: i128 = t.l[off..off + i + 1].iter().zip(&y).map(|(&a, &b)| a * b as i128).sum();
        off += i + 1;
        p1[i] = gauss_center::sample_one(&t.round, cdt, mu + (ly >> 32), bits) as i64;
    }
    // 3. v = u - A p mod q
    let mut v = vec![0u64; n];
    for i in 0..n {
        let mut acc = p1[i] as i128;
        acc += t.a_hat[i * n..(i + 1) * n].iter().zip(&p1[n..]).map(|(&a, &b)| a as i128 * b as i128).sum::<i128>();
        acc += t.b[i * w..(i + 1) * w].iter().zip(&p2).map(|(&a, &b)| a as i128 * b as i128).sum::<i128>();
        v[i] = reduce(u[i] as i128 - acc, &t.red);
    }
    // 4. z: Klein over S_q per coordinate
    let g = &t.gadget;
    let mut z = vec![0i64; w];
    for i in 0..n {
        let c = &mut z[i * k..(i + 1) * k];
        for (j, cj) in c.iter_mut().enumerate() {
            *cj = ((v[i] >> j) & 1) as i64;
        }
        for s in (0..k).rev() {
            let coeff = &g.coeffs[s * k..(s + 1) * k];
            let center: i128 = c.iter().zip(coeff).map(|(&a, &b)| a as i128 * b).sum();
            let zz = gauss_center::sample_one(&g.widths[s], cdt, center, bits) as i64;
            if s + 1 < k {
                c[s] -= 2 * zz;
                c[s + 1] += zz;
            } else {
                for (cj, &d) in c.iter_mut().zip(&g.digits) {
                    *cj -= zz * d;
                }
            }
        }
    }
    // 5. x = (p1 + R z, p2 + z)
    for i in 0..n2 {
        let row = &t.r[i * w..(i + 1) * w];
        out[i] = p1[i] + row.iter().zip(&z).map(|(&a, &b)| a as i64 * b).sum::<i64>();
    }
    for j in 0..w {
        out[n2 + j] = p2[j] + z[j];
    }
    for x in p1.iter_mut().chain(p2.iter_mut()).chain(y.iter_mut()).chain(z.iter_mut()) {
        unsafe { std::ptr::write_volatile(x, 0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrett_reduces_like_rem_euclid() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for &q in &[3u64, 7, 1_099_511_627_689, (1u64 << 61) - 1, (1u64 << 63) - 25] {
            let b = Barrett::new(q);
            for _ in 0..20000 {
                let x = (((next() as u128) << 64 | next() as u128) >> 2) as i128; // |x| < 2^126
                let x = if next() & 1 == 1 { -x } else { x };
                assert_eq!(reduce(x, &b) as i128, x.rem_euclid(q as i128), "q = {q}, x = {x}");
            }
            for x in [0i128, 1, -1, q as i128, -(q as i128), (1i128 << 126) - 1, -(1i128 << 126) + 1] {
                assert_eq!(reduce(x, &b) as i128, x.rem_euclid(q as i128));
            }
        }
    }
}
