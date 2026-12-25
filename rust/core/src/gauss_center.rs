//! The discrete Gaussian with an arbitrary centre of
//! pyfe4ai.primitives.sampling_center.discrete_gaussian_center: D_{Z,sigma,c} for
//! SIGMA_MIN <= sigma <= SIGMA_MAX and a centre c = C / 2^64.
//!
//! For a given bit source the samples are those of the Python reference: one
//! `getrandbits(249)` per trial (u = its top 128 bits, b the next bit, v the low
//! 120 bits), the base table and the width constants from Python, and the same
//! integer arithmetic (see `trial_exponent`): the exponential is `exp_neg_a` of
//! facct.rs, whose tables the Python reference copies. No step defers to Python.
//!
//! Side channels. The values drawn (u, b, v), the candidate, the centre's
//! fraction and the sample reach no branch, no address and no division: the
//! whole base table is read with borrow-chain comparisons, choices are masks,
//! products are full 128 x 128-bit multiplications, and the exponential is the
//! one of facct.rs (read in the release assembly, aarch64). What branches: the
//! decision to draw again after a rejection. Its probability, SIGMA_MIN
//! rho_{sigma,f}(Z) / (2 sigma rho_{SIGMA_MAX}(Z>=0)), does not depend on the width
//! or the centre while sigma is above the smoothing parameter of Z (about 2.13 for
//! 2^-128; SIGMA_MIN is 2.25), so the number of trials says nothing about them or
//! about the sample. Timing tests on an Apple M4 Max (ct_dudect center_trial and its
//! variants, November 2026): the centre does not change the time; the drawn values
//! do, slightly -- with fresh draws a sample with z0 = 0 is about 0.005 ns faster
//! (0.006 %) -- and a batch whose draws repeat differs by up to 0.3 %; the cause
//! was not found. So this kernel is not shown constant-time in the sample's value
//! on that machine (docs/security.rst, Side channels).

use crate::arith::Word;
use crate::facct::{exp_neg_a, mask128, nonzero, opaque, RandBits};

/// Bits of one trial's draw: u (128), b (1), v (120).
pub const TRIAL_BITS: u32 = 249;
/// Entries of the base table (sampling_center.CDT_SIZE).
pub const CDT_SIZE: usize = 83;
/// Fractional bits of the centre.
pub const CENTER_BITS: u32 = 64;
const EXP_BITS: u32 = 120;
/// c = floor(2^C_SHIFT / (2 sigma^2)) (sampling_center._C_SHIFT).
const C_SHIFT: u32 = 130;
/// t1 = (d^2 c) >> (128 + S1): d^2 has 2 CENTER_BITS fractional bits, c C_SHIFT, t EXP_BITS.
const S1: u32 = 2 * CENTER_BITS + C_SHIFT - EXP_BITS - 128;
/// t2 = (z0^2 c_max) >> S2.
const S2: u32 = C_SHIFT - EXP_BITS;
/// floor(2^130 / (2 SIGMA_MAX^2)), SIGMA_MAX = 25/4: floor(2^130 16 / 1250) = floor(2^133 / 625).
pub const C_MAX: u128 = (1u128 << 127) / 625 * 64 + ((1u128 << 127) % 625) * 64 / 625;

/// The constants of one width (sampling_center.CenterTable): c = floor(2^130 /
/// (2 sigma^2)), log_ratio = floor(2^120 ln(sigma / SIGMA_MIN)).
#[derive(Clone, Copy, Debug)]
pub struct Width {
    pub c: u128,
    pub log_ratio: u128,
}

/// a >= b (1 or 0), without a branch.
#[inline(always)]
fn ge(a: u128, b: u128) -> u64 {
    opaque(a.overflowing_sub(b).1 as u64 ^ 1)
}

/// t of one trial (sampling_center._trial_exponent): 120 fractional bits,
/// saturated at 2^128 - 1. z0 < 2^7, |z| <= z0 + 1, frac < 2^64.
#[inline(always)]
fn trial_exponent(w: &Width, z0: u64, z: i64, frac: u64) -> u128 {
    // d = |z 2^64 - frac| < 2^72
    let dd = ((z as i128) << CENTER_BITS) - frac as i128;
    let sign = (dd >> 127) as u128; // all ones if negative
    let d = ((dd as u128) ^ sign).wrapping_sub(sign);
    // t1 = (d^2 c) >> 138, saturated: d^2 = dh 2^128 + dl < 2^144, c < 2^127
    let (dh, dl) = d.full(d);
    let (h1, l1) = dl.full(w.c);
    let (h2, l2) = dh.full(w.c); // dh < 2^16: h2 < 2^15
    let (mid, carry) = h1.overflowing_add(l2);
    let top = h2 + carry as u128;
    let _ = l1; // below bit 128: shifted out
    let fits = nonzero((top >> S1) as u64) ^ 1;
    let t1 = (((top << (128 - S1)) | (mid >> S1)) & mask128(fits)) | !mask128(fits);
    // t2 = (z0^2 c_max) >> 10: z0^2 < 2^14, c_max < 2^124
    let (h3, l3) = ((z0 * z0) as u128).full(C_MAX);
    let t2 = (h3 << (128 - S2)) | (l3 >> S2);
    let (diff, borrow) = t1.overflowing_sub(t2);
    let diff = diff & mask128(borrow as u64 ^ 1);
    let (t, carry) = diff.overflowing_add(w.log_ratio);
    t | mask128(carry as u64)
}

/// One sample of D_{Z, sigma, center / 2^64} from `bits`.
pub fn sample_one(w: &Width, cdt: &[u128; CDT_SIZE], center: i128, bits: &mut dyn RandBits) -> i128 {
    let base = center >> CENTER_BITS;
    let frac = (center - (base << CENTER_BITS)) as u64;
    loop {
        let r = bits.getrandbits(TRIAL_BITS).0;
        // u = bits 121..249, b = bit 120, v = bits 0..120
        let u = (((r[2] >> 57) | (r[3] << 7)) as u128) << 64 | ((r[1] >> 57) | (r[2] << 7)) as u128;
        let b = (r[1] >> 56) & 1;
        let v = (r[0] as u128) | (((r[1] & ((1u64 << 56) - 1)) as u128) << 64);
        let mut z0 = 0u64;
        for &t in cdt.iter() {
            z0 += ge(u, t);
        }
        let mb = 0u64.wrapping_sub(b) as i64; // all ones if b = 1
        let z = ((z0 as i64 + 1) & mb) | ((z0 as i64).wrapping_neg() & !mb);
        let t = trial_exponent(w, z0, z, frac);
        let thr = exp_neg_a(t);
        // accept iff v < thr
        if opaque(ge(v, thr)) == 0 {
            return base + z as i128;
        }
    }
}

/// `out[i]` = one sample per centre, in order.
pub fn sample(w: &Width, cdt: &[u128; CDT_SIZE], centers: &[i128], out: &mut [i128], bits: &mut dyn RandBits) {
    for (o, &c) in out.iter_mut().zip(centers) {
        *o = sample_one(w, cdt, c, bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_max_is_the_floor() {
        // floor(2^130 * 16 / (2 * 625)) = floor(2^133 / 625), computed without overflow
        let (q, r) = ((1u128 << 127) / 625, (1u128 << 127) % 625);
        assert_eq!(C_MAX, q * 64 + r * 64 / 625);
        assert!(C_MAX >> 123 == 1);
    }

    #[test]
    fn exponent_is_nonnegative_and_saturates() {
        let w = Width { c: ((1u128 << 126) as f64 * 16.0 / (2.0 * 5.0625)) as u128, log_ratio: 0 };
        assert_eq!(trial_exponent(&w, 0, 0, 0), 0);
        assert!(trial_exponent(&w, 0, 1, 1 << 63) > 0);
        // a far candidate: (z - f)^2 / (2 sigma^2) beyond 2^8 saturates
        assert_eq!(trial_exponent(&w, 82, 83, 0) >> 120 >= 120, true);
    }
}
