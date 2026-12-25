//! Ed25519 signatures (RFC 8032 Sec. 5.1, pure Ed25519) with the strict verifier of
//! pyfe4ai.primitives.ed25519, byte for byte: curve25519-dalek's edwards25519 arithmetic and the core's
//! SHA-512. Signing is deterministic; the secret parts (the SHA-512 of the seed, the clamped scalar a,
//! the prefix and the nonce r) go through dalek's constant-time fixed-base multiplication and scalar
//! arithmetic and are wiped. The verifier accepts exactly what the reference accepts: a 64-byte
//! signature with S < L, a public key that is a canonical encoding of a point outside the small-order
//! points and inside the prime-order subgroup, and [S]B - [c]A whose encoding equals the bytes R
//! (cofactorless). Used by bcfe/gc_ristretto255 to sign its slot list.

use curve25519_dalek::edwards::{CompressedEdwardsY, EdwardsPoint};
use curve25519_dalek::scalar::{clamp_integer, Scalar};
use pyfe4ai_core::sha512::sha512;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use zeroize::{Zeroize, Zeroizing};

const SEED: usize = 32;
const SIG: usize = 64;

fn seed_of(seed: &[u8]) -> Result<Zeroizing<[u8; SEED]>, String> {
    if seed.len() != SEED {
        return Err(format!("the seed must be {SEED} bytes, got {}", seed.len()));
    }
    let mut s = Zeroizing::new([0u8; SEED]);
    s.copy_from_slice(seed);
    Ok(s)
}

/// (a, prefix) of a seed (RFC 8032 Sec. 5.1.5); both wiped on drop.
fn expand(seed: &[u8; SEED]) -> (Zeroizing<Scalar>, Zeroizing<[u8; 32]>) {
    let mut h = Zeroizing::new(sha512(&[seed]));
    let mut lo = Zeroizing::new([0u8; 32]);
    lo.copy_from_slice(&h[..32]);
    // the clamped integer is below 2^255; reducing it mod L leaves [a]B and S = r + c a mod L unchanged
    let a = Zeroizing::new(Scalar::from_bytes_mod_order(clamp_integer(*lo)));
    let mut prefix = Zeroizing::new([0u8; 32]);
    prefix.copy_from_slice(&h[32..]);
    h.zeroize();
    (a, prefix)
}

fn wide(h: &[u8; 64]) -> Scalar {
    Scalar::from_bytes_mod_order_wide(h)
}

pub fn public_key(seed: &[u8]) -> Result<[u8; 32], String> {
    let s = seed_of(seed)?;
    let (a, _) = expand(&s);
    Ok(EdwardsPoint::mul_base(&a).compress().to_bytes())
}

pub fn sign(seed: &[u8], msg: &[u8]) -> Result<[u8; SIG], String> {
    let s = seed_of(seed)?;
    let (a, prefix) = expand(&s);
    let big_a = EdwardsPoint::mul_base(&a).compress().to_bytes();
    let mut hr = Zeroizing::new(sha512(&[&prefix[..], msg]));
    let r = Zeroizing::new(wide(&hr));
    hr.zeroize();
    let big_r = EdwardsPoint::mul_base(&r).compress().to_bytes();
    let c = wide(&sha512(&[&big_r, &big_a, msg]));
    let s_scalar = Zeroizing::new(*r + c * *a);
    let mut out = [0u8; SIG];
    out[..32].copy_from_slice(&big_r);
    out[32..].copy_from_slice(s_scalar.as_bytes());
    Ok(out)
}

/// The point of a public key the strict verifier accepts, else None.
fn checked_public_key(vk: &[u8]) -> Option<EdwardsPoint> {
    let bytes: [u8; 32] = vk.try_into().ok()?;
    let point = CompressedEdwardsY(bytes).decompress()?;
    // dalek's decompression takes y mod p and fixes the sign of x = 0: re-encoding refuses both forms
    if point.compress().to_bytes() != bytes || point.is_small_order() || !point.is_torsion_free() {
        return None;
    }
    Some(point)
}

pub fn verify(vk: &[u8], msg: &[u8], signature: &[u8]) -> bool {
    if signature.len() != SIG {
        return false;
    }
    let point = match checked_public_key(vk) {
        Some(p) => p,
        None => return false,
    };
    let mut s_bytes = [0u8; 32];
    s_bytes.copy_from_slice(&signature[32..]);
    let s: Option<Scalar> = Scalar::from_canonical_bytes(s_bytes).into();
    let s = match s {
        Some(s) => s,
        None => return false,
    };
    let big_r = &signature[..32];
    let c = wide(&sha512(&[big_r, vk, msg]));
    // [-c] A + [S] B
    let check = EdwardsPoint::vartime_double_scalar_mul_basepoint(&(-c), &point, &s);
    check.compress().to_bytes()[..] == *big_r
}

#[pyfunction]
fn ed25519_public_key(py: Python<'_>, seed: &[u8]) -> PyResult<Py<PyBytes>> {
    let vk = public_key(seed).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &vk).unbind())
}

#[pyfunction]
fn ed25519_sign(py: Python<'_>, seed: &[u8], msg: &[u8]) -> PyResult<Py<PyBytes>> {
    let sig = py.detach(|| sign(seed, msg)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &sig).unbind())
}

#[pyfunction]
fn ed25519_verify(py: Python<'_>, vk: &[u8], msg: &[u8], signature: &[u8]) -> bool {
    py.detach(|| verify(vk, msg, signature))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [
        wrap_pyfunction!(ed25519_public_key, m)?, wrap_pyfunction!(ed25519_sign, m)?,
        wrap_pyfunction!(ed25519_verify, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn rfc8032_test_1() {
        // RFC 8032 Sec. 7.1, TEST 1 (empty message)
        let seed = unhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        let vk = public_key(&seed).unwrap();
        assert_eq!(vk.to_vec(), unhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"));
        let sig = sign(&seed, b"").unwrap();
        assert_eq!(
            sig.to_vec(),
            unhex(concat!(
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46b",
                "d25bf5f0595bbe24655141438e7a100b"
            ))
        );
        assert!(verify(&vk, b"", &sig));
        assert!(!verify(&vk, b"x", &sig));
    }
}
