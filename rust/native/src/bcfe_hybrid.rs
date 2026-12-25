//! The hybrid label KEM of bcfe/gc_mlkem: every position of a slot's table holds a ristretto255
//! point and an ML-KEM-768 encapsulation key (an entry of 32 + 1184 bytes), a key holds per selected
//! position its scalar and its 64-byte ML-KEM seed d || z (a secret of 96 bytes), and a label is
//! encrypted as ct || (L xor H_KH(.., R, r P, ct, K)) with one ML-KEM encapsulation per label.
//! Byte for byte pyfe4ai.primitives.bcfe_hybrid_kem: the same randomness gives the same bytes (the
//! ml-kem crate's KeyGen from the seed and its deterministic encapsulation, FIPS 203 Alg. 16-18).
//! A child module of bcfe (its private helpers: Cells, Instance, the guard check, H_P).

use super::*;
use ml_kem::array::Array;
use ml_kem::ml_kem_768::{DecapsulationKey, EncapsulationKey};
use ml_kem::{Decapsulate, KeyExport, Seed, B32};

const EK: usize = 1184;
const CT: usize = 1088;
const SS: usize = 32;
const MLSEED: usize = 64;
const ENTRY: usize = PT + EK;
const SECRET: usize = PT + MLSEED;
const LCT: usize = CT + LB;
const MASK_DST: &[u8] = b"PYFE4AI-V06-BCFE-HYB-KEM";
const ENCAPS_DST: &[u8] = b"PYFE4AI-V06-BCFE-HYB-ENCAPS";
const UNSEL_ML_DST: &[u8] = b"PYFE4AI-V06-BCFE-HYB-UNSEL";
const Q: u16 = 3329;
const NCOEF: usize = 768; // k n = 3 * 256

/// ByteEncode_12 of 768 coefficients (two per three bytes, low bits first).
fn encode12(coeffs: &[u16], out: &mut [u8]) {
    for (i, pair) in coeffs.chunks_exact(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        out[3 * i] = (a & 0xFF) as u8;
        out[3 * i + 1] = ((a >> 8) as u8) | (((b & 0x0F) << 4) as u8);
        out[3 * i + 2] = (b >> 4) as u8;
    }
}

/// The modulus check of FIPS 203 Sec. 7.2: every 12-bit coefficient of t is below q.
fn ek_modulus_ok(ek: &[u8]) -> bool {
    ek[..3 * NCOEF / 2].chunks_exact(3).all(|c| {
        let a = c[0] as u16 | ((c[1] as u16 & 0x0F) << 8);
        let b = (c[1] as u16 >> 4) | ((c[2] as u16) << 4);
        a < Q && b < Q
    })
}

/// An encapsulation key with a uniform t: rho = SHAKE-256(xof)[0:32], then 12-bit chunks below q
/// (rejection, as SampleNTT) fill t; the stream is read again twice as long if it runs short.
fn uniform_ek(xof: &[u8]) -> [u8; EK] {
    let mut len = 32 + 3 * NCOEF;
    loop {
        let mut stream = vec![0u8; len];
        shake256(xof, &mut stream);
        let mut coeffs: Vec<u16> = Vec::with_capacity(NCOEF);
        let mut pos = 32;
        while coeffs.len() < NCOEF && pos + 3 <= len {
            let (c0, c1, c2) = (stream[pos] as u16, stream[pos + 1] as u16, stream[pos + 2] as u16);
            pos += 3;
            for d in [c0 + 256 * (c1 % 16), c1 / 16 + 16 * c2] {
                if d < Q && coeffs.len() < NCOEF {
                    coeffs.push(d);
                }
            }
        }
        if coeffs.len() == NCOEF {
            let mut out = [0u8; EK];
            encode12(&coeffs, &mut out[..EK - 32]);
            out[EK - 32..].copy_from_slice(&stream[..32]);
            wipe_bytes(&mut stream);
            return out;
        }
        wipe_bytes(&mut stream);
        len *= 2;
    }
}

/// The unselected entry of key bit j: H_P(..) || the uniform ek of "PYFE4AI-V06-BCFE-HYB-UNSEL" ||
/// setup_digest || u64(slot_id) || u32(j) || k.
fn unselected_entry(setup_digest: &[u8], slot_id: u64, j: u32, k: &[u8]) -> [u8; ENTRY] {
    let mut out = [0u8; ENTRY];
    out[..PT].copy_from_slice(&unselected_point(setup_digest, slot_id, j, k));
    let mut xof = Zeroizing::new([UNSEL_ML_DST, setup_digest, &slot_id.to_le_bytes(), &j.to_le_bytes(), k].concat());
    out[PT..].copy_from_slice(&uniform_ek(&xof));
    xof.zeroize();
    out
}

fn decap_key(seed: &[u8]) -> DecapsulationKey {
    let mut s: Seed = Array::try_from(seed).expect("a 64-byte seed");
    let dk = DecapsulationKey::from_seed(s.clone());
    s.as_mut_slice().zeroize();
    dk
}

/// The public entry of a secret s || seed: encode(s B) || ek(seed); a scalar not below l is an error.
fn entry_of(secret: &[u8]) -> Result<[u8; ENTRY], String> {
    let mut sb: [u8; PT] = secret[..PT].try_into().unwrap();
    let parsed = Scalar::from_canonical_bytes(sb).into_option();
    sb.zeroize();
    let mut s = parsed.ok_or("a scalar is not canonical (below the group order)")?;
    let mut out = [0u8; ENTRY];
    out[..PT].copy_from_slice(&RistrettoPoint::mul_base(&s).compress().to_bytes());
    s.zeroize();
    let dk = decap_key(&secret[PT..]);
    out[PT..].copy_from_slice(dk.encapsulation_key().to_bytes().as_slice());
    Ok(out)
}

/// An entry whose point decodes, is not the identity, and whose ek passes the modulus check.
fn check_entry(entry: &[u8], what: &str) -> Result<(RistrettoPoint, EncapsulationKey), String> {
    let enc: [u8; PT] = entry[..PT].try_into().unwrap();
    let p = CompressedRistretto(enc).decompress().ok_or(format!("{what} is not a ristretto255 encoding"))?;
    if bool::from(p.is_identity()) {
        return Err(format!("{what} is the identity"));
    }
    if !ek_modulus_ok(&entry[PT..]) {
        return Err(format!("{what}: its ML-KEM key fails the modulus check"));
    }
    let key = Array::try_from(&entry[PT..]).map_err(|_| format!("{what}: an ML-KEM key has 1184 bytes"))?;
    let ek = EncapsulationKey::new(&key).map_err(|_| format!("{what}: its ML-KEM key fails the modulus check"))?;
    Ok((p, ek))
}

fn assemble_entries(selected: &Cells<ENTRY>, unselected: &Cells<ENTRY>, w: &[u8], m: usize) -> Vec<u8> {
    let mut pks = Vec::with_capacity(ENTRY * (2 * m + 1));
    for (j, &bit) in w.iter().enumerate() {
        let (sel, uns) = (selected.get(j), unselected.get(j));
        pks.extend_from_slice(&select(bit, &sel, &uns));
        pks.extend_from_slice(&select(bit, &uns, &sel));
    }
    pks.extend_from_slice(&selected.get(m));
    pks
}

/// h1: rnd = 64 (m + 1) bytes for the scalars, 64 (m + 1) bytes of ML-KEM seeds, then k (16).
fn new_slot(setup_digest: &[u8], slot_id: u64, m: usize, w: &[u8], rnd: &[u8], threads: usize)
    -> Result<(Zeroizing<Vec<u8>>, Vec<u8>), String>
{
    need(setup_digest, PT, "the setup digest")?;
    let m = key_bits(m)?;
    let mp = m + 1;
    let wb = Zeroizing::new(garble::unpack_bits(w, m, "w")?);
    need(rnd, WIDE * mp + MLSEED * mp + K_LEN, "the randomness of a new slot")?;
    let k = &rnd[(WIDE + MLSEED) * mp..];
    let (secrets, selected, unselected) = (Cells::<SECRET>::new(mp), Cells::<ENTRY>::new(mp), Cells::<ENTRY>::new(m));
    parallel_for(mp, threads, |j| {
        let mut wide: [u8; WIDE] = piece(rnd, j);
        let mut s = Scalar::from_bytes_mod_order_wide(&wide);
        wipe_bytes(&mut wide);
        if s == Scalar::ZERO {
            return secrets.fail(j, "a drawn scalar is 0".into());
        }
        let mut secret = [0u8; SECRET];
        let mut sb = s.to_bytes();
        secret[..PT].copy_from_slice(&sb);
        sb.zeroize();
        secret[PT..].copy_from_slice(&rnd[WIDE * mp + MLSEED * j..WIDE * mp + MLSEED * (j + 1)]);
        s.zeroize();
        match entry_of(&secret) {
            Ok(e) => selected.put(j, &e),
            Err(msg) => secrets.fail(j, msg),
        }
        secrets.put(j, &secret);
        secret.zeroize();
        if j < m {
            unselected.put(j, &unselected_entry(setup_digest, slot_id, j as u32, k));
        }
    });
    secrets.check()?;
    let pks = assemble_entries(&selected, &unselected, &wb, m);
    Ok((Zeroizing::new(secrets.concat()), pks))
}

/// h2: the holder's m + 1 entries (checked) at the selected positions, the unselected ones from k.
fn place_slot(setup_digest: &[u8], slot_id: u64, m: usize, w: &[u8], holder: &[u8], k: &[u8], threads: usize)
    -> Result<Vec<u8>, String>
{
    need(setup_digest, PT, "the setup digest")?;
    let m = key_bits(m)?;
    let mp = m + 1;
    let wb = Zeroizing::new(garble::unpack_bits(w, m, "w")?);
    need(holder, ENTRY * mp, "the holder's entries (m + 1 of 1216 bytes)")?;
    need(k, K_LEN, "k")?;
    let (selected, unselected) = (Cells::<ENTRY>::new(mp), Cells::<ENTRY>::new(m));
    parallel_for(mp, threads, |j| {
        let e: [u8; ENTRY] = piece(holder, j);
        match check_entry(&e, &format!("holder entry {j}")) {
            Ok(_) => selected.put(j, &e),
            Err(msg) => selected.fail(j, msg),
        }
        if j < m {
            unselected.put(j, &unselected_entry(setup_digest, slot_id, j as u32, k));
        }
    });
    selected.check()?;
    Ok(assemble_entries(&selected, &unselected, &wb, m))
}

fn unselected_ok(setup_digest: &[u8], slot_id: u64, m: usize, w: &[u8], k: &[u8], pks: &[u8], threads: usize)
    -> Result<bool, String>
{
    need(setup_digest, PT, "the setup digest")?;
    need(k, K_LEN, "k")?;
    let m = key_bits(m)?;
    let wb = Zeroizing::new(garble::unpack_bits(w, m, "w")?);
    if pks.len() as u64 != ENTRY as u64 * (2 * m as u64 + 1) {
        return Ok(false);
    }
    let diffs = Cells::<1>::new(m);
    parallel_for(m, threads, |j| {
        let want = unselected_entry(setup_digest, slot_id, j as u32, k);
        let got = select(wb[j], &piece::<ENTRY>(pks, 2 * j + 1), &piece::<ENTRY>(pks, 2 * j));
        diffs.put(j, &[want.iter().zip(got.iter()).fold(0u8, |d, (a, b)| d | (a ^ b))]);
    });
    Ok(diffs.concat().iter().fold(0u8, |d, &x| d | x) == 0)
}

/// H_KH = SHAKE-256("PYFE4AI-V06-BCFE-HYB-KEM" || pp_digest || ct_nonce || u64(slot_id) || u32(j) || u8(b)
/// || R || Z || ct || K)[0:16].
fn hkh(inst: &Instance, j: u32, b: u8, r: &[u8; PT], z: &[u8; PT], ct: &[u8], k: &[u8]) -> [u8; LB] {
    let mut msg = Zeroizing::new([MASK_DST, inst.salt(), &j.to_le_bytes(), &[b], r, z, ct, k].concat());
    let mut out = [0u8; LB];
    shake256(&msg, &mut out);
    msg.zeroize();
    out
}

/// m[j, b] = SHAKE-256("PYFE4AI-V06-BCFE-HYB-ENCAPS" || salt || seed || u32(j) || u8(b))[0:32].
fn encaps_randomness(inst: &Instance, seed: &[u8], j: u32, b: u8) -> Zeroizing<[u8; 32]> {
    let mut msg = Zeroizing::new([ENCAPS_DST, inst.salt(), seed, &j.to_le_bytes(), &[b]].concat());
    let mut out = Zeroizing::new([0u8; 32]);
    shake256(&msg, &mut out[..]);
    msg.zeroize();
    out
}

fn encrypt_slot(
    circuit: &[u8], mode: Mode, inst: &Instance, x: &[u8], pks: &[u8], seed: &[u8], threads: usize,
) -> Result<([u8; PT], Vec<u8>, garble::Garbling), String> {
    let m = guarded_key_bits(&garble::Circuit::parse(circuit)?)?;
    if pks.len() as u64 != ENTRY as u64 * (2 * m as u64 + 1) {
        return Err(format!("the slot's table has {} entries of 1216 bytes for m = {m}", 2 * m + 1));
    }
    need(seed, garble::SEED_LEN, "the seed")?;
    let mut msg = Zeroizing::new([EPHEM_DST, inst.salt(), seed].concat());
    let mut wide = Zeroizing::new([0u8; WIDE]);
    shake256(&msg, &mut wide[..]);
    msg.zeroize();
    let mut r = Scalar::from_bytes_mod_order_wide(&wide);
    if r == Scalar::ZERO {
        return Err("the ephemeral scalar r is 0".into());
    }
    let big_r = RistrettoPoint::mul_base(&r).compress().to_bytes();
    let g = match garble::garble(circuit, mode, inst.salt(), x, seed) {
        Ok(g) => g,
        Err(e) => {
            r.zeroize();
            return Err(e);
        }
    };
    let mut delta = u128::from_le_bytes(g.delta);
    let cts = Cells::<LCT>::new(2 * m + 1);
    {
        let (r, delta) = (&r, &delta);
        parallel_for(2 * m + 1, threads, |i| {
            let (j, b) = (i / 2, (i % 2) as u8);
            let (p, ek) = match check_entry(&pks[ENTRY * i..ENTRY * (i + 1)], &format!("entry {i} of the slot")) {
                Ok(v) => v,
                Err(msg) => return cts.fail(i, msg),
            };
            let mut zp = p * r;
            let mut z = zp.compress().to_bytes();
            let mm = encaps_randomness(inst, seed, j as u32, b);
            let mut mbits: B32 = Array::try_from(&mm[..]).unwrap();
            let (ct, mut shared) = ek.encapsulate_deterministic(&mbits);
            mbits.as_mut_slice().zeroize();
            let mut h = hkh(inst, j as u32, b, &big_r, &z, ct.as_slice(), shared.as_slice());
            let l0 = Zeroizing::new(piece::<LB>(&g.key0, j));
            let mut l = u128::from_le_bytes(*l0) ^ if b == 1 { *delta } else { 0 };
            let mut out = [0u8; LCT];
            out[..CT].copy_from_slice(ct.as_slice());
            out[CT..].copy_from_slice(&(l ^ u128::from_le_bytes(h)).to_le_bytes());
            cts.put(i, &out);
            zp.zeroize();
            z.zeroize();
            h.zeroize();
            l.zeroize();
            shared.as_mut_slice().zeroize();
        });
    }
    r.zeroize();
    delta.zeroize();
    cts.check()?;
    Ok((big_r, cts.concat(), g))
}

#[allow(clippy::too_many_arguments)]
fn decrypt_slot(
    circuit: &[u8], mode: Mode, inst: &Instance, r_enc: &[u8], label_cts: &[u8], tables: &[u8], decode: &[u8],
    data_active: &[u8], secrets: &[u8], w: &[u8], threads: usize,
) -> Result<Vec<bool>, String> {
    let m = guarded_key_bits(&garble::Circuit::parse(circuit)?)?;
    let mp = m + 1;
    need(r_enc, PT, "R")?;
    let big_r: [u8; PT] = r_enc.try_into().unwrap();
    let rp = CompressedRistretto(big_r).decompress().ok_or("R is not a ristretto255 encoding")?;
    if bool::from(rp.is_identity()) {
        return Err("R is the identity".into());
    }
    if label_cts.len() as u64 != LCT as u64 * (2 * m as u64 + 1) {
        return Err(format!("{} label ciphertexts of 1104 bytes expected for m = {m}", 2 * m + 1));
    }
    if secrets.len() as u64 != SECRET as u64 * mp as u64 {
        return Err(format!("{mp} secrets of 96 bytes expected"));
    }
    let wb = Zeroizing::new(garble::unpack_bits(w, m, "w")?);
    let table = if mp >= TABLE_FROM { Some(RistrettoBasepointTable::create(&rp)) } else { None };
    let keys = Cells::<LB>::new(mp);
    parallel_for(mp, threads, |j| {
        let secret = Zeroizing::new(piece::<SECRET>(secrets, j));
        let mut sb: [u8; PT] = secret[..PT].try_into().unwrap();
        let parsed = Scalar::from_canonical_bytes(sb).into_option();
        sb.zeroize();
        let mut s = match parsed {
            Some(s) => s,
            None => return keys.fail(j, format!("scalar {j} is not canonical (below the group order)")),
        };
        let mut zp = match &table {
            Some(t) => t * &s,
            None => rp * s,
        };
        let mut z = zp.compress().to_bytes();
        let (b, c) = if j < m {
            (wb[j], select(wb[j], &piece::<LCT>(label_cts, 2 * j), &piece::<LCT>(label_cts, 2 * j + 1)))
        } else {
            (0, piece::<LCT>(label_cts, 2 * m))
        };
        let dk = decap_key(&secret[PT..]);
        let ct: ml_kem::ml_kem_768::Ciphertext = Array::try_from(&c[..CT]).unwrap();
        let mut shared = dk.decapsulate(&ct);
        let mut h = hkh(inst, j as u32, b, &big_r, &z, &c[..CT], shared.as_slice());
        let masked: [u8; LB] = c[CT..].try_into().unwrap();
        let mut l = (u128::from_le_bytes(masked) ^ u128::from_le_bytes(h)).to_le_bytes();
        keys.put(j, &l);
        s.zeroize();
        zp.zeroize();
        z.zeroize();
        h.zeroize();
        l.zeroize();
        shared.as_mut_slice().zeroize();
    });
    drop(table);
    keys.check()?;
    let mut key_active = keys.concat();
    let y = garble::evaluate(circuit, mode, inst.salt(), tables, decode, &key_active, data_active);
    wipe_long(&mut key_active);
    y
}

// ------------------------------------------------------------------ Python functions

#[pyfunction]
#[pyo3(signature = (setup_digest, slot_id, m, w, rnd=None, threads=1))]
fn bcfe_hybrid_new_slot(
    py: Python<'_>, setup_digest: &[u8], slot_id: u64, m: usize, w: &[u8], rnd: Option<&[u8]>, threads: usize,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>, Py<PyBytes>)> {
    let m = key_bits_and_w(m, w).map_err(PyValueError::new_err)?;
    let bytes = draw(rnd, (WIDE + MLSEED) * (m + 1) + K_LEN)?;
    let (secrets, pks) =
        py.detach(|| new_slot(setup_digest, slot_id, m, w, &bytes, threads)).map_err(PyValueError::new_err)?;
    let k = &bytes[(WIDE + MLSEED) * (m + 1)..];
    Ok((PyBytes::new(py, &secrets).unbind(), PyBytes::new(py, &pks).unbind(), PyBytes::new(py, k).unbind()))
}

#[pyfunction]
#[pyo3(signature = (setup_digest, slot_id, m, w, holder_pks, rnd=None, threads=1))]
#[allow(clippy::too_many_arguments)]
fn bcfe_hybrid_place_slot(
    py: Python<'_>, setup_digest: &[u8], slot_id: u64, m: usize, w: &[u8], holder_pks: &[u8], rnd: Option<&[u8]>,
    threads: usize,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
    key_bits_and_w(m, w).map_err(PyValueError::new_err)?;
    let k = draw(rnd, K_LEN)?;
    let pks = py
        .detach(|| place_slot(setup_digest, slot_id, m, w, holder_pks, &k, threads))
        .map_err(PyValueError::new_err)?;
    Ok((PyBytes::new(py, &pks).unbind(), PyBytes::new(py, &k).unbind()))
}

#[pyfunction]
#[pyo3(signature = (setup_digest, slot_id, m, w, k, pks, threads=1))]
#[allow(clippy::too_many_arguments)]
fn bcfe_hybrid_unselected_ok(
    py: Python<'_>, setup_digest: &[u8], slot_id: u64, m: usize, w: &[u8], k: &[u8], pks: &[u8], threads: usize,
) -> PyResult<bool> {
    py.detach(|| unselected_ok(setup_digest, slot_id, m, w, k, pks, threads)).map_err(PyValueError::new_err)
}

/// The public entries of secrets (96 bytes each).
#[pyfunction]
#[pyo3(signature = (secrets, threads=1))]
fn bcfe_hybrid_entries(py: Python<'_>, secrets: &[u8], threads: usize) -> PyResult<Py<PyBytes>> {
    if secrets.is_empty() || secrets.len() % SECRET != 0 {
        return Err(PyValueError::new_err("secrets: a positive multiple of 96 bytes"));
    }
    let n = secrets.len() / SECRET;
    let out = Cells::<ENTRY>::new(n);
    py.detach(|| {
        parallel_for(n, threads, |i| match entry_of(&secrets[SECRET * i..SECRET * (i + 1)]) {
            Ok(e) => out.put(i, &e),
            Err(msg) => out.fail(i, msg),
        })
    });
    out.check().map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out.concat()).unbind())
}

#[pyfunction]
#[pyo3(signature = (circuit, mode, pp_digest, ct_nonce, slot_id, x, pks, seed=None, threads=1))]
#[allow(clippy::too_many_arguments)]
fn bcfe_hybrid_encrypt_slot(
    py: Python<'_>, circuit: &[u8], mode: u8, pp_digest: &[u8], ct_nonce: &[u8], slot_id: u64, x: &[u8], pks: &[u8],
    seed: Option<&[u8]>, threads: usize,
) -> PyResult<Garbled> {
    let mode = mode_of(mode)?;
    let inst = Instance::new(pp_digest, ct_nonce, slot_id).map_err(PyValueError::new_err)?;
    let s = draw(seed, garble::SEED_LEN)?;
    let (big_r, cts, g) =
        py.detach(|| encrypt_slot(circuit, mode, &inst, x, pks, &s, threads)).map_err(PyValueError::new_err)?;
    Ok((
        PyBytes::new(py, &big_r).unbind(),
        PyBytes::new(py, &cts).unbind(),
        PyBytes::new(py, &g.tables).unbind(),
        PyBytes::new(py, &g.decode).unbind(),
        PyBytes::new(py, &g.data_active).unbind(),
    ))
}

#[pyfunction]
#[pyo3(signature = (circuit, mode, pp_digest, ct_nonce, slot_id, r, label_cts, tables, decode, data_active, secrets,
                    w, threads=1))]
#[allow(clippy::too_many_arguments)]
fn bcfe_hybrid_decrypt_slot(
    py: Python<'_>, circuit: &[u8], mode: u8, pp_digest: &[u8], ct_nonce: &[u8], slot_id: u64, r: &[u8],
    label_cts: &[u8], tables: &[u8], decode: &[u8], data_active: &[u8], secrets: &[u8], w: &[u8], threads: usize,
) -> PyResult<Py<PyBytes>> {
    let mode = mode_of(mode)?;
    let inst = Instance::new(pp_digest, ct_nonce, slot_id).map_err(PyValueError::new_err)?;
    let y = py
        .detach(|| decrypt_slot(circuit, mode, &inst, r, label_cts, tables, decode, data_active, secrets, w, threads))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &garble::pack_bits(&y)).unbind())
}

/// ML-KEM-768 KeyGen_internal from the 64-byte seed d || z: the encapsulation key (tests and KATs).
#[pyfunction]
fn mlkem768_keygen(py: Python<'_>, seed: &[u8]) -> PyResult<Py<PyBytes>> {
    need(seed, MLSEED, "the seed").map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, decap_key(seed).encapsulation_key().to_bytes().as_slice()).unbind())
}

/// ML-KEM-768 Encaps_internal(ek, m): (shared key, ciphertext).
#[pyfunction]
fn mlkem768_encaps(py: Python<'_>, ek: &[u8], m: &[u8]) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
    need(ek, EK, "the encapsulation key").map_err(PyValueError::new_err)?;
    need(m, 32, "m").map_err(PyValueError::new_err)?;
    if !ek_modulus_ok(ek) {
        return Err(PyValueError::new_err("the encapsulation key fails the modulus check"));
    }
    let key = EncapsulationKey::new(&Array::try_from(ek).unwrap())
        .map_err(|_| PyValueError::new_err("the encapsulation key fails the modulus check"))?;
    let (ct, shared) = key.encapsulate_deterministic(&Array::try_from(m).unwrap());
    Ok((PyBytes::new(py, shared.as_slice()).unbind(), PyBytes::new(py, ct.as_slice()).unbind()))
}

/// ML-KEM-768 Decaps with the key of the 64-byte seed: the shared key (or the implicit-rejection key).
#[pyfunction]
fn mlkem768_decaps(py: Python<'_>, seed: &[u8], ct: &[u8]) -> PyResult<Py<PyBytes>> {
    need(seed, MLSEED, "the seed").map_err(PyValueError::new_err)?;
    need(ct, CT, "the ciphertext").map_err(PyValueError::new_err)?;
    let c: ml_kem::ml_kem_768::Ciphertext = Array::try_from(ct).unwrap();
    let shared = decap_key(seed).decapsulate(&c);
    let _ = SS;
    Ok(PyBytes::new(py, shared.as_slice()).unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [
        wrap_pyfunction!(bcfe_hybrid_new_slot, m)?, wrap_pyfunction!(bcfe_hybrid_place_slot, m)?,
        wrap_pyfunction!(bcfe_hybrid_unselected_ok, m)?, wrap_pyfunction!(bcfe_hybrid_entries, m)?,
        wrap_pyfunction!(bcfe_hybrid_encrypt_slot, m)?, wrap_pyfunction!(bcfe_hybrid_decrypt_slot, m)?,
        wrap_pyfunction!(mlkem768_keygen, m)?, wrap_pyfunction!(mlkem768_encaps, m)?,
        wrap_pyfunction!(mlkem768_decaps, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
