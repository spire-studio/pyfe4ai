//! Python values and words mod q: ints and decimal strings in (read_values,
//! read_rows, index_mod, ...), packed little-endian words and decimal strings
//! out (words_to_bytes, dec_list, DecBuf), and the gathering of ciphertext
//! strings for the parsers that run without the GIL.

use crate::secret::wipe_word_rows;
use pyfe4ai_core::rlwe;
use pyfe4ai_core::{Modulus, Word, U256};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt, PyList, PyString, PyTuple};

pub(crate) fn u256_arg(ob: &Bound<'_, PyAny>) -> PyResult<U256> {
    let v = py_index(ob)?;
    let err = || PyValueError::new_err("needs a non-negative 256-bit integer");
    if v.lt(0)? {
        return Err(err());
    }
    let b = v.call_method1(intern!(ob.py(), "to_bytes"), (32, intern!(ob.py(), "little"))).map_err(|_| err())?;
    Ok(U256::read_le(b.cast::<PyBytes>()?.as_bytes()))
}

pub(crate) fn py_index<'py>(ob: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    // operator.index(ob)
    unsafe { Bound::from_owned_ptr_or_err(ob.py(), pyo3::ffi::PyNumber_Index(ob.as_ptr())) }
}

/// A Python int in [0, 2^BITS) as a word.
fn pyint_word<W: Word>(v: &Bound<'_, PyAny>) -> PyResult<W> {
    if W::BITS <= 128 {
        return Ok(W::from_u128(v.extract::<u128>()?));
    }
    let b = v.call_method1(intern!(v.py(), "to_bytes"), (W::BITS / 8, intern!(v.py(), "little")))?;
    Ok(W::read_le(b.cast::<PyBytes>()?.as_bytes()))
}

/// A word as a Python int.
pub(crate) fn word_pyint<'py, W: Word>(py: Python<'py>, v: W) -> PyResult<Bound<'py, PyAny>> {
    if W::BITS <= 128 {
        return Ok(v.to_u128().into_pyobject(py)?.into_any());
    }
    let mut b = vec![0u8; (W::BITS / 8) as usize];
    v.write_le(&mut b);
    py.get_type::<PyInt>().call_method1(intern!(py, "from_bytes"), (PyBytes::new(py, &b), intern!(py, "little")))
}

/// int(str(ob)) % q (the semantics of canonical_ring_ciphertext).
pub(crate) fn str_int_mod<W: Word>(ob: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>) -> PyResult<W> {
    let int = ob.py().import("builtins")?.getattr("int")?;
    pyint_word(&int.call1((ob.str()?,))?.rem(q)?)
}

/// ob % q for an exact int, without raising (None: not an exact int, a negative
/// value below -2^63, or a positive one Python must reduce).
pub(crate) fn int_mod_fast<W: Word>(ob: &Bound<'_, PyAny>, m: &Modulus<W>) -> Option<W> {
    let i = ob.cast_exact::<PyInt>().ok()?;
    let mut overflow: std::os::raw::c_int = 0;
    let v = unsafe { pyo3::ffi::PyLong_AsLongLongAndOverflow(i.as_ptr(), &mut overflow) };
    match overflow {
        0 => Some(m.reduce_i64(v)),
        // fails (and is dropped) only at 2^BITS (2^128 for u64 words) and beyond
        1 if W::BITS <= 128 => i.extract::<u128>().ok().map(|x| m.reduce_u128(x)),
        1 => pyint_word::<W>(i.as_any()).ok().map(|x| m.reduce(x)),
        _ => None,
    }
}

/// operator.index(ob) % q.
pub(crate) fn index_mod<W: Word>(ob: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>, m: &Modulus<W>) -> PyResult<W> {
    if let Some(x) = int_mod_fast(ob, m) {
        return Ok(x);
    }
    let v = py_index(ob)?;
    if let Some(x) = int_mod_fast(&v, m) {
        return Ok(x);
    }
    pyint_word(&v.rem(q)?)
}

/// Delta = floor(q / p) mod q, refused if 0 (a ValueError rather than a division by zero).
pub(crate) fn delta_mod<W: Word>(ob: &Bound<'_, PyAny>, q: &Bound<'_, PyAny>, m: &Modulus<W>) -> PyResult<W> {
    let d = index_mod(ob, q, m)?;
    if d == W::ZERO {
        return Err(PyValueError::new_err("Delta must be nonzero mod q"));
    }
    Ok(d)
}

/// Values of a sequence mod q: decimal strings by the fast path, other strings
/// as int(s), anything else by __index__ (str_semantics: int(str(v)) for all).
pub(crate) fn read_values<W: Word>(seq: &Bound<'_, PyAny>, n: Option<usize>, q: &Bound<'_, PyAny>, m: &Modulus<W>,
                        str_semantics: bool) -> PyResult<Vec<W>> {
    let one = |ob: &Bound<'_, PyAny>| -> PyResult<W> {
        if let Ok(s) = ob.cast::<PyString>() {
            if let Some(v) = s.to_str().ok().and_then(|t| W::parse_dec(t.as_bytes(), m.q)) {
                return Ok(v);
            }
            return str_int_mod(ob, q);
        }
        if str_semantics { str_int_mod(ob, q) } else { index_mod(ob, q, m) }
    };
    let check = |len: usize| match n {
        Some(n) if n != len => Err(PyValueError::new_err(format!("expected {} values", n))),
        _ => Ok(()),
    };
    // the values may be secret (x + u, pads): on a malformed value the ones
    // parsed so far are wiped (reserved up front, so no reallocation leaves copies)
    let mut out: Vec<W> = Vec::new();
    let res = (|| -> PyResult<()> {
        if let Ok(list) = seq.cast::<PyList>() {
            check(list.len())?;
            out.reserve_exact(list.len());
            for ob in list.iter() {
                out.push(one(&ob)?);
            }
            return Ok(());
        }
        let items: Vec<Bound<'_, PyAny>> = seq.try_iter()?.collect::<PyResult<_>>()?;
        check(items.len())?;
        out.reserve_exact(items.len());
        for ob in items.iter() {
            out.push(one(ob)?);
        }
        Ok(())
    })();
    match res {
        Ok(()) => Ok(out),
        Err(e) => {
            rlwe::wipe_words(&mut out);
            Err(e)
        }
    }
}

/// Rows of values (each of n values, or any length); on a malformed row the
/// rows parsed so far are wiped (they may be secret: x + u, pads).
pub(crate) fn read_rows<W: Word>(rows: &Bound<'_, PyAny>, n: Option<usize>, q: &Bound<'_, PyAny>, m: &Modulus<W>)
    -> PyResult<Vec<Vec<W>>> {
    let mut out: Vec<Vec<W>> = Vec::new();
    let res = (|| -> PyResult<()> {
        for row in rows.try_iter()? {
            out.push(read_values(&row?, n, q, m, false)?);
        }
        Ok(())
    })();
    match res {
        Ok(()) => Ok(out),
        Err(e) => {
            wipe_word_rows(&mut out);
            Err(e)
        }
    }
}

// Words cross the boundary as packed native-endian (little-endian) bytes.
pub(crate) fn words_to_bytes<W: Word>(py: Python<'_>, w: &[W]) -> Py<PyBytes> {
    let wb = W::BITS as usize / 8;
    PyBytes::new_with(py, w.len() * wb, |out| {
        for (o, v) in out.chunks_exact_mut(wb).zip(w) {
            v.write_le(o);
        }
        Ok(())
    })
    .expect("allocating bytes")
    .unbind()
}

pub(crate) fn bytes_to_words<W: Word>(b: &[u8], count: usize) -> PyResult<Vec<W>> {
    let wb = W::BITS as usize / 8;
    if b.len() != count * wb {
        return Err(PyValueError::new_err(format!("expected {} bytes of words", count * wb)));
    }
    Ok(b.chunks_exact(wb).map(W::read_le).collect())
}

/// A str of ASCII bytes, without UTF-8 decoding.
#[cfg(not(Py_LIMITED_API))]
fn ascii_str<'py>(py: Python<'py>, b: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    debug_assert!(b.is_ascii());
    unsafe {
        let o = pyo3::ffi::PyUnicode_New(b.len() as pyo3::ffi::Py_ssize_t, 127);
        if o.is_null() {
            return Err(PyErr::fetch(py));
        }
        std::ptr::copy_nonoverlapping(b.as_ptr(), pyo3::ffi::PyUnicode_1BYTE_DATA(o), b.len());
        Ok(Bound::from_owned_ptr(py, o))
    }
}

#[cfg(not(Py_LIMITED_API))]
pub(crate) fn dec_list<'py, W: Word>(py: Python<'py>, vals: &[W]) -> PyResult<Bound<'py, PyList>> {
    let mut buf = Vec::with_capacity(80);
    let items = vals
        .iter()
        .map(|v| {
            buf.clear();
            v.format_dec(&mut buf);
            ascii_str(py, &buf)
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

#[cfg(Py_LIMITED_API)]
pub(crate) fn dec_list<'py, W: Word>(py: Python<'py>, vals: &[W]) -> PyResult<Bound<'py, PyList>> {
    limited::dec_list(py, vals)
}

/// Pre-formatted decimal strings of one polynomial (offsets into one buffer).
pub(crate) struct DecBuf {
    pub(crate) text: Vec<u8>,
    off: Vec<u32>,
}

impl DecBuf {
    pub(crate) fn new<W: Word>(vals: &[W]) -> Self {
        let mut text = Vec::with_capacity(vals.len() * (W::BITS as usize * 3 / 10 + 2));
        let mut off = Vec::with_capacity(vals.len() + 1);
        for v in vals {
            off.push(text.len() as u32);
            v.format_dec(&mut text);
        }
        off.push(text.len() as u32);
        DecBuf { text, off }
    }
    #[cfg(not(Py_LIMITED_API))]
    pub(crate) fn list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = self
            .off
            .windows(2)
            .map(|w| ascii_str(py, &self.text[w[0] as usize..w[1] as usize]))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, items)
    }
    #[cfg(Py_LIMITED_API)]
    pub(crate) fn list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        limited::aligned_list(py, &self.text, &self.off)
    }
}

pub(crate) fn materials_of(mats: &Bound<'_, PyAny>) -> PyResult<Option<Vec<Vec<u8>>>> {
    if mats.is_none() {
        return Ok(None);
    }
    let v: Vec<Vec<u8>> = mats
        .try_iter()?
        .map(|m| {
            let m = m?;
            m.cast::<PyBytes>().map(|b| b.as_bytes().to_vec()).map_err(|_| PyTypeError::new_err("pad materials must be bytes"))
        })
        .collect::<PyResult<_>>()?;
    Ok(Some(v))
}

/// An int64 buffer (numpy array, bytes, ...) as a vector.
pub(crate) fn int64_buffer(x: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let b: Vec<u8> = if let Ok(b) = x.cast::<PyBytes>() {
        b.as_bytes().to_vec()
    } else {
        x.call_method0("tobytes")?.extract()?
    };
    if b.len() % 8 != 0 || b.is_empty() {
        return Err(PyValueError::new_err("x must be a non-empty int64 buffer"));
    }
    Ok(b.chunks_exact(8).map(|c| i64::from_ne_bytes(c.try_into().unwrap())).collect())
}

/// One gathered ciphertext value list: plain decimal strings copied, others for Python.
pub(crate) struct GText {
    pub(crate) text: Vec<u8>,
    pub(crate) pos: Vec<(u32, u32)>,
}

pub(crate) struct Gathered<'py> {
    pub(crate) t: GText,
    pub(crate) slow: Vec<(usize, Bound<'py, PyAny>)>,
}

pub(crate) const SLOW: u32 = u32::MAX;

/// The values of a list or tuple of n items; ASCII strings of at most max_len
/// characters are copied for the parser (the rest go to Python).
#[cfg(Py_LIMITED_API)]
pub(crate) fn gather<'py>(seq: &Bound<'py, PyAny>, n: usize, max_len: usize) -> Option<Gathered<'py>> {
    limited::gather(seq, n, max_len)
}

#[cfg(not(Py_LIMITED_API))]
pub(crate) fn gather<'py>(seq: &Bound<'py, PyAny>, n: usize, max_len: usize) -> Option<Gathered<'py>> {
    let items: Vec<Bound<'py, PyAny>> = if let Ok(l) = seq.cast::<PyList>() {
        l.iter().collect()
    } else if let Ok(t) = seq.cast::<PyTuple>() {
        t.iter().collect()
    } else {
        return None;
    };
    if items.len() != n {
        return None;
    }
    let mut g = Gathered { t: GText { text: Vec::with_capacity(n * 24), pos: Vec::with_capacity(n) }, slow: Vec::new() };
    for (i, ob) in items.into_iter().enumerate() {
        let p = ob.as_ptr();
        let plain = unsafe {
            pyo3::ffi::PyUnicode_CheckExact(p) != 0 && pyo3::ffi::PyUnicode_IS_ASCII(p) != 0
                && (pyo3::ffi::PyUnicode_GET_LENGTH(p) as usize) <= max_len
        };
        if plain {
            let t = unsafe {
                std::slice::from_raw_parts(pyo3::ffi::PyUnicode_1BYTE_DATA(p) as *const u8,
                                           pyo3::ffi::PyUnicode_GET_LENGTH(p) as usize)
            };
            g.t.pos.push((g.t.text.len() as u32, t.len() as u32));
            g.t.text.extend_from_slice(t);
        } else {
            g.t.pos.push((SLOW, 0));
            g.slow.push((i, ob));
        }
    }
    Some(g)
}

impl<'py> Gathered<'py> {
    /// Value i as a Python object (the original, or its text).
    pub(crate) fn object(&self, py: Python<'py>, i: usize) -> Bound<'py, PyAny> {
        match self.slow.iter().find(|(k, _)| *k == i) {
            Some((_, o)) => o.clone().into_any(),
            None => {
                let (a, l) = self.t.pos[i];
                PyString::new(py, std::str::from_utf8(&self.t.text[a as usize..(a + l) as usize]).unwrap()).into_any()
            }
        }
    }
}

/// The stable-ABI versions of the text paths. The version-specific build reads and writes the
/// characters of a str in place (`PyUnicode_IS_ASCII`, `PyUnicode_1BYTE_DATA`, a filled
/// `PyUnicode_New`) and fills lists with `PyList_SET_ITEM`, which the stable ABI does not allow; these
/// give the same values and classify the same strings as plain text, with few C API calls per item.
/// They make no copy of the digits that the version-specific build does not make, except their
/// aligned scratch copies, which they wipe. One difference that is not a value: a one-digit value is
/// CPython's shared one-character str here (as the Python backend's), a new str there; the values
/// are equal, but `is` and pickle's memo can tell them apart.
#[cfg(Py_LIMITED_API)]
mod limited {
    use super::{GText, Gathered, PyList, PyTuple, Word, SLOW};
    use pyo3::ffi;
    use pyo3::prelude::*;
    use zeroize::Zeroize;

    /// A new str of ASCII bytes (a new reference, or null with an exception set): PyUnicode_DecodeASCII
    /// makes it with PyUnicode_New and copies the bytes after checking them (one byte: CPython's shared
    /// one-character str).
    fn ascii_str(b: &[u8]) -> *mut ffi::PyObject {
        debug_assert!(b.is_ascii());
        unsafe { ffi::PyUnicode_DecodeASCII(b.as_ptr().cast(), b.len() as ffi::Py_ssize_t, std::ptr::null()) }
    }

    /// Room for the longest decimal value (78 digits) at an 8-byte boundary.
    type Scratch = [u64; 16];

    /// ascii_str of `t` from an 8-byte aligned address: `t` itself if it is aligned, else its copy in
    /// `scratch`. CPython's ASCII decoder copies a word at a time only from an aligned source (else it
    /// checks and copies byte by byte).
    fn ascii_str_aligned(scratch: &mut Scratch, t: &[u8]) -> *mut ffi::PyObject {
        if t.as_ptr().align_offset(8) == 0 || t.len() > std::mem::size_of::<Scratch>() {
            return ascii_str(t);
        }
        // SAFETY: t.len() bytes of the u64 array, which outlives the slice
        let b = unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<u8>(), t.len()) };
        b.copy_from_slice(t);
        ascii_str(b)
    }

    /// A list of n items, item i the new reference item(i) returns (null: its exception is raised).
    fn str_list<'py>(py: Python<'py>, n: usize, mut item: impl FnMut(usize) -> *mut ffi::PyObject)
                     -> PyResult<Bound<'py, PyList>> {
        unsafe {
            let list = Bound::from_owned_ptr_or_err(py, ffi::PyList_New(n as ffi::Py_ssize_t))?;
            for i in 0..n {
                let s = item(i);
                // PyList_SetItem steals s, also when it fails; a list freed with items still unset is
                // fine (they are NULL)
                if s.is_null() || ffi::PyList_SetItem(list.as_ptr(), i as ffi::Py_ssize_t, s) != 0 {
                    return Err(PyErr::fetch(py));
                }
            }
            Ok(list.cast_into_unchecked())
        }
    }

    /// dec_list: each value formatted into a reused buffer, as the version-specific build does (a heap
    /// buffer, aligned in practice), and decoded from an aligned address; a copy in `scratch` is wiped
    /// at the end (the version-specific build has none).
    pub(super) fn dec_list<'py, W: Word>(py: Python<'py>, vals: &[W]) -> PyResult<Bound<'py, PyList>> {
        let mut buf = Vec::with_capacity(80);
        let mut scratch = Scratch::default();
        let out = str_list(py, vals.len(), |i| {
            buf.clear();
            vals[i].format_dec(&mut buf);
            ascii_str_aligned(&mut scratch, &buf)
        });
        scratch.zeroize();
        out
    }

    /// DecBuf::list: the strings text[off[i]..off[i + 1]] (ASCII), each decoded from an aligned address
    /// (`text` holds the values back to back, so most are copied to `scratch`); the copy is wiped at the
    /// end, as `replicated::secret_list` wipes `text`.
    pub(super) fn aligned_list<'py>(py: Python<'py>, text: &[u8], off: &[u32]) -> PyResult<Bound<'py, PyList>> {
        let mut scratch = Scratch::default();
        let out = str_list(py, off.len().saturating_sub(1), |i| {
            ascii_str_aligned(&mut scratch, &text[off[i] as usize..off[i + 1] as usize])
        });
        scratch.zeroize();
        out
    }

    /// The bytes of an exact str that is ASCII and at most `max_len` characters long; None for other
    /// objects, Err(()) if reading the str raised (the exception is cleared). The length comes first,
    /// as in the version-specific build: a longer str goes to Python unread (PyUnicode_AsUTF8AndSize
    /// would encode all of a non-ASCII one and keep the copy in it). For an ASCII str,
    /// PyUnicode_AsUTF8AndSize returns the str's own bytes without allocating, and the str is ASCII
    /// exactly when it has as many UTF-8 bytes as characters. Safety: `p` is live; the slice lives as
    /// long as it does.
    unsafe fn ascii_text<'a>(p: *mut ffi::PyObject, max_len: usize) -> Result<Option<&'a [u8]>, ()> {
        if ffi::PyUnicode_CheckExact(p) == 0 {
            return Ok(None);
        }
        let len = ffi::PyUnicode_GetLength(p);
        if len < 0 {
            ffi::PyErr_Clear(); // readying a legacy str failed (3.10, 3.11)
            return Err(());
        }
        if len as usize > max_len {
            return Ok(None);
        }
        let mut n: ffi::Py_ssize_t = 0;
        let d = ffi::PyUnicode_AsUTF8AndSize(p, &mut n);
        if d.is_null() {
            ffi::PyErr_Clear();
            return Err(());
        }
        Ok((n == len).then(|| std::slice::from_raw_parts(d as *const u8, n as usize)))
    }

    /// gather with borrowed references to the items, fetched by index: the sequence holds them, and
    /// only a failing call in ascii_text (a lone surrogate, a legacy str that cannot be readied) can
    /// run Python code (on 3.10 and 3.11 the collector, through the exception it creates; CPython holds
    /// the str meanwhile), after which this and the later items are fetched again from the sequence as
    /// it is then. Only the items that go to Python are owned.
    pub(super) fn gather<'py>(seq: &Bound<'py, PyAny>, n: usize, max_len: usize) -> Option<Gathered<'py>> {
        let py = seq.py();
        let p = seq.as_ptr();
        let is_list = if seq.cast::<PyList>().is_ok() {
            true
        } else if seq.cast::<PyTuple>().is_ok() {
            false
        } else {
            return None;
        };
        let item = |i: usize| unsafe {
            let ob = if is_list { ffi::PyList_GetItem(p, i as ffi::Py_ssize_t) } else { ffi::PyTuple_GetItem(p, i as ffi::Py_ssize_t) };
            if ob.is_null() {
                ffi::PyErr_Clear(); // shorter than n
            }
            ob
        };
        let len = unsafe { if is_list { ffi::PyList_Size(p) } else { ffi::PyTuple_Size(p) } };
        if len < 0 || len as usize != n {
            unsafe { ffi::PyErr_Clear() };
            return None;
        }
        let mut g = Gathered { t: GText { text: Vec::with_capacity(n * 24), pos: Vec::with_capacity(n) }, slow: Vec::new() };
        for i in 0..n {
            let mut ob = item(i);
            if ob.is_null() {
                return None;
            }
            match unsafe { ascii_text(ob, max_len) } {
                Ok(Some(t)) => {
                    g.t.pos.push((g.t.text.len() as u32, t.len() as u32));
                    g.t.text.extend_from_slice(t);
                    continue;
                }
                Ok(None) => {}
                Err(()) => {
                    ob = item(i);
                    if ob.is_null() {
                        return None;
                    }
                }
            }
            g.t.pos.push((SLOW, 0));
            g.slow.push((i, unsafe { Bound::from_borrowed_ptr(py, ob) }));
        }
        Some(g)
    }
}
