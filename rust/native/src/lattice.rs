//! The lattice trapdoor kernels (pyfe4ai-core gauss_center, mp12): the
//! arbitrary-centre discrete Gaussian and SamplePre of the MP12 trapdoor, for
//! pyfe4ai.backend.native_impl (gaussian_center, trapdoor_preimage). The tables
//! come from Python; for a given XofRandom the outputs are the reference's.

use crate::drbg::CallDrbg;
use crate::sampling::{exact_err, exact_fn, FacctObj};
use pyfe4ai_core::facct::{ByteBits, XofBits};
use pyfe4ai_core::gauss_center::{self, Width, CDT_SIZE};
use pyfe4ai_core::mp12;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use std::sync::Mutex;

fn cdt_arg(cdt: &[u128]) -> PyResult<[u128; CDT_SIZE]> {
    cdt.try_into().map_err(|_| PyValueError::new_err("the base table has another size"))
}

/// discrete_gaussian_center for one width: `(samples, used)`. Bits: XofRandom
/// (`xof_head`, from call `xof_counter`; `used` = the next call), a test's byte
/// stream `rnd` (`used` = bytes read), or the call's DRBG (stream 0, or `seed`).
#[pyfunction]
#[pyo3(signature = (c, log_ratio, cdt, centers, xof_head=None, xof_counter=0, rnd=None, seed=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn center_draw(py: Python<'_>, c: u128, log_ratio: u128, cdt: Vec<u128>, centers: Vec<i128>,
                          xof_head: Option<Vec<u8>>, xof_counter: u64, rnd: Option<Vec<u8>>, seed: Option<Vec<u8>>)
                          -> PyResult<(Vec<i128>, u128)> {
    let cdt = cdt_arg(&cdt)?;
    let w = Width { c, log_ratio };
    let mut out = vec![0i128; centers.len()];
    let used = if let Some(head) = xof_head {
        let head = zeroize::Zeroizing::new(head);
        let mut bits = XofBits::at(&head, xof_counter);
        py.detach(|| gauss_center::sample(&w, &cdt, &centers, &mut out, &mut bits));
        if bits.overflowed() {
            return Err(PyOverflowError::new_err("XofRandom counter beyond 64 bits"));
        }
        bits.next_call()
    } else if let Some(data) = rnd {
        let data = zeroize::Zeroizing::new(data);
        let mut at = 0usize;
        let mut bits = ByteBits::new(256, |buf: &mut [u8]| {
            let n = buf.len().min(data.len() - at);
            buf[..n].copy_from_slice(&data[at..at + n]);
            at += n;
            n
        });
        py.detach(|| gauss_center::sample(&w, &cdt, &centers, &mut out, &mut bits));
        if bits.failed {
            return Err(PyValueError::new_err("not enough random bytes"));
        }
        bits.consumed() as u128
    } else {
        let drbg = CallDrbg::new(seed.as_deref())?;
        let mut offset = 0u64;
        let mut bits = ByteBits::new(4096, |buf: &mut [u8]| {
            drbg.fill_at(0, offset, buf);
            offset += buf.len() as u64;
            buf.len()
        });
        py.detach(|| gauss_center::sample(&w, &cdt, &centers, &mut out, &mut bits));
        0
    };
    Ok((out, used))
}

/// A trapdoor with its perturbation and gadget tables (MP12Trapdoor's native form).
#[pyclass(frozen, module = "pyfe4ai._rust_native", name = "MP12Trapdoor")]
pub(crate) struct MP12Obj {
    trapdoor: mp12::Trapdoor,
    cdt: [u128; CDT_SIZE],
}

#[pymethods]
impl MP12Obj {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(q: u64, n: usize, r: Vec<i8>, a_hat: Vec<u64>, b: Vec<u64>, l: Vec<i128>, kappa: u128,
           round: (u128, u128), digits: Vec<i64>, coeffs: Vec<i128>, widths: Vec<(u128, u128)>, cdt: Vec<u128>,
           p2_bound: u128, y_bound: u128) -> PyResult<Self> {
        let k = digits.len();
        let trapdoor = mp12::Trapdoor {
            q, n, r, a_hat, b, l, kappa,
            round: Width { c: round.0, log_ratio: round.1 },
            gadget: mp12::Gadget {
                k, digits, coeffs,
                widths: widths.into_iter().map(|(c, log_ratio)| Width { c, log_ratio }).collect(),
            },
            p2_bound, y_bound,
            red: mp12::Barrett::new(q),
        };
        if !trapdoor.fits() {
            return Err(PyValueError::new_err("trapdoor sizes outside the native kernel's range"));
        }
        Ok(MP12Obj { trapdoor, cdt: cdt_arg(&cdt)? })
    }
}

impl Drop for MP12Obj {
    fn drop(&mut self) {
        for v in self.trapdoor.r.iter_mut() {
            unsafe { std::ptr::write_volatile(v, 0) };
        }
        for v in self.trapdoor.l.iter_mut() {
            unsafe { std::ptr::write_volatile(v, 0) };
        }
    }
}

/// MP12Trapdoor.preimage(u, XofRandom): `(x, next call)`. The GIL stays held
/// (the FACCT tables may ask Python for an exact threshold).
#[pyfunction]
pub(crate) fn mp12_preimage(td: &Bound<'_, MP12Obj>, facct_p: &Bound<'_, FacctObj>, facct_y: &Bound<'_, FacctObj>,
                            u: Vec<u64>, xof_head: Vec<u8>, xof_counter: u64) -> PyResult<(Vec<i64>, u128)> {
    let obj = td.get();
    let t = &obj.trapdoor;
    if u.len() != t.n || u.iter().any(|&v| v >= t.q) {
        return Err(PyValueError::new_err("the target must have n entries below q"));
    }
    let (fp, fy) = (facct_p.get(), facct_y.get());
    let err = Mutex::new(None);
    let (ep, ey) = (exact_fn(fp, &err), exact_fn(fy, &err));
    let head = zeroize::Zeroizing::new(xof_head);
    let mut bits = XofBits::at(&head, xof_counter);
    let mut out = vec![0i64; 2 * t.n + t.n * t.gadget.k];
    mp12::preimage(t, &obj.cdt, &fp.table, &fy.table, &ep, &ey, &u, &mut bits, &mut out);
    exact_err(&err)?;
    if bits.overflowed() {
        return Err(PyOverflowError::new_err("XofRandom counter beyond 64 bits"));
    }
    Ok((out, bits.next_call()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MP12Obj>()?;
    m.add_function(wrap_pyfunction!(center_draw, m)?)?;
    m.add_function(wrap_pyfunction!(mp12_preimage, m)?)?;
    Ok(())
}
