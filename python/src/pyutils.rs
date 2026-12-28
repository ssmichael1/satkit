use crate::pyinstant::{TimeInput, ToTimeVec};
use crate::pyquaternion::PyQuaternion;

use satkit::mathtypes::*;
use satkit::Instant;

use numpy as np;

use numpy::PyArray1;
use numpy::PyArrayMethods;
use pyo3::prelude::*;
use pyo3::IntoPyObject;
use pyo3::IntoPyObjectExt;

use anyhow::Result;

/// Emit a `DeprecationWarning` attributed to the Python line that called the
/// deprecated method.
///
/// A PyO3 method has no Python frame of its own, so from here stack level 1
/// is already the caller (level 2 would blame the caller's caller).
pub fn warn_deprecated(py: Python<'_>, msg: &std::ffi::CStr) -> PyResult<()> {
    let warning_type = py.get_type::<pyo3::exceptions::PyDeprecationWarning>();
    PyErr::warn(py, warning_type.as_any(), msg, 1)
}

/// The `OSError` subclass Python raises for `err` (`FileNotFoundError`,
/// `PermissionError`, `IsADirectoryError`, else `OSError`), with `path` as its
/// `filename`, so the message names the file:
/// `[Errno 2] No such file or directory: 'x.txt'`.
pub fn io_error_with_path(err: &std::io::Error, path: &std::path::Path) -> PyErr {
    use pyo3::exceptions::{
        PyFileNotFoundError, PyIsADirectoryError, PyOSError, PyPermissionError,
    };
    use std::io::ErrorKind;
    let filename = path.to_string_lossy().into_owned();
    // POSIX errno values; set explicitly (not `raw_os_error`) so the
    // exception and its errno agree on every platform
    match err.kind() {
        ErrorKind::NotFound => {
            PyFileNotFoundError::new_err((2, "No such file or directory", filename))
        }
        ErrorKind::PermissionDenied => {
            PyPermissionError::new_err((13, "Permission denied", filename))
        }
        ErrorKind::IsADirectory => PyIsADirectoryError::new_err((21, "Is a directory", filename)),
        _ => PyOSError::new_err((err.raw_os_error().unwrap_or(0), err.to_string(), filename)),
    }
}

/// Resolve a function's time argument during the `tm` → `time` rename:
/// `time` is the parameter, `tm` its deprecated keyword alias. Passing `tm`
/// emits a `DeprecationWarning`; passing both, or neither, is a `TypeError`
/// as for any duplicated or missing argument. `func` names the function in
/// the messages.
pub fn time_or_deprecated_tm<'a, 'py>(
    func: &str,
    time: Option<&'a Bound<'py, PyAny>>,
    tm: Option<&'a Bound<'py, PyAny>>,
) -> PyResult<&'a Bound<'py, PyAny>> {
    match (time, tm) {
        (Some(t), None) => Ok(t),
        (None, Some(t)) => {
            let msg = std::ffi::CString::new(format!(
                "{func}(): the keyword 'tm' is deprecated; use 'time'"
            ))
            .expect("message has no NUL");
            warn_deprecated(t.py(), &msg)?;
            Ok(t)
        }
        (Some(_), Some(_)) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{func}() got both 'time' and its deprecated alias 'tm'"
        ))),
        // Also an explicit `time=None`, which the signature cannot tell apart
        (None, None) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{func}() missing required argument: 'time' (a satkit.time, datetime.datetime \
             or numpy.datetime64, or a list / array of them where accepted)"
        ))),
    }
}

/// An argument that the signature must declare optional only because it
/// follows the optional `time` of [`time_or_deprecated_tm`]: missing (or
/// None) is the `TypeError` a missing required argument has always been.
pub fn required_arg<'a, 'py>(
    func: &str,
    name: &str,
    arg: Option<&'a Bound<'py, PyAny>>,
) -> PyResult<&'a Bound<'py, PyAny>> {
    arg.ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "{func}() missing required argument: '{name}'"
        ))
    })
}

/// Convert any real numeric array-like (a numpy array of any integer or
/// floating dtype, a numpy scalar, or a nested list / tuple of numbers) to a
/// float64 numpy array, as `numpy.asarray(obj, dtype=float)` would.
///
/// A float64 array is passed through without a copy. Anything that is not
/// real-numeric (complex, bool, string or object dtype) raises `TypeError`,
/// so, for example, the imaginary part of a complex array is never silently
/// dropped.
pub fn to_f64_ndarray<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, np::PyArrayDyn<f64>>> {
    if let Ok(a) = obj.cast::<np::PyArrayDyn<f64>>() {
        return Ok(a.clone());
    }
    let numpy = obj.py().import("numpy")?;
    let arr = numpy.call_method1("asarray", (obj,)).map_err(|e| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "expected a real numeric array-like, got {}: {e}",
            obj.get_type()
        ))
    })?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    if !matches!(kind.as_str(), "i" | "u" | "f") {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected a real numeric array-like, got {} with dtype {}",
            obj.get_type(),
            arr.getattr("dtype")?
        )));
    }
    Ok(arr
        .call_method1("astype", (numpy.getattr("float64")?,))?
        .cast_into::<np::PyArrayDyn<f64>>()?)
}

/// A real 3-vector from any numeric array-like of length 3 (see
/// [`to_f64_ndarray`]); `what` names the argument in the error message.
pub fn to_vector3(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vector3> {
    let arr = to_f64_ndarray(obj)?;
    let ro = arr.readonly();
    let a = ro.as_array();
    if a.ndim() != 1 || a.len() != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{what} must be a 3-element vector, got shape {:?}",
            a.shape()
        )));
    }
    Ok(numeris::vector![a[0], a[1], a[2]])
}

/// Keep the pos/vel argument names and left-to-right validation consistent.
pub fn extract_pv(pos: &Bound<'_, PyAny>, vel: &Bound<'_, PyAny>) -> PyResult<(Vector3, Vector3)> {
    Ok((to_vector3(pos, "pos")?, to_vector3(vel, "vel")?))
}

/// Define `$vis fn $f(&Bound<PyAny>) -> PyResult<$t>` for
/// `#[pyo3(from_py_with = $f)]`: it extracts a `$t` and maps a failure
/// through `$err` (a closure taking the extraction error), so an argument of
/// the wrong type keeps the exception and message it raised when the bindings
/// parsed `**kwargs` by hand.
#[macro_export]
macro_rules! arg_extractor {
    ($vis:vis $f:ident: $t:ty, $err:expr) => {
        $vis fn $f(v: &pyo3::Bound<'_, pyo3::PyAny>) -> pyo3::PyResult<$t> {
            v.extract::<$t>().map_err($err)
        }
    };
}

/// Encode a maneuver / continuous-thrust coordinate frame as a single byte for
/// pickling. Only the frames that are valid for a maneuver or thrust are
/// representable; any other frame is a hard error rather than being silently
/// coerced to GCRF (the previous `_ => 0` behavior corrupted NTW/LVLH burns).
pub fn maneuver_frame_to_u8(frame: satkit::Frame) -> PyResult<u8> {
    use satkit::Frame;
    match frame {
        Frame::GCRF => Ok(0),
        Frame::RTN => Ok(1),
        Frame::NTW => Ok(2),
        Frame::LVLH => Ok(3),
        Frame::ITRF | Frame::TIRS | Frame::CIRS | Frame::TEME | Frame::EME2000 | Frame::ICRF => {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "cannot serialize a maneuver/thrust in frame {frame}; \
             must be GCRF, RTN, NTW, or LVLH"
            )))
        }
    }
}

/// Decode a maneuver / continuous-thrust frame byte written by
/// [`maneuver_frame_to_u8`].
pub fn maneuver_frame_from_u8(tag: u8) -> PyResult<satkit::Frame> {
    use satkit::Frame;
    match tag {
        0 => Ok(Frame::GCRF),
        1 => Ok(Frame::RTN),
        2 => Ok(Frame::NTW),
        3 => Ok(Frame::LVLH),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "invalid frame tag {other} in pickled state"
        ))),
    }
}

/// Pack f64 values into little-endian bytes for `__getstate__` pickle support
pub fn pack_f64s(py: Python, vals: &[f64]) -> PyResult<Py<PyAny>> {
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    pyo3::types::PyBytes::new(py, &raw).into_py_any(py)
}

/// Unpack little-endian `__setstate__` bytes into N f64 values
pub fn unpack_f64s<const N: usize>(
    py: Python,
    state: &Py<pyo3::types::PyBytes>,
) -> PyResult<[f64; N]> {
    let s = state.as_bytes(py);
    if s.len() != N * 8 {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "Invalid serialization length",
        ));
    }
    let mut out = [0.0; N];
    for (i, chunk) in s.as_chunks::<8>().0.iter().enumerate() {
        out[i] = f64::from_le_bytes(*chunk);
    }
    Ok(out)
}

/// Serialize with `serde_pickle` for pickling; `what` names the type in the
/// `RuntimeError` on failure
pub fn serde_pickle_to_vec<T: serde::Serialize>(v: &T, what: &str) -> PyResult<Vec<u8>> {
    serde_pickle::to_vec(v, serde_pickle::SerOptions::default()).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("failed to serialize {what}: {e}"))
    })
}

/// Inverse of [`serde_pickle_to_vec`]; `what` names the type in the
/// `ValueError` for invalid bytes
pub fn serde_pickle_from_slice<T: serde::de::DeserializeOwned>(
    state: &[u8],
    what: &str,
) -> PyResult<T> {
    serde_pickle::from_slice(state, serde_pickle::DeOptions::default())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("invalid {what} pickle: {e}")))
}

/// Pickle support shared by the enum classes (`frame`, `timescale`, ...):
/// `__reduce__` returns `(satkit.satkit._enum_member, (path, name))`, so
/// unpickling looks the member up by name. `path` is the class's attribute
/// path from the `satkit.satkit` extension module (`"frame"`,
/// `"moon.moonphase"`), which works for classes that live in a native
/// submodule too (which predates those being importable as `satkit.<name>`).
pub fn enum_reduce<'py>(
    slf: &Bound<'py, PyAny>,
    path: &'static str,
) -> PyResult<(Bound<'py, PyAny>, (&'static str, String))> {
    let cls = slf.get_type();
    for attr in cls.dir()?.iter() {
        let name: String = attr.extract()?;
        if name.starts_with('_') {
            continue;
        }
        let v = cls.getattr(name.as_str())?;
        if v.get_type().is(&cls) && v.eq(slf)? {
            let f = slf.py().import("satkit.satkit")?.getattr("_enum_member")?;
            return Ok((f, (path, name)));
        }
    }
    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "cannot pickle {}: member not found on its class",
        slf.repr()?
    )))
}

/// Unpickling half of [`enum_reduce`]: `satkit.satkit.<path>.<name>`
#[pyfunction]
#[pyo3(name = "_enum_member")]
pub fn enum_member<'py>(py: Python<'py>, path: &str, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let mut obj = py.import("satkit.satkit")?.into_any();
    for part in path.split('.') {
        obj = obj.getattr(part)?;
    }
    obj.getattr(name)
}

/// `__reduce__` for an enum pyclass that has no other `#[pymethods]` block
/// (see [`enum_reduce`]).
#[macro_export]
macro_rules! enum_pickle {
    ($ty:ty, $path:literal) => {
        #[pyo3::pymethods]
        impl $ty {
            // A member equals its integer value (`eq_int`), so it hashes like
            // it; PyO3's `hash` option would hash the Rust value instead and
            // make `{0: x}[member]` a KeyError although `member == 0`
            fn __hash__(slf: &pyo3::Bound<'_, Self>) -> pyo3::PyResult<isize> {
                use pyo3::prelude::PyAnyMethods;
                slf.as_any().call_method0("__int__")?.extract()
            }

            fn __reduce__<'py>(
                slf: &pyo3::Bound<'py, Self>,
            ) -> pyo3::PyResult<(pyo3::Bound<'py, pyo3::PyAny>, (&'static str, String))> {
                $crate::pyutils::enum_reduce(slf.as_any(), $path)
            }
        }
    };
}

/// Convert a real numeric array-like to a fixed-size matrix: `M * N`
/// elements in a 1-D array-like (filled in storage order, so a 3-vector or a
/// 6-vector reads as written) or an `M x N` 2-D one.
///
/// The input goes through [`to_f64_ndarray`], so any real numeric dtype, a
/// list or a tuple works, and anything that is not real-numeric (a complex
/// array, whose imaginary part used to be dropped with only a
/// `ComplexWarning`; strings; bools) raises `TypeError`. A wrong shape is
/// the `RuntimeError` it has always been; use [`to_vector3`] for a
/// `ValueError` that names the argument.
pub fn py_to_smatrix<const M: usize, const N: usize>(obj: &Bound<PyAny>) -> Result<Matrix<M, N>> {
    let arr = to_f64_ndarray(obj)?;
    let ro = arr.readonly();
    let arr = ro.as_array();
    let mut m: Matrix<M, N> = Matrix::<M, N>::zeros();
    match arr.ndim() {
        1 => {
            if arr.len() != M * N {
                anyhow::bail!(
                    "Expected {} elements for {M}x{N} matrix, got {}",
                    M * N,
                    arr.len()
                );
            }
            // Flat copy handles both contiguous and strided input
            for (dst, src) in m.as_mut_slice().iter_mut().zip(arr.iter()) {
                *dst = *src;
            }
        }
        2 => {
            if arr.shape() != [M, N] {
                anyhow::bail!(
                    "Expected {M}x{N} matrix, got {}x{}",
                    arr.shape()[0],
                    arr.shape()[1]
                );
            }
            // Element-by-element to handle numpy row-major to numeris column-major
            for row in 0..M {
                for col in 0..N {
                    m[(row, col)] = arr[[row, col]];
                }
            }
        }
        _ => anyhow::bail!(
            "Expected {} elements for {M}x{N} matrix, got an array of shape {:?}",
            M * N,
            arr.shape()
        ),
    }
    Ok(m)
}

/// Evaluate once for a scalar or collect a batch outside the GIL. The
/// collectors choose the Python representation (list, ndarray or pair).
/// In particular, a one-element sequence always takes the batch path.
fn map_times<T, B: FromIterator<T> + Send>(
    time: &Bound<'_, PyAny>,
    eval: impl Fn(&Instant) -> Result<T> + Sync,
    single: impl FnOnce(T) -> PyResult<Py<PyAny>>,
    batch: impl FnOnce(B) -> PyResult<Py<PyAny>>,
) -> Result<Py<PyAny>> {
    let TimeInput { times, scalar } = time.to_time_input()?;
    if scalar {
        return Ok(single(eval(&times[0])?)?);
    }
    let values = time
        .py()
        .detach(|| times.iter().map(&eval).collect::<Result<B>>())?;
    Ok(batch(values)?)
}

pub fn py_f64_of_time_arr(f: fn(&Instant) -> f64, time: &Bound<'_, PyAny>) -> Result<Py<PyAny>> {
    let py = time.py();
    map_times(
        time,
        |t| Ok(f(t)),
        |x| x.into_py_any(py),
        |xs| PyArray1::from_vec(py, xs).into_py_any(py),
    )
}

/// Non-numeric results (e.g. phases and quaternions) form a Python list.
pub fn py_func_of_time_arr<'py, T: IntoPyObject<'py> + Send>(
    f: impl Fn(&Instant) -> Result<T> + Sync,
    time: &Bound<'py, PyAny>,
) -> Result<Py<PyAny>> {
    let py = time.py();
    map_times(
        time,
        f,
        |x| x.into_py_any(py),
        |xs: Vec<T>| xs.into_py_any(py),
    )
}

pub fn py_quat_from_time_arr(
    f: fn(&Instant) -> Quaternion,
    time: &Bound<'_, PyAny>,
) -> Result<Py<PyAny>> {
    py_quat_from_time_result_arr(|t| Ok(f(t)), time)
}

pub fn py_quat_from_time_result_arr(
    f: impl Fn(&Instant) -> Result<Quaternion> + Sync,
    time: &Bound<'_, PyAny>,
) -> Result<Py<PyAny>> {
    py_func_of_time_arr(|t| f(t).map(PyQuaternion), time)
}

fn xyz(v: Vector3) -> [f64; 3] {
    [v[0], v[1], v[2]]
}

pub fn py_vec3_of_time_result_arr(
    f: impl Fn(&Instant) -> Result<Vector3> + Sync,
    time: &Bound<'_, PyAny>,
) -> Result<Py<PyAny>> {
    let py = time.py();
    map_times(
        time,
        |t| f(t).map(xyz),
        |v| slice2py1d(py, &v),
        |vs| rows2py(py, vs),
    )
}

pub fn tuple_func_of_time_arr(
    f: impl Fn(&Instant) -> Result<(Vector3, Vector3)> + Sync,
    time: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let py = time.py();
    // Collect directly into separate position and velocity buffers.
    type Rows = Vec<[f64; 3]>;
    // Keep the original ndarray layout, including zero strides for empty pairs.
    let array = |rows: Rows| {
        use numpy::IntoPyArray;
        np::ndarray::Array2::from_shape_vec((rows.len(), 3), rows.into_flattened())
            .map(|a| a.into_pyarray(py))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    };
    Ok(map_times(
        time,
        |t| {
            let (p, v) =
                f(t).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            Ok((xyz(p), xyz(v)))
        },
        |(p, v)| (slice2py1d(py, &p)?, slice2py1d(py, &v)?).into_py_any(py),
        |(p, v): (Rows, Rows)| (array(p)?, array(v)?).into_py_any(py),
    )?)
}

pub fn vec2py<const N: usize>(py: Python, v: &Vector<N>) -> PyResult<Py<PyAny>> {
    slice2py1d(py, v.as_slice())
}

pub fn slice2py1d(py: Python, s: &[f64]) -> PyResult<Py<PyAny>> {
    PyArray1::from_slice(py, s).into_py_any(py)
}

/// A borrowed slice already in row-major order.
pub fn slice2py2d(py: Python, s: &[f64], rows: usize, cols: usize) -> PyResult<Py<PyAny>> {
    PyArray1::from_slice(py, s)
        .reshape([rows, cols])?
        .into_py_any(py)
}

/// Transfer owned rows without another copy, retaining width for empty arrays.
pub fn rows2py<const N: usize>(py: Python, rows: Vec<[f64; N]>) -> PyResult<Py<PyAny>> {
    let n = rows.len();
    PyArray1::from_vec(py, rows.into_flattened())
        .reshape([n, N])?
        .into_py_any(py)
}

/// numeris stores columns consecutively. NumPy reads rows consecutively.
pub fn matrix2py<const R: usize, const C: usize>(
    py: Python,
    m: &Matrix<R, C>,
) -> PyResult<Py<PyAny>> {
    slice2py2d(py, m.transpose().as_slice(), R, C)
}

/// Stack matrices along the leading axis in the same order as matrix2py.
pub fn matrices2py<const R: usize, const C: usize>(
    py: Python,
    matrices: impl ExactSizeIterator<Item = Matrix<R, C>>,
) -> PyResult<Py<PyAny>> {
    let n = matrices.len();
    let mut data = Vec::with_capacity(n * R * C);
    for m in matrices {
        data.extend_from_slice(m.transpose().as_slice());
    }
    PyArray1::from_vec(py, data)
        .reshape([n, R, C])?
        .into_py_any(py)
}

/// Extract a single `satkit::Instant` from a Python object.
///
/// Accepts the stubs' `TimeScalar`: `satkit.time`, `datetime.datetime` (a
/// naive datetime is local time, an aware one uses its own offset; see
/// `datetime_to_instant`) or `numpy.datetime64`. A list or array of times is
/// not a single time, even with one element: it raises `TypeError`, like
/// anything else that is not a time.
pub fn instant_from_pyany(obj: &Bound<'_, PyAny>) -> PyResult<Instant> {
    match obj.to_time_input()? {
        TimeInput {
            times,
            scalar: true,
        } => Ok(times[0]),
        _ => Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected a single time (satkit.time, datetime.datetime or numpy.datetime64), got {}",
            obj.get_type()
        ))),
    }
}
