use crate::pyframes::PyFrame;
use pyo3::prelude::*;
use pyo3::types::{PyDateTime, PyDict, PyList, PyString};
use pyo3::IntoPyObjectExt;
use satkit::Frame;

use crate::pyinstant::ToTimeVec;
use crate::pyomm::omm_from_pydict;
use crate::pytle::PyTLE;
use numpy::PyArray1;
use numpy::PyArrayMethods;
use satkit::sgp4 as psgp4;

use anyhow::{bail, Result};

// Thin Python wrapper around SGP4 Error
#[allow(non_camel_case_types)]
/// Error codes of SGP4 propagation, as in the error array of ``sgp4(..., errflag=True)``
///
/// That array holds plain ``int32`` codes; a member compares equal to its
/// code, so ``err == satkit.sgp4_error.success`` works elementwise, and
/// ``satkit.sgp4_error(code)`` turns one code back into a member.
///
/// Members: ``success`` (0), ``eccen`` (1: mean eccentricity at the
/// requested time is 1 or more, or below -0.001), ``mean_motion`` (2: mean
/// motion zero or negative), ``perturb_eccen`` (3: perturbed eccentricity
/// outside [0, 1]), ``semi_latus_rectum`` (4: negative), ``unused`` (5: not
/// produced), ``orbit_decay`` (6: the computed radius is less than one
/// Earth radius) and ``unsupported`` (7: the element set cannot be
/// propagated by classic SGP4 at all).
///
/// Members are hashable and immutable.
#[pyclass(
    name = "sgp4_error",
    module = "satkit",
    eq,
    eq_int,
    frozen,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PySGP4Error {
    success = psgp4::SGP4Error::SGP4Success as isize,
    eccen = psgp4::SGP4Error::SGP4ErrorEccen as isize,
    mean_motion = psgp4::SGP4Error::SGP4ErrorMeanMotion as isize,
    perturb_eccen = psgp4::SGP4Error::SGP4ErrorPerturbEccen as isize,
    semi_latus_rectum = psgp4::SGP4Error::SGP4ErrorSemiLatusRectum as isize,
    unused = psgp4::SGP4Error::SGP4ErrorUnused as isize,
    orbit_decay = psgp4::SGP4Error::SGP4ErrorOrbitDecay as isize,
    /// Only in the error array of ``sgp4(..., errflag=True)``: the element
    /// set cannot be propagated by classic SGP4 at all (an SGP4-XP set, or
    /// OMM metadata naming another theory, time system, frame or center)
    unsupported = 7,
}

#[pymethods]
impl PySGP4Error {
    // The member with integer code `code`, e.g. one element of the error
    // array of `sgp4(..., errflag=True)` (documented on the class)
    #[new]
    fn new(code: i32) -> PyResult<Self> {
        Ok(match code {
            0 => Self::success,
            1 => Self::eccen,
            2 => Self::mean_motion,
            3 => Self::perturb_eccen,
            4 => Self::semi_latus_rectum,
            5 => Self::unused,
            6 => Self::orbit_decay,
            7 => Self::unsupported,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{code} is not an sgp4_error code (0 to 7)"
                )))
            }
        })
    }

    // A member equals its integer code (`eq_int`), so it must hash like it:
    // PyO3's `hash` option hashes the Rust value instead, which would make
    // `{0: ...}[sgp4_error.success]` a KeyError although `success == 0`.
    const fn __hash__(&self) -> isize {
        *self as isize
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (&'static str, String))> {
        crate::pyutils::enum_reduce(slf.as_any(), "sgp4_error")
    }
}

/// The int → member constructor, `__hash__` and `__reduce__` for an enum
/// pyclass with `eq_int` and no other `#[pymethods]` block: `ty(value)` is
/// the member with that integer value (`ValueError` for any other), and a
/// member hashes like the integer it equals (see `PySGP4Error::__hash__`).
macro_rules! int_enum_methods {
    ($ty:ty, $path:literal, $range:literal, [$($member:ident),+ $(,)?]) => {
        #[pymethods]
        impl $ty {
            #[new]
            fn new(value: i32) -> PyResult<Self> {
                $(
                    if value == Self::$member as i32 {
                        return Ok(Self::$member);
                    }
                )+
                Err(pyo3::exceptions::PyValueError::new_err(format!(
                    concat!("{} is not an ", $path, " value (", $range, ")"),
                    value
                )))
            }

            const fn __hash__(&self) -> isize {
                *self as isize
            }

            fn __reduce__<'py>(
                slf: &Bound<'py, Self>,
            ) -> PyResult<(Bound<'py, PyAny>, (&'static str, String))> {
                crate::pyutils::enum_reduce(slf.as_any(), $path)
            }
        }
    };
}

#[allow(non_camel_case_types)]
/// Gravity constants (Earth radius, mu, J2-J4) used by SGP4 propagation
///
/// Element sets are generated with WGS-72, so ``wgs72`` (the default of
/// ``satkit.sgp4`` and ``TLE.fit_from_states``) is the one that reproduces
/// the orbit a TLE or OMM describes.
///
/// Members: ``wgs72`` (0), ``wgs72old`` (1: WGS-72 with the older,
/// lower-precision constants of the original Spacetrack Report #3 code) and
/// ``wgs84`` (2). Each compares equal to its integer value, and is hashable
/// and immutable. ``satkit.sgp4_gravconst(value)`` is the member with that
/// integer value (``ValueError`` for any other).
#[pyclass(
    name = "sgp4_gravconst",
    module = "satkit",
    eq,
    eq_int,
    frozen,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GravConst {
    wgs72 = psgp4::GravConst::WGS72 as isize,
    wgs72old = psgp4::GravConst::WGS72OLD as isize,
    wgs84 = psgp4::GravConst::WGS84 as isize,
}

int_enum_methods!(
    GravConst,
    "sgp4_gravconst",
    "0 to 2",
    [wgs72, wgs72old, wgs84]
);

impl From<GravConst> for psgp4::GravConst {
    fn from(f: GravConst) -> Self {
        match f {
            GravConst::wgs72 => Self::WGS72,
            GravConst::wgs72old => Self::WGS72OLD,
            GravConst::wgs84 => Self::WGS84,
        }
    }
}

#[allow(non_camel_case_types)]
/// Ops mode for SGP4 propagation
///
/// Selects between the two variants of Vallado's SGP4 code. They differ
/// only for deep-space element sets (period of 225 minutes or more), in how
/// the ascending node is wrapped in the lunar-solar periodic terms.
///
/// Members: ``afspc`` (0: reproduces the Air Force Space Command code that
/// generates TLEs; the default) and ``improved`` (1). Each compares equal
/// to its integer value, and is hashable and immutable.
/// ``satkit.sgp4_opsmode(value)`` is the member with that integer value
/// (``ValueError`` for any other).
#[pyclass(
    name = "sgp4_opsmode",
    module = "satkit",
    eq,
    eq_int,
    frozen,
    from_py_object
)]
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum OpsMode {
    afspc = psgp4::OpsMode::AFSPC as isize,
    improved = psgp4::OpsMode::IMPROVED as isize,
}

int_enum_methods!(OpsMode, "sgp4_opsmode", "0 or 1", [afspc, improved]);

impl From<OpsMode> for psgp4::OpsMode {
    fn from(f: OpsMode) -> Self {
        match f {
            OpsMode::afspc => Self::AFSPC,
            OpsMode::improved => Self::IMPROVED,
        }
    }
}

impl From<psgp4::SGP4Error> for PySGP4Error {
    fn from(f: psgp4::SGP4Error) -> Self {
        match f {
            psgp4::SGP4Error::SGP4Success => Self::success,
            psgp4::SGP4Error::SGP4ErrorEccen => Self::eccen,
            psgp4::SGP4Error::SGP4ErrorMeanMotion => Self::mean_motion,
            psgp4::SGP4Error::SGP4ErrorPerturbEccen => Self::perturb_eccen,
            psgp4::SGP4Error::SGP4ErrorSemiLatusRectum => Self::semi_latus_rectum,
            psgp4::SGP4Error::SGP4ErrorUnused => Self::unused,
            psgp4::SGP4Error::SGP4ErrorOrbitDecay => Self::orbit_decay,
        }
    }
}

/// Convert a Python value to an Instant. can be string, datetime, numpy.datetime64, or PyInstant
pub(crate) fn epoch_from_val(val: &Bound<'_, PyAny>) -> Result<satkit::Instant> {
    if val.is_instance_of::<crate::pyinstant::PyInstant>() {
        let instant: crate::pyinstant::PyInstant = val.extract().unwrap();
        Ok(instant.0)
    } else if val.is_instance_of::<PyString>() {
        let s: String = val.extract()?;
        // ValueError, like the other time-string parsers
        satkit::Instant::from_rfc3339(&s).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Invalid epoch string: {e}")).into()
        })
    } else if val.is_instance_of::<PyDateTime>() {
        // Exact, with the same naive-is-local convention as satkit.time
        let tm = val.cast::<PyDateTime>().map_err(PyErr::from)?;
        Ok(crate::pyinstant::datetime_to_instant(tm)?)
    } else if crate::pyinstant::is_time_scalar(val) {
        // numpy.datetime64 (a UTC label)
        Ok(val.extract::<crate::pyinstant::TimeArg>()?.0)
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "EPOCH must be a str, satkit.time, datetime.datetime or numpy.datetime64, not {}",
            val.get_type()
        ))
        .into())
    }
}

/// The time argument of `sgp4` / `TLE.fit_from_states`: a single time, or a
/// list / array of them. A value that is not a time is a `TypeError` (the
/// shared conversion reports it as `RuntimeError`).
pub(crate) fn time_input(time: &Bound<'_, PyAny>) -> PyResult<crate::pyinstant::TimeInput> {
    time.to_time_input().map_err(|e| {
        if e.is_instance_of::<pyo3::exceptions::PyRuntimeError>(time.py()) {
            pyo3::exceptions::PyTypeError::new_err(e.value(time.py()).to_string())
        } else {
            e
        }
    })
}

/// The integer error code reported, at every time, for an element set that
/// failed to initialize: its SGP4 init code, or `unsupported` when the
/// source refused it (SGP4-XP, foreign OMM metadata).
fn init_error_code(e: &psgp4::Error) -> i32 {
    match e {
        psgp4::Error::SatRecInit(code) => *code as i32,
        psgp4::Error::Source(_) => PySGP4Error::unsupported as i32,
    }
}

// Sources for the SGP4 computation, extracted with the GIL held;
// the computation itself runs below with the GIL released.
// TLE sources keep a handle to the originating Python object and
// the snapshot the copy was made from, so the cached SGP4 init state
// can be written back afterward (see `write_back_tle`).
enum Sgp4Source {
    Tle(Py<PyTLE>, Box<satkit::TLE>, Box<satkit::TLE>),
    Omm(Box<satkit::omm::OMM>),
}

/// Satellite-major buffers transferred directly to NumPy.
struct Flat {
    pos: Vec<f64>,
    vel: Vec<f64>,
    codes: Option<Vec<i32>>,
}

impl Flat {
    fn new(n: usize, errflag: bool) -> Self {
        Self {
            pos: vec![0.0; 3 * n],
            vel: vec![0.0; 3 * n],
            codes: errflag.then(|| vec![0; n]),
        }
    }

    fn rows(&mut self) -> Rows<'_> {
        Rows {
            pos: &mut self.pos,
            vel: &mut self.vel,
            codes: self.codes.as_deref_mut(),
        }
    }

    fn propagate_catalog(
        &mut self,
        sources: &mut [Sgp4Source],
        times: &[satkit::Instant],
        gc: psgp4::GravConst,
        om: psgp4::OpsMode,
    ) -> Option<(usize, psgp4::Error)> {
        use std::{sync::Mutex, thread};

        // Keep each satellite's epochs together: deep-space propagation
        // updates its cached integration state as it walks the time grid.
        let n = times.len();
        // Amortize thread startup over at least 2,048 states per worker,
        // bounding the cost when multiple Python callers run concurrently.
        const STATES_PER_WORKER: usize = 2048;
        const MAX_WORKERS: usize = 8;
        let jobs = (sources.len() * n / STATES_PER_WORKER)
            .min(sources.len())
            .min(MAX_WORKERS);
        let workers = if jobs < 2 {
            1
        } else {
            jobs.min(thread::available_parallelism().map_or(1, usize::from))
        };
        let mut rows = self.rows();
        if workers == 1 {
            return rows.run(sources, times, gc, om);
        }

        // Schedule disjoint chunks. The calling thread also drains the
        // queue, so a failed worker spawn only reduces parallelism.
        let width = sources.len().div_ceil(workers * 2);
        let queue = Mutex::new(
            sources
                .chunks_mut(width)
                .enumerate()
                .map(|(i, chunk)| (i * width, rows.take(chunk.len() * n), chunk)),
        );
        let first = Mutex::new(None);
        let worker = || loop {
            let job = queue.lock().unwrap().next();
            let Some((offset, mut output, chunk)) = job else {
                break;
            };
            if let Some((i, e)) = output.run(chunk, times, gc, om) {
                let index = offset + i;
                let mut failure = first.lock().unwrap();
                if failure
                    .as_ref()
                    .is_none_or(|&(previous, _)| index < previous)
                {
                    *failure = Some((index, e));
                }
            }
        };
        thread::scope(|scope| {
            for _ in 1..workers {
                if thread::Builder::new().spawn_scoped(scope, worker).is_err() {
                    break;
                }
            }
            worker();
        });
        first.into_inner().unwrap()
    }
}

/// Exclusive output slices for a contiguous range of satellites.
struct Rows<'a> {
    pos: &'a mut [f64],
    vel: &'a mut [f64],
    codes: Option<&'a mut [i32]>,
}

impl<'a> Rows<'a> {
    fn take(&mut self, n: usize) -> Self {
        Self {
            pos: self.pos.split_off_mut(..3 * n).unwrap(),
            vel: self.vel.split_off_mut(..3 * n).unwrap(),
            codes: self.codes.as_mut().map(|c| c.split_off_mut(..n).unwrap()),
        }
    }

    fn run(
        &mut self,
        sources: &mut [Sgp4Source],
        times: &[satkit::Instant],
        gc: psgp4::GravConst,
        om: psgp4::OpsMode,
    ) -> Option<(usize, psgp4::Error)> {
        // Finish all sources for cache writeback, reporting errors in input order.
        let mut first = None;
        for (i, src) in sources.iter_mut().enumerate() {
            let output = self.take(times.len());
            let result = match src {
                Sgp4Source::Tle(_, tle, _) => output.write(tle.as_mut(), times, gc, om),
                Sgp4Source::Omm(omm) => output.write(omm.as_mut(), times, gc, om),
            };
            if let Err(e) = result {
                first.get_or_insert((i, e));
            }
        }
        first
    }

    fn write(
        mut self,
        src: &mut impl psgp4::SGP4Source,
        times: &[satkit::Instant],
        gc: psgp4::GravConst,
        om: psgp4::OpsMode,
    ) -> psgp4::Result<()> {
        let pos = self.pos.as_chunks_mut::<3>().0;
        let vel = self.vel.as_chunks_mut::<3>().0;
        let mut i = 0;
        let result = psgp4::sgp4_full_into(src, times, gc, om, |p, v, e| {
            pos[i] = p;
            vel[i] = v;
            if let Some(codes) = &mut self.codes {
                codes[i] = e as i32;
            }
            i += 1;
        });
        if let Err(e) = result {
            let Some(codes) = self.codes else {
                return Err(e);
            };
            self.pos.fill(f64::NAN);
            self.vel.fill(f64::NAN);
            codes.fill(init_error_code(&e));
        }
        Ok(())
    }
}

fn pack_sgp4_result(
    py: Python,
    mut flat: Flat,
    times: &[satkit::Instant],
    frame: Frame,
    dims: Vec<usize>,
    edims: Vec<usize>,
) -> Result<Py<PyAny>> {
    if frame != Frame::TEME {
        py.detach(|| {
            crate::pyframetransform::transform_rows(
                Frame::TEME,
                frame,
                times,
                &mut flat.pos,
                &mut flat.vel,
                false,
            )
        })?;
    }
    let Flat { pos, vel, codes } = flat;
    // ndarray is row-major while numeris/numpy are column-major, so the
    // column-major 3×N blocks read as (N, 3) rows.
    let pos = PyArray1::from_vec(py, pos).reshape(dims.clone())?;
    let vel = PyArray1::from_vec(py, vel).reshape(dims.clone())?;
    match codes {
        None => Ok((pos, vel).into_py_any(py)?),
        Some(codes) => {
            Ok((pos, vel, PyArray1::from_vec(py, codes).reshape(edims)?).into_py_any(py)?)
        }
    }
}

/// Copy of a Python TLE's contents, taken under a short shared borrow.
///
/// `try_borrow` rather than `borrow`: a TLE that another thread is modifying
/// at this instant raises `RuntimeError` instead of panicking (a panic
/// surfaces as `PanicException`, which `except Exception` does not catch).
fn snapshot_tle(pytle: &Bound<'_, PyTLE>) -> PyResult<satkit::TLE> {
    let tle = pytle.try_borrow().map_err(|_| {
        pyo3::exceptions::PyRuntimeError::new_err(
            "TLE is being modified by another thread; retry the call",
        )
    })?;
    Ok(tle.0.clone())
}

/// Store the propagated copy of a TLE back in its Python object.
///
/// The write-back only carries the SGP4 initialisation that SGP4 caches in
/// the TLE on first use, so later calls on the same object skip
/// re-initialising; the elements themselves are unchanged. It is therefore
/// best-effort: it is skipped when another thread holds a borrow of the TLE
/// right now (`try_borrow_mut` fails), or when the TLE's elements no longer
/// equal the `snapshot` taken before SGP4 ran (another thread modified it
/// meanwhile), so a concurrent edit is never overwritten with stale elements.
/// TLE equality ignores the cache, and the cache records the elements,
/// gravity model and ops mode it was built from, so writing back a cache
/// built for other settings than a concurrent call's is harmless: SGP4 just
/// re-initializes next time.
fn write_back_tle(pytle: &Bound<'_, PyTLE>, snapshot: &satkit::TLE, propagated: satkit::TLE) {
    if let Ok(mut cur) = pytle.try_borrow_mut() {
        if cur.0 == *snapshot {
            cur.0 = propagated;
        }
    }
}

/// Run SGP4 on one TLE or OMM at `time` with the GIL released and pack the
/// result. Shared by the TLE-object and OMM-dict branches of [`sgp4`].
///
/// An element set that fails to initialize raises, unless `errflag` is set:
/// then it is NaN at every time, with its init error code.
fn sgp4_one(
    py: Python,
    src: &mut (impl psgp4::SGP4Source + Send),
    time: &Bound<'_, PyAny>,
    gravconst: psgp4::GravConst,
    opsmode: psgp4::OpsMode,
    frame: Frame,
    errflag: bool,
) -> Result<Py<PyAny>> {
    let crate::pyinstant::TimeInput {
        times: tmvec,
        scalar: time_scalar,
    } = time_input(time)?;
    let mut flat = Flat::new(tmvec.len(), errflag);
    py.detach(|| flat.rows().write(src, &tmvec, gravconst, opsmode))?;
    // (3,) for a single time; (N, 3) for a list / array of N times,
    // including N = 1. The error array is (N,) either way.
    let n = tmvec.len();
    let dims = if time_scalar { vec![3] } else { vec![n, 3] };
    pack_sgp4_result(py, flat, &tmvec, frame, dims, vec![n])
}

crate::arg_extractor!(pub(crate) gravconst_arg: GravConst, |e| {
    pyo3::exceptions::PyTypeError::new_err(format!(
        "gravconst must be a satkit.sgp4_gravconst: {e}"
    ))
});
crate::arg_extractor!(pub(crate) opsmode_arg: OpsMode, |e| {
    pyo3::exceptions::PyTypeError::new_err(format!(
        "opsmode must be a satkit.sgp4_opsmode: {e}"
    ))
});

/// SGP-4 propagator for TLE
///
/// Note:
///     Run Simplified General Perturbations (SGP)-4 propagator on Two-Line Element Set to
///     output satellite position and velocity at given time
///     in the requested frame (default TEME)
///
/// Note:
///     A detailed description is in Vallado, Crawford, Hujsak and Kelso,
///     "Revisiting Spacetrack Report #3", AIAA 2006-6753 (AIAA/AAS Astrodynamics
///     Specialist Conference, 2006).
///
/// Args:
///     tle (TLE | dict | list[TLE | dict]): element set(s) to propagate: a ``TLE`` object, an
///         OMM dictionary (see ``satkit.OMMDict``), or a list of either (or mixing both). Must
///         be a ``list``; tuples and other sequences are not accepted
///     time (time | datetime.datetime | numpy.datetime64 | list | tuple | numpy.ndarray): time(s) at
///         which to compute position and velocity: a single time, a list or tuple of times, a 1-D
///         numpy object array of times or a 1-D ``datetime64`` array.
///         A naive ``datetime`` is local time, not UTC (see ``time.from_datetime``); a
///         ``numpy.datetime64`` is UTC
///
/// Keyword Args:
///     gravconst (satkit.sgp4_gravconst): gravity constant to use.  Default is sgp4_gravconst.wgs72
///     opsmode (satkit.sgp4_opsmode): sgp4_opsmode.afspc (Air Force Space Command) or sgp4_opsmode.improved.  Default is sgp4_opsmode.afspc
///     frame (satkit.frame): Output frame, default TEME. Uses transform_state
///         for Earth frames including GCRF and ITRF, with the velocity correction.
///         Orbit-dependent frames raise ValueError.
///     errflag (bool): whether or not to output error conditions for each TLE and time output.  Default is False
///
/// Returns:
///     tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: position and velocity in
///     **meters** and **meters/second**, respectively, in the requested frame at each of the
///     "Ntime" input times and each of the "Ntle" tles. Shape is (3,) for a single TLE and
///     single time, (Ntime, 3) for a single TLE and multiple times, (Ntle, 3) for a list of
///     TLEs and a single time, and (Ntle, Ntime, 3) for a list of TLEs and multiple times.
///     A list keeps its axis even with one element ("list in, list out"):
///     ``sgp4([tle], t)`` is (1, 3) and ``sgp4([tle], [t])`` is (1, 1, 3).
///     Empty lists give empty arrays of the matching shape, e.g.
///     ``sgp4(tle, [])`` is (0, 3) and ``sgp4([tle], [])`` is (1, 0, 3).
///     If errflag is True, a third element is returned: an ``int32`` numpy
///     array of error codes, one per TLE and time — shape ``(1,)`` for a single
///     TLE and time, ``(Ntime,)``, ``(Ntle,)`` or ``(Ntle, Ntime)`` otherwise.
///     ``0`` is success. The codes are the integer values of
///     ``sgp4_error``, so comparing against the enum works
///     elementwise: ``err == satkit.sgp4_error.success`` is a boolean array.
///
/// Raises:
///     TypeError: if ``tle`` is not a ``TLE``, a dict or a list of them, ``time`` is not a
///         time or a list / array of times, or ``gravconst`` / ``opsmode`` is not a member
///         of its enum
///     ValueError: if an OMM dictionary lacks a required key or holds a value that cannot
///         be read
///     RuntimeError: with ``errflag`` False, if an element set cannot be initialized (see
///         "Errors" below)
///
/// Note:
///     OMM dictionaries: any dict with the CCSDS keys ``EPOCH``, ``MEAN_MOTION``,
///     ``ECCENTRICITY``, ``INCLINATION``, ``RA_OF_ASC_NODE``, ``ARG_OF_PERICENTER`` and
///     ``MEAN_ANOMALY`` (plus optional ``BSTAR``, ``MEAN_MOTION_DOT``, ``MEAN_MOTION_DDOT``)
///     is accepted, whether it came from ``omm_from_url`` / ``omm_from_file`` /
///     ``omm_from_text``, from ``json.load`` on a CelesTrak or Space-Track response (numbers
///     may be strings), or from ``xmltodict.parse`` on the XML form: the whole result (root
///     key ``omm``, or ``ndm`` holding one ``omm``) or any node below it. ``EPOCH`` may be
///     an RFC 3339 string, a CCSDS day-of-year string, a ``satkit.time``, a ``datetime``
///     (naive = local time) or a ``numpy.datetime64`` (UTC). Other keys are ignored, except
///     that ``MEAN_ELEMENT_THEORY`` must be ``SGP4``, ``TIME_SYSTEM`` must be ``UTC``,
///     ``REF_FRAME`` must be ``TEME``, ``CENTER_NAME`` must be ``EARTH`` and
///     ``EPHEMERIS_TYPE`` must not be 4 (SGP4-XP) when present.
///
/// Note:
///     Errors are reported per element set and per time, in two ways:
///
///     - A time at which propagation fails (e.g. the orbit has decayed by then) never
///       raises, with or without ``errflag``: its position and velocity rows are NaN,
///       and with ``errflag`` True its code is in the error array. Without ``errflag``,
///       check the output for NaN.
///     - An element set that cannot be initialized at all (e.g. zero mean motion or an
///       eccentricity out of range at epoch, an SGP4-XP set, or OMM metadata SGP4
///       cannot use) raises ``RuntimeError`` when ``errflag`` is False; for a list, the
///       message names its index (``element set 1 of the list: ...``) and nothing is
///       returned for the others. With ``errflag`` True it does not raise: its rows
///       are NaN at every time and every time carries its init code
///       (``sgp4_error.unsupported`` for an SGP4-XP set or OMM metadata SGP4 cannot
///       use), so one bad element set does not fail a list.
///
/// Note:
///     Leap seconds: the time since epoch is the physical (SI) time elapsed. Across a
///     leap second this is one second more than the difference of the UTC labels that
///     Vallado's reference code and python-sgp4 use, so satkit differs from them by 1 s
///     of along-track motion (~7.6 km at LEO) per leap second between epoch and time.
///     This is deliberate: the satellite really flies 86,401 s over such a day, and the
///     SGP4 mean motion is per SI day.
///
/// Note:
///     TEME ("True Equator Mean Equinox") has the true equator and the mean equinox of
///     date, i.e. of each output time (not of the TLE epoch). Rotate to GCRF with
///     ``frametransform.rotation(frame.TEME, frame.GCRF, time)``.
///
/// Note:
///     Units: the canonical Vallado SGP4 implementation (and most other SGP4 libraries)
///     return position in kilometers and velocity in kilometers/second. satkit converts
///     these to meters and meters/second so that SGP4 output is consistent with every
///     other position and velocity in the library.
///
///
/// Example:
///
///
/// >>> import numpy as np
/// >>> import satkit
/// >>>
/// >>> lines = [
/// >>>     "0 INTELSAT 902",
/// >>>     "1 26900U 01039A   06106.74503247  .00000045  00000-0  10000-3 0  8290",
/// >>>     "2 26900   0.0164 266.5378 0003319  86.1794 182.2590  1.00273847 16981",
/// >>> ]
/// >>>
/// >>> tle = satkit.TLE.from_lines(lines)[0]  # from_lines always returns a list
/// >>> tm = tle.epoch
/// >>>
/// >>> # Compute TEME position & velocity at epoch
/// >>> pteme, vteme = satkit.sgp4(tle, tm)
/// >>>
/// >>> # Rotate to ITRF frame; the velocity also loses the Earth-rotation term
/// >>> q = satkit.frametransform.qteme2itrf(tm)
/// >>> pitrf = q * pteme
/// >>> vitrf = q * vteme - np.cross(np.array([0, 0, satkit.consts.omega_earth]), pitrf)
/// >>>
/// >>> # convert to ITRF coordinate object
/// >>> coord = satkit.itrfcoord(pitrf)
/// >>>
/// >>> # Print ITRF coordinate object location
/// >>> print(coord)
/// ITRFCoord(lat:  -0.0362 deg, lon:  62.0172 deg, hae: 35799.52 km)
#[pyfunction]
#[pyo3(signature=(tle, time, *, gravconst=GravConst::wgs72, opsmode=OpsMode::afspc, errflag=false, frame=PyFrame::TEME))]
pub fn sgp4(
    tle: &Bound<'_, PyAny>,
    time: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = gravconst_arg)] gravconst: GravConst,
    #[pyo3(from_py_with = opsmode_arg)] opsmode: OpsMode,
    errflag: bool,
    frame: PyFrame,
) -> Result<Py<PyAny>> {
    let py = tle.py();
    let frame = Frame::from(frame);
    if crate::pyframetransform::is_orbit_frame(frame) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "sgp4 requires a time-dependent Earth frame, not an orbital frame",
        )
        .into());
    }
    if frame != Frame::TEME {
        satkit::frametransform::ierstable::preload()?;
    }
    let gravconst: psgp4::GravConst = gravconst.into();
    let opsmode: psgp4::OpsMode = opsmode.into();

    // Handle input as TLE
    if let Ok(pytle) = tle.cast::<PyTLE>() {
        // No borrow of the Python object is held while the GIL is released,
        // so other threads can read, modify or propagate the same TLE
        // meanwhile; SGP4 runs on a clone.
        let snapshot = snapshot_tle(pytle)?;
        let mut rtle = snapshot.clone();
        let out = sgp4_one(py, &mut rtle, time, gravconst, opsmode, frame, errflag);
        write_back_tle(pytle, &snapshot, rtle);
        out
    }
    // Handle input as dict
    else if let Ok(dict) = tle.cast::<PyDict>() {
        let mut omm = omm_from_pydict(dict)?;
        sgp4_one(py, &mut omm, time, gravconst, opsmode, frame, errflag)
    } else if tle.is_instance_of::<PyList>() {
        let plist = tle.cast::<PyList>().unwrap();
        let crate::pyinstant::TimeInput {
            times: tmarray,
            scalar: time_scalar,
        } = time_input(time)?;

        let mut sources: Vec<Sgp4Source> = plist
            .iter()
            .enumerate()
            .map(|(i, item)| -> PyResult<Sgp4Source> {
                if let Ok(pytle) = item.cast::<PyTLE>() {
                    let snapshot = Box::new(snapshot_tle(pytle)?);
                    let rtle = snapshot.clone();
                    Ok(Sgp4Source::Tle(pytle.clone().unbind(), rtle, snapshot))
                } else if let Ok(dict) = item.cast::<PyDict>() {
                    Ok(Sgp4Source::Omm(Box::new(omm_from_pydict(dict)?)))
                } else {
                    Err(pyo3::exceptions::PyTypeError::new_err(format!(
                        "element {i} of the list must be a TLE or an OMM dict, not {}",
                        item.get_type()
                    )))
                }
            })
            .collect::<PyResult<Vec<_>>>()?;

        let ntimes = tmarray.len();
        let ntles = sources.len();
        let mut flat = Flat::new(ntles * ntimes, errflag);
        let failure =
            py.detach(|| flat.propagate_catalog(&mut sources, &tmarray, gravconst, opsmode));

        for src in sources {
            if let Sgp4Source::Tle(pytle, rtle, snapshot) = src {
                write_back_tle(pytle.bind(py), &snapshot, *rtle);
            }
        }

        if let Some((i, e)) = failure {
            bail!("element set {i} of the list: {e}");
        }

        let (dims, edims) = if time_scalar {
            (vec![ntles, 3], vec![ntles])
        } else {
            (vec![ntles, ntimes, 3], vec![ntles, ntimes])
        };
        pack_sgp4_result(py, flat, &tmarray, frame, dims, edims)
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "tle must be a TLE, an OMM dict or a list of them, not {}",
            tle.get_type()
        ))
        .into())
    }
}
