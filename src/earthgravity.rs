#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
mod scalar;
mod small;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86_64;

#[cfg(all(test, target_arch = "x86_64"))]
mod propagation_trial;

use crate::utils::{datadir, diag, download_if_not_exist};
use std::num::{ParseFloatError, ParseIntError};
use thiserror::Error;

/// Errors produced by the [`earthgravity`](crate::earthgravity) module.
#[derive(Debug, Error)]
pub enum Error {
    /// The header of the gravity model file did not declare a non-zero
    /// `max_degree`.
    #[error("Invalid file; did not find max degree")]
    MissingMaxDegree,

    /// A coefficient line had fewer than the required `n m C [S]` fields.
    #[error("Invalid line: {0}")]
    InvalidLine(String),

    /// Failed to open the gravity model file.
    #[error("Failed to open gravity model file: {0}")]
    OpenFailed(#[source] std::io::Error),

    /// No longer returned: [`Gravity::from_bytes`] decodes non-UTF-8 bytes
    /// (some ICGEM headers are Latin-1) lossily, since only the ASCII header
    /// keywords and coefficient rows are read. Retained so the variant set
    /// stays stable.
    #[error("gravity-model byte buffer is not valid UTF-8: {0}")]
    Utf8(#[from] std::str::Utf8Error),

    /// Returned by [`init_from_bytes`] / [`init_from_path`] when the gravity
    /// singleton for the requested [`GravityModel`] has already been
    /// initialized.
    #[error("gravity singleton for {0} is already initialized")]
    AlreadyInitialized(GravityModel),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    ParseFloat(#[from] ParseFloatError),

    #[error(transparent)]
    ParseInt(#[from] ParseIntError),

    #[error(transparent)]
    Datadir(#[from] crate::utils::datadir::Error),

    #[error(transparent)]
    Download(#[from] crate::utils::download::Error),
}

/// Convenient type alias used throughout the `earthgravity` module.
pub type Result<T> = std::result::Result<T, Error>;

use crate::mathtypes::*;
type CoeffTable = DMatrix<f64>;

/// Legendre recursion workspace, including two extra degrees for partials.
const MAX_COEFF_DIM: usize = MAX_GRAVITY_DEGREE as usize + 4;

/// Highest spherical-harmonic degree (and order) the evaluator supports.
///
/// The evaluator stores coefficients through degree 70. Higher requests are
/// rejected by [`PropSettings::set_gravity`](crate::orbitprop::PropSettings::set_gravity)
/// and at [`propagate`](crate::orbitprop::propagate) entry rather than
/// silently clamped. The compiled-in models are truncated to exactly this
/// degree, so they give the same results as the full files. (EGM96 itself is
/// defined to degree 360 and EGM2008 to 2190.)
pub const MAX_GRAVITY_DEGREE: u16 = 70;

use std::sync::OnceLock;

/// Parse a number that may use a Fortran `D` exponent (`1.0d0`,
/// `0.3986004415D+15`), as EGM2008 and the GGM05 files do.
fn parse_f64(tok: &str) -> std::result::Result<f64, ParseFloatError> {
    tok.parse::<f64>().or_else(|e| {
        if tok.contains(['d', 'D']) {
            tok.replace(['d', 'D'], "e").parse::<f64>()
        } else {
            Err(e)
        }
    })
}

///
/// Gravity model enumeration
///
/// For details of models, see:
/// <http://icgem.gfz-potsdam.de/tom_longtime>
///
/// EGM96, EGM2008, JGM2 and JGM3 are compiled into the library (truncated
/// to degree 70, the evaluator's cap) and need no data
/// directory or network. ITU_GRACE16 is fetched on first use through the
/// SHA-256-verified data manifest (its licence is CC BY 4.0, so it is not
/// redistributed inside the library); see [`ensure_loaded`].
///
/// Each model's tide system (see [`TideSystem`]) is recorded on load and the
/// propagator's solid-tide correction accounts for it, so any model can be
/// combined with any [`TideModel`](crate::orbitprop::TideModel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum GravityModel {
    /// Joint Gravity Model 3 (Tapley et al. 1996). Zero-tide. Compiled in.
    JGM3,
    /// Joint Gravity Model 2 (Nerem et al. 1994). Tide-free. Compiled in.
    JGM2,
    /// Earth Gravitational Model 1996 (Lemoine et al. 1998). Tide-free.
    /// Compiled in. (The orbit propagator's default is [`EGM2008`](Self::EGM2008).)
    EGM96,
    /// ITU_GRACE16 (Akyilmaz et al. 2016), a GRACE-only satellite solution.
    /// Zero-tide. Downloaded on first use (CC BY 4.0).
    ITUGrace16,
    /// Earth Gravitational Model 2008 (Pavlis et al. 2012). Tide-free.
    /// Compiled in. The default for the orbit propagator.
    EGM2008,
}

impl std::fmt::Display for GravityModel {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::JGM3 => write!(f, "JGM3"),
            Self::JGM2 => write!(f, "JGM2"),
            Self::EGM96 => write!(f, "EGM96"),
            Self::ITUGrace16 => write!(f, "ITU_GRACE16"),
            Self::EGM2008 => write!(f, "EGM2008"),
        }
    }
}

impl GravityModel {
    /// Get the singleton Gravity instance for this model.
    ///
    /// # Panics
    ///
    /// Panics if the model's coefficient file cannot be loaded (for
    /// ITU_GRACE16: cannot be downloaded, e.g. offline). Call
    /// [`ensure_loaded`] first to get a typed error instead.
    pub fn get(&self) -> &'static Gravity {
        ensure_loaded(*self).unwrap_or_else(|e| {
            let fname = default_filename(*self);
            panic!(
                "Failed to load Earth gravity model {self:?} from \"{fname}\": {e}. \
                 Ensure the data files are present (set the SATKIT_DATA environment \
                 variable to your data directory, or run \
                 satkit::utils::update_datafiles to download them)."
            )
        })
    }
}

/// Permanent-tide convention of a gravity model's C̄20 coefficient
/// (IERS Conventions 2010, §6.2.2 and §1.1).
///
/// The Sun and Moon raise a *permanent* deformation of the Earth whose
/// contribution to C̄20 is A₀H₀k₂₀ ≈ −4.2×10⁻⁹. A **zero-tide** model keeps
/// that deformation in its coefficients (what a satellite actually senses);
/// a **tide-free** model has it removed with a conventional k₂₀. A
/// **mean-tide** model additionally keeps the direct tidal potential of
/// the bodies (A₀H₀ ≈ −1.4×10⁻⁸); it is a geoid convention and is not used
/// for orbit propagation, where the third-body force already supplies the
/// direct potential.
///
/// The IERS Step 1 solid-tide correction
/// ([`TideModel::SolidStep1`](crate::orbitprop::TideModel::SolidStep1))
/// includes the permanent tide, so it is only complete on a tide-free
/// model; for a zero-tide (or mean-tide) model the propagator removes the
/// permanent part from the correction
/// ([`tides::remove_permanent_tide`](crate::orbitprop::tides::remove_permanent_tide))
/// instead of double-counting it. The coefficients themselves are never
/// modified, so with tides off every model propagates exactly as published.
///
/// Read from the ICGEM `tide_system` header when present and recognised;
/// otherwise classified from the C̄20 value (see
/// [`TideSystem::classify_c20`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TideSystem {
    /// Permanent tide removed from C̄20 (ICGEM `tide_free`).
    TideFree,
    /// Permanent deformation retained in C̄20 (ICGEM `zero_tide`).
    ZeroTide,
    /// Permanent deformation and direct permanent potential retained
    /// (ICGEM `mean_tide`). Not appropriate for orbit propagation.
    MeanTide,
    /// No recognised header and a C̄20 that is not Earth-like (a custom or
    /// non-Earth model): treated as tide-free, i.e. the tide correction is
    /// applied as published.
    Unknown,
}

impl std::fmt::Display for TideSystem {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Self::TideFree => "tide_free",
            Self::ZeroTide => "zero_tide",
            Self::MeanTide => "mean_tide",
            Self::Unknown => "unknown",
        })
    }
}

/// Fully-normalized C̄20 midway between the tide-free value of EGM96
/// (−4.84165372×10⁻⁴) and the zero-tide value of JGM3 / ITU_GRACE16
/// (−4.84169548×10⁻⁴): the two conventions differ by the permanent tide,
/// ≈4.2×10⁻⁹, so a headerless Earth model is classified by which side of
/// this it falls on.
const C20_TIDE_SYSTEM_THRESHOLD: f64 = -4.841675e-4;
/// Half-width of the C̄20 band accepted as "Earth-like" for classification.
/// Earth models agree to ~5×10⁻⁹; anything further off is a different body
/// or a synthetic test model.
const C20_EARTH_TOLERANCE: f64 = 1.0e-7;

impl TideSystem {
    /// Parse the value of an ICGEM `tide_system` header line. Accepts the
    /// documented `tide_free` / `zero_tide` / `mean_tide` and the
    /// space- or hyphen-separated spellings some files use (ITU_GRACE16
    /// writes `zero tide`). Anything else is [`Unknown`](Self::Unknown).
    pub fn from_header(value: &str) -> Self {
        let norm: String = value
            .trim()
            .to_ascii_lowercase()
            .chars()
            .map(|c| {
                if c == '-' || c.is_whitespace() {
                    '_'
                } else {
                    c
                }
            })
            .collect();
        // Collapse runs of separators ("zero  tide" → "zero_tide").
        let norm = norm
            .split('_')
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("_");
        match norm.as_str() {
            "tide_free" | "tidefree" => Self::TideFree,
            "zero_tide" | "zerotide" => Self::ZeroTide,
            "mean_tide" | "meantide" => Self::MeanTide,
            _ => Self::Unknown,
        }
    }

    /// Classify a model without a `tide_system` header from its
    /// fully-normalized C̄20. Returns [`Unknown`](Self::Unknown) when the
    /// value is not within 1×10⁻⁷ of Earth's.
    pub fn classify_c20(c20_normalized: f64) -> Self {
        if !c20_normalized.is_finite()
            || (c20_normalized - C20_TIDE_SYSTEM_THRESHOLD).abs() > C20_EARTH_TOLERANCE
        {
            Self::Unknown
        } else if c20_normalized < C20_TIDE_SYSTEM_THRESHOLD {
            Self::ZeroTide
        } else {
            Self::TideFree
        }
    }

    /// `true` if the model's C̄20 already contains the permanent tidal
    /// deformation, so a solid-tide correction that includes the permanent
    /// tide must have that part removed.
    pub const fn includes_permanent_tide(self) -> bool {
        matches!(self, Self::ZeroTide | Self::MeanTide)
    }
}

// Module-scope singletons. Moved out of their respective accessor
// functions so [`init_from_bytes`] / [`init_from_path`] can populate them
// before any caller triggers the lazy default load.
static JGM3_INSTANCE: OnceLock<Gravity> = OnceLock::new();
static JGM2_INSTANCE: OnceLock<Gravity> = OnceLock::new();
static EGM96_INSTANCE: OnceLock<Gravity> = OnceLock::new();
static ITU_GRACE16_INSTANCE: OnceLock<Gravity> = OnceLock::new();
static EGM2008_INSTANCE: OnceLock<Gravity> = OnceLock::new();

fn instance_for(model: GravityModel) -> &'static OnceLock<Gravity> {
    match model {
        GravityModel::JGM3 => &JGM3_INSTANCE,
        GravityModel::JGM2 => &JGM2_INSTANCE,
        GravityModel::EGM96 => &EGM96_INSTANCE,
        GravityModel::ITUGrace16 => &ITU_GRACE16_INSTANCE,
        GravityModel::EGM2008 => &EGM2008_INSTANCE,
    }
}

/// Default `.gfc` filename for the given model (used by the lazy
/// default-resolver to find the file under [`datadir`]).
const fn default_filename(model: GravityModel) -> &'static str {
    match model {
        GravityModel::JGM3 => "JGM3.gfc",
        GravityModel::JGM2 => "JGM2.gfc",
        GravityModel::EGM96 => "EGM96.gfc",
        GravityModel::ITUGrace16 => "ITU_GRACE16.gfc",
        GravityModel::EGM2008 => "EGM2008.gfc",
    }
}

/// Load the singleton for `model` if it is not loaded yet, returning a
/// typed error instead of panicking when its coefficient file is
/// unavailable.
///
/// The compiled-in models (EGM96, EGM2008, JGM2, JGM3) always succeed.
/// ITU_GRACE16 is fetched into the data directory on first use, so this
/// fails with a [`download`](crate::utils::download::Error) error when
/// offline (`SATKIT_OFFLINE=1`, a build without the `download` feature, or
/// no network) and no copy is present in a data search directory.
///
/// [`propagate`](crate::orbitprop::propagate) calls this on entry, and the
/// Python `gravity()` functions before evaluating; [`GravityModel::get`]
/// and the module-level [`accel`] panic with the same message instead.
pub fn ensure_loaded(model: GravityModel) -> Result<&'static Gravity> {
    let lock = instance_for(model);
    if let Some(g) = lock.get() {
        return Ok(g);
    }
    let gravity = Gravity::from_file(default_filename(model))?;
    // Two threads may both load; the first `set` wins and the other copy is
    // dropped — both parsed the same bytes.
    Ok(lock.get_or_init(|| gravity))
}

/// `true` if the singleton for `model` has been loaded (by any of
/// [`ensure_loaded`], [`GravityModel::get`], [`init_from_bytes`] or
/// [`init_from_path`]).
pub fn is_loaded(model: GravityModel) -> bool {
    instance_for(model).get().is_some()
}

///
/// Singleton for JGM3 gravity model
///
pub fn jgm3() -> &'static Gravity {
    GravityModel::JGM3.get()
}

///
/// Singleton for JGM2 gravity model
///
pub fn jgm2() -> &'static Gravity {
    GravityModel::JGM2.get()
}

///
/// Singleton for EGM96 gravity model
///
pub fn egm96() -> &'static Gravity {
    GravityModel::EGM96.get()
}

///
/// Singleton for ITU GRACE16 gravity model
///
/// Downloaded on first use; see [`ensure_loaded`] for the failure mode.
pub fn itu_grace16() -> &'static Gravity {
    GravityModel::ITUGrace16.get()
}

///
/// Singleton for EGM2008 gravity model
///
pub fn egm2008() -> &'static Gravity {
    GravityModel::EGM2008.get()
}

/// Initialize the gravity-model singleton for `model` from an in-memory
/// byte buffer.
///
/// The bytes must be a valid ICGEM `.gfc` text file (UTF-8).
///
/// Must be called *before* any acceleration / coefficient query for this
/// model, otherwise the lazy default-resolver init has already won and
/// this returns [`Error::AlreadyInitialized`].
pub fn init_from_bytes(model: GravityModel, bytes: &[u8]) -> Result<()> {
    let gravity = Gravity::from_bytes(bytes)?;
    instance_for(model)
        .set(gravity)
        .map_err(|_| Error::AlreadyInitialized(model))
}

/// Initialize the gravity-model singleton for `model` from a file at `path`.
///
/// Same semantics as [`init_from_bytes`]; see that function for details.
pub fn init_from_path(model: GravityModel, path: &std::path::Path) -> Result<()> {
    let gravity = Gravity::from_path(path)?;
    instance_for(model)
        .set(gravity)
        .map_err(|_| Error::AlreadyInitialized(model))
}

///
/// Return acceleration due to Earth gravity at the input position. The
/// acceleration does not include the centrifugal force, and is output
/// in m/s^2 in the International Terrestrial Reference Frame (ITRF)
///
/// # Arguments
///
/// * `pos` - 3-vector representing ITRF position in meters
///
/// * `degree` - The maximum degree of the gravity model to use.
///   Maximum is 70 ([`MAX_GRAVITY_DEGREE`]); a larger degree is evaluated
///   at 70 (the propagator rejects it instead).
///
/// * `order` - The maximum order of the gravity model to use.
///   Should be ≤ `degree`; a larger order is clamped silently to `degree`
///   (no error; the Python `satkit.gravity` raises `ValueError` instead).
///
/// * `model` - The gravity model to use, of type "GravityModel"
///
/// # References
///
/// * For details of models, see: <http://icgem.gfz-potsdam.de/tom_longtime>
///
/// * For details of calculation, see Chapter 3.2 of:
///   "Satellite Orbits: Models, Methods, Applications",
///   O. Montenbruck and E. Gill, Springer, 2000
///   (<https://doi.org/10.1007/978-3-642-58351-3>).
///
pub fn accel(pos_itrf: &Vector3, degree: usize, order: usize, model: GravityModel) -> Vector3 {
    model.get().accel(pos_itrf, degree, order)
}

///
/// Return acceleration due to Earth gravity at the input position, as
/// well as acceleration partials with respect to ITRF position, i.e.
/// d a / dr
///
/// The acceleration does not include the centrifugal force, and is output
/// in m/s^2 in the International Terrestrial Reference Frame (ITRF)
///
/// # Arguments
///
/// * `pos` - 3-vector representing ITRF position in meters
///
/// * `degree` - The maximum degree of the gravity model to use.
///   Maximum is 70 ([`MAX_GRAVITY_DEGREE`]); a larger degree is evaluated
///   at 70 (the propagator rejects it instead).
///
/// * `order` - The maximum order of the gravity model to use.
///   Should be ≤ `degree`; a larger order is clamped silently to `degree`
///   (no error; the Python `satkit.gravity` raises `ValueError` instead).
///
/// * `model` - The gravity model to use, of type "GravityModel"
///
/// # References
///
/// * For details of models, see: <http://icgem.gfz-potsdam.de/tom_longtime>
///
/// * For details of calculation, see Chapter 3.2 of:
///   "Satellite Orbits: Models, Methods, Applications",
///   O. Montenbruck and E. Gill, Springer, 2000
///   (<https://doi.org/10.1007/978-3-642-58351-3>).
///
pub fn accel_and_partials(
    pos_itrf: &Vector3,
    degree: usize,
    order: usize,
    model: GravityModel,
) -> (Vector3, Matrix3) {
    model.get().accel_and_partials(pos_itrf, degree, order)
}

/// Spherical harmonic model loaded from ICGEM data. Use
/// [`Gravity::coefficient`] to read individual unnormalized harmonics.
#[derive(Debug, Clone)]
pub struct Gravity {
    pub name: String,
    pub gravity_constant: f64,
    pub radius: f64,
    /// Degree declared in the file header. Evaluation is capped at [`MAX_GRAVITY_DEGREE`].
    pub max_degree: usize,
    /// Permanent-tide convention of the coefficients, from the file's
    /// `tide_system` header or classified from C̄20 (see [`TideSystem`]).
    pub tide_system: TideSystem,
    // Independent, unpacked input for the reference evaluator in unit tests.
    #[cfg(test)]
    coeffs: CoeffTable,
    // Bounds come from the packed tables, never the public file metadata.
    degree_limit: usize,
    /// C_{n,m} packed by sub-diagonal `k = n - m` (row `k` holds `m = 0..table_dim - k`).
    c_diag: Vec<f64>,
    /// S_{n,m} packed by sub-diagonal `k = n - m` (row `k` holds `m = 0..table_dim - k`; `m = 0` is 0).
    s_diag: Vec<f64>,
    /// Starting index of sub-diagonal `k` in `c_diag` and `s_diag`.
    diag_offsets: [usize; MAX_COEFF_DIM],
    /// Inline C_{n,m} for small degrees (`k + m <= SMALL_MAX_DEG`), indexed as `[k][m]`.
    c_low: [[f64; SMALL_DIM]; SMALL_DIM],
    /// Inline S_{n,m} for small degrees (`k + m <= SMALL_MAX_DEG`), indexed as `[k][m]`.
    s_low: [[f64; SMALL_DIM]; SMALL_DIM],
}

// Largest degree handled by the small fixed-size specialization.
// The general scalar ring has noticeable setup cost for intermediate
// degrees on Apple Silicon. Keep the AVX2 crossover unchanged.
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
const SMALL_MAX_DEG: usize = 12;
#[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
const SMALL_MAX_DEG: usize = 6;
const SMALL_DIM: usize = SMALL_MAX_DEG + 1;

// The portable implementation stays available for direct parity tests.
const USE_NEON: bool = cfg!(all(target_arch = "aarch64", target_feature = "neon"));

/// Precomputed `1.0 / k` for `k = 0..MAX_COEFF_DIM` (`INV_K[0] = 0.0`).
const INV_K: [f64; MAX_COEFF_DIM] = {
    let mut t = [0.0; MAX_COEFF_DIM];
    let mut k = 1;
    while k < MAX_COEFF_DIM {
        t[k] = 1.0 / (k as f64);
        k += 1;
    }
    t
};

impl Gravity {
    /// Unnormalized cosine and sine coefficients (C, S) for a degree and
    /// order. The sine coefficient is zero at order zero. Missing terms
    /// within the stored triangle are zero. Returns `None` outside it.
    pub fn coefficient(&self, degree: usize, order: usize) -> Option<(f64, f64)> {
        if degree > self.degree_limit || order > degree {
            return None;
        }
        let i = self.diag_offsets[degree - order] + order;
        Some((self.c_diag[i], self.s_diag[i]))
    }

    /// Acceleration due to Earth gravity at ITRF position `pos` (meters),
    /// in m/s^2 in ITRF, without the centrifugal term.
    ///
    /// # Arguments
    ///
    /// * `pos` - ITRF position, meters
    /// * `degree` - Maximum degree. Clamped silently to `[1, D]`, where `D`
    ///   is the highest degree held by this model (70 for the built-in
    ///   models)
    /// * `order` - Maximum order. An order above the (clamped) degree is
    ///   **clamped silently** to the degree: no error is returned. The
    ///   Python bindings (`satkit.gravity`) raise `ValueError` for
    ///   `order > degree` instead
    pub fn accel(&self, pos: &Vector3, degree: usize, order: usize) -> Vector3 {
        let degree = degree.clamp(1, self.degree_limit);
        let max_order = order.min(degree);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                if degree > SMALL_MAX_DEG && max_order >= 6 {
                    #[cfg(test)]
                    // SAFETY: both target features checked above.
                    unsafe {
                        match propagation_trial::KERNEL.get() {
                            propagation_trial::Kernel::Ordered => {
                                return self.accel_avx2_fma::<true>(pos, degree, max_order)
                            }
                            propagation_trial::Kernel::Portable => {
                                return self.accel_scalar_avx2_fma(pos, degree, max_order)
                            }
                            propagation_trial::Kernel::Current => {}
                        }
                    }

                    // SAFETY: both `avx2` and `fma` were detected on this CPU.
                    return unsafe { self.accel_avx2_fma::<false>(pos, degree, max_order) };
                }
                // SAFETY: both `avx2` and `fma` were detected on this CPU.
                return unsafe { self.accel_scalar_avx2_fma(pos, degree, max_order) };
            }
            if std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: the `fma` feature was detected on this CPU.
                return unsafe { self.accel_fma(pos, degree, max_order) };
            }
        }
        self.accel_dispatch::<USE_NEON>(pos, degree, max_order)
    }

    /// Acceleration (as [`Gravity::accel`]) and its partial derivatives with
    /// respect to ITRF position, d a / d r.
    ///
    /// `degree` and `order` are clamped silently exactly as in
    /// [`Gravity::accel`]: an order above the degree is evaluated at the
    /// degree, with no error.
    pub fn accel_and_partials(
        &self,
        pos: &Vector3,
        degree: usize,
        order: usize,
    ) -> (Vector3, Matrix3) {
        let degree = degree.clamp(1, self.degree_limit);
        let max_order = order.min(degree);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                if degree > SMALL_MAX_DEG && max_order >= 6 {
                    #[cfg(test)]
                    // SAFETY: both target features checked above.
                    unsafe {
                        match propagation_trial::KERNEL.get() {
                            propagation_trial::Kernel::Ordered => {
                                return self
                                    .accel_and_partials_avx2_fma::<true>(pos, degree, max_order)
                            }
                            propagation_trial::Kernel::Portable => {
                                return self
                                    .accel_and_partials_scalar_avx2_fma(pos, degree, max_order)
                            }
                            propagation_trial::Kernel::Current => {}
                        }
                    }

                    // SAFETY: both `avx2` and `fma` were detected on this CPU.
                    return unsafe {
                        self.accel_and_partials_avx2_fma::<false>(pos, degree, max_order)
                    };
                }
                // SAFETY: both `avx2` and `fma` were detected on this CPU.
                return unsafe { self.accel_and_partials_scalar_avx2_fma(pos, degree, max_order) };
            }
            if std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: the `fma` feature was detected on this CPU.
                return unsafe { self.accel_and_partials_fma(pos, degree, max_order) };
            }
        }
        self.accel_and_partials_dispatch::<USE_NEON>(pos, degree, max_order)
    }

    #[inline(always)]
    fn accel_dispatch<const NEON: bool>(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> Vector3 {
        match degree {
            1 => self.accel_fixed::<1, 3>(pos, max_order),
            2 => self.accel_fixed::<2, 4>(pos, max_order),
            3 => self.accel_fixed::<3, 5>(pos, max_order),
            4 => self.accel_fixed::<4, 6>(pos, max_order),
            5 => self.accel_fixed::<5, 7>(pos, max_order),
            6 => self.accel_fixed::<6, 8>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            7 => self.accel_fixed::<7, 9>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            8 => self.accel_fixed::<8, 10>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            9 => self.accel_fixed::<9, 11>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            10 => self.accel_fixed::<10, 12>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            11 => self.accel_fixed::<11, 13>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            12 => self.accel_fixed::<12, 14>(pos, max_order),
            _ if max_order <= 5 => self.accel_ring::<8, NEON>(pos, degree, max_order),
            _ => self.accel_ring::<MAX_COEFF_DIM, NEON>(pos, degree, max_order),
        }
    }

    #[inline(always)]
    fn accel_and_partials_dispatch<const NEON: bool>(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        match degree {
            1 => self.accel_and_partials_fixed::<1, 4>(pos, max_order),
            2 => self.accel_and_partials_fixed::<2, 5>(pos, max_order),
            3 => self.accel_and_partials_fixed::<3, 6>(pos, max_order),
            4 => self.accel_and_partials_fixed::<4, 7>(pos, max_order),
            5 => self.accel_and_partials_fixed::<5, 8>(pos, max_order),
            6 => self.accel_and_partials_fixed::<6, 9>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            7 => self.accel_and_partials_fixed::<7, 10>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            8 => self.accel_and_partials_fixed::<8, 11>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            9 => self.accel_and_partials_fixed::<9, 12>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            10 => self.accel_and_partials_fixed::<10, 13>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            11 => self.accel_and_partials_fixed::<11, 14>(pos, max_order),
            #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
            12 => self.accel_and_partials_fixed::<12, 15>(pos, max_order),
            _ if max_order <= 5 => self.accel_and_partials_ring::<8, NEON>(pos, degree, max_order),
            _ => self.accel_and_partials_ring::<MAX_COEFF_DIM, NEON>(pos, degree, max_order),
        }
    }

    /// Load gravity-model coefficients from a file under [`datadir()`] by
    /// basename. Auto-downloads via [`download_if_not_exist`] if missing.
    /// Files are at <http://icgem.gfz-potsdam.de/tom_longtime>.
    pub fn from_file(filename: &str) -> Result<Self> {
        // Precedence: a copy in the data directory wins (e.g. a full-degree
        // file installed by `update_datafiles`); otherwise the compiled-in
        // copy (degree 70, the evaluator's cap); a download
        // is only attempted for a name that is not embedded.
        if let Some(path) = crate::utils::find_data_file(filename) {
            return Self::from_path(&path);
        }
        if let Some(bytes) = crate::utils::embedded::get(filename) {
            return Self::from_bytes(&bytes);
        }
        let path = datadir()?.join(filename);
        download_if_not_exist(&path, None)?;
        Self::from_path(&path)
    }

    /// Load gravity-model coefficients from a file at `path`. No download
    /// is attempted — the file is expected to already exist.
    pub fn from_path(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(Error::OpenFailed)?;
        Self::from_bytes(&bytes)
    }

    /// Load gravity-model coefficients from an in-memory byte buffer
    /// holding an ICGEM `.gfc` text file. Non-UTF-8 bytes (some model
    /// headers are Latin-1) are decoded lossily; only ASCII keywords and
    /// numbers are read.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::parse(&String::from_utf8_lossy(bytes))
    }

    /// Parse gravity-model coefficients from an ICGEM `.gfc` text string.
    ///
    /// Reads the `modelname`, `earth_gravity_constant`, `radius`,
    /// `max_degree`, `norm` and `tide_system` header keywords, then the `gfc`
    /// coefficient rows (and `gfct` rows, the static part of an ICGEM 2.0
    /// time-variable model, taken at their reference epoch; the `trnd`,
    /// `asin`, `acos` and `dot` rows describing the time variation are
    /// skipped). Numbers may use Fortran `D` exponents (`1.0d0`). Any other
    /// row keyword after `end_of_head` is an [`Error::InvalidLine`].
    ///
    /// `norm` is `fully_normalized` (the default when absent) or
    /// `unnormalized`, whose coefficients are used as they are; any other
    /// value is an [`Error::InvalidLine`], as is a header without a positive
    /// `earth_gravity_constant` or `radius`. A `tide_system` value that is
    /// not recognised is treated like a missing one (classified from C̄20).
    pub fn parse(text: &str) -> Result<Self> {
        let mut name = String::new();
        let mut gravity_constant: f64 = 0.0;
        let mut radius: f64 = 0.0;
        let mut max_degree: usize = 0;
        let mut tide_system: Option<TideSystem> = None;
        let mut normalized = true;

        let mut lines = text.lines();

        // Read header lines
        for line in lines.by_ref() {
            let s: Vec<&str> = line.split_whitespace().collect();
            // Check for the header terminator before the two-token guard: the
            // ICGEM spec allows a bare "end_of_head" line (no ==== filler),
            // which would otherwise be skipped — silently treating the whole
            // file as header and yielding an all-zero model.
            if s.first() == Some(&"end_of_head") {
                break;
            }
            if s.len() < 2 {
                continue;
            }
            if s[0] == "modelname" {
                name = String::from(s[1]);
            } else if s[0] == "earth_gravity_constant" {
                gravity_constant = parse_f64(s[1])?;
            } else if s[0] == "radius" {
                radius = parse_f64(s[1])?;
            } else if s[0] == "max_degree" {
                max_degree = s[1].parse::<usize>()?;
            } else if s[0] == "tide_system" {
                tide_system = Some(TideSystem::from_header(&s[1..].join(" ")));
            } else if s[0] == "norm" {
                normalized = match s[1] {
                    "fully_normalized" => true,
                    "unnormalized" => false,
                    _ => return Err(Error::InvalidLine(line.to_string())),
                };
            } else if s[0] == "end_of_head" {
                break;
            }
        }
        if max_degree == 0 {
            return Err(Error::MissingMaxDegree);
        }
        // Without these the field is zero (GM) or NaN (radius) everywhere.
        for (value, keyword) in [
            (gravity_constant, "earth_gravity_constant"),
            (radius, "radius"),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(Error::InvalidLine(format!(
                    "header {keyword} is missing or not a positive number ({value})"
                )));
            }
        }

        // Clamp before adding one so even a very large header cannot wrap.
        let degree_limit = max_degree.min(MAX_GRAVITY_DEGREE as usize);
        let table_dim = degree_limit + 1;
        let mut cs: CoeffTable = CoeffTable::zeros(table_dim, table_dim);

        for line in lines {
            let invalid = || Error::InvalidLine(line.to_string());
            // Need at least keyword, degree, order, and the C coefficient;
            // the S coefficient is required only when m > 0. The tokens are
            // read one at a time so the lines beyond the stored degree, most
            // of a full-resolution file, cost only two integer parses.
            let mut s = line.split_whitespace();
            match s.next() {
                // Blank line (e.g. a trailing newline).
                None => continue,
                // Static coefficients; `gfct` is the ICGEM 2.0 static part
                // of a time-variable coefficient, valid at its reference
                // epoch (the C and S columns are in the same positions).
                Some("gfc" | "gfct") => {}
                // ICGEM 2.0 time-variable terms: trend and periodic
                // components. Not modelled; skipping them yields the
                // field at the reference epoch.
                Some("trnd" | "asin" | "acos" | "dot") => continue,
                Some(_) => return Err(invalid()),
            }
            let n: usize = s.next().ok_or_else(invalid)?.parse()?;
            let m: usize = s.next().ok_or_else(invalid)?.parse()?;
            // The gfc format requires order <= degree; a violating line would
            // index outside the triangular layout below (panicking for large m,
            // silently aliasing another coefficient for moderate m).
            if m > n {
                return Err(invalid());
            }
            let c = s.next().ok_or_else(invalid)?;
            // Skip coefficients beyond the stored/evaluated degree.
            if n >= table_dim {
                continue;
            }
            cs[(n, m)] = parse_f64(c)?;
            if m > 0 {
                cs[(m - 1, n)] = parse_f64(s.next().ok_or_else(invalid)?)?;
            }
        }

        // Tide system: the header wins; a file without one (JGM2, JGM3), or
        // with a value that is not recognised, is classified from its
        // fully-normalized C̄20, read here before the denormalization below
        // (an unnormalized file's C20 is √5 C̄20). A header that contradicts
        // an Earth-like C̄20 is reported, since the propagator's tide
        // handling depends on it (silenced with SATKIT_QUIET=1).
        let c20 = match (table_dim > 2, normalized) {
            (false, _) => f64::NAN,
            (true, true) => cs[(2, 0)],
            (true, false) => cs[(2, 0)] / 5.0f64.sqrt(),
        };
        let by_value = TideSystem::classify_c20(c20);
        let tide_system = match tide_system {
            Some(declared) if declared != TideSystem::Unknown => {
                if by_value != TideSystem::Unknown
                    && declared != TideSystem::MeanTide
                    && declared != by_value
                    && std::env::var_os("SATKIT_QUIET").is_none()
                {
                    diag::warn!(
                        "gravity model {name:?} declares tide_system {declared} \
                         but its C20 ({c20:e}) is a {by_value} value; using the header"
                    );
                }
                declared
            }
            _ => by_value,
        };

        // Convert from normalized coefficients to actual coefficients (an
        // unnormalized file already holds them)
        for n in (0..table_dim).filter(|_| normalized) {
            for m in 0..(n + 1) {
                let mut scale: f64 = 1.0;
                for k in (n - m + 1)..(n + m + 1) {
                    scale *= k as f64;
                }
                scale /= 2.0f64.mul_add(n as f64, 1.0);
                if m > 0 {
                    scale /= 2.0;
                }
                scale = 1.0 / f64::sqrt(scale);
                cs[(n, m)] *= scale;

                if m > 0 {
                    cs[(m - 1, n)] *= scale;
                }
            }
        }

        let mut diag_offsets = [0usize; MAX_COEFF_DIM];
        let mut total_diag = 0usize;
        for (k, slot) in diag_offsets.iter_mut().enumerate().take(table_dim) {
            *slot = total_diag;
            total_diag += table_dim - k;
        }
        let mut c_diag = vec![0.0; total_diag];
        let mut s_diag = vec![0.0; total_diag];
        for n in 0..table_dim {
            for m in 0..=n {
                let idx = diag_offsets[n - m] + m;
                c_diag[idx] = cs[(n, m)];
                if m > 0 {
                    s_diag[idx] = cs[(m - 1, n)];
                }
            }
        }

        let mut c_low = [[0.0; SMALL_DIM]; SMALL_DIM];
        let mut s_low = [[0.0; SMALL_DIM]; SMALL_DIM];
        let small_lim = table_dim.min(SMALL_DIM);
        for n in 0..small_lim {
            for m in 0..=n {
                let k = n - m;
                c_low[k][m] = cs[(n, m)];
                if m > 0 {
                    s_low[k][m] = cs[(m - 1, n)];
                }
            }
        }

        Ok(Self {
            name,
            gravity_constant,
            radius,
            max_degree,
            tide_system,
            degree_limit,
            #[cfg(test)]
            coeffs: cs,
            c_diag,
            s_diag,
            diag_offsets,
            c_low,
            s_low,
        })
    }
}
