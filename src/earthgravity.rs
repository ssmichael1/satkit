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

type DivisorTable = Matrix<MAX_COEFF_DIM, MAX_COEFF_DIM>;

/// Largest table dimension the evaluator can ever index. Acceleration and
/// partials are evaluated up to degree ≤ 70 (`MAX_GRAVITY_DEGREE`) and the
/// Cunningham recursion uses up to `degree + 2` sub-diagonals (fitting within
/// the 74-element ring buffers and 74×74 divisor tables). Storing coefficients
/// beyond this is wasted memory for high-resolution models (EGM96 is degree
/// 360, EGM2008 degree 2190); capping the stored table keeps both `coeffs` and
/// the packed sub-diagonal coefficient tables `c_diag` / `s_diag` small and
/// cache-resident.
const MAX_COEFF_DIM: usize = MAX_GRAVITY_DEGREE as usize + 4;

/// Highest spherical-harmonic degree (and order) the evaluator supports.
///
/// The built-in coefficient tables are capped at `MAX_COEFF_DIM` rows and
/// the accelerator dispatches on degree ≤ 70; requests above this are
/// rejected by [`PropSettings::set_gravity`](crate::orbitprop::PropSettings::set_gravity)
/// and at [`propagate`](crate::orbitprop::propagate) entry rather than
/// silently clamped. The compiled-in models are truncated to exactly this
/// degree, so they give the same results as the full files. (EGM96 itself is
/// defined to degree 360 and EGM2008 to 2190; supporting that would need
/// heap-allocated Legendre tables — see the note on `MAX_COEFF_DIM`.)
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

#[derive(Debug, Clone)]
pub struct Gravity {
    pub name: String,
    pub gravity_constant: f64,
    pub radius: f64,
    pub max_degree: usize,
    /// Permanent-tide convention of the coefficients, from the file's
    /// `tide_system` header or classified from C̄20 (see [`TideSystem`]).
    pub tide_system: TideSystem,
    pub coeffs: CoeffTable,
    pub divisor_table: DivisorTable,
    pub divisor_table2: DivisorTable,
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

/// Largest degree handled by the small fixed-size specialization (`c_low`/`s_low`).
const SMALL_MAX_DEG: usize = 6;
const SMALL_DIM: usize = SMALL_MAX_DEG + 1;

/// Padded row length for 32-byte-aligned AVX2 Legendre ring buffers (`76 * 8 = 608`, divisible by 32).
#[cfg(target_arch = "x86_64")]
const AVX2_RING_LEN: usize = (MAX_COEFF_DIM + 3) & !3;

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct AlignedRows<const ROWS: usize>([[f64; AVX2_RING_LEN]; ROWS]);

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

///
/// Return acceleration due to Earth gravity at the input position. The
/// acceleration does not include the centrifugal force, and is output
/// in m/s^2 in the International Terrestrial Reference Frame (ITRF)
///
/// # Inputs Arguments
///
/// * `pos` - Position as ITRF coordinate (satkit.itrfcoord) or numpy
///   3-vector representing ITRF position in meters
///
/// * `order` - Order of the gravity model, up to 70
///
/// # References
///
/// See Equation 3.33 of Montenbruck & Gill (referenced above) for
/// calculation details.
impl Gravity {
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
        // Clamp to the stored coefficient table and MAX_GRAVITY_DEGREE: a
        // custom low-degree model combined with a larger requested degree would
        // index past the table. The lower bound of 1 keeps degree 0 out of
        // invalid ranges; degree 1 is the point-mass field (the n=1 terms
        // vanish for a center-of-mass-origin model).
        let max_deg = self
            .coeffs
            .nrows()
            .saturating_sub(1)
            .min(MAX_GRAVITY_DEGREE as usize);
        let degree = degree.clamp(1, max_deg);
        let max_order = order.min(degree);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                if degree > SMALL_MAX_DEG && max_order >= 6 {
                    // SAFETY: both `avx2` and `fma` were detected on this CPU.
                    return unsafe { self.accel_avx2_fma(pos, degree, max_order) };
                }
                // SAFETY: both `avx2` and `fma` were detected on this CPU.
                return unsafe { self.accel_scalar_avx2_fma(pos, degree, max_order) };
            }
            if std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: the `fma` feature was detected on this CPU.
                return unsafe { self.accel_fma(pos, degree, max_order) };
            }
        }
        self.accel_scalar_dispatch(pos, degree, max_order)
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
        // See the identical clamp in `accel` for rationale.
        let max_deg = self
            .coeffs
            .nrows()
            .saturating_sub(1)
            .min(MAX_GRAVITY_DEGREE as usize);
        let degree = degree.clamp(1, max_deg);
        let max_order = order.min(degree);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                if degree > SMALL_MAX_DEG && max_order >= 6 {
                    // SAFETY: both `avx2` and `fma` were detected on this CPU.
                    return unsafe { self.accel_and_partials_avx2_fma(pos, degree, max_order) };
                }
                // SAFETY: both `avx2` and `fma` were detected on this CPU.
                return unsafe { self.accel_and_partials_scalar_avx2_fma(pos, degree, max_order) };
            }
            if std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: the `fma` feature was detected on this CPU.
                return unsafe { self.accel_and_partials_fma(pos, degree, max_order) };
            }
        }
        self.accel_and_partials_scalar_dispatch(pos, degree, max_order)
    }

    /// Direct small-degree acceleration (`DEG <= SMALL_MAX_DEG`) using inline `c_low`/`s_low`
    /// and a tiny compile-time-sized sub-diagonal table (no ring rotation, no heap indirection).
    #[inline(always)]
    fn accel_small_core<const DEG: usize, const ROWS: usize>(
        &self,
        pos: &Vector3,
        max_order: usize,
    ) -> Vector3 {
        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = DEG + 1;
        let m_lim = |r: usize| (max_order + 1).min(max_r - r);

        let mut v = [[0.0f64; ROWS]; ROWS];
        let mut w = [[0.0f64; ROWS]; ROWS];

        // Row 0 (diagonal k = 0)
        {
            let mut vmm = self.radius / rsq.sqrt();
            let mut wmm = 0.0;
            v[0][0] = vmm;
            w[0][0] = wmm;
            let lim0 = m_lim(0);
            for m in 1..=lim0 {
                let d = (2 * m - 1) as f64;
                let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
                let wn = d * xfac.mul_add(wmm, yfac * vmm);
                v[0][m] = vn;
                w[0][m] = wn;
                vmm = vn;
                wmm = wn;
            }
        }
        // Row 1 (k = 1)
        {
            let lim1 = m_lim(1);
            for m in 0..=lim1 {
                let d = (2 * m + 1) as f64 * zfac;
                v[1][m] = d * v[0][m];
                w[1][m] = d * w[0][m];
            }
        }
        // Rows r = 2..=DEG+1
        for r in 2..=max_r {
            let lim = m_lim(r);
            let inv_k = INV_K[r];
            let zk = zfac * inv_k;
            let rk = rfac * inv_k;
            let two_k_m1 = (2 * r - 1) as f64;
            let k_m1 = (r - 1) as f64;
            for m in 0..=lim {
                let two_m = (2 * m) as f64;
                let d = (two_m + two_k_m1) * zk;
                let d2 = (two_m + k_m1) * rk;
                v[r][m] = d.mul_add(v[r - 1][m], -(d2 * v[r - 2][m]));
                w[r][m] = d.mul_add(w[r - 1][m], -(d2 * w[r - 2][m]));
            }
        }

        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;

        for k in 0..=DEG {
            let m_hi = max_order.min(DEG - k);
            let f1 = (k + 1) as f64;
            let c0 = self.c_low[k][0];
            ax0 -= c0 * v[k][1];
            ay0 -= c0 * w[k][1];
            az -= f1 * c0 * v[k + 1][0];

            if m_hi >= 1 {
                let f21 = ((k + 2) * (k + 1)) as f64;
                let mut s_cvm1 = 0.0;
                let mut s_cvp1 = 0.0;
                let mut s_svm1 = 0.0;
                let mut s_svp1 = 0.0;
                let mut s_cv0 = 0.0;
                for m in 1..=m_hi {
                    let cnm = self.c_low[k][m];
                    let snm = self.s_low[k][m];
                    let vm1 = v[k + 2][m - 1];
                    let wm1 = w[k + 2][m - 1];
                    let vm = v[k + 1][m];
                    let wm = w[k + 1][m];
                    let vp1 = v[k][m + 1];
                    let wp1 = w[k][m + 1];
                    s_cvm1 += cnm.mul_add(vm1, snm * wm1);
                    s_cvp1 += cnm.mul_add(vp1, snm * wp1);
                    s_svm1 += snm.mul_add(vm1, -(cnm * wm1));
                    s_svp1 += snm.mul_add(vp1, -(cnm * wp1));
                    s_cv0 += cnm.mul_add(vm, snm * wm);
                }
                ax_m += f21.mul_add(s_cvm1, -s_cvp1);
                ay_m += f21.mul_add(s_svm1, s_svp1);
                az -= f1 * s_cv0;
            }
        }

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius
    }

    /// Direct small-degree acceleration and partials (`DEG <= SMALL_MAX_DEG`) using inline
    /// `c_low`/`s_low` and a tiny compile-time-sized sub-diagonal table.
    #[inline(always)]
    fn accel_and_partials_small_core<const DEG: usize, const ROWS: usize>(
        &self,
        pos: &Vector3,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = DEG + 2;
        let m_lim = |r: usize| (max_order + 2).min(max_r - r);

        let mut v = [[0.0f64; ROWS]; ROWS];
        let mut w = [[0.0f64; ROWS]; ROWS];

        // Row 0
        {
            let mut vmm = self.radius / rsq.sqrt();
            let mut wmm = 0.0;
            v[0][0] = vmm;
            w[0][0] = wmm;
            let lim0 = m_lim(0);
            for m in 1..=lim0 {
                let d = (2 * m - 1) as f64;
                let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
                let wn = d * xfac.mul_add(wmm, yfac * vmm);
                v[0][m] = vn;
                w[0][m] = wn;
                vmm = vn;
                wmm = wn;
            }
        }
        // Row 1
        {
            let lim1 = m_lim(1);
            for m in 0..=lim1 {
                let d = (2 * m + 1) as f64 * zfac;
                v[1][m] = d * v[0][m];
                w[1][m] = d * w[0][m];
            }
        }
        // Rows 2..=DEG+2
        for r in 2..=max_r {
            let lim = m_lim(r);
            let inv_k = INV_K[r];
            let zk = zfac * inv_k;
            let rk = rfac * inv_k;
            let two_k_m1 = (2 * r - 1) as f64;
            let k_m1 = (r - 1) as f64;
            let (v_prev, v_rest) = v.split_at_mut(r);
            let (w_prev, w_rest) = w.split_at_mut(r);
            let len = lim + 1;
            let vm2 = &v_prev[r - 2][..len];
            let wm2 = &w_prev[r - 2][..len];
            let vm1 = &v_prev[r - 1][..len];
            let wm1 = &w_prev[r - 1][..len];
            let vcur = &mut v_rest[0][..len];
            let wcur = &mut w_rest[0][..len];
            for m in 0..len {
                let two_m = (2 * m) as f64;
                let d = (two_m + two_k_m1) * zk;
                let d2 = (two_m + k_m1) * rk;
                vcur[m] = d.mul_add(vm1[m], -(d2 * vm2[m]));
                wcur[m] = d.mul_add(wm1[m], -(d2 * wm2[m]));
            }
        }

        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;

        let mut daxdx0 = 0.0;
        let mut daxdy0 = 0.0;
        let mut daxdz0 = 0.0;
        let mut daydz0 = 0.0;
        let mut dazdz = 0.0;
        let mut daxdx_m = 0.0;
        let mut daxdy_m = 0.0;
        let mut daxdz_m = 0.0;
        let mut daydz_m = 0.0;

        for k in 0..=DEG {
            let m_hi = max_order.min(DEG - k);
            let f1 = (k + 1) as f64;
            let f21 = (f1 + 1.0) * f1;
            let c_k = &self.c_low[k];
            let s_k = &self.s_low[k];
            let v0 = &v[k];
            let w0 = &w[k];
            let v1 = &v[k + 1];
            let w1 = &w[k + 1];
            let v2 = &v[k + 2];
            let w2 = &w[k + 2];

            // m = 0
            let c0 = c_k[0];
            ax0 -= c0 * v0[1];
            ay0 -= c0 * w0[1];
            az -= f1 * c0 * v1[0];

            let v_np2_0 = v2[0];
            daxdx0 += c0 * f21.mul_add(-v_np2_0, v0[2]);
            daxdy0 += c0 * w0[2];
            daxdz0 += f1 * c0 * v1[1];
            daydz0 += f1 * c0 * w1[1];
            dazdz += f21 * c0 * v_np2_0;

            if m_hi >= 1 && k + 3 < ROWS {
                let f31 = (f1 + 2.0) * f21;
                let v3 = &v[k + 3];
                let w3 = &w[k + 3];
                // m = 1
                {
                    let cnm = c_k[1];
                    let snm = s_k[1];

                    ax_m += f21.mul_add(
                        cnm.mul_add(v2[0], snm * w2[0]),
                        (-cnm).mul_add(v0[2], -(snm * w0[2])),
                    );
                    ay_m += f21.mul_add(
                        (-cnm).mul_add(w2[0], snm * v2[0]),
                        (-cnm).mul_add(w0[2], snm * v0[2]),
                    );
                    az -= f1 * cnm.mul_add(v1[1], snm * w1[1]);

                    let vnp2mm1 = v3[0];
                    let wnp2mm1 = w3[0];
                    let vnp2m = v2[1];
                    let wnp2m = w2[1];
                    let vnp2mp1 = v1[2];
                    let wnp2mp1 = w1[2];
                    let vnp2mp2 = v0[3];
                    let wnp2mp2 = w0[3];

                    daxdx_m += f21.mul_add(
                        -(3.0 * cnm).mul_add(vnp2m, snm * wnp2m),
                        cnm.mul_add(vnp2mp2, snm * wnp2mp2),
                    );
                    daxdy_m += f21.mul_add(
                        -cnm.mul_add(wnp2m, snm * vnp2m),
                        cnm.mul_add(wnp2mp2, -(snm * vnp2mp2)),
                    );
                    daxdz_m += f1.mul_add(
                        cnm.mul_add(vnp2mp1, snm * wnp2mp1),
                        -(f31 * cnm.mul_add(vnp2mm1, snm * wnp2mm1)),
                    );
                    daydz_m += f1.mul_add(
                        cnm.mul_add(wnp2mp1, -(snm * vnp2mp1)),
                        f31 * cnm.mul_add(wnp2mm1, -(snm * vnp2mm1)),
                    );
                    dazdz += f21 * cnm.mul_add(vnp2m, snm * wnp2m);
                }

                // m >= 2
                if m_hi >= 2 && k + 4 < ROWS {
                    let f41 = (f1 + 3.0) * f31;
                    let v4 = &v[k + 4];
                    let w4 = &w[k + 4];
                    let len = m_hi - 1;
                    let c_m = &c_k[2..=m_hi];
                    let s_m = &s_k[2..=m_hi];
                    let v4_m = &v4[..len];
                    let w4_m = &w4[..len];
                    let v3_m = &v3[1..=len];
                    let w3_m = &w3[1..=len];
                    let v2_m1 = &v2[1..=len];
                    let w2_m1 = &w2[1..=len];
                    let v2_m = &v2[2..=m_hi];
                    let w2_m = &w2[2..=m_hi];
                    let v1_m = &v1[2..=m_hi];
                    let w1_m = &w1[2..=m_hi];
                    let v1_p1 = &v1[3..m_hi + 2];
                    let w1_p1 = &w1[3..m_hi + 2];
                    let v0_p1 = &v0[3..m_hi + 2];
                    let w0_p1 = &w0[3..m_hi + 2];
                    let v0_p2 = &v0[4..m_hi + 3];
                    let w0_p2 = &w0[4..m_hi + 3];

                    for i in 0..len {
                        let cnm = c_m[i];
                        let snm = s_m[i];

                        let avm1 = v2_m1[i];
                        let awm1 = w2_m1[i];
                        let avm = v1_m[i];
                        let awm = w1_m[i];
                        let avp1 = v0_p1[i];
                        let awp1 = w0_p1[i];
                        ax_m += f21.mul_add(
                            cnm.mul_add(avm1, snm * awm1),
                            (-cnm).mul_add(avp1, -(snm * awp1)),
                        );
                        ay_m += f21.mul_add(
                            (-cnm).mul_add(awm1, snm * avm1),
                            (-cnm).mul_add(awp1, snm * avp1),
                        );
                        az -= f1 * cnm.mul_add(avm, snm * awm);

                        let vnp2mm2 = v4_m[i];
                        let wnp2mm2 = w4_m[i];
                        let vnp2mm1 = v3_m[i];
                        let wnp2mm1 = w3_m[i];
                        let vnp2m = v2_m[i];
                        let wnp2m = w2_m[i];
                        let vnp2mp1 = v1_p1[i];
                        let wnp2mp1 = w1_p1[i];
                        let vnp2mp2 = v0_p2[i];
                        let wnp2mp2 = w0_p2[i];

                        let daz_term = f21 * cnm.mul_add(vnp2m, snm * wnp2m);
                        dazdz += daz_term;
                        daxdx_m += f41.mul_add(
                            cnm.mul_add(vnp2mm2, snm * wnp2mm2),
                            2.0f64.mul_add(-daz_term, cnm.mul_add(vnp2mp2, snm * wnp2mp2)),
                        );
                        daxdy_m += f41.mul_add(
                            -cnm.mul_add(wnp2mm2, -(snm * vnp2mm2)),
                            cnm.mul_add(wnp2mp2, -(snm * vnp2mp2)),
                        );
                        daxdz_m += f1.mul_add(
                            cnm.mul_add(vnp2mp1, snm * wnp2mp1),
                            -(f31 * cnm.mul_add(vnp2mm1, snm * wnp2mm1)),
                        );
                        daydz_m += f1.mul_add(
                            cnm.mul_add(wnp2mp1, -(snm * vnp2mp1)),
                            f31 * cnm.mul_add(wnp2mm1, -(snm * vnp2mm1)),
                        );
                    }
                }
            }
        }

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        let accel =
            numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius;

        let daxdx = 0.5 * daxdx0 + 0.25 * daxdx_m;
        let daxdy = 0.5 * daxdy0 + 0.25 * daxdy_m;
        let daxdz = daxdz0 + 0.5 * daxdz_m;
        let daydz = daydz0 + 0.5 * daydz_m;
        let daydy = -daxdx - dazdz;
        let partials = Matrix3::new([
            [daxdx, daxdy, daxdz],
            [daxdy, daydy, daydz],
            [daxdz, daydz, dazdz],
        ]) * self.gravity_constant
            / self.radius.powi(3);

        (accel, partials)
    }

    #[inline(always)]
    fn accel_fixed<const DEG: usize, const ROWS: usize>(
        &self,
        pos: &Vector3,
        max_order: usize,
    ) -> Vector3 {
        if max_order == DEG {
            self.accel_small_core::<DEG, ROWS>(pos, DEG)
        } else {
            self.accel_small_core::<DEG, ROWS>(pos, max_order)
        }
    }

    #[inline(always)]
    fn accel_and_partials_fixed<const DEG: usize, const ROWS: usize>(
        &self,
        pos: &Vector3,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        if max_order == DEG {
            self.accel_and_partials_small_core::<DEG, ROWS>(pos, DEG)
        } else {
            self.accel_and_partials_small_core::<DEG, ROWS>(pos, max_order)
        }
    }

    #[inline(always)]
    fn accel_scalar_dispatch(&self, pos: &Vector3, degree: usize, max_order: usize) -> Vector3 {
        match degree {
            1 => self.accel_fixed::<1, 3>(pos, max_order),
            2 => self.accel_fixed::<2, 4>(pos, max_order),
            3 => self.accel_fixed::<3, 5>(pos, max_order),
            4 => self.accel_fixed::<4, 6>(pos, max_order),
            5 => self.accel_fixed::<5, 7>(pos, max_order),
            6 => self.accel_fixed::<6, 8>(pos, max_order),
            _ if max_order <= 5 => self.accel_scalar::<8>(pos, degree, max_order),
            _ => self.accel_scalar::<MAX_COEFF_DIM>(pos, degree, max_order),
        }
    }

    #[inline(always)]
    fn accel_and_partials_scalar_dispatch(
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
            _ if max_order <= 5 => self.accel_and_partials_scalar::<8>(pos, degree, max_order),
            _ => self.accel_and_partials_scalar::<MAX_COEFF_DIM>(pos, degree, max_order),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn accel_scalar_avx2_fma(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> Vector3 {
        self.accel_scalar_dispatch(pos, degree, max_order)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn accel_and_partials_scalar_avx2_fma(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        self.accel_and_partials_scalar_dispatch(pos, degree, max_order)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn accel_fma(&self, pos: &Vector3, degree: usize, max_order: usize) -> Vector3 {
        self.accel_scalar_dispatch(pos, degree, max_order)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn accel_and_partials_fma(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        self.accel_and_partials_scalar_dispatch(pos, degree, max_order)
    }

    /// Fill sub-diagonal `k = 0` (the diagonal `V_{m,m}, W_{m,m}`) for `m = 0..=m_lim`.
    #[inline(always)]
    fn legendre_diag(
        radius: f64,
        rsq: f64,
        xfac: f64,
        yfac: f64,
        m_lim: usize,
        v0: &mut [f64],
        w0: &mut [f64],
    ) {
        let mut vmm = radius / rsq.sqrt();
        let mut wmm = 0.0;
        v0[0] = vmm;
        w0[0] = wmm;
        for m in 1..=m_lim {
            let d = (2 * m - 1) as f64;
            let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
            let wn = d * xfac.mul_add(wmm, yfac * vmm);
            v0[m] = vn;
            w0[m] = wn;
            vmm = vn;
            wmm = wn;
        }
    }

    /// Fill sub-diagonal `k = 1` (`V_{m+1,m}, W_{m+1,m}`) for `m = 0..=m_lim` (scalar).
    #[inline(always)]
    fn legendre_row1_scalar(
        zfac: f64,
        m_lim: usize,
        v0: &[f64],
        w0: &[f64],
        v1: &mut [f64],
        w1: &mut [f64],
    ) {
        let len = m_lim + 1;
        let v0 = &v0[..len];
        let w0 = &w0[..len];
        let v1 = &mut v1[..len];
        let w1 = &mut w1[..len];
        for m in 0..len {
            let d = (2 * m + 1) as f64 * zfac;
            v1[m] = d * v0[m];
            w1[m] = d * w0[m];
        }
    }

    /// Fill sub-diagonal `k >= 2` (`V_{m+k,m}, W_{m+k,m}`) for `m = 0..=m_lim` (scalar).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn legendre_row_k_scalar(
        k: usize,
        zfac: f64,
        rfac: f64,
        m_lim: usize,
        v_m2: &[f64],
        w_m2: &[f64],
        v_m1: &[f64],
        w_m1: &[f64],
        v_cur: &mut [f64],
        w_cur: &mut [f64],
    ) {
        let len = m_lim + 1;
        let v_m2 = &v_m2[..len];
        let w_m2 = &w_m2[..len];
        let v_m1 = &v_m1[..len];
        let w_m1 = &w_m1[..len];
        let v_cur = &mut v_cur[..len];
        let w_cur = &mut w_cur[..len];
        let inv_k = INV_K[k];
        let zk = zfac * inv_k;
        let rk = rfac * inv_k;
        let two_k_m1 = (2 * k - 1) as f64;
        let k_m1 = (k - 1) as f64;
        for m in 0..len {
            let two_m = (2 * m) as f64;
            let d = (two_m + two_k_m1) * zk;
            let d2 = (two_m + k_m1) * rk;
            v_cur[m] = d.mul_add(v_m1[m], -(d2 * v_m2[m]));
            w_cur[m] = d.mul_add(w_m1[m], -(d2 * w_m2[m]));
        }
    }

    /// Portable scalar acceleration using a 3-row sub-diagonal (`k = n - m`) ring buffer
    /// and contiguous `c_diag` / `s_diag` tables. See Montenbruck & Gill Eq. 3.33.
    #[inline(always)]
    fn accel_scalar<const BUF: usize>(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> Vector3 {
        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = degree + 1;
        let m_lim = |r: usize| (max_order + 1).min(max_r - r);

        let mut v_ring = [[0.0f64; BUF]; 3];
        let mut w_ring = [[0.0f64; BUF]; 3];

        // Row 0 (diagonal k = 0)
        Self::legendre_diag(
            self.radius,
            rsq,
            xfac,
            yfac,
            m_lim(0),
            &mut v_ring[0],
            &mut w_ring[0],
        );
        // Row 1 (k = 1)
        {
            let (v0, v_rest) = v_ring.split_at_mut(1);
            let (w0, w_rest) = w_ring.split_at_mut(1);
            Self::legendre_row1_scalar(
                zfac,
                m_lim(1),
                &v0[0],
                &w0[0],
                &mut v_rest[0],
                &mut w_rest[0],
            );
        }
        // Row 2 (k = 2)
        {
            let (v_prev, v_cur) = v_ring.split_at_mut(2);
            let (w_prev, w_cur) = w_ring.split_at_mut(2);
            Self::legendre_row_k_scalar(
                2,
                zfac,
                rfac,
                m_lim(2),
                &v_prev[0],
                &w_prev[0],
                &v_prev[1],
                &w_prev[1],
                &mut v_cur[0],
                &mut w_cur[0],
            );
        }

        let (mut r0, mut r1, mut r2) = (0usize, 1usize, 2usize);
        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;

        for k in 0..=degree {
            let off = self.diag_offsets[k];
            let m_hi = max_order.min(degree - k);
            let c_row = &self.c_diag[off..=off + m_hi];
            let s_row = &self.s_diag[off..=off + m_hi];

            let f1 = (k + 1) as f64;
            // m = 0
            let c0 = c_row[0];
            ax0 -= c0 * v_ring[r0][1];
            ay0 -= c0 * w_ring[r0][1];
            az -= f1 * c0 * v_ring[r1][0];

            // m >= 1
            if m_hi >= 1 {
                let f21 = ((k + 2) * (k + 1)) as f64;
                let c_m = &c_row[1..=m_hi];
                let s_m = &s_row[1..=m_hi];
                let v0_m = &v_ring[r0][2..m_hi + 2];
                let w0_m = &w_ring[r0][2..m_hi + 2];
                let v1_m = &v_ring[r1][1..=m_hi];
                let w1_m = &w_ring[r1][1..=m_hi];
                let v2_m = &v_ring[r2][..m_hi];
                let w2_m = &w_ring[r2][..m_hi];
                let mut s_cvm1 = 0.0;
                let mut s_cvp1 = 0.0;
                let mut s_svm1 = 0.0;
                let mut s_svp1 = 0.0;
                let mut s_cv0 = 0.0;
                for i in 0..m_hi {
                    let cnm = c_m[i];
                    let snm = s_m[i];
                    let vm1 = v2_m[i];
                    let wm1 = w2_m[i];
                    let vm = v1_m[i];
                    let wm = w1_m[i];
                    let vp1 = v0_m[i];
                    let wp1 = w0_m[i];

                    s_cvm1 += cnm.mul_add(vm1, snm * wm1);
                    s_cvp1 += cnm.mul_add(vp1, snm * wp1);
                    s_svm1 += snm.mul_add(vm1, -(cnm * wm1));
                    s_svp1 += snm.mul_add(vp1, -(cnm * wp1));
                    s_cv0 += cnm.mul_add(vm, snm * wm);
                }
                ax_m += f21.mul_add(s_cvm1, -s_cvp1);
                ay_m += f21.mul_add(s_svm1, s_svp1);
                az -= f1 * s_cv0;
            }

            if k < degree {
                (r0, r1, r2) = (r1, r2, r0);
                let next_r = k + 3;
                if next_r <= max_r {
                    let lim = m_lim(next_r);
                    let inv_k = INV_K[next_r];
                    let zk = zfac * inv_k;
                    let rk = rfac * inv_k;
                    let two_k_m1 = (2 * next_r - 1) as f64;
                    let k_m1 = (next_r - 1) as f64;
                    for m in 0..=lim {
                        let two_m = (2 * m) as f64;
                        let d = (two_m + two_k_m1) * zk;
                        let d2 = (two_m + k_m1) * rk;
                        v_ring[r2][m] = d.mul_add(v_ring[r1][m], -(d2 * v_ring[r0][m]));
                        w_ring[r2][m] = d.mul_add(w_ring[r1][m], -(d2 * w_ring[r0][m]));
                    }
                }
            }
        }

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius
    }

    /// Portable scalar acceleration and position partials using a 5-row sub-diagonal
    /// (`k = n - m`) ring buffer. See Montenbruck & Gill Eqs. 3.33 and 7.65–7.69.
    #[inline(always)]
    fn accel_and_partials_scalar<const BUF: usize>(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = degree + 2;
        let m_lim = |r: usize| (max_order + 2).min(max_r - r);

        let mut v_ring = [[0.0f64; BUF]; 5];
        let mut w_ring = [[0.0f64; BUF]; 5];

        Self::legendre_diag(
            self.radius,
            rsq,
            xfac,
            yfac,
            m_lim(0),
            &mut v_ring[0],
            &mut w_ring[0],
        );
        {
            let (v0, v_rest) = v_ring.split_at_mut(1);
            let (w0, w_rest) = w_ring.split_at_mut(1);
            Self::legendre_row1_scalar(
                zfac,
                m_lim(1),
                &v0[0],
                &w0[0],
                &mut v_rest[0],
                &mut w_rest[0],
            );
        }
        let prefill_max = max_r.min(4);
        for r in 2..=prefill_max {
            let (v_prev, v_cur) = v_ring.split_at_mut(r);
            let (w_prev, w_cur) = w_ring.split_at_mut(r);
            Self::legendre_row_k_scalar(
                r,
                zfac,
                rfac,
                m_lim(r),
                &v_prev[r - 2],
                &w_prev[r - 2],
                &v_prev[r - 1],
                &w_prev[r - 1],
                &mut v_cur[0],
                &mut w_cur[0],
            );
        }

        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (0usize, 1usize, 2usize, 3usize, 4usize);
        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;

        let mut daxdx0 = 0.0;
        let mut daxdy0 = 0.0;
        let mut daxdz0 = 0.0;
        let mut daydz0 = 0.0;
        let mut dazdz = 0.0;
        let mut daxdx_m = 0.0;
        let mut daxdy_m = 0.0;
        let mut daxdz_m = 0.0;
        let mut daydz_m = 0.0;

        for k in 0..=degree {
            let off = self.diag_offsets[k];
            let m_hi = max_order.min(degree - k);
            let c_row = &self.c_diag[off..=off + m_hi];
            let s_row = &self.s_diag[off..=off + m_hi];

            let f1 = (k + 1) as f64;
            let f21 = (f1 + 1.0) * f1;

            // m = 0 (accel + partials)
            let c0 = c_row[0];
            ax0 -= c0 * v_ring[r0][1];
            ay0 -= c0 * w_ring[r0][1];
            az -= f1 * c0 * v_ring[r1][0];

            let v_np2_0 = v_ring[r2][0];
            daxdx0 += c0 * f21.mul_add(-v_np2_0, v_ring[r0][2]);
            daxdy0 += c0 * w_ring[r0][2];
            daxdz0 += f1 * c0 * v_ring[r1][1];
            daydz0 += f1 * c0 * w_ring[r1][1];
            dazdz += f21 * c0 * v_np2_0;

            if m_hi >= 1 {
                let f31 = (f1 + 2.0) * f21;
                let v0 = &v_ring[r0];
                let w0 = &w_ring[r0];
                let v1 = &v_ring[r1];
                let w1 = &w_ring[r1];
                let v2 = &v_ring[r2];
                let w2 = &w_ring[r2];
                let v3 = &v_ring[r3];
                let w3 = &w_ring[r3];

                // Accel for m = 1..=m_hi
                {
                    let c_m = &c_row[1..=m_hi];
                    let s_m = &s_row[1..=m_hi];
                    let v0_m = &v0[2..m_hi + 2];
                    let w0_m = &w0[2..m_hi + 2];
                    let v1_m = &v1[1..=m_hi];
                    let w1_m = &w1[1..=m_hi];
                    let v2_m = &v2[..m_hi];
                    let w2_m = &w2[..m_hi];
                    let mut sa_cvm1 = 0.0;
                    let mut sa_cvp1 = 0.0;
                    let mut sa_svm1 = 0.0;
                    let mut sa_svp1 = 0.0;
                    let mut sa_cv0 = 0.0;
                    for i in 0..m_hi {
                        let cnm = c_m[i];
                        let snm = s_m[i];
                        let avm1 = v2_m[i];
                        let awm1 = w2_m[i];
                        let avm = v1_m[i];
                        let awm = w1_m[i];
                        let avp1 = v0_m[i];
                        let awp1 = w0_m[i];
                        sa_cvm1 += cnm.mul_add(avm1, snm * awm1);
                        sa_cvp1 += cnm.mul_add(avp1, snm * awp1);
                        sa_svm1 += snm.mul_add(avm1, -(cnm * awm1));
                        sa_svp1 += snm.mul_add(avp1, -(cnm * awp1));
                        sa_cv0 += cnm.mul_add(avm, snm * awm);
                    }
                    ax_m += f21.mul_add(sa_cvm1, -sa_cvp1);
                    ay_m += f21.mul_add(sa_svm1, sa_svp1);
                    az -= f1 * sa_cv0;
                }

                // Partials for m = 1
                {
                    let cnm = c_row[1];
                    let snm = s_row[1];
                    let vnp2mm1 = v3[0];
                    let wnp2mm1 = w3[0];
                    let vnp2m = v2[1];
                    let wnp2m = w2[1];
                    let vnp2mp1 = v1[2];
                    let wnp2mp1 = w1[2];
                    let vnp2mp2 = v0[3];
                    let wnp2mp2 = w0[3];

                    daxdx_m += f21.mul_add(
                        -(3.0 * cnm).mul_add(vnp2m, snm * wnp2m),
                        cnm.mul_add(vnp2mp2, snm * wnp2mp2),
                    );
                    daxdy_m += f21.mul_add(
                        -cnm.mul_add(wnp2m, snm * vnp2m),
                        cnm.mul_add(wnp2mp2, -(snm * vnp2mp2)),
                    );
                    daxdz_m += f1.mul_add(
                        cnm.mul_add(vnp2mp1, snm * wnp2mp1),
                        -(f31 * cnm.mul_add(vnp2mm1, snm * wnp2mm1)),
                    );
                    daydz_m += f1.mul_add(
                        cnm.mul_add(wnp2mp1, -(snm * vnp2mp1)),
                        f31 * cnm.mul_add(wnp2mm1, -(snm * vnp2mm1)),
                    );
                    dazdz += f21 * cnm.mul_add(vnp2m, snm * wnp2m);
                }

                // Partials for m = 2..=m_hi (split into even/odd passes to avoid register spills)
                if m_hi >= 2 {
                    let f41 = (f1 + 3.0) * f31;
                    let len = m_hi - 1;
                    let c_m = &c_row[2..=m_hi];
                    let s_m = &s_row[2..=m_hi];
                    let v4_m = &v_ring[r4][..len];
                    let w4_m = &w_ring[r4][..len];
                    let v2_m = &v2[2..=m_hi];
                    let w2_m = &w2[2..=m_hi];
                    let v0_m = &v0[4..m_hi + 3];
                    let w0_m = &w0[4..m_hi + 3];

                    let mut sp_cmm2 = 0.0;
                    let mut sp_cm0 = 0.0;
                    let mut sp_cmp2 = 0.0;
                    let mut sp_smm2 = 0.0;
                    let mut sp_smp2 = 0.0;
                    for i in 0..len {
                        let cnm = c_m[i];
                        let snm = s_m[i];
                        let vmm2 = v4_m[i];
                        let wmm2 = w4_m[i];
                        let vm = v2_m[i];
                        let wm = w2_m[i];
                        let vmp2 = v0_m[i];
                        let wmp2 = w0_m[i];

                        sp_cmm2 += cnm.mul_add(vmm2, snm * wmm2);
                        sp_cm0 += cnm.mul_add(vm, snm * wm);
                        sp_cmp2 += cnm.mul_add(vmp2, snm * wmp2);
                        sp_smm2 += snm.mul_add(vmm2, -(cnm * wmm2));
                        sp_smp2 += cnm.mul_add(wmp2, -(snm * vmp2));
                    }
                    let daz_k = f21 * sp_cm0;
                    dazdz += daz_k;
                    daxdx_m += f41.mul_add(sp_cmm2, 2.0f64.mul_add(-daz_k, sp_cmp2));
                    daxdy_m += f41.mul_add(sp_smm2, sp_smp2);

                    let v3_m = &v3[1..=len];
                    let w3_m = &w3[1..=len];
                    let v1_m = &v1[3..m_hi + 2];
                    let w1_m = &w1[3..m_hi + 2];
                    let mut sp_cmm1 = 0.0;
                    let mut sp_cmp1 = 0.0;
                    let mut sp_smm1 = 0.0;
                    let mut sp_smp1 = 0.0;
                    for i in 0..len {
                        let cnm = c_m[i];
                        let snm = s_m[i];
                        let vmm1 = v3_m[i];
                        let wmm1 = w3_m[i];
                        let vmp1 = v1_m[i];
                        let wmp1 = w1_m[i];

                        sp_cmm1 += cnm.mul_add(vmm1, snm * wmm1);
                        sp_cmp1 += cnm.mul_add(vmp1, snm * wmp1);
                        sp_smm1 += cnm.mul_add(wmm1, -(snm * vmm1));
                        sp_smp1 += cnm.mul_add(wmp1, -(snm * vmp1));
                    }
                    daxdz_m += f1.mul_add(sp_cmp1, -(f31 * sp_cmm1));
                    daydz_m += f1.mul_add(sp_smp1, f31 * sp_smm1);
                }
            }

            if k < degree {
                (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r0);
                let next_r = k + 5;
                if next_r <= max_r {
                    let lim = m_lim(next_r);
                    let inv_k = INV_K[next_r];
                    let zk = zfac * inv_k;
                    let rk = rfac * inv_k;
                    let two_k_m1 = (2 * next_r - 1) as f64;
                    let k_m1 = (next_r - 1) as f64;
                    for m in 0..=lim {
                        let two_m = (2 * m) as f64;
                        let d = (two_m + two_k_m1) * zk;
                        let d2 = (two_m + k_m1) * rk;
                        v_ring[r4][m] = d.mul_add(v_ring[r3][m], -(d2 * v_ring[r2][m]));
                        w_ring[r4][m] = d.mul_add(w_ring[r3][m], -(d2 * w_ring[r2][m]));
                    }
                }
            }
        }

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        let accel =
            numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius;

        let daxdx = 0.5 * daxdx0 + 0.25 * daxdx_m;
        let daxdy = 0.5 * daxdy0 + 0.25 * daxdy_m;
        let daxdz = daxdz0 + 0.5 * daxdz_m;
        let daydz = daydz0 + 0.5 * daydz_m;
        // From fact that laplacian is zero
        let daydy = -daxdx - dazdz;
        let partials = Matrix3::new([
            [daxdx, daxdy, daxdz],
            [daxdy, daydy, daydz],
            [daxdz, daydz, dazdz],
        ]) * self.gravity_constant
            / self.radius.powi(3);

        (accel, partials)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum256_pd(v: std::arch::x86_64::__m256d) -> f64 {
        use std::arch::x86_64::*;
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum2 = _mm_add_pd(lo, hi);
        let high64 = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_sd(sum2, high64))
    }

    /// Fill sub-diagonal `k = 1` for `m = 0..=m_lim` using 4-wide aligned AVX2.
    ///
    /// # Safety
    /// Caller must ensure `avx2` is enabled, all pointers are 32-byte aligned into
    /// `AVX2_RING_LEN`-element rows, and `v0`/`w0` are initialized through the 4-element
    /// block covering `m_lim`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn legendre_row1_avx2(
        zfac: f64,
        m_lim: usize,
        v0: *const f64,
        w0: *const f64,
        v1: *mut f64,
        w1: *mut f64,
    ) {
        use std::arch::x86_64::*;
        let vstep = _mm256_set1_pd(8.0 * zfac);
        let mut vdz = _mm256_mul_pd(_mm256_setr_pd(1.0, 3.0, 5.0, 7.0), _mm256_set1_pd(zfac));
        let mut m = 0usize;
        while m <= m_lim {
            let vv0 = _mm256_load_pd(v0.add(m));
            let vw0 = _mm256_load_pd(w0.add(m));
            _mm256_store_pd(v1.add(m), _mm256_mul_pd(vdz, vv0));
            _mm256_store_pd(w1.add(m), _mm256_mul_pd(vdz, vw0));
            vdz = _mm256_add_pd(vdz, vstep);
            m += 4;
        }
    }

    /// Fill sub-diagonal `k >= 2` for `m = 0..=m_lim` using 4-wide aligned AVX2+FMA.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` are enabled, `k < MAX_COEFF_DIM`,
    /// all pointers are 32-byte aligned into `AVX2_RING_LEN`-element rows, and
    /// `v_m2`/`w_m2`/`v_m1`/`w_m1` are initialized through the 4-element block covering `m_lim`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn legendre_row_k_avx2(
        k: usize,
        zfac: f64,
        rfac: f64,
        m_lim: usize,
        v_m2: *const f64,
        w_m2: *const f64,
        v_m1: *const f64,
        w_m1: *const f64,
        v_cur: *mut f64,
        w_cur: *mut f64,
    ) {
        use std::arch::x86_64::*;
        let inv_k = *INV_K.get_unchecked(k);
        let zk = zfac * inv_k;
        let rk = rfac * inv_k;
        let two_k_m1 = (2 * k - 1) as f64;
        let k_m1 = (k - 1) as f64;

        let vbase = _mm256_setr_pd(0.0, 2.0, 4.0, 6.0);
        let mut vd = _mm256_mul_pd(
            _mm256_add_pd(vbase, _mm256_set1_pd(two_k_m1)),
            _mm256_set1_pd(zk),
        );
        let mut vd2 = _mm256_mul_pd(
            _mm256_add_pd(vbase, _mm256_set1_pd(k_m1)),
            _mm256_set1_pd(rk),
        );
        let vstep_z = _mm256_set1_pd(8.0 * zk);
        let vstep_r = _mm256_set1_pd(8.0 * rk);

        let mut m = 0usize;
        while m <= m_lim {
            let vm1 = _mm256_load_pd(v_m1.add(m));
            let vm2 = _mm256_load_pd(v_m2.add(m));
            let wm1 = _mm256_load_pd(w_m1.add(m));
            let wm2 = _mm256_load_pd(w_m2.add(m));

            let vres = _mm256_fmsub_pd(vd, vm1, _mm256_mul_pd(vd2, vm2));
            let wres = _mm256_fmsub_pd(vd, wm1, _mm256_mul_pd(vd2, wm2));
            _mm256_store_pd(v_cur.add(m), vres);
            _mm256_store_pd(w_cur.add(m), wres);

            vd = _mm256_add_pd(vd, vstep_z);
            vd2 = _mm256_add_pd(vd2, vstep_r);
            m += 4;
        }
    }

    /// Accumulate `m = m_start..=m_hi` acceleration terms for sub-diagonal `k` using AVX2+FMA.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn accel_m_range_avx2(
        m_start: usize,
        m_hi: usize,
        f1: f64,
        f21: f64,
        c_ptr: *const f64,
        s_ptr: *const f64,
        v0: *const f64,
        w0: *const f64,
        v1: *const f64,
        w1: *const f64,
        v2: *const f64,
        w2: *const f64,
        vax: &mut std::arch::x86_64::__m256d,
        vay: &mut std::arch::x86_64::__m256d,
        vaz: &mut std::arch::x86_64::__m256d,
        ax_m: &mut f64,
        ay_m: &mut f64,
        az: &mut f64,
    ) {
        use std::arch::x86_64::*;
        let mut m = m_start;
        if m + 3 <= m_hi {
            let mut s_cvm1 = _mm256_setzero_pd();
            let mut s_cvp1 = _mm256_setzero_pd();
            let mut s_svm1 = _mm256_setzero_pd();
            let mut s_svp1 = _mm256_setzero_pd();
            let mut s_cv0 = _mm256_setzero_pd();

            while m + 3 <= m_hi {
                let c = _mm256_loadu_pd(c_ptr.add(m));
                let s = _mm256_loadu_pd(s_ptr.add(m));

                let vm1 = _mm256_loadu_pd(v2.add(m - 1));
                let wm1 = _mm256_loadu_pd(w2.add(m - 1));
                let vm = _mm256_loadu_pd(v1.add(m));
                let wm = _mm256_loadu_pd(w1.add(m));
                let vp1 = _mm256_loadu_pd(v0.add(m + 1));
                let wp1 = _mm256_loadu_pd(w0.add(m + 1));

                s_cvm1 = _mm256_add_pd(s_cvm1, _mm256_fmadd_pd(c, vm1, _mm256_mul_pd(s, wm1)));
                s_cvp1 = _mm256_add_pd(s_cvp1, _mm256_fmadd_pd(c, vp1, _mm256_mul_pd(s, wp1)));
                s_svm1 = _mm256_add_pd(s_svm1, _mm256_fmsub_pd(s, vm1, _mm256_mul_pd(c, wm1)));
                s_svp1 = _mm256_add_pd(s_svp1, _mm256_fmsub_pd(s, vp1, _mm256_mul_pd(c, wp1)));
                s_cv0 = _mm256_add_pd(s_cv0, _mm256_fmadd_pd(c, vm, _mm256_mul_pd(s, wm)));

                m += 4;
            }

            let vf1 = _mm256_set1_pd(f1);
            let vf21 = _mm256_set1_pd(f21);
            *vax = _mm256_add_pd(*vax, _mm256_fmsub_pd(vf21, s_cvm1, s_cvp1));
            *vay = _mm256_add_pd(*vay, _mm256_fmadd_pd(vf21, s_svm1, s_svp1));
            *vaz = _mm256_fnmadd_pd(vf1, s_cv0, *vaz);
        }
        while m <= m_hi {
            let cnm = *c_ptr.add(m);
            let snm = *s_ptr.add(m);
            let vm1 = *v2.add(m - 1);
            let wm1 = *w2.add(m - 1);
            let vm = *v1.add(m);
            let wm = *w1.add(m);
            let vp1 = *v0.add(m + 1);
            let wp1 = *w0.add(m + 1);

            *ax_m += f21.mul_add(
                cnm.mul_add(vm1, snm * wm1),
                (-cnm).mul_add(vp1, -(snm * wp1)),
            );
            *ay_m += f21.mul_add(
                (-cnm).mul_add(wm1, snm * vm1),
                (-cnm).mul_add(wp1, snm * vp1),
            );
            *az -= f1 * cnm.mul_add(vm, snm * wm);
            m += 1;
        }
    }

    /// Accumulate `m = 2..=m_hi` partial-derivative terms for sub-diagonal `k` using two
    /// register-pressure-free AVX2+FMA passes (even-offset `r0/r2/r4` then odd-offset `r1/r3`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn partials_m2_range_avx2(
        m_hi: usize,
        f1: f64,
        f21: f64,
        f31: f64,
        f41: f64,
        c_ptr: *const f64,
        s_ptr: *const f64,
        v0: *const f64,
        w0: *const f64,
        v1: *const f64,
        w1: *const f64,
        v2: *const f64,
        w2: *const f64,
        v3: *const f64,
        w3: *const f64,
        v4: *const f64,
        w4: *const f64,
        vdaxdx: &mut std::arch::x86_64::__m256d,
        vdaxdy: &mut std::arch::x86_64::__m256d,
        vdaxdz: &mut std::arch::x86_64::__m256d,
        vdaydz: &mut std::arch::x86_64::__m256d,
        vdazdz: &mut std::arch::x86_64::__m256d,
        daxdx_m: &mut f64,
        daxdy_m: &mut f64,
        daxdz_m: &mut f64,
        daydz_m: &mut f64,
        dazdz: &mut f64,
    ) {
        use std::arch::x86_64::*;
        let mut m = 2usize;
        if m + 3 <= m_hi {
            // Pass A: daxdx, daxdy, dazdz (rows r4[m-2], r2[m], r0[m+2]) — 5 accumulators, 0 spills.
            let mut s_cmm2 = _mm256_setzero_pd();
            let mut s_cm0 = _mm256_setzero_pd();
            let mut s_cmp2 = _mm256_setzero_pd();
            let mut s_smm2 = _mm256_setzero_pd();
            let mut s_smp2 = _mm256_setzero_pd();

            let mut m_a = m;
            while m_a + 3 <= m_hi {
                let c = _mm256_loadu_pd(c_ptr.add(m_a));
                let s = _mm256_loadu_pd(s_ptr.add(m_a));

                let vmm2 = _mm256_loadu_pd(v4.add(m_a - 2));
                let wmm2 = _mm256_loadu_pd(w4.add(m_a - 2));
                let vm = _mm256_loadu_pd(v2.add(m_a));
                let wm = _mm256_loadu_pd(w2.add(m_a));
                let vmp2 = _mm256_loadu_pd(v0.add(m_a + 2));
                let wmp2 = _mm256_loadu_pd(w0.add(m_a + 2));

                s_cmm2 = _mm256_add_pd(s_cmm2, _mm256_fmadd_pd(c, vmm2, _mm256_mul_pd(s, wmm2)));
                s_cm0 = _mm256_add_pd(s_cm0, _mm256_fmadd_pd(c, vm, _mm256_mul_pd(s, wm)));
                s_cmp2 = _mm256_add_pd(s_cmp2, _mm256_fmadd_pd(c, vmp2, _mm256_mul_pd(s, wmp2)));
                s_smm2 = _mm256_add_pd(s_smm2, _mm256_fmsub_pd(s, vmm2, _mm256_mul_pd(c, wmm2)));
                s_smp2 = _mm256_add_pd(s_smp2, _mm256_fmsub_pd(c, wmp2, _mm256_mul_pd(s, vmp2)));

                m_a += 4;
            }

            let vf21 = _mm256_set1_pd(f21);
            let vf41 = _mm256_set1_pd(f41);
            let daz_k = _mm256_mul_pd(vf21, s_cm0);
            *vdazdz = _mm256_add_pd(*vdazdz, daz_k);
            *vdaxdx = _mm256_add_pd(
                *vdaxdx,
                _mm256_fmadd_pd(
                    vf41,
                    s_cmm2,
                    _mm256_fnmadd_pd(_mm256_set1_pd(2.0), daz_k, s_cmp2),
                ),
            );
            *vdaxdy = _mm256_add_pd(*vdaxdy, _mm256_fmadd_pd(vf41, s_smm2, s_smp2));

            // Pass B: daxdz, daydz (rows r3[m-1], r1[m+1]) — 4 accumulators, 0 spills.
            let mut s_cmm1 = _mm256_setzero_pd();
            let mut s_cmp1 = _mm256_setzero_pd();
            let mut s_smm1 = _mm256_setzero_pd();
            let mut s_smp1 = _mm256_setzero_pd();

            let mut m_b = m;
            while m_b + 3 <= m_hi {
                let c = _mm256_loadu_pd(c_ptr.add(m_b));
                let s = _mm256_loadu_pd(s_ptr.add(m_b));

                let vmm1 = _mm256_loadu_pd(v3.add(m_b - 1));
                let wmm1 = _mm256_loadu_pd(w3.add(m_b - 1));
                let vmp1 = _mm256_loadu_pd(v1.add(m_b + 1));
                let wmp1 = _mm256_loadu_pd(w1.add(m_b + 1));

                s_cmm1 = _mm256_add_pd(s_cmm1, _mm256_fmadd_pd(c, vmm1, _mm256_mul_pd(s, wmm1)));
                s_cmp1 = _mm256_add_pd(s_cmp1, _mm256_fmadd_pd(c, vmp1, _mm256_mul_pd(s, wmp1)));
                s_smm1 = _mm256_add_pd(s_smm1, _mm256_fmsub_pd(c, wmm1, _mm256_mul_pd(s, vmm1)));
                s_smp1 = _mm256_add_pd(s_smp1, _mm256_fmsub_pd(c, wmp1, _mm256_mul_pd(s, vmp1)));

                m_b += 4;
            }

            let vf1 = _mm256_set1_pd(f1);
            let vf31 = _mm256_set1_pd(f31);
            *vdaxdz = _mm256_add_pd(
                *vdaxdz,
                _mm256_fmsub_pd(vf1, s_cmp1, _mm256_mul_pd(vf31, s_cmm1)),
            );
            *vdaydz = _mm256_add_pd(
                *vdaydz,
                _mm256_fmadd_pd(vf1, s_smp1, _mm256_mul_pd(vf31, s_smm1)),
            );

            m = m_a;
        }
        while m <= m_hi {
            let cnm = *c_ptr.add(m);
            let snm = *s_ptr.add(m);
            let vnp2mm2 = *v4.add(m - 2);
            let wnp2mm2 = *w4.add(m - 2);
            let vnp2mm1 = *v3.add(m - 1);
            let wnp2mm1 = *w3.add(m - 1);
            let vnp2m = *v2.add(m);
            let wnp2m = *w2.add(m);
            let vnp2mp1 = *v1.add(m + 1);
            let wnp2mp1 = *w1.add(m + 1);
            let vnp2mp2 = *v0.add(m + 2);
            let wnp2mp2 = *w0.add(m + 2);

            let cm_0 = cnm.mul_add(vnp2m, snm * wnp2m);
            let daz_term = f21 * cm_0;
            *dazdz += daz_term;

            *daxdx_m += f41.mul_add(
                cnm.mul_add(vnp2mm2, snm * wnp2mm2),
                2.0f64.mul_add(-daz_term, cnm.mul_add(vnp2mp2, snm * wnp2mp2)),
            );
            *daxdy_m += f41.mul_add(
                -cnm.mul_add(wnp2mm2, -(snm * vnp2mm2)),
                cnm.mul_add(wnp2mp2, -(snm * vnp2mp2)),
            );
            *daxdz_m += f1.mul_add(
                cnm.mul_add(vnp2mp1, snm * wnp2mp1),
                -(f31 * cnm.mul_add(vnp2mm1, snm * wnp2mm1)),
            );
            *daydz_m += f1.mul_add(
                cnm.mul_add(wnp2mp1, -(snm * vnp2mp1)),
                f31 * cnm.mul_add(wnp2mm1, -(snm * vnp2mm1)),
            );
            m += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn accel_avx2_fma(&self, pos: &Vector3, degree: usize, max_order: usize) -> Vector3 {
        use std::arch::x86_64::*;
        use std::mem::MaybeUninit;

        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = degree + 1;
        let m_lim = |r: usize| (max_order + 1).min(max_r - r);

        let mut v_ring = MaybeUninit::<AlignedRows<3>>::uninit();
        let mut w_ring = MaybeUninit::<AlignedRows<3>>::uninit();
        let vp = v_ring.as_mut_ptr() as *mut [f64; AVX2_RING_LEN];
        let wp = w_ring.as_mut_ptr() as *mut [f64; AVX2_RING_LEN];
        let row_v = |i: usize| (*vp.add(i)).as_mut_ptr();
        let row_w = |i: usize| (*wp.add(i)).as_mut_ptr();

        // Row 0 (diagonal k = 0)
        {
            let lim0 = m_lim(0);
            let mut vmm = self.radius / rsq.sqrt();
            let mut wmm = 0.0;
            let v0 = row_v(0);
            let w0 = row_w(0);
            *v0 = vmm;
            *w0 = wmm;
            for m in 1..=lim0 {
                let d = (2 * m - 1) as f64;
                let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
                let wn = d * xfac.mul_add(wmm, yfac * vmm);
                *v0.add(m) = vn;
                *w0.add(m) = wn;
                vmm = vn;
                wmm = wn;
            }
            let pad_end = (lim0 + 4) & !3;
            for m in (lim0 + 1)..pad_end {
                *v0.add(m) = 0.0;
                *w0.add(m) = 0.0;
            }
        }
        // Row 1 (k = 1)
        Self::legendre_row1_avx2(zfac, m_lim(1), row_v(0), row_w(0), row_v(1), row_w(1));
        // Row 2 (k = 2)
        Self::legendre_row_k_avx2(
            2,
            zfac,
            rfac,
            m_lim(2),
            row_v(0),
            row_w(0),
            row_v(1),
            row_w(1),
            row_v(2),
            row_w(2),
        );

        let (mut r0, mut r1, mut r2) = (0usize, 1usize, 2usize);
        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;
        let mut vax = _mm256_setzero_pd();
        let mut vay = _mm256_setzero_pd();
        let mut vaz = _mm256_setzero_pd();

        let c_base = self.c_diag.as_ptr();
        let s_base = self.s_diag.as_ptr();

        for k in 0..=degree {
            let off = *self.diag_offsets.get_unchecked(k);
            let c_ptr = c_base.add(off);
            let s_ptr = s_base.add(off);
            let m_hi = max_order.min(degree - k);

            let v0 = row_v(r0);
            let w0 = row_w(r0);
            let v1 = row_v(r1);
            let w1 = row_w(r1);

            let f1 = (k + 1) as f64;
            let c0 = *c_ptr;
            ax0 -= c0 * *v0.add(1);
            ay0 -= c0 * *w0.add(1);
            az -= f1 * c0 * *v1;

            if m_hi >= 1 {
                let f21 = ((k + 2) * (k + 1)) as f64;
                Self::accel_m_range_avx2(
                    1,
                    m_hi,
                    f1,
                    f21,
                    c_ptr,
                    s_ptr,
                    v0,
                    w0,
                    v1,
                    w1,
                    row_v(r2),
                    row_w(r2),
                    &mut vax,
                    &mut vay,
                    &mut vaz,
                    &mut ax_m,
                    &mut ay_m,
                    &mut az,
                );
            }

            if k < degree {
                (r0, r1, r2) = (r1, r2, r0);
                let next_r = k + 3;
                if next_r <= max_r {
                    Self::legendre_row_k_avx2(
                        next_r,
                        zfac,
                        rfac,
                        m_lim(next_r),
                        row_v(r0),
                        row_w(r0),
                        row_v(r1),
                        row_w(r1),
                        row_v(r2),
                        row_w(r2),
                    );
                }
            }
        }

        ax_m += Self::hsum256_pd(vax);
        ay_m += Self::hsum256_pd(vay);
        az += Self::hsum256_pd(vaz);

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn accel_and_partials_avx2_fma(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        use std::arch::x86_64::*;
        use std::mem::MaybeUninit;

        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = degree + 2;
        let m_lim = |r: usize| (max_order + 2).min(max_r - r);

        let mut v_ring = MaybeUninit::<AlignedRows<5>>::uninit();
        let mut w_ring = MaybeUninit::<AlignedRows<5>>::uninit();
        let vp = v_ring.as_mut_ptr() as *mut [f64; AVX2_RING_LEN];
        let wp = w_ring.as_mut_ptr() as *mut [f64; AVX2_RING_LEN];
        let row_v = |i: usize| (*vp.add(i)).as_mut_ptr();
        let row_w = |i: usize| (*wp.add(i)).as_mut_ptr();

        // Row 0 (diagonal k = 0)
        {
            let lim0 = m_lim(0);
            let mut vmm = self.radius / rsq.sqrt();
            let mut wmm = 0.0;
            let v0 = row_v(0);
            let w0 = row_w(0);
            *v0 = vmm;
            *w0 = wmm;
            for m in 1..=lim0 {
                let d = (2 * m - 1) as f64;
                let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
                let wn = d * xfac.mul_add(wmm, yfac * vmm);
                *v0.add(m) = vn;
                *w0.add(m) = wn;
                vmm = vn;
                wmm = wn;
            }
            let pad_end = (lim0 + 4) & !3;
            for m in (lim0 + 1)..pad_end {
                *v0.add(m) = 0.0;
                *w0.add(m) = 0.0;
            }
        }
        Self::legendre_row1_avx2(zfac, m_lim(1), row_v(0), row_w(0), row_v(1), row_w(1));
        let prefill_max = max_r.min(4);
        for r in 2..=prefill_max {
            Self::legendre_row_k_avx2(
                r,
                zfac,
                rfac,
                m_lim(r),
                row_v(r - 2),
                row_w(r - 2),
                row_v(r - 1),
                row_w(r - 1),
                row_v(r),
                row_w(r),
            );
        }

        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (0usize, 1usize, 2usize, 3usize, 4usize);
        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;
        let mut vax = _mm256_setzero_pd();
        let mut vay = _mm256_setzero_pd();
        let mut vaz = _mm256_setzero_pd();

        let mut daxdx0 = 0.0;
        let mut daxdy0 = 0.0;
        let mut daxdz0 = 0.0;
        let mut daydz0 = 0.0;
        let mut dazdz = 0.0;
        let mut daxdx_m = 0.0;
        let mut daxdy_m = 0.0;
        let mut daxdz_m = 0.0;
        let mut daydz_m = 0.0;
        let mut vdaxdx = _mm256_setzero_pd();
        let mut vdaxdy = _mm256_setzero_pd();
        let mut vdaxdz = _mm256_setzero_pd();
        let mut vdaydz = _mm256_setzero_pd();
        let mut vdazdz = _mm256_setzero_pd();

        let c_base = self.c_diag.as_ptr();
        let s_base = self.s_diag.as_ptr();

        for k in 0..=degree {
            let off = *self.diag_offsets.get_unchecked(k);
            let c_ptr = c_base.add(off);
            let s_ptr = s_base.add(off);
            let m_hi = max_order.min(degree - k);

            let v0 = row_v(r0);
            let w0 = row_w(r0);
            let v1 = row_v(r1);
            let w1 = row_w(r1);
            let v2 = row_v(r2);
            let w2 = row_w(r2);

            let f1 = (k + 1) as f64;
            let f21 = (f1 + 1.0) * f1;

            // m = 0 (accel + partials)
            let c0 = *c_ptr;
            ax0 -= c0 * *v0.add(1);
            ay0 -= c0 * *w0.add(1);
            az -= f1 * c0 * *v1;

            let v_np2_0 = *v2;
            daxdx0 += c0 * f21.mul_add(-v_np2_0, *v0.add(2));
            daxdy0 += c0 * *w0.add(2);
            daxdz0 += f1 * c0 * *v1.add(1);
            daydz0 += f1 * c0 * *w1.add(1);
            dazdz += f21 * c0 * v_np2_0;

            if m_hi >= 1 {
                let f31 = (f1 + 2.0) * f21;
                let v3 = row_v(r3);
                let w3 = row_w(r3);

                // Accel for m = 1..=m_hi
                Self::accel_m_range_avx2(
                    1, m_hi, f1, f21, c_ptr, s_ptr, v0, w0, v1, w1, v2, w2, &mut vax, &mut vay,
                    &mut vaz, &mut ax_m, &mut ay_m, &mut az,
                );

                // Partials for m = 1
                {
                    let cnm = *c_ptr.add(1);
                    let snm = *s_ptr.add(1);
                    let vnp2mm1 = *v3;
                    let wnp2mm1 = *w3;
                    let vnp2m = *v2.add(1);
                    let wnp2m = *w2.add(1);
                    let vnp2mp1 = *v1.add(2);
                    let wnp2mp1 = *w1.add(2);
                    let vnp2mp2 = *v0.add(3);
                    let wnp2mp2 = *w0.add(3);

                    daxdx_m += f21.mul_add(
                        -(3.0 * cnm).mul_add(vnp2m, snm * wnp2m),
                        cnm.mul_add(vnp2mp2, snm * wnp2mp2),
                    );
                    daxdy_m += f21.mul_add(
                        -cnm.mul_add(wnp2m, snm * vnp2m),
                        cnm.mul_add(wnp2mp2, -(snm * vnp2mp2)),
                    );
                    daxdz_m += f1.mul_add(
                        cnm.mul_add(vnp2mp1, snm * wnp2mp1),
                        -(f31 * cnm.mul_add(vnp2mm1, snm * wnp2mm1)),
                    );
                    daydz_m += f1.mul_add(
                        cnm.mul_add(wnp2mp1, -(snm * vnp2mp1)),
                        f31 * cnm.mul_add(wnp2mm1, -(snm * vnp2mm1)),
                    );
                    dazdz += f21 * cnm.mul_add(vnp2m, snm * wnp2m);
                }

                // Partials for m = 2..=m_hi (4-wide AVX2+FMA)
                if m_hi >= 2 {
                    let f41 = (f1 + 3.0) * f31;
                    Self::partials_m2_range_avx2(
                        m_hi,
                        f1,
                        f21,
                        f31,
                        f41,
                        c_ptr,
                        s_ptr,
                        v0,
                        w0,
                        v1,
                        w1,
                        v2,
                        w2,
                        v3,
                        w3,
                        row_v(r4),
                        row_w(r4),
                        &mut vdaxdx,
                        &mut vdaxdy,
                        &mut vdaxdz,
                        &mut vdaydz,
                        &mut vdazdz,
                        &mut daxdx_m,
                        &mut daxdy_m,
                        &mut daxdz_m,
                        &mut daydz_m,
                        &mut dazdz,
                    );
                }
            }

            if k < degree {
                (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r0);
                let next_r = k + 5;
                if next_r <= max_r {
                    Self::legendre_row_k_avx2(
                        next_r,
                        zfac,
                        rfac,
                        m_lim(next_r),
                        row_v(r2),
                        row_w(r2),
                        row_v(r3),
                        row_w(r3),
                        row_v(r4),
                        row_w(r4),
                    );
                }
            }
        }

        ax_m += Self::hsum256_pd(vax);
        ay_m += Self::hsum256_pd(vay);
        az += Self::hsum256_pd(vaz);

        daxdx_m += Self::hsum256_pd(vdaxdx);
        daxdy_m += Self::hsum256_pd(vdaxdy);
        daxdz_m += Self::hsum256_pd(vdaxdz);
        daydz_m += Self::hsum256_pd(vdaydz);
        dazdz += Self::hsum256_pd(vdazdz);

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        let accel =
            numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius;

        let daxdx = 0.5 * daxdx0 + 0.25 * daxdx_m;
        let daxdy = 0.5 * daxdy0 + 0.25 * daxdy_m;
        let daxdz = daxdz0 + 0.5 * daxdz_m;
        let daydz = daydz0 + 0.5 * daydz_m;
        let daydy = -daxdx - dazdz;
        let partials = Matrix3::new([
            [daxdx, daxdy, daxdz],
            [daxdy, daydy, daydz],
            [daxdz, daydz, dazdz],
        ]) * self.gravity_constant
            / self.radius.powi(3);

        (accel, partials)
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

        // Create matrix with lookup values. Cap the stored table at the
        // largest degree the evaluator can use (see `MAX_COEFF_DIM`); higher
        // coefficients in the file are unused and would only hurt cache
        // locality.
        let table_dim = (max_degree + 1).min(MAX_COEFF_DIM);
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

        let mut d1 = DivisorTable::zeros();
        let mut d2 = DivisorTable::zeros();
        for m in 0..(MAX_COEFF_DIM - 1) {
            if m > 0 {
                d1[(m, m)] = (2 * m - 1) as f64
            }
            let n = m + 1;
            d1[(n, m)] = (2 * n - 1) as f64 / (n - m) as f64;
            for n in (m + 2)..(MAX_COEFF_DIM - 1) {
                d1[(n, m)] = (2 * n - 1) as f64 / (n - m) as f64;
                d2[(n, m)] = (n + m - 1) as f64 / (n - m) as f64;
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
            coeffs: cs,
            divisor_table: d1,
            divisor_table2: d2,
            c_diag,
            s_diag,
            diag_offsets,
            c_low,
            s_low,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::consts::OMEGA_EARTH;
    use crate::itrfcoord::ITRFCoord;
    use crate::mathtypes::Vector3;
    use approx::assert_relative_eq;

    const TINY_MODEL: &str = "\
modelname test
earth_gravity_constant 3.986004415e14
radius 6378136.3
max_degree 4
end_of_head
gfc 0 0 1.0 0.0
gfc 2 0 -4.841653e-4 0.0
gfc 2 2 2.439383e-6 -1.400273e-6
";

    #[test]
    fn tide_system_from_header_spellings() {
        for (s, want) in [
            ("tide_free", TideSystem::TideFree),
            ("zero_tide", TideSystem::ZeroTide),
            ("zero tide", TideSystem::ZeroTide), // ITU_GRACE16 spelling
            ("Zero-Tide", TideSystem::ZeroTide),
            ("mean_tide", TideSystem::MeanTide),
            ("unknown", TideSystem::Unknown),
            ("", TideSystem::Unknown),
        ] {
            assert_eq!(TideSystem::from_header(s), want, "{s:?}");
        }
        let with = |v: &str| {
            TINY_MODEL.replacen(
                "max_degree 4\n",
                &format!("max_degree 4\ntide_system {v}\n"),
                1,
            )
        };
        assert_eq!(
            Gravity::parse(&with("zero tide")).unwrap().tide_system,
            TideSystem::ZeroTide
        );
        assert_eq!(
            Gravity::parse(&with("tide_free")).unwrap().tide_system,
            TideSystem::TideFree
        );
        assert_eq!(
            Gravity::parse(&with("mean_tide")).unwrap().tide_system,
            TideSystem::MeanTide
        );
        assert!(TideSystem::MeanTide.includes_permanent_tide());
        assert!(TideSystem::ZeroTide.includes_permanent_tide());
        assert!(!TideSystem::TideFree.includes_permanent_tide());
        assert!(!TideSystem::Unknown.includes_permanent_tide());
    }

    #[test]
    fn tide_system_classified_from_c20_without_header() {
        // TINY_MODEL has no tide_system line and EGM96's C20 → tide-free.
        assert_eq!(
            Gravity::parse(TINY_MODEL).unwrap().tide_system,
            TideSystem::TideFree
        );
        // JGM3's C20 (4.2e-9 more negative) → zero-tide.
        let zt = TINY_MODEL.replace("-4.841653e-4", "-4.841695e-4");
        assert_eq!(
            Gravity::parse(&zt).unwrap().tide_system,
            TideSystem::ZeroTide
        );
        // A C20 that is not Earth's (a synthetic or non-Earth body) → unknown.
        let other = TINY_MODEL.replace("-4.841653e-4", "-2.0e-4");
        assert_eq!(
            Gravity::parse(&other).unwrap().tide_system,
            TideSystem::Unknown
        );
        // A model that stops below degree 2 has no C20 to classify.
        let deg1 = "modelname t\nearth_gravity_constant 3.986e14\nradius 6378136.3\nmax_degree 1\nend_of_head\ngfc 0 0 1.0 0.0\n";
        assert_eq!(
            Gravity::parse(deg1).unwrap().tide_system,
            TideSystem::Unknown
        );
        assert_eq!(
            TideSystem::classify_c20(-4.84165371736e-4),
            TideSystem::TideFree
        );
        assert_eq!(
            TideSystem::classify_c20(-4.84169548456e-4),
            TideSystem::ZeroTide
        );
    }

    /// A `tide_system` header value that is not recognised is treated like
    /// no header: the model is classified from C̄20 (it used to stay
    /// `Unknown`, skipping the permanent-tide handling of a zero-tide model).
    #[test]
    fn unrecognised_tide_header_falls_back_to_c20() {
        let with = |v: &str, c20: &str| {
            TINY_MODEL
                .replacen(
                    "max_degree 4\n",
                    &format!("max_degree 4\ntide_system {v}\n"),
                    1,
                )
                .replace("-4.841653e-4", c20)
        };
        for v in ["unknown", "conventional", "zero-ish"] {
            assert_eq!(
                Gravity::parse(&with(v, "-4.841653e-4"))
                    .unwrap()
                    .tide_system,
                TideSystem::TideFree,
                "{v}"
            );
            assert_eq!(
                Gravity::parse(&with(v, "-4.841695e-4"))
                    .unwrap()
                    .tide_system,
                TideSystem::ZeroTide,
                "{v}"
            );
            assert_eq!(
                Gravity::parse(&with(v, "-2.0e-4")).unwrap().tide_system,
                TideSystem::Unknown,
                "{v}"
            );
        }
    }

    /// An ICGEM `norm unnormalized` file holds the coefficients as used and
    /// is not de-normalized a second time (it used to be, scaling C22 by
    /// ~0.26); an unknown `norm` value is refused.
    #[test]
    fn unnormalized_header_is_honoured() {
        let g = Gravity::parse(TINY_MODEL).unwrap();
        let unnorm = format!(
            "modelname test\nearth_gravity_constant 3.986004415e14\nradius 6378136.3\n\
             max_degree 4\nnorm unnormalized\nend_of_head\n\
             gfc 0 0 {:e} 0.0\ngfc 2 0 {:e} 0.0\ngfc 2 2 {:e} {:e}\n",
            g.coeffs[(0, 0)],
            g.coeffs[(2, 0)],
            g.coeffs[(2, 2)],
            g.coeffs[(1, 2)],
        );
        let u = Gravity::parse(&unnorm).unwrap();
        for (n, m) in [(0, 0), (2, 0), (2, 2), (1, 2)] {
            assert_relative_eq!(u.coeffs[(n, m)], g.coeffs[(n, m)], max_relative = 1e-14);
        }
        // Classified from the normalized C̄20 it corresponds to.
        assert_eq!(u.tide_system, g.tide_system);
        let pos = numeris::vector![7.0e6, 1.0e6, 2.0e6];
        let (au, ag) = (u.accel(&pos, 4, 4), g.accel(&pos, 4, 4));
        assert!((au - ag).norm() / ag.norm() < 1e-13);

        let explicit =
            TINY_MODEL.replacen("max_degree 4\n", "max_degree 4\nnorm fully_normalized\n", 1);
        assert_eq!(Gravity::parse(&explicit).unwrap().coeffs, g.coeffs);
        let bogus = TINY_MODEL.replacen("max_degree 4\n", "max_degree 4\nnorm geodesy\n", 1);
        assert!(matches!(Gravity::parse(&bogus), Err(Error::InvalidLine(_))));
    }

    /// A header without a positive GM or radius is refused at parse time
    /// (a missing radius used to give NaN accelerations, a missing GM a
    /// zero field).
    #[test]
    fn missing_gm_or_radius_is_an_error() {
        for (from, to) in [
            ("earth_gravity_constant 3.986004415e14\n", ""),
            ("radius 6378136.3\n", ""),
            (
                "earth_gravity_constant 3.986004415e14",
                "earth_gravity_constant 0.0",
            ),
            ("radius 6378136.3", "radius -6378136.3"),
        ] {
            let txt = TINY_MODEL.replacen(from, to, 1);
            assert_ne!(txt, TINY_MODEL);
            assert!(
                matches!(Gravity::parse(&txt), Err(Error::InvalidLine(_))),
                "{from:?} -> {to:?}"
            );
        }
    }

    #[test]
    fn builtin_models_tide_systems() {
        // Header-declared: EGM96 / EGM2008 tide_free. Headerless, by value:
        // JGM2 tide-free, JGM3 zero-tide. (The forces guide once listed
        // JGM2 as zero-tide; its C20 says otherwise.)
        assert_eq!(egm96().tide_system, TideSystem::TideFree);
        assert_eq!(egm2008().tide_system, TideSystem::TideFree);
        assert_eq!(jgm2().tide_system, TideSystem::TideFree);
        assert_eq!(jgm3().tide_system, TideSystem::ZeroTide);
        // ITU_GRACE16 is downloaded on demand; only check it when available.
        if let Ok(g) = ensure_loaded(GravityModel::ITUGrace16) {
            assert_eq!(g.tide_system, TideSystem::ZeroTide);
            assert!(is_loaded(GravityModel::ITUGrace16));
        }
    }

    #[test]
    fn parse_fortran_d_exponents() {
        // EGM2008 writes its C00 row as `1.0d0`; GGM05 uses D in the header.
        let txt = TINY_MODEL
            .replace(
                "earth_gravity_constant 3.986004415e14",
                "earth_gravity_constant 0.3986004415D+15",
            )
            .replace("gfc 0 0 1.0 0.0", "gfc 0 0 1.0d0 0.0d0");
        let g = Gravity::parse(&txt).unwrap();
        assert_eq!(g.gravity_constant, 3.986004415e14);
        assert_eq!(g.coeffs[(0, 0)], 1.0);
        assert!(Gravity::parse(&TINY_MODEL.replace("gfc 0 0 1.0 0.0", "gfc 0 0 abc 0.0")).is_err());
    }

    #[test]
    fn parse_icgem2_time_variable_rows() {
        // `gfct` is the static part (read); trnd/asin/acos describe the
        // time variation (skipped); anything else is an error.
        let txt = format!(
            "{TINY_MODEL}gfct 3 0 9.5e-7 0.0 0.0 0.0 20050101.0000\n\
             trnd 3 0 1.0e-11 0.0 0.0 0.0\n\
             asin 3 0 2.0e-11 0.0 0.0 0.0 1.0\n\
             acos 3 0 3.0e-11 0.0 0.0 0.0 1.0\n\n"
        );
        let g = Gravity::parse(&txt).unwrap();
        let g0 = Gravity::parse(TINY_MODEL).unwrap();
        assert!(g.coeffs[(3, 0)] != 0.0, "gfct row read as a coefficient");
        assert_eq!(g.coeffs[(2, 0)], g0.coeffs[(2, 0)], "static rows untouched");
        let bad = format!("{TINY_MODEL}bogus 3 0 1.0 0.0\n");
        assert!(matches!(Gravity::parse(&bad), Err(Error::InvalidLine(_))));
    }

    #[test]
    fn from_bytes_tolerates_latin1_header() {
        // EIGEN-6C4's header carries a Latin-1 author name; only the ASCII
        // keywords matter.
        let mut bytes = b"modelname t\xe9st\n".to_vec();
        bytes.extend_from_slice(TINY_MODEL.as_bytes());
        assert!(Gravity::from_bytes(&bytes).is_ok());
    }

    #[test]
    fn egm2008_agrees_with_egm96_at_low_degree() {
        // The two NGA models agree at the 1e-9 level in the low-degree
        // coefficients; at 400 km the degree-20 accelerations differ by
        // well under 1e-6 relative.
        let coord = ITRFCoord::from_geodetic_deg(35.0, -100.0, 400.0e3);
        let a96 = egm96().accel(&coord.itrf, 20, 20);
        let a08 = egm2008().accel(&coord.itrf, 20, 20);
        let rel = (a96 - a08).norm() / a96.norm();
        assert!(rel < 1.0e-6, "EGM96 vs EGM2008 relative difference {rel:e}");
        assert!(rel > 0.0, "the two models are not identical");
        assert_eq!(egm2008().name, "EGM2008");
        assert_eq!(GravityModel::EGM2008.to_string(), "EGM2008");
    }

    /// Textbook reference for the tests below: the potential
    /// V = μ/r Σₙ (R/r)ⁿ Σₘ Pₙₘ(sin φ)(Cₙₘ cos mλ + Sₙₘ sin mλ) with
    /// *unnormalised* Pₙₘ from the forward-column recursion and the stored
    /// (de-normalised) coefficients, differentiated by central differences.
    /// It shares nothing with the Cunningham V/W recursion the evaluator uses.
    fn reference_accel(
        g: &Gravity,
        pos: &Vector3,
        nmin: usize,
        nmax: usize,
        mmax: usize,
    ) -> Vector3 {
        let potential = |p: &Vector3| -> f64 {
            let r = p.norm();
            let t = p[2] / r;
            let u = (p[0] * p[0] + p[1] * p[1]).sqrt() / r;
            let lam = p[1].atan2(p[0]);
            let dim = nmax + 1;
            let mut pnm = vec![0.0_f64; dim * dim];
            pnm[0] = 1.0;
            for m in 1..=nmax {
                pnm[m * dim + m] = (2 * m - 1) as f64 * u * pnm[(m - 1) * dim + (m - 1)];
            }
            for m in 0..nmax {
                pnm[(m + 1) * dim + m] = (2 * m + 1) as f64 * t * pnm[m * dim + m];
                for n in (m + 2)..=nmax {
                    pnm[n * dim + m] = ((2 * n - 1) as f64 * t * pnm[(n - 1) * dim + m]
                        - (n + m - 1) as f64 * pnm[(n - 2) * dim + m])
                        / (n - m) as f64;
                }
            }
            let mut v = 0.0;
            for n in nmin..=nmax {
                let mut sum = 0.0;
                for m in 0..=n.min(mmax) {
                    let c = g.coeffs[(n, m)];
                    let s = if m > 0 { g.coeffs[(m - 1, n)] } else { 0.0 };
                    let ml = m as f64 * lam;
                    sum += pnm[n * dim + m] * (c * ml.cos() + s * ml.sin());
                }
                v += (g.radius / r).powi(n as i32) * sum;
            }
            g.gravity_constant / r * v
        };
        let h = 1.0;
        let mut a = Vector3::zeros();
        for i in 0..3 {
            let mut pp = *pos;
            pp[i] += h;
            let mut pm = *pos;
            pm[i] -= h;
            a[i] = (potential(&pp) - potential(&pm)) / (2.0 * h);
        }
        a
    }

    #[test]
    fn embedded_models_hold_degree_70() {
        // The compiled-in files hold every coefficient up to MAX_GRAVITY_DEGREE
        // (EGM96/EGM2008 truncated to it, JGM2/JGM3 natively degree 70).
        for g in [egm96(), egm2008(), jgm2(), jgm3()] {
            let n = MAX_GRAVITY_DEGREE as usize;
            assert!(
                g.coeffs.nrows() > n,
                "{}: {} rows",
                g.name,
                g.coeffs.nrows()
            );
            assert!(g.coeffs[(n, 0)] != 0.0, "{}: C(70,0) missing", g.name);
            assert!(g.coeffs[(n, n)] != 0.0, "{}: C(70,70) missing", g.name);
            assert!(g.coeffs[(n - 1, n)] != 0.0, "{}: S(70,70) missing", g.name);
        }
    }

    #[test]
    fn degree_70_matches_reference_potential() {
        // Degrees 41–70 were never exercised before the cap was raised (0.23);
        // check the full field, the new band alone and an order truncation
        // against the finite-difference reference at LEO, near the pole and
        // at GEO. The finite-difference floor is ~1e-9 relative.
        let pts = [
            ITRFCoord::from_geodetic_deg(35.0, -100.0, 400.0e3).itrf,
            ITRFCoord::from_geodetic_deg(89.0, 20.0, 400.0e3).itrf,
            ITRFCoord::from_geodetic_deg(0.0, 137.0, 400.0e3).itrf,
            ITRFCoord::from_geodetic_deg(-60.0, 45.0, 800.0e3).itrf,
        ];
        for g in [egm96(), egm2008(), jgm3()] {
            for pos in &pts {
                let a70 = g.accel(pos, 70, 70);
                let full = reference_accel(g, pos, 0, 70, 70);
                let rel = (a70 - full).norm() / full.norm();
                assert!(rel < 1.0e-7, "{} full field rel err {rel:e}", g.name);

                // Degrees 41–70 alone: a linear difference on both sides.
                let band = a70 - g.accel(pos, 40, 40);
                let band_ref = reference_accel(g, pos, 41, 70, 70);
                let rel = (band - band_ref).norm() / band_ref.norm();
                assert!(rel < 1.0e-6, "{} band 41–70 rel err {rel:e}", g.name);
                // ...and it is a real signal, not zeros from a short table.
                assert!(
                    band_ref.norm() > 1.0e-7 && band_ref.norm() < 1.0e-4,
                    "{} band 41–70 magnitude {:e}",
                    g.name,
                    band_ref.norm()
                );

                let a70o30 = g.accel(pos, 70, 30);
                let o30 = reference_accel(g, pos, 0, 70, 30);
                let rel = (a70o30 - o30).norm() / o30.norm();
                assert!(
                    rel < 1.0e-7,
                    "{} degree 70 / order 30 rel err {rel:e}",
                    g.name
                );

                let (a2, p2) = g.accel_and_partials(pos, 70, 70);
                assert_eq!(a2, a70);
                assert!(p2.as_slice().iter().all(|v| v.is_finite()));
            }
        }
        // GEO: the band is ~1e-40 m/s²; only the full field is meaningful.
        let geo = numeris::vector![42164.0e3 * 0.985, 42164.0e3 * 0.174, 0.0];
        let full = reference_accel(egm2008(), &geo, 0, 70, 70);
        let rel = (egm2008().accel(&geo, 70, 70) - full).norm() / full.norm();
        assert!(rel < 1.0e-7, "GEO rel err {rel:e}");
    }

    #[test]
    fn test_parse_rejects_order_above_degree() {
        // m > n would index outside the triangular coefficient layout
        // (panic for large m, silent aliasing for moderate m)
        let bad = format!("{}gfc 2 3 1.0 1.0\n", TINY_MODEL);
        assert!(matches!(Gravity::parse(&bad), Err(Error::InvalidLine(_))));
        // A large m used to panic on the flat matrix index
        let bad = format!("{}gfc 2 100 1.0 1.0\n", TINY_MODEL);
        assert!(Gravity::parse(&bad).is_err());
    }

    #[test]
    fn test_custom_model_degree_clamped() {
        // Requesting a degree beyond a custom low-degree model's table used
        // to index past the table (panic) or silently read S as C. It must
        // clamp to the stored degree instead.
        let g = Gravity::parse(TINY_MODEL).unwrap();
        let pos = numeris::vector![7000.0e3, 1000.0e3, 3000.0e3];
        let a_clamped = g.accel(&pos, 16, 16);
        let a_max = g.accel(&pos, 4, 4);
        assert_relative_eq!(a_clamped.norm(), a_max.norm(), max_relative = 1.0e-12);
        let (a2, p2) = g.accel_and_partials(&pos, 16, 16);
        assert!(a2.norm().is_finite());
        assert!(p2.as_slice().iter().all(|v| v.is_finite()));
        // Degree 0 no longer falls into the top dispatch arm
        let a0 = g.accel(&pos, 0, 0);
        assert!(a0.norm().is_finite());
    }

    #[test]
    fn test_gravity_order_1() {
        // Order 1 = point mass: accel should be μ/r², radially inward
        let r = 7000.0e3; // 7000 km
        let pos = numeris::vector![r, 0.0, 0.0];
        let accel = jgm3().accel(&pos, 1, 1);
        let expected_mag = crate::consts::MU_EARTH / (r * r);
        assert_relative_eq!(accel.norm(), expected_mag, max_relative = 1.0e-6);
        // Should point radially inward (negative x)
        assert!(accel[0] < 0.0);
        assert!(accel[1].abs() < 1.0e-10);
        assert!(accel[2].abs() < 1.0e-10);
    }

    #[test]
    fn test_gravity_models_agree_order1() {
        // At order 1 (point mass), all models should agree closely
        let pos = numeris::vector![7000.0e3, 1000.0e3, 3000.0e3];
        let a_jgm3 = jgm3().accel(&pos, 1, 1);
        let a_jgm2 = jgm2().accel(&pos, 1, 1);
        let a_egm96 = egm96().accel(&pos, 1, 1);
        let a_grace = itu_grace16().accel(&pos, 1, 1);
        // All should be very close (small differences due to different GM values)
        assert!((a_jgm3 - a_jgm2).norm() < 1.0e-6 * a_jgm3.norm().max(a_jgm2.norm()));
        assert!((a_jgm3 - a_egm96).norm() < 1.0e-6 * a_jgm3.norm().max(a_egm96.norm()));
        assert!((a_jgm3 - a_grace).norm() < 1.0e-6 * a_jgm3.norm().max(a_grace.norm()));
    }

    #[test]
    fn test_gravity_increases_with_order() {
        // Off-equator point: higher-order (J2 effect) should differ from order 1
        let coord = ITRFCoord::from_geodetic_deg(60.0, 30.0, 300.0e3);
        let a1 = jgm3().accel(&coord.itrf, 1, 1);
        let a16 = jgm3().accel(&coord.itrf, 16, 16);
        // They should differ (J2 effect is ~1e-3 relative)
        let diff = (a16 - a1).norm() / a1.norm();
        assert!(
            diff > 1.0e-4,
            "Order 16 vs 1 relative difference is {}, expected > 1e-4",
            diff
        );
    }

    #[test]
    fn test_gravity2() {
        // Lexington, ma
        let latitude: f64 = 42.4473;
        let longitude: f64 = -71.2272;
        let altitude: f64 = 0.0;
        let coord = ITRFCoord::from_geodetic_deg(latitude, longitude, altitude);
        let gaccel: Vector3 = jgm3().accel(&coord.itrf, 6, 6);
        let gaccel_truth =
            numeris::vector![-2.3360599811572618, 6.8730769266931615, -6.616497962860285];
        assert!((gaccel - gaccel_truth).norm() < 1.0e-6 * gaccel.norm().max(gaccel_truth.norm()));
    }

    #[test]
    fn test_gravity() {
        // Lexington, ma
        let latitude: f64 = 42.4473;
        let longitude: f64 = -71.2272;
        let altitude: f64 = 0.0;

        // reference gravity computations, using
        // JGM3 model, with 16 terms, found at:
        // http://icgem.gfz-potsdam.de/calcstat/
        // Outputs from above web page below:
        let reference_gravitation: f64 = 9.822206169031;
        // "gravity" includes centrifugal force, "gravitation" does not
        let reference_gravity: f64 = 9.803696372738;
        // Gravity deflections from normal along east-west and north-south
        // direction, in arcseconds
        let reference_ew_deflection_asec: f64 = -1.283542043355E+00;
        let reference_ns_deflection_asec: f64 = -1.311709802440E+00;

        let g = Gravity::from_file("JGM3.gfc").unwrap();
        let coord = ITRFCoord::from_geodetic_deg(latitude, longitude, altitude);
        let gravitation: Vector3 = g.accel(&coord.itrf, 16, 16);
        let centrifugal: Vector3 =
            numeris::vector![coord.itrf[0], coord.itrf[1], 0.0] * OMEGA_EARTH * OMEGA_EARTH;
        let gravity = gravitation + centrifugal;

        // Check gravitation matches the reference value
        // from http://icgem.gfz-potsdam.de/calcstat/
        assert!(f64::abs(gravitation.norm() / reference_gravitation - 1.0) < 1.0E-9);
        // Check that gravity matches reference value
        assert!(f64::abs(gravity.norm() / reference_gravity - 1.0) < 1.0E-9);

        // Rotate to ENU coordinate frame
        let g_enu: Vector3 = coord.q_enu2itrf().conjugate() * gravity;

        // Compute East/West and North/South deflections, in arcsec
        let ew_deflection: f64 = (-f64::atan2(g_enu[0], -g_enu[2])).to_degrees() * 3600.0;
        let ns_deflection: f64 = (-f64::atan2(g_enu[1], -g_enu[2])).to_degrees() * 3600.0;

        // Compare with reference values
        assert_relative_eq!(
            ew_deflection,
            reference_ew_deflection_asec,
            max_relative = 1.0e-5
        );
        assert_relative_eq!(
            ns_deflection,
            reference_ns_deflection_asec,
            max_relative = 1.0e-5
        );
    }

    #[test]
    fn test_partials() {
        use rand::random;
        let g = Gravity::from_file("JGM3.gfc").unwrap();

        for _idx in 0..100 {
            // Generate a random coordinate
            let latitude = random::<f64>() * 360.0;
            let longitude = random::<f64>().mul_add(180.0, -90.0);
            let altitude = random::<f64>().mul_add(100.0, 500.0);
            let coord = ITRFCoord::from_geodetic_deg(latitude, longitude, altitude);

            // generate a random shift
            let dpos = numeris::vector![
                random::<f64>() * 100.0,
                random::<f64>() * 100.0,
                random::<f64>() * 100.0,
            ];

            // get acceleration and partials at coordinate
            let (accel1, partials) = g.accel_and_partials(&coord.itrf, 6, 6);

            // apply (small) random shift
            let v2 = coord.itrf + dpos;

            // get gravity accelaration at new coordinate
            let accel2 = g.accel(&v2, 6, 6);

            // Get what would be expected from partial derivative
            let accel3 = accel1 + partials * dpos;

            // show that they are approximately equal
            assert!((accel2 - accel3).norm() < 1.0e-4 * accel2.norm().max(accel3.norm()));
        }
    }

    #[test]
    fn test_zonal_only_differs_from_full() {
        // order=0 means zonal harmonics only (m=0 terms).
        // This should give a different result than order=degree for
        // a position that is off the polar axis.
        let coord = ITRFCoord::from_geodetic_deg(45.0, 30.0, 400.0e3);
        let a_full = jgm3().accel(&coord.itrf, 8, 8);
        let a_zonal = jgm3().accel(&coord.itrf, 8, 0);

        // They must differ (tesseral terms are non-zero off-axis)
        let diff = (a_full - a_zonal).norm();
        assert!(
            diff > 1.0e-6,
            "Zonal-only and full gravity should differ, got diff = {:e}",
            diff
        );

        // But both should be reasonable gravity magnitudes
        assert!(a_full.norm() > 5.0);
        assert!(a_zonal.norm() > 5.0);
    }

    #[test]
    fn test_order_less_than_degree() {
        // Verify that order < degree gives intermediate results
        let coord = ITRFCoord::from_geodetic_deg(45.0, 30.0, 400.0e3);
        let a_order0 = jgm3().accel(&coord.itrf, 8, 0);
        let a_order4 = jgm3().accel(&coord.itrf, 8, 4);
        let a_order8 = jgm3().accel(&coord.itrf, 8, 8);

        // All three should be distinct
        let diff_04 = (a_order4 - a_order0).norm();
        let diff_48 = (a_order8 - a_order4).norm();
        let diff_08 = (a_order8 - a_order0).norm();
        assert!(
            diff_04 > 1.0e-7,
            "order=4 and order=0 should differ, diff = {:e}",
            diff_04
        );
        assert!(
            diff_48 > 1.0e-7,
            "order=8 and order=4 should differ, diff = {:e}",
            diff_48
        );
        assert!(
            diff_08 > 1.0e-7,
            "order=8 and order=0 should differ, diff = {:e}",
            diff_08
        );
    }

    #[test]
    fn test_order_equals_degree_matches_legacy() {
        // When order == degree, results should be identical to the old behavior
        // (which implicitly set order = degree).
        // We verify this by comparing degree=6,order=6 against the known truth value.
        let latitude: f64 = 42.4473;
        let longitude: f64 = -71.2272;
        let coord = ITRFCoord::from_geodetic_deg(latitude, longitude, 0.0);
        let gaccel = jgm3().accel(&coord.itrf, 6, 6);
        let gaccel_truth =
            numeris::vector![-2.3360599811572618, 6.8730769266931615, -6.616497962860285];
        assert!((gaccel - gaccel_truth).norm() < 1.0e-6 * gaccel.norm().max(gaccel_truth.norm()));
    }

    #[test]
    fn test_partials_with_order_less_than_degree() {
        // Verify partials are consistent when order < degree
        let g = Gravity::from_file("JGM3.gfc").unwrap();
        let coord = ITRFCoord::from_geodetic_deg(45.0, 30.0, 400.0e3);
        let dpos = numeris::vector![50.0, -30.0, 80.0];

        // Use degree=6, order=2
        let (accel1, partials) = g.accel_and_partials(&coord.itrf, 6, 2);
        let v2 = coord.itrf + dpos;
        let accel2 = g.accel(&v2, 6, 2);
        let accel3 = accel1 + partials * dpos;

        assert!((accel2 - accel3).norm() < 1.0e-4 * accel2.norm().max(accel3.norm()));
    }

    /// Textbook column-major Cunningham reference implementation (Montenbruck & Gill
    /// Eqs. 3.28–3.33 and 7.65–7.69) reading directly from `g.coeffs`, `g.divisor_table`,
    /// and `g.divisor_table2` with zero shared code with the sub-diagonal ring buffer,
    /// packed `c_diag`/`s_diag`/`c_low`/`s_low` tables, or AVX2 kernels.
    fn cunningham_reference(
        g: &Gravity,
        pos: &Vector3,
        degree: usize,
        order: usize,
    ) -> (Vector3, Matrix3) {
        let max_deg = g
            .coeffs
            .nrows()
            .saturating_sub(1)
            .min(MAX_GRAVITY_DEGREE as usize);
        let n_max = degree.clamp(1, max_deg);
        let m_max = order.min(n_max);
        let dim = n_max + 4;

        let rsq = pos.norm_squared();
        let scale = g.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = g.radius * scale;

        let mut v = vec![0.0_f64; dim * dim];
        let mut w = vec![0.0_f64; dim * dim];
        let idx = |n: usize, m: usize| m * dim + n;

        v[idx(0, 0)] = g.radius / rsq.sqrt();
        w[idx(0, 0)] = 0.0;
        for m in 0..dim {
            if m > 0 {
                let d = g.divisor_table[(m, m)];
                let vm1 = v[idx(m - 1, m - 1)];
                let wm1 = w[idx(m - 1, m - 1)];
                v[idx(m, m)] = d * (xfac * vm1 - yfac * wm1);
                w[idx(m, m)] = d * (xfac * wm1 + yfac * vm1);
            }
            if m + 1 >= dim {
                continue;
            }
            let d = g.divisor_table[(m + 1, m)] * zfac;
            v[idx(m + 1, m)] = d * v[idx(m, m)];
            w[idx(m + 1, m)] = d * w[idx(m, m)];
            for n in (m + 2)..dim {
                let d1 = g.divisor_table[(n, m)] * zfac;
                let d2 = g.divisor_table2[(n, m)] * rfac;
                v[idx(n, m)] = d1 * v[idx(n - 1, m)] - d2 * v[idx(n - 2, m)];
                w[idx(n, m)] = d1 * w[idx(n - 1, m)] - d2 * w[idx(n - 2, m)];
            }
        }

        let mut ax = 0.0;
        let mut ay = 0.0;
        let mut az = 0.0;
        let mut daxdx = 0.0;
        let mut daxdy = 0.0;
        let mut daxdz = 0.0;
        let mut daydz = 0.0;
        let mut dazdz = 0.0;

        for n in 0..=n_max {
            let cnm = g.coeffs[(n, 0)];
            ax -= cnm * v[idx(n + 1, 1)];
            ay -= cnm * w[idx(n + 1, 1)];
            az -= (n + 1) as f64 * cnm * v[idx(n + 1, 0)];

            let np2 = n + 2;
            let fnp1 = (n + 1) as f64;
            let fnp21 = ((n + 2) * (n + 1)) as f64;
            let vnp2m = v[idx(np2, 0)];
            daxdx += 0.5 * cnm * (-fnp21 * vnp2m + v[idx(np2, 2)]);
            daxdy += 0.5 * cnm * w[idx(np2, 2)];
            daxdz += fnp1 * cnm * v[idx(np2, 1)];
            daydz += fnp1 * cnm * w[idx(np2, 1)];
            dazdz += fnp21 * cnm * vnp2m;
        }

        for m in 1..=m_max {
            for n in m..=n_max {
                let cnm = g.coeffs[(n, m)];
                let snm = g.coeffs[(m - 1, n)];
                let f1 = (n - m + 1) as f64;
                let f21 = (f1 + 1.0) * f1;
                let f31 = (f1 + 2.0) * f21;

                ax += 0.5
                    * (f21 * (cnm * v[idx(n + 1, m - 1)] + snm * w[idx(n + 1, m - 1)])
                        - (cnm * v[idx(n + 1, m + 1)] + snm * w[idx(n + 1, m + 1)]));
                ay += 0.5
                    * (f21 * (-cnm * w[idx(n + 1, m - 1)] + snm * v[idx(n + 1, m - 1)])
                        + (-cnm * w[idx(n + 1, m + 1)] + snm * v[idx(n + 1, m + 1)]));
                az -= f1 * (cnm * v[idx(n + 1, m)] + snm * w[idx(n + 1, m)]);

                let np2 = n + 2;
                let vnp2mm1 = v[idx(np2, m - 1)];
                let wnp2mm1 = w[idx(np2, m - 1)];
                let vnp2m = v[idx(np2, m)];
                let wnp2m = w[idx(np2, m)];
                let vnp2mp1 = v[idx(np2, m + 1)];
                let wnp2mp1 = w[idx(np2, m + 1)];
                let vnp2mp2 = v[idx(np2, m + 2)];
                let wnp2mp2 = w[idx(np2, m + 2)];

                if m == 1 {
                    daxdx += 0.25
                        * (f21 * -(3.0 * cnm * vnp2m + snm * wnp2m)
                            + (cnm * vnp2mp2 + snm * wnp2mp2));
                    daxdy += 0.25
                        * (f21 * -(cnm * wnp2m + snm * vnp2m) + (cnm * wnp2mp2 - snm * vnp2mp2));
                } else {
                    let f41 = (f1 + 3.0) * f31;
                    let vnp2mm2 = v[idx(np2, m - 2)];
                    let wnp2mm2 = w[idx(np2, m - 2)];
                    daxdx += 0.25
                        * (f41 * (cnm * vnp2mm2 + snm * wnp2mm2)
                            - 2.0 * f21 * (cnm * vnp2m + snm * wnp2m)
                            + (cnm * vnp2mp2 + snm * wnp2mp2));
                    daxdy += 0.25
                        * (f41 * -(cnm * wnp2mm2 - snm * vnp2mm2)
                            + (cnm * wnp2mp2 - snm * vnp2mp2));
                }
                daxdz += 0.5
                    * (f1 * (cnm * vnp2mp1 + snm * wnp2mp1)
                        - f31 * (cnm * vnp2mm1 + snm * wnp2mm1));
                daydz += 0.5
                    * (f1 * (cnm * wnp2mp1 - snm * vnp2mp1)
                        + f31 * (cnm * wnp2mm1 - snm * vnp2mm1));
                dazdz += f21 * (cnm * vnp2m + snm * wnp2m);
            }
        }

        let accel = numeris::vector![ax, ay, az] * g.gravity_constant / g.radius / g.radius;
        let daydy = -daxdx - dazdz;
        let partials = Matrix3::new([
            [daxdx, daxdy, daxdz],
            [daxdy, daydy, daydz],
            [daxdz, daydz, dazdz],
        ]) * g.gravity_constant
            / g.radius.powi(3);
        (accel, partials)
    }

    fn matrix3_rel_err(a: &Matrix3, b: &Matrix3) -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&x, &y) in a.as_slice().iter().zip(b.as_slice().iter()) {
            num += (x - y) * (x - y);
            den += y * y;
        }
        (num / den.max(1e-300)).sqrt()
    }

    #[test]
    fn parity_against_cunningham_reference_across_regimes_and_degrees() {
        let positions = [
            // North and South poles (x = y = 0; W vanishes)
            ("north_pole", numeris::vector![0.0, 0.0, 6800.0e3]),
            ("south_pole", numeris::vector![0.0, 0.0, -6800.0e3]),
            // Near-pole
            (
                "near_pole",
                ITRFCoord::from_geodetic_deg(89.95, 42.0, 450.0e3).itrf,
            ),
            // Equator (z = 0) at 0°, 90°, -135°
            ("equator_x", numeris::vector![6778.0e3, 0.0, 0.0]),
            ("equator_y", numeris::vector![0.0, 6778.0e3, 0.0]),
            ("equator_diag", numeris::vector![-4800.0e3, -4800.0e3, 0.0]),
            // General LEO, MEO (GPS), GEO, HEO
            (
                "leo",
                ITRFCoord::from_geodetic_deg(35.0, -100.0, 400.0e3).itrf,
            ),
            (
                "meo",
                ITRFCoord::from_geodetic_deg(-48.0, 127.0, 20200.0e3).itrf,
            ),
            (
                "geo",
                numeris::vector![42164.0e3 * 0.985, 42164.0e3 * 0.174, 15.0e3],
            ),
            ("heo", numeris::vector![-25000.0e3, 41000.0e3, -32000.0e3]),
        ];

        // Covers every small specialization (1..=6), the AVX2 dispatch threshold (6 -> 7),
        // SIMD tail lengths 0/1/2/3, zonal-only (order=0), m=1-only (order=1), m=2, and full deg 70.
        let deg_ord_cases = [
            (1, 0),
            (1, 1),
            (2, 2),
            (3, 1),
            (4, 0),
            (4, 2),
            (4, 4),
            (5, 5),
            (6, 3),
            (6, 6),
            (7, 7),
            (8, 8),
            (12, 5),
            (16, 16),
            (20, 10),
            (20, 20),
            (40, 40),
            (70, 0),
            (70, 1),
            (70, 2),
            (70, 5),
            (70, 6),
            (70, 30),
            (70, 70),
        ];

        for g in [egm2008(), egm96(), jgm3(), jgm2()] {
            for &(label, pos) in &positions {
                for &(deg, ord) in &deg_ord_cases {
                    let (ref_a, ref_p) = cunningham_reference(g, &pos, deg, ord);

                    let a = g.accel(&pos, deg, ord);
                    let (ap, p) = g.accel_and_partials(&pos, deg, ord);

                    // Portable scalar path checked directly alongside dispatched path.
                    let a_scalar = g.accel_scalar_dispatch(&pos, deg, ord);
                    let (ap_scalar, p_scalar) =
                        g.accel_and_partials_scalar_dispatch(&pos, deg, ord);

                    let rel_a = (a - ref_a).norm() / ref_a.norm();
                    let rel_ap = (ap - ref_a).norm() / ref_a.norm();
                    let rel_p = matrix3_rel_err(&p, &ref_p);
                    let rel_as = (a_scalar - ref_a).norm() / ref_a.norm();
                    let rel_aps = (ap_scalar - ref_a).norm() / ref_a.norm();
                    let rel_ps = matrix3_rel_err(&p_scalar, &ref_p);

                    assert!(
                        rel_a < 1.0e-13,
                        "{} {label} ({deg},{ord}) accel rel err {rel_a:e}",
                        g.name
                    );
                    assert!(
                        rel_ap < 1.0e-13,
                        "{} {label} ({deg},{ord}) accel_and_partials.accel rel err {rel_ap:e}",
                        g.name
                    );
                    assert!(
                        rel_p < 1.0e-13,
                        "{} {label} ({deg},{ord}) partials rel err {rel_p:e}",
                        g.name
                    );
                    assert!(
                        rel_as < 1.0e-13 && rel_aps < 1.0e-13 && rel_ps < 1.0e-13,
                        "{} {label} ({deg},{ord}) scalar path rel err ({rel_as:e}, {rel_aps:e}, {rel_ps:e})",
                        g.name
                    );

                    // Gravity gradient tensor must be symmetric and traceless (Laplace equation).
                    let sym_err = matrix3_rel_err(&p, &p.transpose());
                    assert!(
                        sym_err < 1.0e-14,
                        "{} {label} ({deg},{ord}) partials symmetry err {sym_err:e}",
                        g.name
                    );
                    let trace = (p[(0, 0)] + p[(1, 1)] + p[(2, 2)]).abs();
                    let p_scale = p.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt();
                    assert!(
                        trace / p_scale < 1.0e-14,
                        "{} {label} ({deg},{ord}) Laplacian trace/norm = {:e}",
                        g.name,
                        trace / p_scale
                    );
                }
            }
        }
    }

    #[test]
    fn partials_match_central_differences_high_degree() {
        let g = egm2008();
        let pts = [
            ITRFCoord::from_geodetic_deg(35.0, -100.0, 400.0e3).itrf,
            ITRFCoord::from_geodetic_deg(-60.0, 45.0, 800.0e3).itrf,
            numeris::vector![0.0, 0.0, 6900.0e3],
            numeris::vector![6778.0e3, 0.0, 0.0],
        ];
        let h = 1.0; // 1 meter central difference
        for pos in &pts {
            for &(deg, ord) in &[(4, 4), (16, 16), (40, 40), (70, 70), (70, 30)] {
                let (_a, p) = g.accel_and_partials(pos, deg, ord);
                let mut fd = Matrix3::zeros();
                for col in 0..3 {
                    let mut pp = *pos;
                    pp[col] += h;
                    let mut pm = *pos;
                    pm[col] -= h;
                    let da = (g.accel(&pp, deg, ord) - g.accel(&pm, deg, ord)) / (2.0 * h);
                    for row in 0..3 {
                        fd[(row, col)] = da[row];
                    }
                }
                let rel = matrix3_rel_err(&p, &fd);
                assert!(
                    rel < 1.0e-7,
                    "central-diff partials mismatch at ({deg},{ord}): rel={rel:e}"
                );
            }
        }
    }

    #[test]
    fn edge_clamping_degree_zero_above_max_and_order_above_degree() {
        let g = egm2008();
        let pos = ITRFCoord::from_geodetic_deg(28.5, -80.6, 500.0e3).itrf;

        // degree 0 clamps to 1
        assert_eq!(g.accel(&pos, 0, 0), g.accel(&pos, 1, 0));
        assert_eq!(
            g.accel_and_partials(&pos, 0, 0),
            g.accel_and_partials(&pos, 1, 0)
        );
        // degree above MAX_GRAVITY_DEGREE clamps to 70
        assert_eq!(g.accel(&pos, 120, 120), g.accel(&pos, 70, 70));
        assert_eq!(
            g.accel_and_partials(&pos, 120, 120),
            g.accel_and_partials(&pos, 70, 70)
        );
        // order above degree clamps to degree
        for deg in [1, 4, 6, 16, 40] {
            assert_eq!(g.accel(&pos, deg, deg + 10), g.accel(&pos, deg, deg));
            assert_eq!(
                g.accel_and_partials(&pos, deg, deg + 10),
                g.accel_and_partials(&pos, deg, deg)
            );
        }
    }
}
