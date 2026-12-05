//! # SatKit: Satellite Toolkit
//!
//! A comprehensive, high-performance satellite astrodynamics library combining the speed of Rust
//! with the convenience of Python. SatKit provides industrial-grade satellite orbital mechanics
//! calculations with a clean, intuitive API. Built from the ground up in Rust for maximum performance
//! and memory safety, it offers complete Python bindings for all functionality, making advanced orbital
//! mechanics accessible to both systems programmers and data scientists.
//!
//! ## Guides and Examples
//!
//! The [Rust section](https://satkit.dev/rust/) of the satkit website
//! covers Cargo features, data files, logging and errors, with a page per
//! topic built around a complete program from the repository's
//! [`examples/`](https://github.com/ssmichael1/satkit/tree/main/examples)
//! directory (`cargo run --example <name>`):
//!
//! - [Time and Time Scales](https://satkit.dev/rust/time/)
//! - [Coordinate Frames](https://satkit.dev/rust/frames/)
//! - [SGP4, TLEs and OMMs](https://satkit.dev/rust/sgp4/)
//! - [Numerical Propagation](https://satkit.dev/rust/propagation/)
//! - [Sun, Moon and Ephemerides](https://satkit.dev/rust/ephemerides/)
//! - [Kepler and Lambert](https://satkit.dev/rust/kepler-lambert/)
//!
//! The theory guides and tutorials on the same site apply to both languages.
//!
//! ## Core Features
//!
//! ### Time Systems
//! - Comprehensive timescale transformations (UTC, GPS, UT1, TDB, TT, TAI)
//! - Leap second handling
//! - High-precision time arithmetic and conversions
//!
//! ### Coordinate Frame Transformations
//! High-precision coordinate transforms between multiple reference frames:
//! - **International Terrestrial Reference Frame (ITRF)**: Earth-fixed frame
//! - **Geocentric Celestial Reference Frame (GCRF)**: Inertial frame using IERS 2010 reduction
//! - **True Equinox Mean Equator (TEME)**: Frame used in SGP4 propagation
//! - **Celestial Intermediate Reference Frame (CIRF)**: IERS 2010 intermediate frame
//! - **Terrestrial Intermediate Reference Frame (TIRF)**: Earth-rotation intermediate frame
//! - **RTN / NTW / LVLH**: Satellite-local frames for maneuvers, thrust, and
//!   covariance (`RTN` is the CCSDS OEM canonical name; `RIC` and `RSW` are aliases)
//! - **Geodetic Coordinates**: Latitude, longitude, altitude conversions
//!
//! Unified API: [`frametransform::rotation`] / [`frametransform::transform_state`]
//! dispatch any Earth-chain frame pair, [`frametransform::rotation_with_state`]
//! additionally covers the orbit-local frames (RTN / NTW / LVLH), and
//! [`frametransform::to_gcrf`] / [`frametransform::from_gcrf`] give the
//! orbit-local direction-cosine matrices directly — together they replace the
//! per-frame helper explosion.
//!
//! ### Orbit Propagation
//! Multiple propagation methods for various accuracy requirements:
//! - **SGP4**: Simplified General Perturbations for Two-Line Element (TLE) sets with fitting capability
//! - **Numerical Integration**: High-precision propagation using adaptive
//!   Runge-Kutta (9(8), 8(7), 6(5), 5(4)), RODAS4 (stiff), or **Gauss-Jackson 8**
//!   (fixed-step multistep predictor-corrector specialised for long-duration
//!   orbit propagation, with per-step dense output)
//! - **Keplerian**: Simplified two-body propagation
//! - **State Transition Matrix**: Support for covariance propagation
//! - **Configurable `max_steps`**: [`PropSettings::max_steps`] bounds runaway propagation
//!
//! ### Orbit Maneuvers
//! - **Impulsive maneuvers**: Instantaneous delta-v at scheduled times in GCRF,
//!   RTN (= RIC / RSW), NTW, or LVLH frames. Ergonomic helpers (`prograde`,
//!   `retrograde`, `radial_out`, `normal`) cover the common scalar-magnitude burns.
//! - **Continuous thrust**: Constant-acceleration arcs integrated into the force model
//! - Automatic propagation segmentation through maneuver sequences, including
//!   backward propagation
//!
//! ### Force Models
//! Comprehensive perturbation modeling:
//! - High-order Earth gravity (EGM96, EGM2008, JGM2, JGM3, ITU GRACE16)
//! - Solar and lunar gravity perturbations
//! - Atmospheric drag using NRLMSISE-00 density model with space weather data
//! - Solar radiation pressure
//!
//! ### Ephemerides
//! - **JPL Ephemerides**: High-precision planetary and lunar positions
//! - **Low-Precision Ephemerides**: Fast analytical models for sun and moon
//!
//! ### Additional Capabilities
//! - Keplerian orbital elements and conversions
//! - Geodesic distance calculations
//! - TLE parsing, generation, and orbit fitting
//! - CCSDS OMM (mean elements) and OEM (ephemeris) message readers
//!
//! ## Language Bindings
//!
//! - **Rust**: Native library available on [crates.io](https://crates.io/crates/satkit)
//! - **Python**: Complete Python bindings via PyO3, available on [PyPI](https://pypi.org/project/satkit/)
//!   - Binary wheels for Windows (x86_64), macOS (Apple silicon), and Linux (x86_64 & ARM64)
//!   - Python versions 3.11 through 3.15
//!   - Documentation at <https://satkit.dev/>
//!
//! ## Linear Algebra
//!
//! SatKit uses the [`numeris`](https://crates.io/crates/numeris) crate for all linear algebra
//! (vectors, matrices, quaternions, ODE solvers). Types are re-exported via [`mathtypes`].
//! If you need nalgebra types for interoperability with other crates, enable the `nalgebra`
//! feature for `From`/`Into` conversions between the vector and matrix types and
//! nalgebra's (nalgebra 0.33 to 0.35, the versions `numeris` converts to):
//!
//! ```toml
//! satkit = { version = "0.25", features = ["nalgebra"] }
//! nalgebra = "0.35"
//! ```
//!
//! The `mint` feature converts 3-vectors, rotation matrices and quaternions to and
//! from the [`mint`](https://crates.io/crates/mint) exchange types, which nalgebra,
//! glam and cgmath all convert to as well, whatever their version:
//!
//! ```toml
//! satkit = { version = "0.25", features = ["mint"] }
//! mint = "0.5"
//! ```
//!
//! ## Optional Features
//!
//! - **download** (default): downloads data files on first use, and
//!   provides `utils::update_datafiles`, `TLE::from_url` and `OMM::from_url`.
//! - **omm-xml** (default): parses OMM XML, and OEM XML when `oem` is on.
//! - **oem** (default): the [`oem`] module, a reader, writer and interpolator for CCSDS
//!   Orbit Ephemeris Messages.
//! - **chrono**: Enables interoperability with `chrono::DateTime` by implementing the `TimeLike` trait.
//!   Activate with Cargo feature `chrono`.
//! - **jiff**: Enables interoperability with `jiff::Timestamp` and `jiff::ZonedDateTime` by implementing the `TimeLike` trait.
//!   Activate with Cargo feature `jiff`.
//! - **nalgebra**: Enables `From` / `Into` conversions between the [`mathtypes`] vectors and matrices
//!   and nalgebra's `SMatrix` / `SVector` (and `DMatrix`), by turning on the `nalgebra` feature of `numeris`.
//!   Activate with Cargo feature `nalgebra`.
//! - **mint**: Enables `From` / `Into` conversions between the [`mathtypes`] vectors, matrices (up to 4x4)
//!   and quaternions and the `mint` exchange types, by turning on the `mint` feature of `numeris`.
//!   Activate with Cargo feature `mint`.
//!
//! See [Cargo features](https://satkit.dev/rust/#cargo-features).
//!
//! ## Data Files
//!
//! The IERS nutation tables and the EGM96 / EGM2008 / JGM-2 / JGM-3 gravity
//! models are compiled in, so gravity, SGP4 and time scales need no files
//! (Earth-fixed frame transforms also read the Earth orientation table). The JPL ephemeris (and ITU_GRACE16, if selected) is
//! downloaded on first use and SHA-256 verified; the Earth orientation and
//! space-weather tables are fetched on first use and refreshed by
//! `utils::update_datafiles` (the `download` feature, on by default). See
//! [Data Files](https://satkit.dev/getting-started/datafiles/) for
//! directories, sources and offline use.
//!
//! ```no_run
//! # #[cfg(feature = "download")]
//! satkit::utils::update_datafiles(None, false);
//! ```
//!
//! ## Warnings and Logging
//!
//! Warnings (stale or missing Earth orientation or space-weather data, data
//! file fallbacks, download notices) go through the [`log`](https://docs.rs/log)
//! facade, with the emitting module as target (e.g.
//! `satkit::earth_orientation_params`). Install any `log` backend
//! (`env_logger`, `tracing-subscriber`, …) to route and filter them, e.g.
//! `RUST_LOG=satkit=error`; with no logger installed they are printed to
//! stderr. The Python bindings forward them to the `logging` module under the
//! `satkit` logger. `env_logger` shows only errors unless `RUST_LOG` is set,
//! so give it a default filter such as `satkit=warn`; see
//! [Warnings and logging](https://satkit.dev/rust/#warnings-and-logging).
//!
//! ## Example Usage
//!
//! ```no_run
//! use satkit::prelude::*;
//!
//! // Create a time instant
//! let time = Instant::from_datetime(2024, 1, 1, 12, 0, 0.0).unwrap();
//!
//! // Coordinate frame transformations
//! let itrf_pos = ITRFCoord::from_geodetic_deg(42.0, -71.0, 100.0);
//!
//! // Get planetary ephemeris
//! let (moon_pos, moon_vel) = satkit::jplephem::geocentric_state(
//!     SolarSystem::Moon,
//!     &time
//! ).unwrap();
//! ```
//!
//! ## Running Tests
//!
//! The tests need downloaded data files and test vectors; see
//! [CONTRIBUTING.md](https://github.com/ssmichael1/satkit/blob/main/CONTRIBUTING.md#running-tests).
//!
//! ## References
//!
//! This implementation relies heavily on the following excellent references:
//!
//! - **"Fundamentals of Astrodynamics and Applications, Fourth Edition"**
//!   by D. Vallado, Microcosm Press and Springer, 2013
//! - **"Satellite Orbits: Models, Methods, Applications"**
//!   by O. Montenbruck and E. Gill, Springer, 2000
//!
//! ## License
//!
//! Dual-licensed under MIT OR Apache-2.0, at your option — see the
//! `LICENSE-MIT` and `LICENSE-APACHE` files for details.

#![warn(clippy::all, clippy::use_self, clippy::cargo)]
#![allow(clippy::multiple_crate_versions)]

// Math type definitions using the numeris crate
pub mod mathtypes;

/// Universal constants
pub mod consts;
/// Earth orientation parameters (polar motion, delta-UT1, length of day)
pub mod earth_orientation_params;
/// Zonal gravity model for Earth gravity
pub mod earthgravity;
/// Conversion between coordinate frames
pub mod frametransform;
/// International Terrestrial Reference Frame coordinates &
/// transformations to Geodetic, East-North-Up, North-East-Down
pub mod itrfcoord;
/// Solar system body ephemerides, as published by the Jet Propulsion Laboratory (JPL)
pub mod jplephem;
/// Keplerian orbital elements
pub mod kepler;
/// Lambert's problem solver for orbital targeting
pub mod lambert;
/// Low-precision ephemeris for sun and moon
pub mod lpephem;
/// NRLMSISE-00 Density model
pub mod nrlmsise;
/// High-Precision Orbit Propagation using numeris ODE solvers
pub mod orbitprop;
/// SGP-4 Orbit Propagator
pub mod sgp4;
/// Solar Cycle Forecast (NOAA/SWPC predicted F10.7)
/// Solar system bodies
mod solarsystem;
/// Space Weather
pub mod spaceweather;
/// Two-line Element Set
pub mod tle;
/// Utility functions
pub mod utils;

/// Coordinate frames (re-exported as `Frame` at crate root)
pub mod frames;

// Orbital Mean-Element Messages
pub mod omm;

// CCSDS Orbit Ephemeris Messages: tabulated position and velocity
#[cfg(feature = "oem")]
pub mod oem;

// Time and duration
mod time;
pub use time::{
    Duration, Instant, InstantError, InvalidTimeScale, InvalidWeekday, TimeLike, TimeScale, Weekday,
};

// Top-level façade error type (deprecated 0.17.0; re-exported for source compat).
mod error;
#[allow(deprecated)]
pub use error::{Error, Result};

// Core types available at crate level
pub use frames::Frame;
pub use itrfcoord::{Geodetic, ITRFCoord};
pub use kepler::Kepler;
pub use mathtypes::{Quaternion, Vector3};
pub use orbitprop::{propagate, PropSettings, SatState};
pub use solarsystem::SolarSystem;
pub use tle::TLE;

/// Prelude for convenient wildcard import.
///
/// Brings the most commonly used types, traits, and functions into scope.
///
/// ```
/// use satkit::prelude::*;
/// ```
pub mod prelude {
    // Math types
    pub use crate::mathtypes::{Matrix3, Matrix6, Quaternion, Vector3, Vector6};

    // Time
    pub use crate::time::{Duration, Instant, TimeLike, TimeScale, Weekday};

    // Core types
    pub use crate::frames::Frame;
    pub use crate::itrfcoord::{Geodetic, ITRFCoord};
    pub use crate::kepler::{Anomaly, Kepler};
    pub use crate::lambert::lambert;
    #[cfg(feature = "oem")]
    pub use crate::oem::OEM;
    pub use crate::omm::OMM;
    pub use crate::solarsystem::SolarSystem;
    pub use crate::tle::TLE;

    // Propagation
    pub use crate::orbitprop::{
        propagate, CovState, PropSettings, PropagationResult, SatProperties, SatPropertiesSimple,
        SatState, SimpleState, StateCov,
    };

    // SGP4
    pub use crate::sgp4::{sgp4, GravConst, OpsMode, SGP4State};

    // Frame transforms
    pub use crate::frametransform::{qgcrf2itrf, qitrf2gcrf, qteme2gcrf, qteme2itrf};

    // Gravity
    pub use crate::earthgravity::GravityModel;
}
