# Rust guide

Use SatKit from a Cargo project with stable Rust 1.89 or newer. Follow the [Rust Quick Start](../getting-started/rust.md) to locate the ISS, or open the [Rust API reference](api.md) for types and functions.

## Add the crate

```bash
cargo add satkit
```

??? tip "Configure Cargo.toml and work with vectors"

    ```toml
    [dependencies]
    satkit = "0.25"
    ```

    SatKit re-exports [numeris](https://crates.io/crates/numeris) types such as `Vector3`, `Matrix3` and `Quaternion` in [satkit::mathtypes](https://docs.rs/satkit/latest/satkit/mathtypes/). Construct a vector with `Vector3::from_array([x, y, z])` or add `numeris` directly to use its `vector!` macro.

## Examples

Each guide includes a complete program. From a [repository checkout](https://github.com/ssmichael1/satkit/tree/main/examples), run `cargo run --example quickstart` or substitute an example name below.

<div class="topic-index" markdown="1">

- [Time and time scales](time.md)
  Convert between time scales and use chrono or jiff with `time_scales`, `chrono_interop` and `jiff_interop`.
- [Coordinate frames](frames.md)
  Rotate vectors and convert geodetic coordinates with `frames`.
- [SGP4, TLEs and OMMs](sgp4.md)
  Parse a catalog and compute ground tracks and look angles with `sgp4_tle`.
- [Numerical propagation](propagation.md)
  Configure a force model and interpolate a trajectory with `propagate_leo`.
- [Maneuvers and covariance](satstate.md)
  Apply a burn and propagate uncertainty with `satstate_maneuver`.
- [User-defined forces](user-forces.md)
  Implement a custom acceleration with `user_force`.
- [Orbit ephemeris messages](oem.md)
  Export a trajectory and interpolate CCSDS data with `oem`.
- [Sun, Moon and ephemerides](ephemerides.md)
  Compare analytical models and JPL data with `sun_moon` and `ephemeris`.
- [Kepler and Lambert](kepler-lambert.md)
  Work with orbital elements and solve for transfer velocities with `kepler_lambert`.

</div>

??? info "Example requirements"

    - `chrono_interop` and `jiff_interop` need `--features chrono` and `--features jiff` respectively. The `oem` example uses the default `oem` feature.
    - `kepler_lambert` and `sun_moon` run offline. `time_scales` needs Earth orientation parameters (EOP) only for UT1.
    - `quickstart`, `frames`, `sgp4_tle` and `user_force` use EOP. `ephemeris` needs the JPL ephemeris.
    - `propagate_leo`, `satstate_maneuver` and `oem` use both EOP and the JPL ephemeris. `propagate_leo` also uses space weather.

## Cargo features

SatKit enables `download`, `omm-xml` and `oem` by default. Enable `chrono`, `jiff`, `nalgebra` or `mint` to use types from those crates.

??? info "Feature details and offline builds"

    | Feature | Default | What it does |
    |---|---|---|
    | `download` | on | HTTP(S) downloads through `ureq`: fetching data files on first use, `utils::update_datafiles`, `TLE::from_url` and `OMM::from_url`. Without it, data files must already be on disk ([Provisioning up front](../getting-started/datadirs.md#provisioning-up-front)) and the URL loaders are not compiled |
    | `omm-xml` | on | Parsing OMM XML (`OMM::from_xml_string`, `from_xml_file`, and XML in `OMM::from_text` / `from_file`) through `quick-xml`. OMM JSON and CSV need no feature |
    | `oem` | on | The `oem` module: reading CCSDS Orbit Ephemeris Messages (KVN, and XML when `omm-xml` is also on), interpolating their states, and writing KVN. No extra dependencies |
    | `chrono` | off | Interoperability with [chrono](https://crates.io/crates/chrono): `From` conversions between `Instant` and `chrono::DateTime`, and `TimeLike` for `chrono::DateTime`, so chrono times can be passed to every satkit function that takes a time |
    | `jiff` | off | Interoperability with [jiff](https://crates.io/crates/jiff): `From` conversions between `Instant` and `jiff::Timestamp` (and from `jiff::ZonedDateTime`), and `TimeLike` for both, so jiff times can be passed to every satkit function that takes a time |
    | `nalgebra` | off | Interoperability with [nalgebra](https://crates.io/crates/nalgebra) 0.33 to 0.35: `From` / `Into` conversions between satkit's vectors and matrices (`Vector3`, `Matrix3`, `Matrix6`, `DMatrix`, ...) and nalgebra's `SVector` / `SMatrix` / `DMatrix`, by turning on the `nalgebra` feature of numeris. Quaternions do not convert; go through `to_rotation_matrix()` |
    | `mint` | off | Interoperability through [mint](https://crates.io/crates/mint), the exchange types that nalgebra, glam, cgmath and others each convert to, so it does not depend on which version of those crates you use: `From` / `Into` conversions between satkit's `Vector2` to `Vector4` and `mint::Vector2` to `Vector4` (and `Point2`, `Point3`), matrices from 2x2 to 4x4 (`Matrix3`, ...) and `mint::ColumnMatrix3` / `RowMatrix3` and the other shapes, and `Quaternion` and `mint::Quaternion`, by turning on the `mint` feature of numeris. mint stops at dimension 4, so 6-element states and 6x6 covariances need the `nalgebra` feature or a slice |

    To keep both message formats and omit the HTTP client, configure the dependency as follows.

    ```toml
    satkit = { version = "0.25", default-features = false, features = ["omm-xml", "oem"] }
    ```

## Data files

SGP4, Kepler, Lambert and the bundled gravity models work offline. With `download` enabled, SatKit fetches Earth orientation and space weather data on first use. The JPL DE440 ephemeris is a one-time 102 MB download.

Without Earth orientation data, ITRF transforms warn once and use zero polar motion and UT1 = UTC. This can shift positions by hundreds of meters in low Earth orbit. Numerical propagation returns `orbitprop::Error::EopUnavailable`.

??? info "Refresh data and check coverage"

    ```rust
    // Download anything missing and refresh the Earth orientation and
    // space-weather tables (needs the `download` feature)
    satkit::utils::update_datafiles(None, false)?;
    ```

    - [Data Files](../getting-started/datafiles.md): what is compiled in, downloaded and refreshed.
    - [Data Directories](../getting-started/datadirs.md): where satkit looks and writes, `SATKIT_DATA`, `SATKIT_OFFLINE`, and provisioning a machine up front (`utils::set_datadir`, `utils::set_offline`).
    - [Data Coverage](../getting-started/datacoverage.md): checking that the tables cover your epochs (`earth_orientation_params::status`, `spaceweather::status`).

## Warnings and logging

Without a logger, SatKit prints warnings to stderr. If you use `env_logger`, set `RUST_LOG=satkit=warn` to see warnings about missing or stale data.

??? info "Configure logging and filter warnings by module"

    SatKit reports stale or missing data, fallbacks and download notices through the [`log`](https://docs.rs/log) facade, with the emitting module as the target (e.g. `satkit::earth_orientation_params`). With no logger installed they are printed to stderr. Once you install a logger it decides what is shown. [`env_logger`](https://docs.rs/env_logger) shows only errors unless `RUST_LOG` says otherwise, which would hide satkit's warnings, so give it a default:

    ```rust
    fn main() {
        // Show satkit's warnings unless RUST_LOG says otherwise
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("satkit=warn"))
            .init();
        // ...
    }
    ```

    and filter per module at run time, e.g. `RUST_LOG=satkit=error` or `RUST_LOG=satkit=warn,satkit::spaceweather=error`. The EOP and space-weather warnings can also be turned off at the source with `earth_orientation_params::disable_eop_time_warning()` and `spaceweather::disable_space_weather_time_warning()`. See [Warnings and logging](../getting-started/troubleshooting.md#warnings-and-logging-how-do-i-silence-or-redirect-these-warnings) for what each warning means.

## Errors

Fallible functions return a `Result` with a module-specific error type. Match the variants you can handle and use `?` to propagate other errors.

??? info "Error types and common causes"

    | Module | Error type | Typical causes |
    |---|---|---|
    | time | `InstantError` | out-of-range date fields, unparsable strings, invalid leap second |
    | `frametransform` | `frametransform::Error` | frame pair not supported by the chosen function |
    | `tle`, `omm` | `tle::Error`, `omm::Error` | malformed records (with line number and satellite), checksum mismatch, HTTP errors |
    | `sgp4` | `sgp4::Error` | initialization failure (eccentricity, decayed orbit); per-time failures are in `SGP4State::errcode` |
    | `orbitprop` | `orbitprop::Error` | no EOP data, invalid settings, a failed ephemeris lookup |
    | `jplephem` | `jplephem::Error` | ephemeris file missing (offline) or invalid, time outside its span |
    | `kepler`, `lambert`, `lpephem` | `kepler::Error`, `lambert::Error`, `lpephem::Error` | out-of-domain elements, no convergence, no sunrise |
    | data | `earth_orientation_params::Error`, `spaceweather::Error`, `utils::download::Error` | unreadable or unwritable data files, failed downloads |

    Some are `#[non_exhaustive]`, so a `match` on them needs a wildcard arm. All implement `std::error::Error + Send + Sync`, so in an application `Box<dyn std::error::Error>` (as in the examples) or `anyhow::Result` collects them with `?`. The crate-level `satkit::Error` is deprecated; use the module errors.

See [Concepts](../guide/index.md) for the models shared by Rust and Python and [Tutorials](../tutorials/index.md) for worked Python examples.
