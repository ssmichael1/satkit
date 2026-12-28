# Changelog

Only recent releases are listed. Older entries are in this file's git history (`git show vX.Y.Z:CHANGELOG.md`) and on the [GitHub Releases](https://github.com/ssmichael1/satkit/releases) page.

## Unreleased

### Changed

- **Breaking (Python)** `propresult.interp(times, output_phi=True)` returns two arrays of shapes `(N, 6)` and `(N, 6, 6)` in place of a list of pairs. Propagation accepts `settings=` and `properties=`. The old keyword names and `duration_secs=` / `duration_days=` are deprecated. Frame rotations and state transforms accept `approximate=True`, and `time.from_datetime64` reads a NumPy UTC scalar. See [migration](docs/migration.md#unreleased-python-changes) ([#326](https://github.com/ssmichael1/satkit/pull/326))
- Python bindings share duration and vector validation, scalar and batch time evaluation, and NumPy matrix conversion across propagation, frame transforms and ephemerides ([#327](https://github.com/ssmichael1/satkit/pull/327))
- Python frame transforms reuse rotations across satellites at each epoch, SGP4 writes directly into output buffers, and propagation and batch interpolation release the GIL during Rust computation ([#328](https://github.com/ssmichael1/satkit/pull/328))
- Python speeds up dense state-only interpolation after propagation with a state transition matrix, runs large SGP4 catalogs in parallel and speeds up time conversion for lists, tuples and NumPy microsecond arrays ([#329](https://github.com/ssmichael1/satkit/pull/329))

### Added

- Python: build elapsed-time grids with `time.arange` and `time.linspace`, transform batches with `frametransform.transform_state`, request an output `frame` from `sgp4`, create a `satstate` from a TLE and convert it to and from Cartesian vectors or Keplerian elements, and pass a `(pos, vel)` tuple to `propagate` ([#325](https://github.com/ssmichael1/satkit/pull/325))

### CI

- Rust tests share compiled binaries across adapter and offline checks, and documentation builds run only for changes to site inputs and tooling ([#320](https://github.com/ssmichael1/satkit/pull/320))
- PRs run a smaller compatibility matrix. Main and manual builds retain full coverage, and weekly checks add Python 3.12 and the minimum supported Rust version ([#321](https://github.com/ssmichael1/satkit/pull/321))
- Windows Python CI builds the extension with 16 codegen units and no cross-crate LTO. Release wheels keep their existing settings ([#322](https://github.com/ssmichael1/satkit/pull/322))
- Windows Rust CI omits debug information to speed up test builds. Failure backtraces may have less detail ([#323](https://github.com/ssmichael1/satkit/pull/323))
- Documentation checks and GitHub Pages now use the same Python 3.13 build for plots, tutorials and the site ([#324](https://github.com/ssmichael1/satkit/pull/324))

## 0.26.0 - 2026-12-27

See the [0.26.0 migration notes](https://satkit.dev/migration/#0260) for changes to Numeris, nalgebra, Rust gravity tables, numerical reproducibility, invalid instants and time formatting.

### Added

- Python: `time.to_datetime64()` returns the instant as a `numpy.datetime64[us]` UTC label, the exact inverse of how a `datetime64` is read, and the static `time.datetime64_array(times)` converts a list or array of times to one `datetime64[us]` array ([#310](https://github.com/ssmichael1/satkit/pull/310))

### Changed

- **Breaking (Rust)** SatKit now uses Numeris 0.8.0 for its public math types. The `nalgebra` feature selects 0.35. Use `nalgebra-033`, `nalgebra-034` or `nalgebra-035` to match your dependency. All three support direct quaternion conversions ([#318](https://github.com/ssmichael1/satkit/pull/318))
- **Breaking (Rust)** Earth gravity now uses AVX2/FMA on supported x86-64 CPUs and NEON on supported AArch64 CPUs. Use `Gravity::coefficient` in place of direct table access. Both divisor tables have been removed. Thanks to Nicholas Bowen (@offlineartisan) for [#313](https://github.com/ssmichael1/satkit/pull/313) ([#316](https://github.com/ssmichael1/satkit/pull/316))
- Docs: start with runnable Python and Rust examples, browse the site by task, and run downloaded tutorials without the site’s plot style ([#317](https://github.com/ssmichael1/satkit/pull/317))
- Docs: the site is reorganized into Tutorials and Concepts, with new Quick Start and Units and Conventions pages and three Rust pages (OEM, maneuvers and covariance, user-defined forces); tutorial notebooks are renamed to slugs with redirects from the old URLs, the Plots tutorial is folded into its topics, and the site now deploys on release and builds with `--strict` ([#308](https://github.com/ssmichael1/satkit/pull/308))
- Time robustness: a NaN passed to a floating-point `Instant` constructor gives `Instant::INVALID` (was 1970-01-01 or 1858-11-17), whose MJD, JD and Unix time are NaN, with new `Instant::is_valid()`; `Debug` for `Instant` shows microseconds; a negative `Duration` (Python `duration`) prints as days, hours, minutes and seconds with a minus sign; `Instant::now()` no longer panics when the system clock is before 1970; `Instant` and `Duration` implement `Hash`, and `Duration` gains `Default`, `Neg`, `* f64`, `/ f64` and `Sum` ([#311](https://github.com/ssmichael1/satkit/pull/311))
- Tests: the naive-datetime property test builds its local time with the right `fold`, so the weekly deep run no longer fails in the repeated hour at the end of DST ([#312](https://github.com/ssmichael1/satkit/pull/312))
- CI: rustdoc on Rust 1.101 resolves a module's `//!` docs in the module's own scope even when `pub mod` carries a `///` line, which broke two links and made twenty explicit link targets redundant; the duplicate `///` summaries on the four affected `pub mod` lines are removed and the links follow the module scope, which builds on 1.100 and 1.101 alike ([#315](https://github.com/ssmichael1/satkit/pull/315))
- Docs: the tutorials are Jupytext percent-format scripts (`.py` with `# %%` cells) instead of `.ipynb` notebooks, executed by the docs build with unchanged page URLs; the ECOM tutorial, until now published from stored outputs, is executed as well ([#314](https://github.com/ssmichael1/satkit/pull/314))

## 0.25.0 - 2026-12-06

Upgrading from 0.24: the removed names, the Python API review changes and the change in `rodas4` results are in the [0.25 section of Migrating](https://satkit.dev/migration/#025).

### Added

- Rust: `jiff` feature (off by default) with `From` conversions between `Instant` and `jiff::Timestamp`, from `jiff::ZonedDateTime`, and `TimeLike` for both; the `chrono` feature no longer enables chrono's default features, dropping `iana-time-zone`, `js-sys` and `wasm-bindgen` from the dependency tree ([#302](https://github.com/ssmichael1/satkit/pull/302))
- CCSDS Orbit Ephemeris Message (OEM) reader: `satkit.OEM.from_file` / `from_text` (Rust `satkit::oem::OEM`, behind the new default-on `oem` Cargo feature) read the KVN and XML encodings, with segments, metadata, states in meters and m/s, covariances, and Lagrange / Hermite interpolation; new tutorial *Orbit Ephemeris Message* ([#303](https://github.com/ssmichael1/satkit/pull/303))
- OEM writer: `satkit.OEM.from_propagation` samples a `propagate` result into a message, and `to_text` / `to_file` write any message in the KVN encoding (Rust `OEM::from_propagation`, `to_kvn_string`, `to_file`, plus `Segment::from_states` and `OEM::new` for arbitrary states) ([#304](https://github.com/ssmichael1/satkit/pull/304))
- Python: `satkit.satproperties` can be subclassed to supply drag, radiation-pressure and ECOM coefficients and an arbitrary additional acceleration as functions of time and state (`cd_a_over_m`, `cr_a_over_m`, `srp_ecom`, `thrust_accel`), for `satkit.propagate` and `satstate.propagate`; new "User-Defined Forces" tutorial ([#301](https://github.com/ssmichael1/satkit/pull/301))
- Rust: `nalgebra` feature (off by default) passes through to `numeris/nalgebra`, giving `From` / `Into` conversions between satkit's vector and matrix types and nalgebra's ([#305](https://github.com/ssmichael1/satkit/pull/305))
- Rust: `mint` feature (off by default) passes through to `numeris/mint`, giving `From` / `Into` conversions between satkit's 2- to 4-dimensional vectors and matrices and quaternions and the [mint](https://crates.io/crates/mint) exchange types, for interop with nalgebra, glam or cgmath that does not depend on their version ([#307](https://github.com/ssmichael1/satkit/pull/307))

### Changed

- **Breaking:** Python: the `as_*` conversions deprecated in 0.23 are removed (`time.as_date`, `as_gregorian`, `as_datetime`, `as_mjd`, `as_jd`, `as_unixtime`, `as_iso8601`, `as_rfc3339`; `quaternion.as_rotation_matrix`, `as_euler`; use `to_*`), as is `frametransform.eop_source()`, deprecated in 0.24 (use `eop_coverage()`) ([#306](https://github.com/ssmichael1/satkit/pull/306))
- **Breaking:** Python API review: wrong results fixed (near-antipodal `geodesic_distance`, barycentric Moon, `satstate.cov` transpose, `gravity_degree` setter, `can_interp`, TLE designator fields), silent misuse and non-finite input now raise, and `TypeError` / `ValueError` / `FileNotFoundError` replace `RuntimeError` for bad arguments; submodules are importable (`import satkit.sun`), enums hashable, `duration` / `time` gain `timedelta` interop, array functions return `ndarray`, and stubs and docstrings are corrected throughout. New: `satkit.eop` module, `TLE(...)` keyword constructor, `time.to_gps_week_and_second`, `scale=` on the date conversions, `quaternion.angle_to` / `isclose` / `to_axis_angle`, `itrfcoord.from_geodetic`, `propresult.to_satstate`, `jplephem.constants`, durations accepted as `duration | timedelta | seconds`; the `tm=` keyword becomes `time=` (`tm=` deprecated). Rust is affected too: the `TLE` fields `desig_year`, `desig_launch` and `desig_piece` become methods, `jplephem::barycentric_*` returns the barycentric Moon, and `Instant::as_unixtime` rounds to the nearest float. See [Migrating](https://satkit.dev/migration/) ([#295](https://github.com/ssmichael1/satkit/pull/295))
- **Behaviour change:** numeris 0.7.1 (was 0.6): the `rodas4` integrator gains the time-derivative term it was missing, so its results change (see [Migrating](https://satkit.dev/migration/#numeris-07)); the `nalgebra` feature accepts nalgebra 0.33 to 0.35; building from source needs Rust 1.89 ([#307](https://github.com/ssmichael1/satkit/pull/307))

### Fixed

- Packaging: `license-files` moves from `[tool.setuptools]` to `[project]`, ending the setuptools deprecation warning on every build; the build now requires `setuptools>=77` ([#297](https://github.com/ssmichael1/satkit/pull/297))
- API reference: an operator or function whose forms differ (`time + x`, `time - x`, `duration` arithmetic, `quaternion * x`, `density.nrlmsise`) shows each form's documentation instead of one form's; scalar / array pairs show the scalar form; signatures show their real defaults in place of `= ...`; doctest-style examples, literal blocks and rotation matrices render as code blocks ([#296](https://github.com/ssmichael1/satkit/pull/296))
- Docs accuracy and API reference: statements that disagreed with the code are corrected (integrator step acceptance and Gauss-Jackson startup, GMAT drag figures, STM integrators, drag default, SGP4-XP with `errflag`, README and docs.rs landing page); wrong docstrings fixed (`qitrf2tirs`, `to_iso8601` / `to_rfc3339` precision, `wgs84_a`, `to_euler` order); reST roles no longer render as literal text, Returns sections render as one typed row, and `Args` names match the signatures; `pyproject.toml` gains project URLs ([#294](https://github.com/ssmichael1/satkit/pull/294))
- Docs: the API reference gains `sgp4_error`, `sgp4_gravconst`, `sgp4_opsmode`, `tlefitstatus`, `weekday`, `geodetic`, `solarsystem` and `nrlmsise00`; the `TLE.from_url` stub documents `on_error` and `sgp4_opsmode`'s members are typed as `sgp4_opsmode`; wrong names and contradictions in the guide pages are corrected and repeated material is cut ([#291](https://github.com/ssmichael1/satkit/pull/291))
- Tutorials and navigation: the GPS example reads SP3 epochs as GPS time (the day-1 fit drops to 6 cm), the forces plot uses gravity degree instead of order, the ground-contacts example uses a UTC date, and wrong coordinates and labels are corrected; the ECOM tutorial joins the navigation, the OMM tutorial moves beside the TLE one, and the API index lists `spaceweather`, `propresult`, `thrust`, the OMM readers and `TLEWarning` ([#292](https://github.com/ssmichael1/satkit/pull/292))
- Tutorials: one density call (`sk.nrlmsise00`) and `sk.consts` values in place of hard-coded constants, the Optical Observations example split into three steps with a seeded random generator, the Lambert transfer drawn with `kepler.propagate`, and page titles that match the navigation ([#293](https://github.com/ssmichael1/satkit/pull/293))

## 0.24.3 - 2026-11-11

The one change in behaviour from 0.24.2 (text read as OMM CSV) is marked "0.24.3" in [Migrating to 0.24](https://satkit.dev/migration/).

### Added

- `TLE.from_lines`, `TLE.from_file` and `TLE.from_url` take `on_error="raise" | "warn" | "skip"`: `"warn"` and `"skip"` keep the good element sets of a file with bad ones, `"warn"` reporting each one left out as a `satkit.TLEWarning`; Rust gains `TLE::records_from_url`, the per-record form of `from_url` ([#287](https://github.com/ssmichael1/satkit/pull/287))
- OMM CSV: `omm_from_text`, `omm_from_file` and `omm_from_url` (Rust `OMM::from_text`, `from_file`, `from_url`, and the new `OMM::from_csv_string`) read the header-row-plus-one-row-per-object table CelesTrak and Space-Track serve, which is what a CelesTrak GP query returns when no `FORMAT` is given ([#288](https://github.com/ssmichael1/satkit/pull/288))

### Fixed

- Docs: a guide section on catalog numbers above 99,999 (Alpha-5, CelesTrak's 404 for TLEs, OMM as the format to use), troubleshooting entries for that 404 and for one bad line losing a TLE file, CSV in the OMM tutorial, and that tutorial's XML example, whose code cell had been overwritten with a copy of the next one ([#289](https://github.com/ssmichael1/satkit/pull/289))
- CI: the docs check and docs deploy no longer install GEOS / PROJ with apt (cartopy, shapely and pyproj ship self-contained wheels), so an unreachable Ubuntu mirror cannot hang or fail them, and both jobs time out after 20 minutes ([#290](https://github.com/ssmichael1/satkit/pull/290))

## 0.24.2 - 2026-11-02

Results that change from 0.24.1 are marked "0.24.2" in [Migrating to 0.24](https://satkit.dev/migration/).

### Added

- `earth_orientation_params::set_table` installs an EOP table given by value, a slice of the new `EopRecord` rows (another provider, a subset or smoothed IERS table, a synthetic table in a test; rows need not be a day apart), and `reset` discards it and loads the data-directory `finals2000A.all` again; Rust only ([#284](https://github.com/ssmichael1/satkit/pull/284))

### Changed

- **Breaking (Rust):** `earth_orientation_params::Error` is `#[non_exhaustive]` and gains `InvalidTable` (rows rejected by `set_table`); an exhaustive match outside satkit needs a wildcard arm ([#284](https://github.com/ssmichael1/satkit/pull/284))
- Type stubs mark every satkit class `@final`, matching the runtime, so type checkers reject subclassing them ([#280](https://github.com/ssmichael1/satkit/pull/280))
- PyO3 0.30 (and numpy 0.30); `pyo3-log`, which does not support PyO3 0.30 yet, is replaced by a small in-tree bridge with the same behaviour: satkit's `Info`-and-above records go to the `satkit.<module>` Python loggers, and records logged while the interpreter is shutting down are dropped instead of panicking ([#279](https://github.com/ssmichael1/satkit/pull/279))

### Fixed

- `TLE.fit_from_states` fits in equinoctial elements, which are not singular at zero eccentricity or inclination: a near-equatorial (e.g. geostationary) arc fitted at an epoch other than its element set's collapsed the inclination to ~1e-10° with the node left at its two-body seed, kilometres off (GOES-19, a day of its own SGP4 states re-epoched by 7 h: 3.9 km, now 0.4 m, the rest being SGP4's own epoch dependence); other orbits give the same elements in about half the iterations. The finite-difference step of the dimensionless elements now scales with their size, so an exactly equatorial arc converges (8 cm) instead of running out of iterations at ~1 m ([#283](https://github.com/ssmichael1/satkit/pull/283))
- Solid Earth tides: the degree-3 order-3 normalization factor was mistyped (0.1394338 instead of sqrt(7/360) = 0.1394433, 7e-5 relative), scaling the smallest tide term; a unit test now checks every normalization factor against its formula
- CI: rustdoc on Rust 1.99 rejected two redundant intra-doc link targets in `orbitprop::srp`; stubtest on mypy 2.4 reports PyO3's auto-generated reflected operator slots, now allowlisted (test extra requires `mypy>=2.4`); rustls 0.23.46 for RUSTSEC-2026-0346/0347/0348 ([#278](https://github.com/ssmichael1/satkit/pull/278))
- Dependencies: rustls-webpki 0.103.16 and webpki-roots / webpki-root-certs 1.0.11, which distrust the compromised emSign intermediates (RUSTSEC-2026-0381/0382/0383) ([#282](https://github.com/ssmichael1/satkit/pull/282))

## 0.24.1 - 2026-09-30

Results that change from 0.24.0 are marked "0.24.1" in [Migrating to 0.24](https://satkit.dev/migration/).

### Added

- Moonrise / moonset (`moon::riseset`, Python `moon.rise_set`: upper limb with refraction, `None` on days without the event) and principal Moon phase times (`moon::phase_times` / `next_phase`), built-in analytic or `use_jpl` ([#270](https://github.com/ssmichael1/satkit/pull/270))
- `sun.rise_set(..., use_jpl=True)` (Rust `sun::riseset_with`) takes the Sun from the JPL ephemeris, within 0.01 s of Skyfield; the analytic Sun (`sun.pos_mod`, `pos_gcrf`, `rise_set`) adds the largest VSOP87 planetary and lunar terms to Meeus's solar coordinates, 3.6″ from JPL (was 43″), so `rise_set` is within 0.5 s (was 2.8 s) ([#272](https://github.com/ssmichael1/satkit/pull/272))

### Changed

- Sun and Moon third-body gravity use Battin's form, which avoids subtracting the nearly equal direct and indirect terms: the perturbation is now at machine precision (was 1e-12 relative for the Sun in LEO); orbits change only at the rounding level ([#275](https://github.com/ssmichael1/satkit/pull/275))

### Fixed

- `propresult.interp` interpolates every time in a `numpy.datetime64` array (0.24.0 used only the first); type stubs: `sgp4` returns a 2- or 3-tuple by `errflag`, and `list[TLE]`, `list[np.datetime64]`, `list[int]` days, array-like `fit_from_states` states and a run-time `output_phi` bool type-check; the API docs list the overloaded functions (`sgp4`, `frametransform`, `sun`/`moon` positions, `propresult.interp`, `time` operators), which were missing ([#274](https://github.com/ssmichael1/satkit/pull/274))
- `sun.rise_set` iterates Algorithm 30 at the event and adds nutation and solar parallax: within 3 s of Skyfield up to 65° latitude (was up to 35 s); clearer polar day/night error; horizon (sea level), dip and UT1 documented ([#268](https://github.com/ssmichael1/satkit/pull/268))

### Docs

- New tutorial on solar eclipse prediction: Besselian elements from the JPL ephemerides, the path of totality with its limits and duration contours for 2024 and 2045, checked against NASA's elements and path table (within 1 km) ([#269](https://github.com/ssmichael1/satkit/pull/269))
- New Rust section on satkit.dev: quick start (Cargo features, data files, logging, errors) and topic pages built on runnable programs in `examples/`, linked from the docs.rs front page ([#271](https://github.com/ssmichael1/satkit/pull/271))
- The eclipse tutorial is renamed "Solar Eclipse Predictions", explains the algorithm step by step with four diagrams, and adds local circumstances for eleven cities; it replaces the older "Eclipse" tutorial, whose averaged Moon distance made totality too short ([#273](https://github.com/ssmichael1/satkit/pull/273))

### CI

- The docs check also runs on pull requests that change the type stubs or the griffe overload extension, which the API pages are built from ([#277](https://github.com/ssmichael1/satkit/pull/277))
