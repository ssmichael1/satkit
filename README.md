# SatKit

**Satellite astrodynamics for Rust and Python.**

![Build](https://github.com/ssmichael1/satkit/actions/workflows/build.yml/badge.svg)
[![PyPI](https://img.shields.io/pypi/v/satkit)](https://pypi.org/project/satkit/)
[![Python](https://img.shields.io/pypi/pyversions/satkit)](https://pypi.org/project/satkit/)
[![Crates.io](https://img.shields.io/crates/v/satkit)](https://crates.io/crates/satkit)
![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)

Use SatKit to predict satellite positions, calculate ground contacts, and plan maneuvers. The Rust crate and NumPy-compatible Python bindings share the same orbit models and numerical integrators.

[Python quick start](https://satkit.dev/getting-started/quickstart/) · [Rust quick start](https://satkit.dev/rust/) · [Tutorials](https://satkit.dev/tutorials/) · [Python API](https://satkit.dev/api/) · [Rust API](https://docs.rs/satkit/)

## Where was the ISS?

These examples use SGP4 to predict the ISS position 46 minutes after the epoch of a historical two-line element set (TLE). Both run offline.

### Python

Install with `python -m pip install satkit` or `conda install -c conda-forge satkit`. See [Installation](https://satkit.dev/getting-started/installation/) for supported platforms and source builds.

```python
import satkit as sk

tle = sk.TLE.from_lines([
    "ISS (ZARYA)",
    "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9009",
    "2 25544  51.6432 351.4697 0007417 130.5364 329.6482 15.48915330299350",
], check_checksum=True)[0]

time = tle.epoch + sk.duration.from_minutes(46)
pos, vel = sk.sgp4(tle, time)
print(*(f"{x / 1000:.2f}" for x in pos))
```

### Rust

Run `cargo add satkit` in a Cargo project, save this as `src/main.rs`, then run `cargo run`. See the [Rust guide](https://satkit.dev/rust/) for Cargo features and linear algebra interoperability.

```rust
use satkit::sgp4::sgp4;
use satkit::{Duration, TLE};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tle = TLE::load_3line(
        "ISS (ZARYA)",
        "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9009",
        "2 25544  51.6432 351.4697 0007417 130.5364 329.6482 15.48915330299350",
    )?;
    let time = tle.epoch + Duration::from_minutes(46.0);
    let state = sgp4(&mut tle, &[time])?;
    let p = state.pos.col_slice(0);
    println!("{:.2} {:.2} {:.2}", p[0] / 1000.0, p[1] / 1000.0, p[2] / 1000.0);
    Ok(())
}
```

Both print the TEME position in kilometers at 12:46 UTC on January 1, 2024.

```text
358.15 -4283.23 -5278.22
```

SGP4 returns meters and meters per second. To plot a [ground track](https://satkit.dev/getting-started/quickstart/#3-sgp4-and-a-ground-track), rotate the positions to the Earth-fixed ITRF frame before converting to latitude and longitude.

Earth-fixed rotations and UT1 use Earth orientation data. Without the table, UT1 falls back to UTC. Numerical propagation also uses a JPL ephemeris (102 MB for DE440). See [Data files](https://satkit.dev/getting-started/datafiles/) for first-use downloads, refreshes, and offline setup.

## Capabilities

| Task | Models and tools |
| --- | --- |
| [Propagate or fit an orbit](https://satkit.dev/guide/tle/) | SGP4, TLE and OMM fitting, Keplerian motion, CCSDS OEM interpolation and export |
| [Configure numerical propagation](https://satkit.dev/guide/forces/) | Gravity to degree and order 70, solid Earth tides, Sun and Moon gravity, NRLMSISE-00 drag, cannonball and ECOM radiation pressure, relativity, user-defined forces |
| [Choose an integrator](https://satkit.dev/guide/integrators/) | Adaptive Runge–Kutta, RODAS4, Gauss–Jackson 8 and dense output |
| [Plan maneuvers](https://satkit.dev/tutorials/orbit-maneuvers/) | Impulsive burns, continuous thrust, local orbital frames and Lambert targeting |
| [Propagate uncertainty](https://satkit.dev/guide/satstate/) | State transition matrices and covariance propagation |
| [Transform coordinates and times](https://satkit.dev/getting-started/conventions/) | IERS 2010 frame transformations, WGS-84 geodesy, UTC, TAI, TT, TDB, UT1 and GPS |
| [Compute ephemerides](https://satkit.dev/tutorials/planetary-ephemerides/) | JPL DE440/441, analytical Sun and Moon models, rise and set times |

## Accuracy and validation

The test suite compares SatKit with Vallado reference cases, JPL test vectors, ICGEM gravity values, precise GPS orbits and 25 NASA GMAT trajectories.

In seven-day GMAT comparisons from LEO to GEO, maximum position differences ranged from **2 to 13 cm** with matched low-degree gravity and Sun and Moon forces. These numbers measure agreement between propagators. Prediction accuracy also depends on the initial state and force model. See the [GMAT comparison](https://satkit.dev/guide/gmat_validation/) for drag cases, settings and tolerances.

## Documentation and contributions

- [Tutorials](https://satkit.dev/tutorials/) and [runnable Rust examples](https://github.com/ssmichael1/satkit/tree/main/examples)
- [Models and algorithms](https://satkit.dev/guide/) and [scientific references](https://satkit.dev/guide/references/)
- [Migration guide](https://satkit.dev/migration/) and [changelog](https://github.com/ssmichael1/satkit/blob/main/CHANGELOG.md)
- [Report an issue](https://github.com/ssmichael1/satkit/issues) or [build, test and contribute](https://github.com/ssmichael1/satkit/blob/main/CONTRIBUTING.md)

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/ssmichael1/satkit/blob/main/LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](https://github.com/ssmichael1/satkit/blob/main/LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

The gravity models and IERS tables compiled into the library are third-party
data (US Government works and IERS tables, all freely redistributable) — see
[THIRDPARTY-DATA.md](https://github.com/ssmichael1/satkit/blob/main/THIRDPARTY-DATA.md). The optional ITU_GRACE16 model
(CC BY 4.0) is not part of the library; it is downloaded only when selected.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
