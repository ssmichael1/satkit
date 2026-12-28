# SatKit

**Satellite astrodynamics in Rust, with full Python bindings.**

![PyPI - Version](https://img.shields.io/pypi/v/satkit)
![PyPI - Downloads](https://img.shields.io/pypi/dm/satkit)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/satkit)
[![Crates.io](https://img.shields.io/crates/v/satkit)](https://crates.io/crates/satkit)
[![docs.rs](https://img.shields.io/docsrs/satkit)](https://docs.rs/satkit)
![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)

📚 **API documentation:** [**Python**](api/index.md) on this site · [**Rust**](https://docs.rs/satkit) on docs.rs, with a [Rust guide](rust/index.md) on this site.

SatKit is a high-performance orbital mechanics library written in Rust with complete Python bindings via PyO3. It handles coordinate transforms, orbit propagation, time systems, gravity models, atmospheric density, and JPL ephemerides — everything needed for satellite astrodynamics work.

Pre-built wheels are available for **Linux** (x86_64, aarch64), **macOS** (Apple silicon), and **Windows** (x86_64) on Python 3.11–3.15; Intel Macs build from source or use conda-forge.

## Quick Start

```bash
pip install satkit        # or: conda install -c conda-forge satkit
```

For Rust, `cargo add satkit`; the [Rust section](rust/index.md) covers the Cargo features and has an example program per topic.

SGP4, the bundled gravity models and time conversions other than UT1 work offline. UT1 falls back to UTC without Earth orientation data. The IERS nutation tables and gravity models are compiled into the package. The JPL ephemeris, Earth orientation and space weather are downloaded on first use — see [Data Files](getting-started/datafiles.md).

```python
import satkit as sk

tle = sk.TLE.from_lines([
    "ISS (ZARYA)",
    "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9009",
    "2 25544  51.6432 351.4697 0007417 130.5364 329.6482 15.48915330299350"
], check_checksum=True)[0]

pos, vel = sk.sgp4(tle, sk.time(2024, 1, 2))  # meters and m/s, TEME frame
```

The [Quick Start](getting-started/quickstart.md) continues from here to a ground track and a numerical propagation.

## Features

- **Coordinate frames** — the full IERS 2010 reduction (IAU 2006/2000A) between ITRF, GCRF, TEME, CIRS, TIRS and geodetic coordinates, with Earth orientation parameters, plus ENU / NED and geodesic distance: [Coordinate Frames](tutorials/coordinate-frames.py)
- **Numerical propagation** — adaptive Runge-Kutta, RODAS4 and Gauss-Jackson 8 integrators with dense output and the state transition matrix: [ODE Integrators](guide/integrators.md), [State Vectors, STM & Covariance](guide/satstate.md)
- **Force models** — EGM2008 / EGM96 / JGM gravity to degree 70 with solid tides, Sun and Moon from JPL DE440, NRLMSISE-00 drag with automatic space weather, solar radiation pressure and relativity: [Force Model](guide/forces.md), validated against [GMAT](guide/gmat_validation.md)
- **SGP4, Kepler and Lambert** — TLE / OMM propagation and TLE fitting, two-body propagation, multi-revolution Lambert targeting: [TLEs, SGP4 & OMMs](guide/tle.md), [Keplerian Elements](guide/kepler.md), [Lambert's Problem](guide/lambert.md)
- **Time systems** — UTC, TAI, TT, TDB, UT1 and GPS with full leap-second handling: [Time Systems](tutorials/time-systems.py)
- **Solar system** — JPL DE440/441 ephemerides, fast analytic Sun / Moon models, sunrise / sunset and Moon phase: [Planetary Ephemerides](tutorials/planetary-ephemerides.py)

## Quick Links

| | |
|---|---|
| **[Installation](getting-started/installation.md)** | Install from PyPI or build from source |
| **[Quick Start](getting-started/quickstart.md)** | Times, frames, SGP4 and numerical propagation in four steps |
| **[Units and Conventions](getting-started/conventions.md)** | Meters, radians, UTC, TEME and GCRF: what every function assumes |
| **[Data Files](getting-started/datafiles.md)** | What is compiled in, what is downloaded, and when |
| **[Tutorials](tutorials/index.md)** | Worked examples as executed notebooks, from basics to orbit fits |
| **[Concepts](guide/index.md)** | The models and algorithms behind the API, and how they are validated |
| **[API Reference](api/index.md)** | Full Python API documentation |
| **[References](guide/references.md)** | Sources for every model and algorithm |
| **[Rust](rust/index.md)** | Using the Rust crate: features, data, logging, and runnable examples |
| **[Rust API (docs.rs)](https://docs.rs/satkit/)** | Rust API reference |
| **[Migrating](migration.md)** and **[Changelog](https://github.com/ssmichael1/satkit/blob/main/CHANGELOG.md)** | What changed between releases |
| **[GitHub](https://github.com/ssmichael1/satkit)** | Source code and issue tracker |

## Questions, bugs and contributions

Report an error in the code or the calculations, ask a question, or suggest an API improvement on the [GitHub issue tracker](https://github.com/ssmichael1/satkit/issues). Contributions are welcome; see [CONTRIBUTING](https://github.com/ssmichael1/satkit/blob/main/CONTRIBUTING.md).

## Citing satkit

If satkit contributes to published work, please cite the repository, with the version you used:

```bibtex
@software{satkit,
  author = {Michael, Steven},
  title  = {satkit: satellite astrodynamics in Rust, with Python bindings},
  url    = {https://github.com/ssmichael1/satkit}
}
```

The models satkit implements have their own sources, listed under [References](guide/references.md); some downloaded data sets ask to be cited as well (see [Data Files](getting-started/datafiles.md)).

## Author

Steven Michael
