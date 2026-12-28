---
hide:
  - navigation
  - toc
---

# SatKit

**Satellite astrodynamics for Rust and Python** · [Version @SATKIT_VERSION@](migration.md)

SatKit is a toolkit for high-accuracy orbital dynamics, written in Rust with native Python bindings. The Python interface accepts NumPy arrays and runs the numerical calculations in compiled Rust.

It includes a high-precision numerical orbit propagator with detailed force models for Earth’s gravity, atmospheric drag, solar radiation pressure, third-body gravity, solid Earth tides, and relativistic effects. It provides full-fidelity coordinate transformations following the IERS 2010 Conventions, a dedicated time system supporting UTC, TAI, TT, TDB, UT1, and GPS, and standard SGP4 propagation of TLEs and OMMs.

Additional capabilities include orbit determination, maneuver modeling, covariance propagation, planetary ephemerides, and Lambert targeting.

<div class="grid cards featured" markdown>

-   **[:material-orbit: Numerical orbit propagation](guide/forces.md)**

    Choose an [integrator](guide/integrators.md) such as adaptive Runge–Kutta or fixed-step Gauss–Jackson. Use gravity fields up to degree and order 70, add custom forces, and integrate the state transition matrix alongside the orbit.

    In seven-day [NASA GMAT comparisons](guide/gmat_validation.md#measured-agreement) from LEO to GEO, maximum position differences ranged from **2 to 13 cm** with matched 2×2 EGM96 gravity and Sun and Moon gravity.

    [Compare a GPS orbit with precise ephemerides →](tutorials/gps-example.py)

-   **[:material-axis-arrow: Coordinate transforms](tutorials/coordinate-frames.py)**

    Transform positions and velocities between GCRF, ITRF, and TEME. The GCRF–ITRF transformation combines IAU 2006/2000A precession and nutation with Earth rotation and polar motion, including the velocity correction for Earth’s rotation.

    In [Vallado’s Example 3-14](guide/references.md#vallado2013), the ITRF-to-GCRF result differed from the published state by **0.28 m** in position and **0.63 mm/s** in velocity.

    [Convert an orbit into a ground track →](getting-started/quickstart.md#3-sgp4-and-a-ground-track)

</div>

[Python quick start](getting-started/quickstart.md){ .md-button .md-button--primary }
[Rust quick start](getting-started/rust.md){ .md-button }

<figure class="ground-track" markdown>
  ![Three westward-shifting ISS ground tracks between 52° south and 52° north](images/iss_ground_track.svg)
  <figcaption markdown>Three ISS orbits from 12:00 UTC on January 1, 2024. The gold dot marks the final position. [Plot a ground track](tutorials/two-line-element-set.py).</figcaption>
</figure>

## What would you like to do?

<div class="grid cards" markdown>

-   **[:material-satellite-variant: Compare SGP4 and numerical propagation](tutorials/sgp4-vs-numerical-propagation.py)**

    Start with a two-line element set (TLE) and see how two predictions diverge over three days.

-   **[:material-vector-curve: Design a transfer](tutorials/lambert-targeting.py)**

    Solve Lambert’s problem to find the burns needed to reach a target at a given time.

-   **[:material-antenna: Predict ground contacts](tutorials/satellite-ground-contacts.py)**

    Find rise, culmination and set times for a ground station.

-   **[:material-rocket-launch-outline: Plan a maneuver](tutorials/orbit-maneuvers.py)**

    Apply an impulsive burn or model a continuous thrust arc.

-   **[:material-chart-line: Fit a TLE](tutorials/tle-fitting.py)**

    Estimate mean elements from a series of position and velocity measurements.

-   **[:material-chart-bell-curve: Propagate uncertainty](tutorials/covariance-propagation.py)**

    Follow a position and velocity covariance along an orbit.

</div>

[All tutorials](tutorials/index.md) · [Concepts](guide/index.md) · [Python API](api/index.md) · [Rust guide](rust/index.md) · [Rust API](https://docs.rs/satkit/)

## Install and run

=== "Python"

    ```bash
    python -m pip install satkit
    ```

    [Compute a ground track](getting-started/quickstart.md) or see [other installation options](getting-started/installation.md).

=== "Rust"

    ```bash
    cargo new iss
    cd iss
    cargo add satkit
    ```

    [Add the ISS program](getting-started/rust.md) to `src/main.rs` and run `cargo run`.

SGP4 works offline. Earth-fixed coordinates and UT1 use Earth orientation data. Numerical propagation also downloads a JPL ephemeris on first use. See [Data files](getting-started/datafiles.md) for offline setup and [Units and conventions](getting-started/conventions.md) for frames and time scales.

## Accuracy and validation

The comparisons above measure agreement with specific reference cases. Orbit prediction accuracy also depends on the initial state, force model, and available [Earth orientation and space weather data](getting-started/datacoverage.md). The [GMAT validation guide](guide/gmat_validation.md) covers all 25 trajectories, including separate drag and deep-space cases.

## Questions, bugs and contributions

Report an error in the code or the calculations, ask a question, or suggest an API improvement on the [GitHub issue tracker](https://github.com/ssmichael1/satkit/issues). Contributions are welcome; see [CONTRIBUTING](https://github.com/ssmichael1/satkit/blob/main/CONTRIBUTING.md).

## Citing SatKit

If SatKit contributes to published work, please cite the repository, with the version you used:

```bibtex
@software{satkit,
  author = {Michael, Steven},
  title  = {satkit: satellite astrodynamics in Rust, with Python bindings},
  url    = {https://github.com/ssmichael1/satkit}
}
```

The models SatKit implements have their own sources, listed under [References](guide/references.md); some downloaded data sets ask to be cited as well (see [Data Files](getting-started/datafiles.md)).

## Author

Steven Michael
