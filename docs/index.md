---
hide:
  - navigation
  - toc
---

# SatKit

**Satellite astrodynamics for Rust and Python** · [Version @SATKIT_VERSION@](migration.md)

Predict a satellite’s position, find its next pass over a ground station, or plan an orbital maneuver. Both languages use the same Rust implementation.

[Python quick start](getting-started/quickstart.md){ .md-button .md-button--primary }
[Rust quick start](getting-started/rust.md){ .md-button }

<figure markdown>
  ![Three westward-shifting ISS ground tracks between 52° south and 52° north](images/iss_ground_track.svg)
  <figcaption markdown>Three ISS orbits from 12:00 UTC on January 1, 2024. The gold dot marks the final position. [Plot a ground track](tutorials/two-line-element-set.py).</figcaption>
</figure>

## What would you like to do?

<div class="grid cards" markdown>

-   **[Propagate an orbit](tutorials/sgp4-vs-numerical-propagation.py)**

    Compare SGP4 with numerical integration from the same initial state.

-   **[Transform coordinates](tutorials/coordinate-frames.py)**

    Convert inertial positions to Earth-fixed and local coordinates.

-   **[Predict ground contacts](tutorials/satellite-ground-contacts.py)**

    Find rise, culmination and set times for a ground station.

-   **[Plan a maneuver](tutorials/orbit-maneuvers.py)**

    Apply an impulsive burn or model a continuous thrust arc.

-   **[Fit a TLE](tutorials/tle-fitting.py)**

    Estimate mean elements from a series of position and velocity measurements.

-   **[Propagate uncertainty](tutorials/covariance-propagation.py)**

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

In seven-day tests from low Earth orbit to geostationary orbit, maximum position differences from NASA GMAT ranged from **2 to 13 cm** with matched low-degree gravity and Sun and Moon forces. The [GMAT comparison](guide/gmat_validation.md) describes the test conditions and separate drag cases.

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
