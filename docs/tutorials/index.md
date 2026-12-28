# Tutorials

Explore SatKit with runnable Python examples. For a first orbit, follow the [Quick Start](../getting-started/quickstart.md). For the mathematics behind each example, see [Concepts](../guide/index.md).

??? tip "Download and run a tutorial"

    Each page includes the output from a notebook run during the documentation build. Download its Python source and run it as a script, or open its `# %%` cells in VS Code, PyCharm, Spyder or Jupyter with [Jupytext](https://jupytext.readthedocs.io).

    Install the packages the script imports, or install the dependencies for all tutorials together.

    ```bash
    python -m pip install satkit matplotlib cartopy certifi pandas jinja2 scipy requests
    ```

    Downloaded examples use Matplotlib’s default style. The GPS and ECOM tutorials download precise orbit files on first use.

<div class="topic-index" markdown="1">

## Foundations

- [Time systems](time-systems.py)
  Convert between UTC, TAI, TT, TDB, UT1 and GPS.
- [Quaternions](quaternion-rotations.py)
  Compose rotations and interpolate between attitudes.
- [Coordinate frames](coordinate-frames.py)
  Rotate vectors between GCRF, ITRF and TEME.
- [Geodetic coordinates](geodetic-coordinates.py)
  Convert latitude and longitude to Cartesian and local coordinates.
- [Keplerian elements](keplerian-elements.py)
  Compare two-body motion with numerical propagation.

## SGP4 propagation

- [Two-line element sets](two-line-element-set.py)
  Load a TLE and plot a satellite’s ground track.
- [Orbital mean-element messages](orbital-mean-element-message.py)
  Read an OMM from JSON, XML or CSV and run SGP4.
- [TLE fitting](tle-fitting.py)
  Estimate mean elements from a series of state vectors.
- [SGP4 vs numerical propagation](sgp4-vs-numerical-propagation.py)
  See how two predictions diverge over three days.

## Numerical propagation

- [GPS orbit determination](gps-example.py)
  Fit an orbit to ESA SP3 data and compare integrators.
- [ECOM solar radiation pressure](ecom-solar-radiation-pressure.py)
  Fit radiation pressure coefficients and test a 30-day prediction.
- [Orbit maneuvers](orbit-maneuvers.py)
  Model impulsive burns and low-thrust orbit raising.
- [User-defined forces](user-defined-forces.py)
  Simulate an electric thruster as it consumes propellant.
- [Orbit ephemeris messages](orbit-ephemeris-message.py)
  Export a trajectory to CCSDS OEM and interpolate its states.
- [Covariance propagation](covariance-propagation.py)
  Track uncertainty along an orbit with the state transition matrix.

## Applications

- [Satellite ground contacts](satellite-ground-contacts.py)
  Find when a satellite is visible from a ground station.
- [Solar eclipse predictions](solar-eclipse-predictions.py)
  Map the path of totality and compare predictions with NASA.
- [Sun and Moon rise and set](sun-moon-rise-set.py)
  Calculate twilight, rise and set times, and lunar phases.
- [Optical observations](optical-observations-of-satellites.py)
  Simulate satellite observations from the ground.

## Mission design and environment

- [Lambert targeting](lambert-targeting.py)
  Compare transfer costs across launch and arrival dates.
- [Planetary ephemerides](planetary-ephemerides.py)
  Compare JPL DE440 positions with analytical models.
- [Atmospheric density](atmospheric-density.py)
  Explore how altitude and solar activity affect drag.

</div>
