# Tutorials

Worked examples for the `satkit` Python package, organized from foundational concepts to applications. Each tutorial is a notebook, executed when the site is built, and its source can be downloaded from its page: a Python script with `# %%` cell markers, which VS Code, PyCharm, Spyder and Jupyter (with [Jupytext](https://jupytext.readthedocs.io)) open as a notebook. New to the package? Start with the [Quick Start](../getting-started/quickstart.md) and [Units and Conventions](../getting-started/conventions.md).

To run a downloaded script, install SatKit and the packages it imports. For all tutorials, run `python -m pip install satkit matplotlib cartopy certifi pandas jinja2 scipy requests`. The plots use Matplotlib defaults outside the documentation tree. The GPS and ECOM examples also download precise orbit files on first use.

The models and algorithms behind the examples are described under [Concepts](../guide/index.md); each section below names its background pages.

## Foundations

Core concepts that underpin the rest of the library.

Background: [Keplerian Elements](../guide/kepler.md).

| Page | Description |
|----------|-------------|
| [Time Systems](time-systems.py) | UTC, TAI, TT, TDB, UT1, GPS conversions and why they matter |
| [Quaternions](quaternion-rotations.py) | Constructing, composing, and interpolating 3D rotations |
| [Coordinate Frames](coordinate-frames.py) | GCRF, ITRF, TEME, and the rotations between them |
| [Geodetic Coordinates](geodetic-coordinates.py) | The `itrfcoord` data type: geodetic, Cartesian, and local tangent planes |
| [Keplerian Elements](keplerian-elements.py) | Orbital elements, Cartesian conversion, and two-body vs numerical propagation |

## SGP4 Propagation

Analytic mean-element propagation from TLEs and OMMs.

Background: [TLEs, SGP4 & OMMs](../guide/tle.md).

| Page | Description |
|----------|-------------|
| [Two-Line Element Set](two-line-element-set.py) | Loading and using TLEs with SGP4 |
| [Orbital Mean-Element Message](orbital-mean-element-message.py) | Loading OMMs (JSON, XML, CSV) for SGP4; the format for catalog numbers above 99,999 |
| [TLE Fitting](tle-fitting.py) | Fitting TLEs from state vectors |
| [SGP4 vs Numerical Propagation](sgp4-vs-numerical-propagation.py) | Comparing analytical and numerical orbit propagation |

## Numerical Propagation

High-fidelity force-model propagation with Runge-Kutta and Gauss-Jackson integrators.

Background: [Force Model](../guide/forces.md), [Empirical SRP (ECOM)](../guide/ecom.md), [ODE Integrators](../guide/integrators.md), [State Vectors, STM & Covariance](../guide/satstate.md), [Maneuver Coordinate Frames](../guide/maneuver_frames.md) and the [GMAT comparison](../guide/gmat_validation.md).

| Page | Description |
|----------|-------------|
| [GPS Example](gps-example.py) | GPS orbit fit against ESA SP3 truth, integrator comparison |
| [ECOM Solar Radiation Pressure](ecom-solar-radiation-pressure.py) | ECOM fit to IGS GPS orbits, 30-day prediction and constellation benchmark |
| [Orbit Maneuvers](orbit-maneuvers.py) | Impulsive maneuvers, frame choice, low-thrust orbit raising |
| [User-Defined Forces](user-defined-forces.py) | Subclassing `satproperties`: an electric thruster with propellant use, checked against the analytic spiral |
| [Orbit Ephemeris Message](orbit-ephemeris-message.py) | Writing a propagation as a CCSDS OEM, reading and interpolating ephemerides, segments and covariance |
| [Covariance Propagation](covariance-propagation.py) | State transition matrix, uncertainty growth, and orbital frame analysis |

## Applications

Common tasks built on top of the core library.

| Page | Description |
|----------|-------------|
| [Satellite Ground Contacts](satellite-ground-contacts.py) | Computing satellite ground contacts and visibility |
| [Solar Eclipse Predictions](solar-eclipse-predictions.py) | Besselian elements, path of totality, limits, duration and local circumstances, checked against NASA |
| [Sun & Moon Rise/Set](sun-moon-rise-set.py) | Computing sunrise, sunset, twilight, moonrise, moonset and Moon phase times |
| [Optical Observations](optical-observations-of-satellites.py) | Simulating optical satellite observations |

## Mission Design and Environment

Transfer design and the solar-system and atmosphere models.

Background: [Lambert's Problem](../guide/lambert.md).

| Page | Description |
|----------|-------------|
| [Lambert Targeting](lambert-targeting.py) | Orbit transfer design with delta-v computation and pork-chop plots |
| [Planetary Ephemerides](planetary-ephemerides.py) | JPL DE440 and low-precision Sun/Moon/planet positions |
| [Atmospheric Density](atmospheric-density.py) | NRLMSISE-00 density profiles, solar activity effects, and drag |
