# Concepts

Background on the models and algorithms in `satkit`: what each one computes, the conventions it follows, its limits, and the sources it is taken from. These pages explain; the [Tutorials](../tutorials/index.md) show the same things at work, and the [API Reference](../api/index.md) documents each function.

Time scales, coordinate frames and quaternions are explained in their tutorials ([Time Systems](../tutorials/time-systems.ipynb), [Coordinate Frames](../tutorials/coordinate-frames.ipynb), [Quaternions](../tutorials/quaternion-rotations.ipynb)), and the package-wide units and defaults are in [Units and Conventions](../getting-started/conventions.md).

## Orbits and elements

| Page | Description |
|------|-------------|
| [Keplerian Elements](kepler.md) | The classical element set, its conventions and limits, and conversions |
| [TLEs, SGP4 & OMMs](tle.md) | SGP4, the TLE and OMM formats, loading element sets, catalog numbers above 99,999 |
| [Lambert's Problem](lambert.md) | Izzo's method, the Lancaster-Blanchard parameterization, multi-revolution solutions |

## Numerical propagation

| Page | Description |
|------|-------------|
| [Force Model](forces.md) | Modeled forces: gravity, third-body, drag, SRP, solid Earth tides, GR, thrust and user-defined forces |
| [Empirical SRP (ECOM)](ecom.md) | The experimental ECOM solar-radiation-pressure model: DYB frame, coefficients, measured accuracy |
| [ODE Integrators](integrators.md) | RKV / GJ8 integrators, step-size selection, tolerances |
| [State Vectors, STM & Covariance](satstate.md) | The `satstate` class, state transition matrix, covariance, maneuvers |
| [Maneuver Coordinate Frames](maneuver_frames.md) | RTN / NTW / LVLH definitions and when to use each |

## Validation and sources

| Page | Description |
|------|-------------|
| [GMAT Comparison](gmat_validation.md) | The committed GMAT regression corpus: regimes, force models, measured agreement |
| [References](references.md) | Sources for every model and algorithm |
