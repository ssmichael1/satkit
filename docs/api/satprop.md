# High-Precision Orbit Propagator

API reference for the numerical (force-model) propagator: `satkit.propagate`
integrates a Cartesian state under a configurable force model (gravity field,
Sun/Moon, drag, radiation pressure, tides, relativity). It is one of three
ways to move a satellite forward in time in satkit — pick by what you have and
how accurate you need to be:

| you have | use | what it does |
|---|---|---|
| a Cartesian state and a force model | **this page** — `satkit.propagate` / `satstate.propagate` | numerical integration, the most accurate; needs the ephemeris and EOP data files |
| a TLE / OMM element set | [`satkit.sgp4`](tle.md) | the analytic SGP4/SDP4 theory the elements were fitted with; km-level accuracy for days; no data files for TEME output |
| classical elements and an unperturbed (two-body) model | [`satkit.kepler.propagate`](kepler.md) | advances the anomaly only; instantaneous, no data files; see the [Keplerian Elements guide](../guide/kepler.md) |

For `sk.propagate`, pass either a six-element GCRF state or a tuple of two three-element vectors `(pos, vel)` in meters and meters per second. The tuple can come directly from `state.to_pv()`, from Earth-centered GCRF elements via `elements.to_pv()`, or from `sk.sgp4(tle, epoch, frame=sk.frame.GCRF)` at one epoch.

Both `sk.propagate` and `state.propagate` take `settings=` for a `sk.propsettings` object and `properties=` for a `sk.satproperties` object. Use `duration=` on `sk.propagate` for an elapsed interval in seconds, a `timedelta` or a `sk.duration`.

## Sampling states and transition matrices

Request the state transition matrix during integration and interpolation. Each row of `states` corresponds to the same index in `phi`.

```python
import satkit as sk

start = sk.time(2024, 1, 1)
stop = start + sk.duration(minutes=10)
result = sk.propagate([7000e3, 0, 0, 0, 7500, 0], start, stop, output_phi=True)
times = sk.time.linspace(start, stop, 11)
states, phi = result.interp(times, output_phi=True)
assert states.shape == (11, 6)
assert phi.shape == (11, 6, 6)
```

For background on the numerical propagator, see:

- [Force Model](../guide/forces.md) — modeled forces and physical motivation
- [Empirical SRP: ECOM](../guide/ecom.md) — the experimental ECOM solar-radiation-pressure model behind `satproperties.ecom`
- [ODE Integrators](../guide/integrators.md) — solver families, step-size selection, tolerances
- [State Vectors, STM & Covariance](../guide/satstate.md) — state representation, STM, covariance propagation, maneuvers
- Tutorial: [GPS Example](../tutorials/gps-example.py)
- [References](../guide/references.md) — primary sources for each force model and integrator
- Tutorial: [ECOM Solar Radiation Pressure](../tutorials/ecom-solar-radiation-pressure.py)

::: satkit.propagate

::: satkit.propresult

::: satkit.propsettings

::: satkit.integrator

::: satkit.tidemodel

::: satkit.propstats

::: satkit.satproperties

::: satkit.ecomparams

::: satkit.thrust
