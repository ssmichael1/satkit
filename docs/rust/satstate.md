# Maneuvers and Covariance

`orbitprop::SatState` wraps the [numerical propagator](propagation.md) with a time, a GCRF state, an optional 6×6 covariance and a list of impulsive maneuvers. The [State Vectors, STM & Covariance](../guide/satstate.md) and [Maneuver Coordinate Frames](../guide/maneuver_frames.md) guides describe the method and the frames; this page shows the Rust API.

## Creating a state

`SatState::from_pv(&time, &pos, &vel)` takes GCRF position (m) and velocity (m/s); `SatState::from_kepler(&time, &kepler)` takes osculating elements, treated as GCRF. The fields `time`, `pv` (a `Vector6`), `cov` and `maneuvers` are public; `pos_gcrf()` and `vel_gcrf()` return the two halves of `pv`.

## Covariance

`set_pos_uncertainty(&sigma, frame)` and `set_vel_uncertainty(&sigma, frame)` take 1-σ values along the axes of `Frame::GCRF`, `RTN`, `NTW` or `LVLH`, rotate the diagonal covariance into GCRF at the current state, and store it in the position or velocity block. Each keeps the other block and clears the position–velocity cross terms; other frames return `orbitprop::Error::UnsupportedUncertaintyFrame`. For a full matrix, `set_cov(StateCov::PVCov(m))` takes a 6×6 GCRF covariance in m², m²/s and m²/s². `cov()` returns a copy, `StateCov::None` when none is set.

The covariance is always held in GCRF. To read it in RTN, rotate it with `frametransform::gcrf_to_rtn(&pos, &vel)` applied to both the position and velocity blocks, as `cov_rtn` in the example does (`gcrf_to_ntw` and `gcrf_to_lvlh` likewise).

## Maneuvers

`ImpulsiveManeuver::new(time, delta_v, frame)` is a Δv (m/s) in `Frame::GCRF`, `RTN`, `NTW` or `LVLH`, resolved against the state at the burn time. The named constructors cover the usual cases: `prograde` and `retrograde` (the NTW T axis, along the velocity, so the speed changes by exactly the amount given), `radial_out` (NTW N), `normal` (cross-track), and `gcrf`, `ric` and `ntw` for a vector in that frame. On an eccentric orbit the RTN and NTW in-plane axes differ by the flight-path angle; see [Maneuver Coordinate Frames](../guide/maneuver_frames.md). Add burns with `add_maneuver`.

## Propagating

`sat.propagate(&t, Some(&settings), satprops)` returns a new `SatState` at `t` (`None` for the settings uses `PropSettings::default()`; `satprops` is as for [`propagate`](propagation.md)). It splits the propagation at each maneuver whose time is in `[start, t)`, applies the Δv there, and carries the maneuver list over to the result. Propagating backward subtracts the burns in reverse order. A maneuver in any other frame (ITRF, TEME, ...) returns `orbitprop::Error::UnsupportedManeuverFrame` before anything is integrated.

With a covariance set, each arc is integrated with the 6×7 state that carries the state transition matrix Φ, and the covariance becomes Φ P Φᵀ. A burn passes the covariance through unchanged: no execution error is added. The STM needs one of the explicit Runge–Kutta integrators (`Integrator::RKV98`, the default, or another); `RODAS4` and `GaussJackson8` return an error. Thrust, from `SatPropertiesSimple::with_thrust` or a [user-defined force](user-forces.md), contributes no partial derivatives to it.

## Example

```rust
--8<-- "examples/satstate_maneuver.rs"
```

```text
$ cargo run --release --example satstate_maneuver
at t0  : 1-sigma R, T, N = 10.0 m, 50.0 m, 5.0 m
at 1 d : 1-sigma R, T, N = 71.6 m, 3829.1 m, 8.9 m
         R-T correlation -0.365
burns vs coast after 1 d: R -1.05 km, T -118.81 km, N +0.73 km
ITRF burn: Unsupported frame for maneuver: ITRF. Must be GCRF, RTN (RIC), NTW, or LVLH
```

The in-track uncertainty grows fastest: an error in the radial position or the in-track velocity is an error in the orbital period, which accumulates along the track. The prograde burn raises the orbit, so the satellite falls behind the coasting one.

## See also

- [State Vectors, STM & Covariance](../guide/satstate.md) and [Maneuver Coordinate Frames](../guide/maneuver_frames.md).
- [Orbit Maneuvers](../tutorials/orbit-maneuvers.ipynb) and [Covariance Propagation](../tutorials/covariance-propagation.ipynb) tutorials.
- [Numerical Propagation](propagation.md) for the settings and the free `propagate` function, and [Orbit Ephemeris Messages](oem.md) for exchanging the result.
- [`SatState`](https://docs.rs/satkit/latest/satkit/orbitprop/struct.SatState.html) and [`ImpulsiveManeuver`](https://docs.rs/satkit/latest/satkit/orbitprop/struct.ImpulsiveManeuver.html) on docs.rs.
