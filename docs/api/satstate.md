# Satellite State

A satellite state at an epoch: position (m) and velocity (m/s) in the GCRF, with an optional 6×6 covariance and scheduled maneuvers, and a `propagate()` method that carries all of them forward with the [numerical propagator](satprop.md). Background: [State Vectors, STM & Covariance](../guide/satstate.md) and [Maneuver Coordinate Frames](../guide/maneuver_frames.md). Tutorials: [Covariance Propagation](../tutorials/covariance-propagation.py) and [Orbit Maneuvers](../tutorials/orbit-maneuvers.py).

Use `satstate.from_tle(tle, time)` to evaluate SGP4 and transform its result to GCRF. The elements returned by `to_kepler()` are osculating elements at that epoch. They differ from the mean elements in the TLE.

```python
import satkit as sk

t = sk.time(2024, 1, 1)
state = sk.satstate.from_pv(t, [7000000, 0, 0], [0, 7400, 1000])
elements = state.to_kepler()
result = sk.propagate(state.to_pv(), t, duration=sk.duration(minutes=10))
```

The position and velocity arrays from `to_pv()` are independent copies. Use `state.propagate(...)` to carry covariance and scheduled maneuvers along with the orbit.

::: satkit.satstate
