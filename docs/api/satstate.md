# Satellite State

A satellite state at an epoch: position (m) and velocity (m/s) in the GCRF, with an optional 6×6 covariance and scheduled maneuvers, and a `propagate()` method that carries all of them forward with the [numerical propagator](satprop.md). Background: [State Vectors, STM & Covariance](../guide/satstate.md) and [Maneuver Coordinate Frames](../guide/maneuver_frames.md). Tutorials: [Covariance Propagation](../tutorials/covariance-propagation.py) and [Orbit Maneuvers](../tutorials/orbit-maneuvers.py).

::: satkit.satstate
