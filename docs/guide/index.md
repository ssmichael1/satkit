# Concepts

Choose an orbit model, understand its assumptions and check its accuracy. See the [tutorials](../tutorials/index.md) for worked examples or the [Python API](../api/index.md) for function signatures.

<div class="topic-index" markdown="1">

## Orbits and elements

- [Keplerian elements](kepler.md)
  How six orbital elements describe a two-body orbit and where the representation breaks down.
- [TLEs, SGP4 and OMMs](tle.md)
  How SGP4 interprets mean elements and when to use the OMM format.
- [Lambert’s problem](lambert.md)
  How two positions and a flight time determine possible transfer orbits.

## Numerical propagation

- [Force model](forces.md)
  Which forces matter at different altitudes and how to choose a gravity field.
- [ODE integrators](integrators.md)
  How adaptive and fixed-step methods balance accuracy and computation time.
- [Empirical radiation pressure](ecom.md)
  How the experimental ECOM model represents solar radiation pressure in the DYB frame.
- [State vectors and covariance](satstate.md)
  How the state transition matrix maps initial uncertainty to a later time.
- [Maneuver coordinate frames](maneuver_frames.md)
  How RTN, NTW and LVLH define burn directions on eccentric orbits.

## Validation and sources

- [GMAT comparison](gmat_validation.md)
  Which force models were matched and how closely SatKit reproduced 25 NASA GMAT trajectories.
- [References](references.md)
  Original papers, standards and data sources for SatKit’s models and algorithms.

</div>

## Time and coordinates

Start with [Units and Conventions](../getting-started/conventions.md). The [time systems](../tutorials/time-systems.py), [coordinate frames](../tutorials/coordinate-frames.py) and [quaternions](../tutorials/quaternion-rotations.py) tutorials explain how to apply them.
