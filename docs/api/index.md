# Python API Reference

Find signatures, parameters and return values for the Python bindings. Start with the [Python Quick Start](../getting-started/quickstart.md) for a complete example, or check [Units and Conventions](../getting-started/conventions.md) before working with arrays.

<div class="topic-index" markdown="1">

## Time & duration

- [Time](time.md)
  Represent an instant with `time` and select a [timescale](time.md#satkit.timescale).
- [Duration](time.md#satkit.duration)
  Add an interval to an instant or measure elapsed time.
- [Weekday](time.md#satkit.weekday)
  Interpret the value returned by `time.weekday`.

## Attitude & coordinates

- [Frame transforms](frametransform.md)
  Rotate vectors or transform position and velocity together.
- [Reference frames](frame.md)
  Choose an inertial, Earth-fixed or satellite-local `frame`.
- [ITRF coordinates](itrfcoord.md)
  Convert between Cartesian coordinates and [geodetic](itrfcoord.md#satkit.geodetic) latitude, longitude and height.
- [Quaternions](quaternion.md)
  Compose and interpolate three-dimensional rotations.

## SGP4 and element sets

- [Two-line element sets](tle.md)
  Parse a `TLE` and handle skipped records with [TLEWarning](tle.md#satkit.TLEWarning).
- [SGP4 propagation](tle.md#satkit.sgp4)
  Choose [gravity constants](tle.md#satkit.sgp4_gravconst) and [operation mode](tle.md#satkit.sgp4_opsmode), then check [error codes](tle.md#satkit.sgp4_error).
- [OMM dictionaries](tle.md#satkit.OMMDict)
  Load mean elements using [omm_from_url](tle.md#satkit.omm_from_url), [omm_from_file](tle.md#satkit.omm_from_file) or [omm_from_text](tle.md#satkit.omm_from_text).
- [TLE fit results](tle.md#satkit.TLEFitResult)
  Inspect the fitted elements and [termination status](tle.md#satkit.tlefitstatus) from `TLE.fit_from_states`.

## Numerical propagation

- [Propagate an orbit](satprop.md)
  Integrate a Cartesian state with `propagate`.
- [Propagation settings](satprop.md#satkit.propsettings)
  Set tolerances and choose an [integrator](satprop.md#satkit.integrator) and [tide model](satprop.md#satkit.tidemodel).
- [Satellite properties](satprop.md#satkit.satproperties)
  Configure drag, radiation pressure, [ECOM coefficients](satprop.md#satkit.ecomparams) and [thrust arcs](satprop.md#satkit.thrust).
- [Propagation results](satprop.md#satkit.propresult)
  Interpolate states and inspect [step and force evaluation counts](satprop.md#satkit.propstats).
- [Satellite state](satstate.md)
  Propagate a `satstate` with maneuvers and covariance.

## Ephemeris messages

- [Orbit ephemeris messages](oem.md)
  Read or write a CCSDS `OEM` and interpolate an [OEMSegment](oem.md#satkit.OEMSegment).
- [OEM covariance](oem.md#satkit.OEMCovariance)
  Look up the fields in a covariance record.

## Two-body orbits and transfers

- [Keplerian elements](kepler.md)
  Convert between orbital elements and Cartesian states.
- [Lambert solver](lambert.md)
  Find transfer velocities for two positions and a flight time.

## Environment models

- [Earth gravity](gravity.md)
  Select a [gravity model](gravity.md#satkit.gravmodel) and compute acceleration and its [position gradient](gravity.md#satkit.gravity_and_partials).
- [Atmospheric density](density.md)
  Estimate density with [nrlmsise00](density.md#satkit.nrlmsise00) using altitude in kilometers and angles in degrees.
- [Space weather](spaceweather.md)
  Query solar flux, geomagnetic indices and data coverage.
- [Earth orientation](eop.md)
  Look up UT1 − UTC, polar motion and table coverage.
- [Sun](sun.md)
  Compute the Sun’s position, rise and set times, and Earth’s shadow.
- [Moon](moon.md)
  Find the Moon’s position, illumination, phase and rise and set times.
- [Planetary positions](planets.md)
  Estimate planet positions with analytical models.
- [JPL ephemerides](jplephem.md)
  Query precise positions and velocities for [solar system bodies](jplephem.md#satkit.solarsystem).

## Utilities

- [Constants](consts.md)
  Look up physical constants and orbital parameters.
- [Data management](utils.md)
  Locate the data directory and refresh downloaded files.

</div>
