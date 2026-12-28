# Units and Conventions

The conventions below hold across the whole Python package; the Rust crate uses the same units, frames and models. Most "results that look wrong" trace back to one of them; the [Troubleshooting & FAQ](troubleshooting.md#results-that-look-wrong) page lists the symptoms.

## Units

| Quantity | Unit | Notes |
|---|---|---|
| Position, distance, altitude | meters | Including the output of `sgp4()`, which most SGP4 libraries give in kilometers, and states read from an [OEM](../api/oem.md), which are converted from the file's kilometers |
| Velocity | meters per second | |
| Angles | radians | `kepler` takes radians. TLE fields (`tle.inclination`, `tle.raan`, …) are in **degrees**, as in the TLE format. `itrfcoord` has separate `latitude_deg=` / `latitude_rad=` keywords and properties |
| Area-to-mass ratios | m²/kg | `satproperties(cdaoverm=..., craoverm=...)` |
| A bare number added to a time | days | `t + 60` is sixty days later. Use `satkit.duration` for anything else |
| A bare number given as a propagation `duration` | seconds | `propagate(duration=600.0)`; `duration_secs=` and `duration_days=` name the unit |

A unit that differs from this table is named in the function's own documentation.

## Time

- A `satkit.time` is an instant, stored with microsecond resolution. It has no time scale of its own: the scale is chosen when a number goes in or comes out.
- Numbers are read and written as **UTC** unless a scale is passed: `sk.time(2024, 1, 1, 12, 0, 0, scale=sk.timescale.TT)`, `t.to_mjd(sk.timescale.TT)`. Times print in UTC.
- The constructor takes the date alone or all six fields: `sk.time(2024, 1, 1)` or `sk.time(2024, 1, 1, 12, 0, 0)`.
- Every function that takes a time also accepts a `datetime.datetime` or a `numpy.datetime64`:
    - a **naive** `datetime` (no `tzinfo`) is read as the machine's **local** time, as Python itself does;
    - an aware `datetime` uses its own UTC offset;
    - a `numpy.datetime64` is read as UTC.
- satkit has no time-zone support of its own.

See the [Time Systems](../tutorials/time-systems.py) tutorial and the [`time` reference](../api/time.md).

## Frames

- `sgp4()` returns states in **TEME** by default. Use `frame=sk.frame.GCRF` for numerical propagation or `frame=sk.frame.ITRF` for a ground track.
- `propagate()` and `satstate` work in **GCRF**, the default inertial frame.
- `itrfcoord` is a position in the Earth-fixed **ITRF**. Its latitude is geodetic and its altitude is the height above the WGS-84 ellipsoid.
- `ITRF` means whichever ITRF realization (ITRF2014, ITRF2020, …) your inputs are in. satkit applies no transformation between realizations and does not model plate motion; the realizations differ by a few centimeters at most. See [Coordinate Frames](../tutorials/coordinate-frames.py).
- Frame transforms rotate only; they do not shift the origin. `ICRF` has the axes of `GCRF`.
- The satellite-local frames are `RTN` (also named `RSW` and `RIC`), `NTW` and `LVLH`. Functions that take a maneuver or an uncertainty in one of them require the frame to be named; there is no default. See [Maneuver Coordinate Frames](../guide/maneuver_frames.md).

The [`frame` reference](../api/frame.md) lists every frame and the [Coordinate Frames](../tutorials/coordinate-frames.py) tutorial explains them.

## Rotations

- A rotation is a `satkit.quaternion`, and `q * v` rotates the vector `v`. `v` is a 3-element vector or an N×3 array.
- The rotation is a right-handed rotation **of the vector**: rotating +x by 90° about +z gives +y. Some attitude-control texts use the opposite convention.
- `q1 * q2` applies `q2` first, then `q1`.
- A function named `qA2B` returns the rotation that takes a vector expressed in frame A to frame B: `sk.frametransform.qitrf2gcrf(t) * r_itrf` is the GCRF vector. `sk.frametransform.rotation(from_frame=..., to_frame=..., time=...)` does the same for any pair of frames.

See the [Quaternions](../tutorials/quaternion-rotations.py) tutorial.

## States and arrays

- Positions and velocities are NumPy arrays of 3 elements. A 6-element state is position followed by velocity.
- Functions that accept a list or array of N times return one row per time: `sk.sgp4(tle, times)` returns two N×3 arrays.

## Element sets

- A TLE or OMM holds SGP4 **mean** elements. They are not osculating Keplerian elements and are only meaningful through `sgp4()`.
- `satkit.kepler` holds classical osculating elements, in meters and radians, referred to whatever inertial frame the state they came from was in.

See [TLEs, SGP4 & OMMs](../guide/tle.md) and [Keplerian Elements](../guide/kepler.md).

## Propagator defaults

The `propsettings` defaults are a quick configuration, not a high-fidelity one:

- Gravity is EGM2008 truncated to degree and order 4 (`gravity_degree`, `gravity_order`; the maximum is 70).
- Drag and solar radiation pressure are applied only when `satproperties` is passed. Drag is skipped above about 1,000 km altitude.
- Space weather and Earth orientation are forecasts, or held constant, past their [coverage](datacoverage.md).

See the [Force Model](../guide/forces.md) page.

## Sun, Moon and planets

`satkit.sun`, `satkit.moon` and `satkit.planets` are analytic low-precision models that need no data file. `satkit.jplephem` reads the JPL ephemeris, which is what the numerical propagator uses. See the [Planetary Ephemerides](../tutorials/planetary-ephemerides.py) tutorial.

## Data files

What is compiled in, what is downloaded and when is on the [Data Files](datafiles.md) page.
