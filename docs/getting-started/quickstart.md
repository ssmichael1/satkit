# Quick Start

Four short steps that cover the core of the Python package: a time, a place on the Earth, an SGP4 propagation with a ground track, and a numerical propagation. Each block continues from the one before. For Rust, see the [Rust Quick Start](../rust/index.md).

```bash
pip install satkit
```

Steps 1 and the SGP4 call in step 3 need no data files. The Earth-fixed rotations in steps 2 and 3 fetch the Earth orientation file on first use, and step 4 fetches the JPL ephemeris (102 MB, once); see [Data Files](datafiles.md).

## 1. Times and durations

A `satkit.time` is an instant. Numbers are read as UTC unless a time scale is given, and a `satkit.duration` is the difference between two instants.

```python
import numpy as np
import satkit as sk

t = sk.time(2024, 1, 1, 12, 0, 0)
later = t + sk.duration.from_minutes(90)

print(later)                      # 2024-01-01T13:30:00.000000Z
print((later - t).seconds)        # 5400.0
print(t.to_mjd(sk.timescale.TT))  # Modified Julian Date on the TT scale
```

Every function that takes a time also accepts a `datetime.datetime` or a `numpy.datetime64`. More in the [Time Systems](../tutorials/time-systems.py) tutorial.

## 2. A place on the Earth, in two frames

`satkit.itrfcoord` is a position in the Earth-fixed ITRF frame, built from geodetic or Cartesian coordinates. Rotations between frames are quaternions that multiply a vector.

```python
station = sk.itrfcoord(latitude_deg=42.36, longitude_deg=-71.09, altitude=20.0)
print(station.vector)  # Cartesian ITRF position, meters

q = sk.frametransform.qitrf2gcrf(t)  # rotation from ITRF to the inertial GCRF at time t
station_gcrf = q * station.vector
```

More in the [Coordinate Frames](../tutorials/coordinate-frames.py) and [Geodetic Coordinates](../tutorials/geodetic-coordinates.py) tutorials.

## 3. SGP4 and a ground track

A two-line element set (TLE) is propagated with SGP4. The result is in **meters** and **meters per second**, in the **TEME** frame, so it is rotated to ITRF before it is read as latitude and longitude.

```python
tle = sk.TLE.from_lines([
    "ISS (ZARYA)",
    "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9009",
    "2 25544  51.6432 351.4697 0007417 130.5364 329.6482 15.48915330299350",
], check_checksum=True)[0]

# One orbit at one-minute steps
times = [tle.epoch + sk.duration.from_minutes(m) for m in range(96)]
pos, vel = sk.sgp4(tle, times)  # two (96, 3) arrays

# One TEME -> ITRF rotation per time, then geodetic coordinates
rotations = sk.frametransform.rotation(
    from_frame=sk.frame.TEME, to_frame=sk.frame.ITRF, time=times
)
track = [sk.itrfcoord(q * p) for q, p in zip(rotations, pos)]

print(track[0])
# ITRFCoord(lat:  50.6802 deg, lon: 176.9218 deg, hae: 421.35 km)
```

`track[i].latitude_deg`, `.longitude_deg` and `.altitude` are ready to plot. More in the [Two-Line Element Set](../tutorials/two-line-element-set.py) tutorial, and [TLEs, SGP4 & OMMs](../guide/tle.md) for the background.

## 4. Numerical propagation

`satkit.propagate` integrates a Cartesian state in the inertial **GCRF** frame under a force model. Here the first SGP4 state is rotated from TEME to GCRF and propagated for a day with an 8×8 gravity field, the Sun and Moon, drag and solar radiation pressure.

```python
q = sk.frametransform.qteme2gcrf(tle.epoch)
state0 = np.concatenate([q * pos[0], q * vel[0]])  # x, y, z (m), vx, vy, vz (m/s)

result = sk.propagate(
    state0,
    tle.epoch,
    duration_days=1.0,
    propsettings=sk.propsettings(gravity_degree=8, gravity_order=8),
    # Drag and radiation pressure are applied only when these are given (m^2/kg)
    satproperties=sk.satproperties(cdaoverm=0.01, craoverm=0.01),
)

print(result.time_end)  # 2024-01-02T12:00:00.000000Z
print(result.pos)       # position at the end, meters

# Dense output: the state at any time inside the propagation
state_6h = result.interp(tle.epoch + sk.duration.from_hours(6))
```

The default settings are a quick configuration, not a high-fidelity one (a 4×4 gravity field, no drag or radiation pressure without `satproperties`). The [Force Model](../guide/forces.md) and [ODE Integrators](../guide/integrators.md) pages describe the choices, and [`satstate`](../guide/satstate.md) adds maneuvers and covariance on top of the same propagator.

## Where next

- [Units and Conventions](conventions.md): the units, frames and defaults that every function shares.
- [Tutorials](../tutorials/index.md): worked examples with plots, from time systems to orbit fits.
- [Concepts](../guide/index.md): the models and algorithms behind the API, with references.
- [API Reference](../api/index.md): every class and function.
- [Troubleshooting & FAQ](troubleshooting.md): data warnings, download failures and results that look wrong.
