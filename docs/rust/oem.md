# Orbit Ephemeris Messages

A CCSDS Orbit Ephemeris Message (OEM) is a table of position and velocity at a sequence of times, with the frame, central body and time system they are in. Unlike an [OMM](sgp4.md), which is one set of mean elements for SGP4, an OEM is the trajectory itself and is only interpolated. The [Orbit Ephemeris Messages](../api/oem.md) API page describes the format; this page shows the Rust API, in the `satkit::oem` module (`oem` feature, on by default).

## Reading

`OEM::from_text` and `OEM::from_file` read the KVN ("keyword = value") encoding and, with the `omm-xml` feature, the XML encoding, of message versions 1.0 to 3.0; the encoding is detected from the content. A message is a list of `Segment`s, each with its `Metadata` (object, `ref_frame`, `time_system`, start and stop times, the recommended interpolation), its `states` (`State`: `time`, `pos`, `vel` and an optional `acc`) and its `covariances` (`Covariance`: a 6×6 `matrix` with an optional `ref_frame` such as `RTN`).

Positions and velocities are converted from the file's kilometers to meters and m/s, and covariances to m², m²/s and m²/s². Epochs are read in the segment's time system and held as `Instant`s. States stay in the frame the file names; nothing is rotated. `Metadata::frame()` returns the satkit `Frame` for `EME2000`, `GCRF`, `ICRF`, `TEME` and any `ITRF` realization, and `None` for other frames, for use with [`frametransform`](frames.md).

## Interpolating

`OEM::interp(&t)` returns position and velocity at `t` from the segment that holds it, with the method and degree the file recommends: `HERMITE` (also the default when the file names none), `LAGRANGE` or `LINEAR`, and degree 7 if the file gives none. `interp_with(&t, Interpolation::Lagrange, degree)` overrides them. Segments are never interpolated across or extrapolated: a time outside every segment's usable span (`USEABLE_START_TIME` to `USEABLE_STOP_TIME`, within the first and last state) returns `oem::Error::OutOfRange`. `Segment::interp` and `interp_with` do the same for one segment.

## Writing

`OEM::from_propagation(&result, step, object_name, object_id, originator)` samples a [`propagate`](propagation.md) result every `step` into a one-segment message in the GCRF with UTC epochs, recommending Hermite interpolation of degree 7. The two ends are the propagator's own states; the samples between come from its dense output, so the propagation needs `enable_interp` (the default). State transition matrices are not written.

For other sources, such as SGP4 output in TEME, build a segment with `Segment::from_states(object_name, object_id, ref_frame, states)` and a message with `OEM::new(originator, segments)`; set further metadata (interpolation hint, usable span, comments, covariances) on the public fields. `to_kvn_string` and `to_file` write the KVN encoding, converting back to kilometers, with positions to the micrometer and epochs to the microsecond. There is no XML writer. `OEM::new` sets `creation_date` to the current time; assign it for reproducible output.

## Example

```rust
--8<-- "examples/oem.rs"
```

```text
$ cargo run --example oem
CCSDS_OEM_VERS = 2.0
CREATION_DATE = 2024-06-15T00:00:00.000000
ORIGINATOR = SATKIT EXAMPLE

META_START
COMMENT 500 km sun-synchronous test orbit
OBJECT_NAME = DEMOSAT
OBJECT_ID = 2024-999A
CENTER_NAME = EARTH
REF_FRAME = GCRF
TIME_SYSTEM = UTC
START_TIME = 2024-06-15T00:00:00.000000
STOP_TIME = 2024-06-15T03:00:00.000000
INTERPOLATION = HERMITE
INTERPOLATION_DEGREE = 7
META_STOP

2024-06-15T00:00:00.000000 5950.684731337 3435.629431500 0.000000000 0.490725686159 -0.849961821007 7.556756978283
2024-06-15T00:01:00.000000 5966.932226090 3377.063443013 453.069773842 0.050659690274 -1.101515885638 7.539978127115
...

read back: 1 segment(s), 181 states, 2024-06-15T00:00:00.000000Z to 2024-06-15T03:00:00.000000Z
REF_FRAME GCRF -> Some(GCRF), interpolation (Hermite, 7)
at 2024-06-15T01:30:30.000000Z: Hermite 7 vs propagator: 0.0010 m, 0.0116 mm/s
  Lagrange 3 vs propagator: 3.1909 m
  Lagrange 7 vs propagator: 0.0008 m
1 min past the end: 2024-06-15T03:01:00.000000Z is outside the usable span of the OEM (2024-06-15T00:00:00.000000Z to 2024-06-15T03:00:00.000000Z)
```

At a 60 s spacing the degree-7 interpolants reproduce the propagated orbit to about a millimeter; degree 3 is off by meters.

## See also

- [Orbit Ephemeris Message](../tutorials/orbit-ephemeris-message.ipynb) tutorial and the [OEM API page](../api/oem.md).
- [Numerical Propagation](propagation.md) for the propagation being written, and [SGP4, TLEs and OMMs](sgp4.md) for mean-element messages.
- [`oem`](https://docs.rs/satkit/latest/satkit/oem/) on docs.rs.
