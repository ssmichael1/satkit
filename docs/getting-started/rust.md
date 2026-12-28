# Rust Quick Start

Use SGP4 to locate the ISS 46 minutes after the epoch of a historical TLE. The program rotates the position into the Earth-fixed frame and prints latitude, longitude and altitude above the WGS-84 ellipsoid.

## Create a project

Use stable Rust 1.89 or newer.

```bash
cargo new iss
cd iss
cargo add satkit
```

## Locate the ISS

Replace the contents of `src/main.rs` with this program. SGP4 works offline. The rotation to ITRF uses [Earth orientation data](datafiles.md), downloaded on first use.

```rust
--8<-- "examples/quickstart.rs"
```

```text
$ cargo run
ISS (ZARYA) at 2024-01-01T12:46:00.000000Z
  latitude -51.019 deg, longitude -17.397 deg, altitude 441.6 km
```

The [Rust guide](../rust/index.md) covers optional features, data and error handling. Continue with [SGP4, TLEs and OMMs](../rust/sgp4.md) to compute a ground track and look angles.
