//! CCSDS Orbit Ephemeris Messages: write a numerical propagation as an OEM,
//! read it back, and interpolate its states.
//!
//! Needs the `oem` feature (on by default), and for the propagation the JPL
//! ephemeris for the Sun and Moon and Earth orientation parameters (both
//! downloaded on first use).
//!
//! ```text
//! cargo run --example oem
//! ```

use satkit::kepler::{Anomaly, Kepler};
use satkit::oem::{Interpolation, OEM};
use satkit::orbitprop::{propagate, PropSettings};
use satkit::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::from_datetime(2024, 6, 15, 0, 0, 0.0)?;
    let t1 = t0 + Duration::from_hours(3.0);

    // A 500 km, 97.4 deg orbit, propagated for 3 hours with dense output on
    let kep = Kepler::new(
        satkit::consts::EARTH_RADIUS + 500.0e3,
        0.001,
        97.4_f64.to_radians(),
        30.0_f64.to_radians(),
        0.0,
        Anomaly::Mean(0.0),
    );
    let (r0, v0) = kep.to_pv();
    let mut pv0 = satkit::mathtypes::Vector6::zeros();
    pv0.set_block(0, 0, &r0);
    pv0.set_block(3, 0, &v0);
    let res = propagate(&pv0, &t0, &t1, &PropSettings::default(), None)?;

    // Sample the trajectory every 60 s into a one-segment OEM (GCRF, UTC)
    let mut oem = OEM::from_propagation(
        &res,
        Duration::from_seconds(60.0),
        "DEMOSAT",
        "2024-999A",
        "SATKIT EXAMPLE",
    )?;
    // CREATION_DATE defaults to now; fix it so the output is reproducible
    oem.creation_date = t0;
    oem.segments[0]
        .metadata
        .comments
        .push("500 km sun-synchronous test orbit".to_string());

    // The KVN text: positions in km, velocities in km/s
    let text = oem.to_kvn_string()?;
    for line in text.lines().take(19) {
        println!("{line}");
    }
    println!("...\n");

    // Write it to a file and read it back
    let path = std::env::temp_dir().join("satkit_example.oem");
    oem.to_file(&path)?;
    let back = OEM::from_file(&path)?;
    std::fs::remove_file(&path)?;
    let seg = &back.segments[0];
    println!(
        "read back: {} segment(s), {} states, {} to {}",
        back.segments.len(),
        seg.states.len(),
        seg.metadata.start_time,
        seg.metadata.stop_time
    );
    println!(
        "REF_FRAME {} -> {:?}, interpolation {:?}",
        seg.metadata.ref_frame,
        seg.metadata.frame(),
        seg.interpolation()?
    );

    // Interpolate between the samples and compare with the propagator's
    // own dense output at the same time
    let t = t0 + Duration::from_seconds(5430.0);
    let truth = res.interp(&t)?;
    let truth_pos = truth.block::<3, 1>(0, 0);
    let truth_vel = truth.block::<3, 1>(3, 0);
    let (pos, vel) = back.interp(&t)?;
    println!(
        "at {t}: Hermite 7 vs propagator: {:.4} m, {:.4} mm/s",
        (pos - truth_pos).norm(),
        (vel - truth_vel).norm() * 1e3
    );
    for degree in [3, 7] {
        let (pos, _) = back.interp_with(&t, Interpolation::Lagrange, degree)?;
        println!(
            "  Lagrange {degree} vs propagator: {:.4} m",
            (pos - truth_pos).norm()
        );
    }

    // Segments are never extrapolated
    if let Err(e) = back.interp(&(t1 + Duration::from_minutes(1.0))) {
        println!("1 min past the end: {e}");
    }

    Ok(())
}
