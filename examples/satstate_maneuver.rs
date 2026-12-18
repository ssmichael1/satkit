//! `SatState`: impulsive maneuvers in a chosen frame, and a covariance set
//! in the radial / in-track / cross-track (RTN) frame and propagated with
//! the state transition matrix.
//!
//! Needs the JPL ephemeris for the Sun and Moon (downloaded on first use)
//! and Earth orientation parameters.
//!
//! ```text
//! cargo run --release --example satstate_maneuver
//! ```

use satkit::frametransform::gcrf_to_rtn;
use satkit::kepler::{Anomaly, Kepler};
use satkit::mathtypes::Matrix6;
use satkit::orbitprop::{ImpulsiveManeuver, PropSettings, SatState, StateCov};
use satkit::{Duration, Frame, Instant, Vector3};

/// The state covariance rotated from GCRF into the RTN frame of the state
fn cov_rtn(sat: &SatState) -> Option<Matrix6> {
    let StateCov::PVCov(cov) = sat.cov() else {
        return None;
    };
    let d = gcrf_to_rtn(&sat.pos_gcrf(), &sat.vel_gcrf());
    let mut d6 = Matrix6::zeros();
    d6.set_block(0, 0, &d);
    d6.set_block(3, 3, &d);
    Some(d6 * cov * d6.transpose())
}

fn print_sigma(label: &str, sat: &SatState) {
    if let Some(c) = cov_rtn(sat) {
        println!(
            "{label}: 1-sigma R, T, N = {:.1} m, {:.1} m, {:.1} m",
            c[(0, 0)].sqrt(),
            c[(1, 1)].sqrt(),
            c[(2, 2)].sqrt()
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::from_datetime(2024, 6, 15, 0, 0, 0.0)?;
    let t1 = t0 + Duration::from_days(1.0);
    let settings = PropSettings::default();

    // A 500 km, 97.4 deg orbit; SatState holds GCRF position and velocity
    let kep = Kepler::new(
        satkit::consts::EARTH_RADIUS + 500.0e3,
        0.001,
        97.4_f64.to_radians(),
        30.0_f64.to_radians(),
        0.0,
        Anomaly::Mean(0.0),
    );
    let mut sat = SatState::from_kepler(&t0, &kep);

    // Covariance: 1-sigma values along the R, T, N axes at t0, rotated into
    // GCRF and stored as a 6x6 position/velocity matrix
    sat.set_pos_uncertainty(&Vector3::from_array([10.0, 50.0, 5.0]), Frame::RTN)?;
    sat.set_vel_uncertainty(&Vector3::from_array([0.05, 0.01, 0.01]), Frame::RTN)?;
    print_sigma("at t0  ", &sat);

    // Propagating carries the covariance through the state transition
    // matrix: P1 = Phi P0 Phi^T
    let coast = sat.propagate(&t1, Some(&settings), None)?;
    print_sigma("at 1 d ", &coast);
    if let Some(c) = cov_rtn(&coast) {
        println!(
            "         R-T correlation {:.3}",
            c[(0, 1)] / (c[(0, 0)] * c[(1, 1)]).sqrt()
        );
    }

    // Two burns: 0.5 m/s along the velocity (NTW frame) at 2 h, and
    // 1 m/s cross-track given as a vector in the RTN frame at 8 h
    let mut burn = sat.clone();
    burn.add_maneuver(ImpulsiveManeuver::prograde(
        t0 + Duration::from_hours(2.0),
        0.5,
    ));
    burn.add_maneuver(ImpulsiveManeuver::new(
        t0 + Duration::from_hours(8.0),
        Vector3::from_array([0.0, 0.0, 1.0]),
        Frame::RTN,
    ));
    let burn1 = burn.propagate(&t1, Some(&settings), None)?;

    // Where the burns put the satellite, in the RTN frame of the coasting one
    let d = gcrf_to_rtn(&coast.pos_gcrf(), &coast.vel_gcrf());
    let dr = d * (burn1.pos_gcrf() - coast.pos_gcrf());
    println!(
        "burns vs coast after 1 d: R {:+.2} km, T {:+.2} km, N {:+.2} km",
        dr[0] / 1e3,
        dr[1] / 1e3,
        dr[2] / 1e3
    );

    // An Earth-fixed frame is not a maneuver frame: refused, not guessed
    let mut bad = sat.clone();
    bad.add_maneuver(ImpulsiveManeuver::new(
        t0 + Duration::from_hours(1.0),
        Vector3::from_array([1.0, 0.0, 0.0]),
        Frame::ITRF,
    ));
    if let Err(e) = bad.propagate(&t1, Some(&settings), None) {
        println!("ITRF burn: {e}");
    }

    Ok(())
}
