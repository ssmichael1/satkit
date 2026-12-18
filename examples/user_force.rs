//! A user-defined force: implement the `SatProperties` trait for a
//! constant-force electric thruster whose acceleration grows as it burns
//! propellant, and check the orbit raise against the analytic low-thrust
//! spiral.
//!
//! Point-mass gravity with no Sun or Moon, so that the result can be compared
//! with the analytic solution; the trait works the same with the full force
//! model. Needs Earth orientation parameters.
//!
//! ```text
//! cargo run --release --example user_force
//! ```

use satkit::consts::{EARTH_RADIUS, MU_EARTH};
use satkit::orbitprop::{
    propagate, ContinuousThrust, PropSettings, SatProperties, SatPropertiesSimple, SimpleState,
    ThrustProfile,
};
use satkit::{Duration, Frame, Instant, Vector3};

/// Standard gravity, m/s^2: converts specific impulse to exhaust velocity
const G0: f64 = 9.80665;

/// Constant-force thruster along the velocity vector, with propellant use
struct ElectricThruster {
    thrust: f64, // N
    mdot: f64,   // kg/s
    mass0: f64,  // kg at ignition
    start: Instant,
}

impl ElectricThruster {
    fn new(thrust: f64, isp: f64, mass0: f64, start: Instant) -> Self {
        Self {
            thrust,
            mdot: thrust / (G0 * isp),
            mass0,
            start,
        }
    }

    fn mass(&self, time: &Instant) -> f64 {
        self.mass0 - self.mdot * (*time - self.start).as_seconds()
    }
}

impl SatProperties for ElectricThruster {
    // No drag and no radiation pressure
    fn cd_a_over_m(&self, _time: &Instant, _state: &SimpleState) -> f64 {
        0.0
    }

    fn cr_a_over_m(&self, _time: &Instant, _state: &SimpleState) -> f64 {
        0.0
    }

    // Added to the acceleration as returned; must be GCRF, m/s^2.
    // A vector along the GCRF velocity is already in GCRF.
    fn thrust_accel(&self, time: &Instant, _pos: &Vector3, vel: &Vector3) -> Option<Vector3> {
        Some(*vel / vel.norm() * (self.thrust / self.mass(time)))
    }
}

/// Semi-major axis from the vis-viva equation
fn semi_major_axis(state: &SimpleState) -> f64 {
    let r = state.block::<3, 1>(0, 0).norm();
    let v = state.block::<3, 1>(3, 0).norm();
    1.0 / (2.0 / r - v * v / MU_EARTH)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let days = 10.0;
    let t0 = Instant::from_datetime(2025, 6, 15, 0, 0, 0.0)?;
    let t1 = t0 + Duration::from_days(days);

    // 400 km circular orbit
    let r0 = EARTH_RADIUS + 400.0e3;
    let v0 = (MU_EARTH / r0).sqrt();
    let state0 = SimpleState::from_array([r0, 0.0, 0.0, 0.0, v0, 0.0]);

    // 200 kg spacecraft, 0.5 N thruster with a 1500 s specific impulse
    let isp = 1500.0;
    let thruster = ElectricThruster::new(0.5, isp, 200.0, t0);

    let mut settings = PropSettings::default();
    settings.set_gravity(1, 1)?;
    settings.use_sun_gravity = false;
    settings.use_moon_gravity = false;

    let res = propagate(&state0, &t0, &t1, &settings, Some(&thruster))?;
    println!(
        "propellant {:.2} kg/day; mass {:.1} kg of {:.0} kg after {days} days",
        thruster.mdot * 86400.0,
        thruster.mass(&t1),
        thruster.mass0
    );
    println!(
        "{} accepted steps, final altitude {:.0} km",
        res.accepted_steps,
        (res.state_end.block::<3, 1>(0, 0).norm() - EARTH_RADIUS) / 1e3
    );

    // The built-in alternative: a constant-acceleration arc at the ignition
    // value F / m0 along the velocity (the T axis of NTW)
    let arc = ContinuousThrust::new(
        Vector3::from_array([0.0, thruster.thrust / thruster.mass0, 0.0]),
        Frame::NTW,
        t0,
        t1,
    )?;
    let fixed = SatPropertiesSimple::default().with_thrust(ThrustProfile::new(vec![arc]));
    let res_fixed = propagate(&state0, &t0, &t1, &settings, Some(&fixed))?;

    // Analytic: the rocket equation gives the delta-v, and a nearly
    // circular spiral lowers the circular speed by exactly that much
    // (Edelbaum 1961), so a = mu / (v0 - dv)^2
    let analytic = |t: &Instant| {
        let dv = G0 * isp * (thruster.mass0 / thruster.mass(t)).ln();
        MU_EARTH / (v0 - dv).powi(2)
    };
    let times: Vec<Instant> = (0..=500)
        .map(|i| t0 + Duration::from_days(days * i as f64 / 500.0))
        .collect();
    let max_diff = res
        .interp_batch(&times)?
        .iter()
        .zip(&times)
        .map(|(s, t)| (semi_major_axis(s) - analytic(t)).abs())
        .fold(0.0, f64::max);

    println!(
        "final semi-major axis: {:.1} km (trait), {:.1} km (analytic), {:.1} km (constant arc)",
        semi_major_axis(&res.state_end) / 1e3,
        analytic(&t1) / 1e3,
        semi_major_axis(&res_fixed.state_end) / 1e3
    );
    println!("largest trait - analytic difference: {max_diff:.0} m");

    Ok(())
}
