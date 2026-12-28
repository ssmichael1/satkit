use super::drag::{drag_and_partials, drag_force};
use super::point_gravity::{point_gravity, point_gravity_and_partials};
use super::relativity::gr_accel;
use super::settings::PropSettings;
use super::srp;
use super::tides::{self, TideModel};

use crate::lpephem;
use crate::orbitprop::Precomputed;
use crate::{Duration, Instant, TimeLike};
use lpephem::sun::shadowfunc;

use numeris::ode::{self, RKAdaptive, Rosenbrock};

use super::error::{Error, Result};

use crate::mathtypes::*;

use crate::consts;
use crate::orbitprop::SatProperties;

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct PropagationResult<const T: usize> {
    pub time_begin: Instant,
    pub state_begin: Matrix<6, T>,
    pub time_end: Instant,
    pub state_end: Matrix<6, T>,
    pub accepted_steps: u32,
    pub rejected_steps: u32,
    pub num_eval: u32,
    /// Step (seconds) the integrator would take next, i.e. its working
    /// stride at `time_end` — the controller's last unclamped proposal for
    /// the adaptive integrators (the final step is shortened to land on
    /// `time_end`; that shortening is not reflected here), the fixed step
    /// for Gauss-Jackson 8, and 0 for a zero-duration propagation. Signed
    /// like the propagation direction. Pass it as
    /// [`PropSettings::initial_step_secs`] to continue this arc without the
    /// start-up ramp.
    #[serde(default)]
    pub next_step_secs: f64,
    pub odesol: Option<ode::Solution<f64, 6, T>>,
    /// Dense output from Gauss-Jackson 8 (populated only when the propagation
    /// used `Integrator::GaussJackson8` with `settings.enable_interp = true`).
    /// Stores per-step (t, r, v, a) samples for quintic Hermite interpolation
    /// via [`interp_propresult`]. The RK-based integrators use `odesol`
    /// instead; exactly one of the two is populated for a given propagation.
    pub gj_dense: Option<crate::orbitprop::ode::GJDenseOutput<f64, 3>>,
    pub integrator: super::settings::Integrator,
}

impl<const T: usize> std::fmt::Debug for PropagationResult<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PropagationResult")
            .field("time_begin", &self.time_begin)
            .field("state_begin", &self.state_begin)
            .field("time_end", &self.time_end)
            .field("state_end", &self.state_end)
            .field("accepted_steps", &self.accepted_steps)
            .field("rejected_steps", &self.rejected_steps)
            .field("num_eval", &self.num_eval)
            .field("next_step_secs", &self.next_step_secs)
            .field("odesol", &self.odesol.as_ref().map(|_| "..."))
            .field("integrator", &self.integrator)
            .finish()
    }
}

impl<const T: usize> PropagationResult<T> {
    /// Whether this result carries dense output, i.e. whether
    /// [`interp`](Self::interp) and [`interp_batch`](Self::interp_batch) work
    /// between `time_begin` and `time_end`.
    ///
    /// False when the propagation ran with `enable_interp = false`, for the
    /// integrators that have no interpolant ([`Integrator::RODAS4`](super::settings::Integrator::RODAS4),
    /// [`Integrator::RKV98NoInterp`](super::settings::Integrator::RKV98NoInterp))
    /// and for a zero-duration propagation. (`interp` at exactly `time_begin`
    /// still returns `state_begin` in every case.)
    pub fn can_interp(&self) -> bool {
        use super::settings::Integrator;
        match self.integrator {
            Integrator::GaussJackson8 => self.gj_dense.is_some(),
            Integrator::RKV98NoInterp | Integrator::RODAS4 => false,
            Integrator::RKV98 | Integrator::RKV87 | Integrator::RKV65 | Integrator::RKTS54 => {
                self.odesol.as_ref().is_some_and(|s| s.dense.is_some())
            }
        }
    }

    pub fn interp<U: TimeLike>(&self, time: &U) -> Result<Matrix<6, T>> {
        interp_propresult(self, time)
    }

    pub fn interp_batch(&self, times: &[Instant]) -> Result<Vec<StateType<T>>> {
        interp_propresult_batch(self, times)
    }
}

pub type StateType<const C: usize> = Matrix<6, C>;

// Simple state with position & velocity
pub type SimpleState = StateType<1>;

// Covariance State in includes
pub type CovState = StateType<7>;

//
// This actually implements the force model that is used to
// integrate the ODE to get position and velocity
//
// State is position and velocity
// Force is computed and integrated to get velocity
// Velocity is integrated to get position
//
// If C=7, a 6x6 state transition matrix is appended as additional
// colums, making the integrated "state" a 6x7 matrix
// The state transition matrix can be used to propagate covariances
//
// See Montenbruk & Gill for details (Chapter 7)
//

/// Cannonball solar radiation pressure acceleration in GCRF.
///
/// `shadow` is the Earth-shadow factor ν ∈ [0, 1] (see
/// [`shadowfunc`](crate::lpephem::sun::shadowfunc)), computed once by the
/// caller and shared with the ECOM term. The force is directed along the
/// satellite→Sun line (not the geocentric Sun direction; the ~1e-4 rad
/// difference at LEO is small but free to get right), and the 1 AU
/// pressure [`consts::SOLAR_PRESSURE_1AU`] is scaled by `(AU / d)²` with
/// `d` the satellite–Sun distance (±3.4 % over the year from Earth's
/// orbital eccentricity).
fn solar_pressure_accel(
    sun_gcrf: &Vector3,
    pos_gcrf: &Vector3,
    shadow: f64,
    cr_a_over_m: f64,
) -> Vector3 {
    let sat_to_sun = sun_gcrf - pos_gcrf;
    let d2 = sat_to_sun.norm_squared();
    let pressure = consts::SOLAR_PRESSURE_1AU * (consts::AU * consts::AU / d2);
    sat_to_sun * (-shadow * cr_a_over_m * pressure / d2.sqrt())
}

/// GCRF radius (meters) above which drag is skipped: 1,000 km above the
/// equatorial radius, the upper limit of NRLMSISE-00's validity. Comparing
/// `pos.norm_squared()` against the square of this value lets the force model
/// avoid a square root on every evaluation.
const DRAG_RADIUS_LIMIT_M: f64 = 1000.0e3 + consts::EARTH_RADIUS;

/// Selects what [`force_model`] computes, so the single physics
/// implementation can serve every integrator.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ForceEval {
    /// Acceleration only — explicit integrators' state derivative
    /// (RK with `C == 1`, RODAS4 `ydot`, Gauss-Jackson).
    Accel,
    /// Acceleration plus ∂a/∂r and ∂a/∂v — RK state-transition matrix
    /// (`C == 7`).
    AccelAndPartials,
    /// Partials only — RODAS4 Jacobian. The acceleration-only terms (tides,
    /// GR, SRP, thrust) are skipped because the caller discards the
    /// acceleration, and those terms contribute no partials anyway.
    PartialsOnly,
}

/// The complete force model, shared by every integrator.
///
/// The integrators differ only in state layout and in whether they need
/// partials; they all funnel the physics through here so a force term lives
/// in exactly one place. Returns `(accel, dadr, dadv)` in GCRF.
///
/// * `dadr`/`dadv` are zero unless `eval` requests partials. They include
///   the dominant terms only — Earth gravity, Sun/Moon third-body, and drag.
///   Solid-tide, relativistic, and SRP partials are negligible against J2's
///   (≲1e-12, ~1e-15/m, and SRP respectively) and are intentionally omitted
///   from the Jacobian, matching the prior per-integrator implementations.
///
/// Marked `#[inline]` so that, since every call site passes a compile-time
/// constant `eval`, the compiler constant-folds the `need_partials` /
/// `need_accel` branches away and reproduces the previously hand-specialized
/// per-integrator code (no extra call, no runtime dispatch).
#[inline]
#[allow(clippy::too_many_arguments)]
fn force_model(
    x: f64,
    pos_gcrf: &Vector3,
    vel_gcrf: &Vector3,
    begin: &Instant,
    interp: &Precomputed,
    gravity: &crate::earthgravity::Gravity,
    settings: &PropSettings,
    satprops: Option<&dyn SatProperties>,
    eval: ForceEval,
) -> (Vector3, Matrix3, Matrix3) {
    let time: Instant = *begin + Duration::from_seconds(x);
    // interp_or_compute rather than interp: adaptive integrators can probe
    // outside the padded interval (initial step-size heuristic), and the
    // ODE closure signature leaves no way to surface an Err from here.
    let sample = interp.interp_or_compute(&time);
    let (qgcrf2itrf, sun_gcrf, moon_gcrf, sun_vel_gcrf) = (
        sample.qgcrf2itrf,
        sample.sun_pos_gcrf,
        sample.moon_pos_gcrf,
        sample.sun_vel_gcrf,
    );
    let qitrf2gcrf = qgcrf2itrf.conjugate();
    let pos_itrf = qgcrf2itrf * *pos_gcrf;

    let need_partials = eval != ForceEval::Accel;
    // Acceleration-only terms (tides, GR, SRP, thrust) carry no partials, so
    // the Jacobian-only pass skips them entirely.
    let need_accel = eval != ForceEval::PartialsOnly;

    // Earth gravity (spherical harmonics), evaluated in ITRF and rotated to
    // GCRF. When partials are needed, a single Legendre pass yields both the
    // acceleration and its gradient.
    let (mut accel, mut dadr, mut dadv) = if need_partials {
        let (ga, gp) = gravity.accel_and_partials(
            &pos_itrf,
            settings.gravity_degree as usize,
            settings.gravity_order as usize,
        );
        let ritrf2gcrf = qitrf2gcrf.to_rotation_matrix();
        (
            qitrf2gcrf * ga,
            ritrf2gcrf * gp * ritrf2gcrf.transpose(),
            Matrix3::zeros(),
        )
    } else {
        (
            qitrf2gcrf
                * gravity.accel(
                    &pos_itrf,
                    settings.gravity_degree as usize,
                    settings.gravity_order as usize,
                ),
            Matrix3::zeros(),
            Matrix3::zeros(),
        )
    };

    // Sun / Moon third-body perturbations.
    if settings.use_sun_gravity {
        if need_partials {
            let (a, p) = point_gravity_and_partials(pos_gcrf, &sun_gcrf, consts::MU_SUN);
            accel += a;
            dadr += p;
        } else {
            accel += point_gravity(pos_gcrf, &sun_gcrf, consts::MU_SUN);
        }
    }
    if settings.use_moon_gravity {
        if need_partials {
            let (a, p) = point_gravity_and_partials(pos_gcrf, &moon_gcrf, consts::MU_MOON);
            accel += a;
            dadr += p;
        } else {
            accel += point_gravity(pos_gcrf, &moon_gcrf, consts::MU_MOON);
        }
    }

    // Solid Earth tides. Partials are negligible and omitted from the STM.
    if need_accel && settings.tide_model != TideModel::None {
        let sun_itrf = qgcrf2itrf * sun_gcrf;
        let moon_itrf = qgcrf2itrf * moon_gcrf;
        let mut deltas =
            tides::solid_tide_deltas(&sun_itrf, &moon_itrf, &time, settings.tide_model);
        // Step 1 includes the permanent tide; a zero-tide model already has
        // it in C20, so take it back out rather than count it twice.
        if gravity.tide_system.includes_permanent_tide() {
            tides::remove_permanent_tide(&mut deltas);
        }
        accel += qitrf2gcrf
            * tides::tide_accel(&pos_itrf, &deltas, gravity.gravity_constant, gravity.radius);
    }

    // General-relativistic correction (IERS 2010 Eq. 10.12: Schwarzschild +
    // geodesic precession + Lense–Thirring). Partials skipped.
    if need_accel && settings.use_relativistic_correction {
        accel += gr_accel(
            pos_gcrf,
            vel_gcrf,
            gravity.gravity_constant,
            &sun_gcrf,
            &sun_vel_gcrf,
            &qitrf2gcrf,
        );
    }

    if let Some(props) = satprops {
        // Reconstruct a SimpleState from (r, v) for the state-aware property
        // queries (area/mass, drag coefficient, radiation susceptibility).
        let mut ss: SimpleState = SimpleState::zeros();
        ss.set_block(0, 0, pos_gcrf);
        ss.set_block(3, 0, vel_gcrf);

        // Solar radiation pressure: cannonball term plus optional ECOM
        // empirical model, sharing one shadow-function evaluation. Neither
        // contributes partials (see the `force_model` docs).
        if need_accel {
            let cr_a_over_m = props.cr_a_over_m(&time, &ss);
            let ecom = props.srp_ecom(&time, &ss);
            if cr_a_over_m != 0.0 || ecom.is_some() {
                let shadow = shadowfunc(&sun_gcrf, pos_gcrf);
                if cr_a_over_m != 0.0 {
                    accel += solar_pressure_accel(&sun_gcrf, pos_gcrf, shadow, cr_a_over_m);
                }
                if let Some(p) = ecom {
                    accel += srp::ecom_accel(&p, pos_gcrf, vel_gcrf, &sun_gcrf, shadow);
                }
            }
        }

        // Atmospheric drag below ~1,000 km altitude. The squared-radius gate
        // avoids a square root on every evaluation.
        if pos_gcrf.norm_squared() < DRAG_RADIUS_LIMIT_M * DRAG_RADIUS_LIMIT_M {
            let cd_a_over_m = props.cd_a_over_m(&time, &ss);
            if cd_a_over_m > 1e-6 {
                if need_partials {
                    let (drag_a, drag_dr, drag_dv) = drag_and_partials(
                        pos_gcrf,
                        &qgcrf2itrf,
                        vel_gcrf,
                        &time,
                        cd_a_over_m,
                        settings.use_spaceweather,
                    );
                    accel += drag_a;
                    dadr += drag_dr;
                    dadv += drag_dv;
                } else {
                    accel += drag_force(
                        pos_gcrf,
                        &pos_itrf,
                        vel_gcrf,
                        &time,
                        cd_a_over_m,
                        settings.use_spaceweather,
                    );
                }
            }
        }

        // Continuous thrust acceleration.
        if need_accel {
            if let Some(a_thrust) = props.thrust_accel(&time, pos_gcrf, vel_gcrf) {
                accel += a_thrust;
            }
        }
    }

    (accel, dadr, dadv)
}

/// Starting step for the adaptive integrators, derived from the initial state
/// and the tolerances:
///
/// ```text
/// h0 = 1.5 · |r|/|v| · tol^(1/(p+1)),   tol = rel_error + abs_error / |r|
/// ```
///
/// where `p` is the integrator's order and `tol` is the effective relative
/// tolerance of the position components (the tightest in the integrator's
/// error norm). The settled stride of an order-`p` method scales as
/// `tol^(1/(p+1))`; the constant is fit to LEO strides across RKTS54..RKV98
/// and tolerances 1e-6..1e-12, where the prediction lands within ~2.5× of
/// the settled stride (RKV98 at 1e-9: 170 s predicted, 270 s settled), so
/// the controller is on stride within a step or two. `None` (Gauss-Jackson,
/// or a degenerate state / tolerance) leaves the integrator's own heuristic
/// in charge.
fn default_initial_step<const C: usize>(
    state: &StateType<C>,
    settings: &PropSettings,
) -> Option<f64> {
    use crate::orbitprop::Integrator;
    let order = match settings.integrator {
        Integrator::RKV98 => ode::RKV98::ORDER,
        Integrator::RKV98NoInterp => ode::RKV98NoInterp::ORDER,
        Integrator::RKV87 => ode::RKV87::ORDER,
        Integrator::RKV65 => ode::RKV65::ORDER,
        Integrator::RKTS54 => ode::RKTS54::ORDER,
        Integrator::RODAS4 => ode::RODAS4::ORDER,
        Integrator::GaussJackson8 => return None,
    };
    let r: Vector3 = state.block::<3, 1>(0, 0);
    let v: Vector3 = state.block::<3, 1>(3, 0);
    let (r, v) = (r.norm(), v.norm());
    let tol = settings.rel_error + settings.abs_error / r;
    let h = 1.5 * r / v * tol.powf(1.0 / (order as f64 + 1.0));
    (h.is_finite() && h > 0.0).then_some(h)
}

///
/// High-precision propagation of a satellite state from a given begin time
/// to a given end time, with input settings and
/// satellite properties
///
/// Uses Runge-Kutta methods for integrating the force equations
///
/// The default propagator uses a Runge-Kutta 9(8) integrator
/// with coefficients computed by Verner:
/// <https://www.sfu.ca/~jverner/>
///
/// This works much better than lower-order Runge-Kutta solvers such as
/// Dormand-Prince, and I don't know why it isn't more popular in
/// numerical packages
///
/// # Forces included in the propagator:
///
/// * Earth gravity with higher-order spherical-harmonic terms
/// * Gravitational pull of sun, moon
/// * Solid Earth tides (IERS 2010 Step 1 by default; see
///   [`PropSettings::tide_model`](crate::orbitprop::PropSettings::tide_model))
/// * General relativity (IERS 2010 Eq. 10.12; see
///   [`PropSettings::use_relativistic_correction`](crate::orbitprop::PropSettings::use_relativistic_correction))
/// * Solar radiation pressure
/// * Atmospheric drag: NRL-MSISE 2000 model, with option to include space weather
///   (effects can be large)
///
/// # Arguments:
///
/// * `state` - The satellite state, represented as:
///    * `SimpleState` - a 6x1 matrix where the 1st three elements represent GCRF position in meters,
///      and the 2nd three elements represent GCRF velocity in meters / second
///    * `CovState` - a 6x7 matrix where the first column is the same as SimpleState above, and columns
///      2-7 represent the 6x6 state transition matrix, dS/dS0
///      The state transition matrix should be initialized to identity when running
///      The output of the state transition matrix can be used to compute the evolution of the
///      state covariance  (see Montenbruck and Gill for details)
///  * `begin` - The time at the initial state
///  * `end` - Propagate to this time from the begin
///  * `step_seconds` - An optional value representing intervals between `begin` and `end` at which
///    the new state will be computed
///  * `settings` - Settings for the Runge-Kutta propagator
///  * `satprops` - Properties of the satellite, such as ballistic coefficient & susceptibility to
///    radiation pressure
///
/// # Returns
/// * `PropagationResult` object with details of the propagation compute, the final state, and intermediate states if step size
///   is set
///
/// # Example:
///
/// ```
/// // Setup a simple Geosynchronous orbit with initial position along the x axis
/// // and initial velocity along the y axis
/// let mut state = satkit::orbitprop::SimpleState::zeros();
/// state[0] = satkit::consts::GEO_R;
/// state[4] = (satkit::consts::MU_EARTH / satkit::consts::GEO_R).sqrt();
///
/// // Setup the details of the propagation
/// let mut settings = satkit::orbitprop::PropSettings::default();
/// settings.abs_error = 1.0e-9;
/// settings.rel_error = 1.0e-14;
/// settings.gravity_degree = 4;
///
/// // Pick an arbitrary begin time
/// let begintime = satkit::Instant::from_datetime(2015, 3, 20, 0, 0, 0.0).unwrap();
/// // Propagate to 1/2 day ahead
/// let endtime = begintime + satkit::Duration::from_days(0.5);
///
/// // Look at the results
/// let res = satkit::orbitprop::propagate(&state, &begintime, &endtime, &settings, None).unwrap();
///
/// println!("results = {:?}", res);
/// // Expect:
/// // res = PropagationResult { time: [Instant { mjd_tai: 57101.50040509259 }],
/// //                           state: [[[-42153870.84175911, -379423.6616440884, -26.239180898423687,
/// //                                     27.66411233952899, -3075.146656613106, 0.0020580348953689828]]],
/// //                           accepted_steps: 45, rejected_steps: 0, num_eval: 722
/// //                          }
/// ```
///
/// # Example 2:
///
/// ```
/// // Now, propagate the state transition matrix
///
/// // Setup a simple Geosynchronous orbit with initial position along the x axis
/// // and initial velocity along the y axis
/// use satkit::mathtypes::*;
/// let mut state = satkit::orbitprop::CovState::zeros();
/// state.set_block(0, 0, &numeris::vector![satkit::consts::GEO_R, 0.0, 0.0]);
/// state.set_block(3, 0, &numeris::vector![0.0, (satkit::consts::MU_EARTH/satkit::consts::GEO_R).sqrt(), 0.0]);
/// // initialize state transition matrix to identity
/// state.set_block(0, 1, &Matrix6::eye());
///
///
/// // Setup the details of the propagation
/// let mut settings = satkit::orbitprop::PropSettings::default();
/// settings.abs_error = 1.0e-9;
/// settings.rel_error = 1.0e-14;
/// settings.gravity_degree = 4;
///
/// // Pick an arbitrary begin time
/// let begintime = satkit::Instant::from_datetime(2015, 3, 20, 0, 0, 0.0).unwrap();
/// // Propagate to 1/2 day ahead
/// let endtime = begintime + satkit::Duration::from_days(0.5);
///
/// // Look at the results
/// let res = satkit::orbitprop::propagate(&state, &begintime, &endtime, &settings, None).unwrap();
///
/// println!("results = {:?}", res);
/// ```
pub fn propagate<const C: usize, T: TimeLike>(
    state: &StateType<C>,
    begin: &T,
    end: &T,
    settings: &PropSettings,
    satprops: Option<&dyn SatProperties>,
) -> Result<PropagationResult<C>> {
    // Settings built by struct literal bypass `set_gravity`; check here so an
    // unsupported degree errors instead of silently evaluating at the cap.
    settings.validate_gravity()?;
    // Only plain state (C==1) and state + state-transition-matrix (C==7)
    // propagation are supported; reject other instantiations up front so
    // the force closure (which cannot error) never sees them.
    if C != 1 && C != 7 {
        return Err(Error::InvalidStateColumns { c: C });
    }

    let begin = begin.as_instant();
    let end = end.as_instant();

    // Check for zero-duration case and return immediately
    if end == begin {
        return Ok(PropagationResult {
            time_begin: begin,
            state_begin: *state,
            time_end: end,
            state_end: *state,
            accepted_steps: 0,
            rejected_steps: 0,
            num_eval: 0,
            next_step_secs: 0.0,
            odesol: None,
            gj_dense: None,
            integrator: settings.integrator,
        });
    }

    // RODAS4 does not support state transition matrix (C==7)
    if C == 7 && settings.integrator == crate::orbitprop::Integrator::RODAS4 {
        return Err(Error::RODAS4NoSTM);
    }
    // Gauss-Jackson 8 is 2nd-order only and does not propagate STM
    if C == 7 && settings.integrator == crate::orbitprop::Integrator::GaussJackson8 {
        return Err(Error::GaussJackson8NoSTM);
    }

    // Duration to end of integration, in seconds
    let x_end: f64 = (end - begin).as_seconds();

    let odesettings = ode::AdaptiveSettings {
        abs_tol: settings.abs_error,
        rel_tol: settings.rel_error,
        // The 16-stage tableau has no interpolant: storing its steps would
        // only cost memory (interpolation on them fails)
        dense_output: settings.enable_interp
            && settings.integrator != crate::orbitprop::Integrator::RKV98NoInterp,
        max_steps: settings.max_steps,
        initial_step: settings
            .initial_step_secs
            .or_else(|| default_initial_step(state, settings)),
        ..Default::default()
    };

    // A typed error (not a panic) when the model cannot be loaded: the
    // on-demand ITU_GRACE16 download can fail offline. Checked before the
    // ephemeris table is built so a settings problem is reported as itself
    // rather than masked by a missing JPL ephemeris.
    let gravity = crate::earthgravity::ensure_loaded(settings.gravity_model)?;

    // Get or create precomputed ephemeris data.
    //
    // The integrator determines how far outside the nominal [begin, end]
    // interval the force closure can be evaluated. For Runge-Kutta methods
    // this is effectively zero; for Gauss-Jackson 8 the symmetric ±4·h_gj
    // startup extends the required range by ~4·gj_step_seconds on both
    // ends. We use `required_precompute_padding()` to size this correctly,
    // and validate that any user-supplied precomputed table covers the
    // padded range — not just the nominal interval.
    let (tmin, tmax) = if end > begin {
        (begin, end)
    } else {
        (end, begin)
    };
    let padding_secs = settings.required_precompute_padding();
    let padding = Duration::from_seconds(padding_secs);
    let required_min = tmin - padding;
    let required_max = tmax + padding;
    if settings.require_eop_coverage {
        let cov = crate::earth_orientation_params::coverage()
            .ok_or(crate::orbitprop::Error::EopUnavailable)?;
        if required_min < cov.first || required_max > cov.last {
            return Err(crate::orbitprop::Error::EopCoverage {
                span_start: required_min,
                span_end: required_max,
                table_start: cov.first,
                table_end: cov.last,
            });
        }
    }
    let interp: &Precomputed = match &settings.precomputed {
        Some(p) if required_min >= p.begin && required_max <= p.end => p,
        _ => &Precomputed::new_padded(&begin, &end, 60.0, padding_secs)?,
    };

    let ydot = |x: f64, y: &Matrix<6, C>| -> Matrix<6, C> {
        let pos_gcrf: Vector3 = y.block::<3, 1>(0, 0);
        let vel_gcrf: Vector3 = y.block::<3, 1>(3, 0);

        if C == 1 {
            // Explicit integrators don't need partials in ydot.
            let (accel, _, _) = force_model(
                x,
                &pos_gcrf,
                &vel_gcrf,
                &begin,
                interp,
                gravity,
                settings,
                satprops,
                ForceEval::Accel,
            );
            let mut dy = Matrix::<6, C>::zeros();
            dy.set_block(0, 0, &vel_gcrf);
            dy.set_block(3, 0, &accel);
            dy
        } else if C == 7 {
            let (accel, dadr, dadv) = force_model(
                x,
                &pos_gcrf,
                &vel_gcrf,
                &begin,
                interp,
                gravity,
                settings,
                satprops,
                ForceEval::AccelAndPartials,
            );
            // Equation 7.42: dfdy * state_transition_matrix
            let mut dfdy = Matrix::<6, 6>::zeros();
            dfdy.set_block(0, 3, &Matrix3::eye());
            dfdy.set_block(3, 0, &dadr);
            dfdy.set_block(3, 3, &dadv);
            let dphi = dfdy * y.block::<6, 6>(0, 1);

            let mut dy = Matrix::<6, C>::zeros();
            dy.set_block(0, 0, &vel_gcrf);
            dy.set_block(3, 0, &accel);
            dy.set_block(0, 1, &dphi);
            dy
        } else {
            panic!("Invalid number of columns: {}", C);
        }
    };

    // Jacobian closure for RODAS4: computes the 6x6 df/dy matrix
    let jac_fn = |x: f64, y: &numeris::Vector<f64, 6>| -> Matrix<6, 6> {
        let pos_gcrf: Vector3 = y.block::<3, 1>(0, 0);
        let vel_gcrf: Vector3 = y.block::<3, 1>(3, 0);

        let (_, dadr, dadv) = force_model(
            x,
            &pos_gcrf,
            &vel_gcrf,
            &begin,
            interp,
            gravity,
            settings,
            satprops,
            ForceEval::PartialsOnly,
        );

        // Build the 6x6 Jacobian: df/dy where f = [vel; accel]
        let mut dfdy = Matrix::<6, 6>::zeros();
        dfdy.set_block(0, 3, &Matrix3::eye());
        dfdy.set_block(3, 0, &dadr);
        dfdy.set_block(3, 3, &dadv);
        dfdy
    };

    use crate::orbitprop::Integrator;

    let res = match settings.integrator {
        // Without dense output the 16-stage Verner 9(8) tableau has the same
        // order and error control as the 21-stage interpolating one at 24%
        // fewer force evaluations per step; the five extra stages exist only
        // to build the interpolant.
        Integrator::RKV98 if !settings.enable_interp => {
            ode::RKV98NoInterp::integrate(0.0, x_end, state, &ydot, &odesettings)
        }
        Integrator::RKV98 => ode::RKV98::integrate(0.0, x_end, state, &ydot, &odesettings),
        Integrator::RKV98NoInterp => {
            ode::RKV98NoInterp::integrate(0.0, x_end, state, &ydot, &odesettings)
        }
        Integrator::RKV87 => ode::RKV87::integrate(0.0, x_end, state, &ydot, &odesettings),
        Integrator::RKV65 => ode::RKV65::integrate(0.0, x_end, state, &ydot, &odesettings),
        Integrator::RKTS54 => ode::RKTS54::integrate(0.0, x_end, state, &ydot, &odesettings),
        Integrator::RODAS4 => {
            // RODAS4 only supports SimpleState (6x1 = Vector<f64, 6>)
            // At this point C==1 is guaranteed (C==7 was rejected above)
            let y0_vec: numeris::Vector<f64, 6> = state.block::<6, 1>(0, 0);
            let ydot_vec = |x: f64, y: &numeris::Vector<f64, 6>| -> numeris::Vector<f64, 6> {
                let pos_gcrf: Vector3 = y.block::<3, 1>(0, 0);
                let vel_gcrf: Vector3 = y.block::<3, 1>(3, 0);

                let (accel, _, _) = force_model(
                    x,
                    &pos_gcrf,
                    &vel_gcrf,
                    &begin,
                    interp,
                    gravity,
                    settings,
                    satprops,
                    ForceEval::Accel,
                );

                let mut dy = numeris::Vector::<f64, 6>::zeros();
                dy.set_block(0, 0, &vel_gcrf);
                dy.set_block(3, 0, &accel);
                dy
            };

            let rosenbrock_res =
                ode::RODAS4::integrate(0.0, x_end, &y0_vec, ydot_vec, jac_fn, &odesettings)?;

            // Convert RosenbrockSolution<f64, 6> to Solution<f64, 6, C>
            // Since C==1, this is essentially the same data
            return Ok(PropagationResult {
                time_begin: begin,
                state_begin: *state,
                time_end: end,
                state_end: {
                    let mut s = Matrix::<6, C>::zeros();
                    s.set_block(0, 0, &rosenbrock_res.y);
                    s
                },
                accepted_steps: rosenbrock_res.accepted as u32,
                rejected_steps: rosenbrock_res.rejected as u32,
                num_eval: rosenbrock_res.evals as u32,
                next_step_secs: rosenbrock_res.next_step,
                odesol: None,
                gj_dense: None,
                integrator: settings.integrator,
            });
        }
        Integrator::GaussJackson8 => {
            // Gauss-Jackson 8 is specialised for 2nd-order ODEs: r'' = f(t, r, v).
            // It takes position and velocity separately (not a flat 6-vector)
            // and uses a fixed step size. Only supports C==1 (no STM).
            use crate::orbitprop::ode::{GJSettings, GaussJackson8};

            let r0: Vector3 = state.block::<3, 1>(0, 0);
            let v0: Vector3 = state.block::<3, 1>(3, 0);

            let accel_fn = |x: f64, r: &Vector3, v: &Vector3| -> Vector3 {
                let (accel, _, _) = force_model(
                    x,
                    r,
                    v,
                    &begin,
                    interp,
                    gravity,
                    settings,
                    satprops,
                    ForceEval::Accel,
                );
                accel
            };

            // GJ8 needs at least 8 steps to start up. Detect a too-short span
            // here and report it clearly rather than letting the integrator
            // surface its generic "step not finite" error.
            let min_span = 8.0 * settings.gj_step_seconds.abs();
            if x_end.abs() < min_span {
                return Err(Error::GJIntervalTooShort {
                    span: x_end.abs(),
                    min: min_span,
                });
            }

            let gj_settings = GJSettings {
                h: settings.gj_step_seconds,
                dense_output: settings.enable_interp,
                max_steps: settings.max_steps,
                ..GJSettings::default()
            };

            let mut gj_sol =
                GaussJackson8::integrate(0.0, x_end, &r0, &v0, accel_fn, &gj_settings)?;

            // Assemble final 6x1 state
            let mut final_state = Matrix::<6, C>::zeros();
            let mut r_final: numeris::Vector<f64, 6> = numeris::Vector::<f64, 6>::zeros();
            r_final.set_block(0, 0, &gj_sol.r);
            r_final.set_block(3, 0, &gj_sol.v);
            final_state.set_block(0, 0, &r_final);

            let dense = gj_sol.dense.take();
            return Ok(PropagationResult {
                time_begin: begin,
                state_begin: *state,
                time_end: end,
                state_end: final_state,
                accepted_steps: gj_sol.steps as u32,
                rejected_steps: 0,
                num_eval: gj_sol.evals as u32,
                next_step_secs: settings.gj_step_seconds.abs().copysign(x_end),
                odesol: None,
                gj_dense: dense,
                integrator: settings.integrator,
            });
        }
    }?;

    Ok(PropagationResult {
        time_begin: begin,
        state_begin: *state,
        time_end: end,
        state_end: res.y,
        accepted_steps: res.accepted as u32,
        rejected_steps: res.rejected as u32,
        num_eval: res.evals as u32,
        next_step_secs: res.next_step,
        odesol: Some(res),
        gj_dense: None,
        integrator: settings.integrator,
    })
}

pub fn interp_propresult<const C: usize, T: TimeLike>(
    res: &PropagationResult<C>,
    time: &T,
) -> Result<StateType<C>> {
    use crate::orbitprop::Integrator;

    let time = time.as_instant();
    if time == res.time_begin {
        return Ok(res.state_begin);
    }
    let x = (time - res.time_begin).as_seconds();

    // Gauss-Jackson 8 uses its own dense-output format (per-step (t, r, v, a)
    // samples with quintic Hermite interpolation) rather than the RK solvers'
    // stage-based interpolant.
    if res.integrator == Integrator::GaussJackson8 {
        let dense = res
            .gj_dense
            .as_ref()
            .ok_or(Error::NoDenseOutputInSolution)?;
        let (r, v) = crate::orbitprop::ode::GaussJackson8::interpolate(x, dense)?;
        let mut out: StateType<C> = Matrix::<6, C>::zeros();
        let mut rv: numeris::Vector<f64, 6> = numeris::Vector::<f64, 6>::zeros();
        rv.set_block(0, 0, &r);
        rv.set_block(3, 0, &v);
        out.set_block(0, 0, &rv);
        return Ok(out);
    }

    let sol = res
        .odesol
        .as_ref()
        .filter(|s| s.dense.is_some())
        .ok_or(Error::NoDenseOutputInSolution)?;
    let result = match res.integrator {
        Integrator::RKV98 => ode::RKV98::interpolate(x, sol),
        Integrator::RKV98NoInterp => ode::RKV98NoInterp::interpolate(x, sol),
        Integrator::RKV87 => ode::RKV87::interpolate(x, sol),
        Integrator::RKV65 => ode::RKV65::interpolate(x, sol),
        Integrator::RKTS54 => ode::RKTS54::interpolate(x, sol),
        Integrator::RODAS4 => {
            return Err(Error::NoDenseOutputInSolution);
        }
        Integrator::GaussJackson8 => unreachable!("handled above"),
    };
    Ok(result?)
}

impl PropagationResult<7> {
    /// Evaluate just the state column of an STM propagation. Project the
    /// stored RK stages once for dense grids, avoiding an N × 42 result.
    #[doc(hidden)]
    pub fn interp_states_batch(&self, times: &[Instant]) -> Result<Vec<SimpleState>> {
        // Projection costs one copy per stage of every accepted step. For
        // sparse queries keep the normal path, including its error handling.
        let rk = self
            .odesol
            .as_ref()
            .and_then(|sol| Some((sol, sol.dense.as_ref()?)));
        let Some((sol, dense)) = rk.filter(|(_, dense)| {
            self.integrator != super::Integrator::GaussJackson8
                && times.len() >= 16
                && times.len() / 8 >= dense.t.len()
        }) else {
            return Ok(self.interp_batch(times)?.iter().map(|m| m.col(0)).collect());
        };

        let column = |m: &CovState| m.col(0);
        let projected = ode::Solution {
            t: sol.t,
            y: column(&sol.y),
            evals: sol.evals,
            accepted: sol.accepted,
            rejected: sol.rejected,
            next_step: sol.next_step,
            dense: Some(ode::DenseOutput {
                t: dense.t.clone(),
                h: dense.h.clone(),
                y: dense.y.iter().map(column).collect(),
                stages: dense
                    .stages
                    .iter()
                    .map(|step| step.iter().map(column).collect())
                    .collect(),
            }),
        };
        let xs: Vec<_> = times
            .iter()
            .map(|t| (*t - self.time_begin).as_seconds())
            .collect();
        interp_rk_batch(self.integrator, &xs, &projected)
    }
}

pub fn interp_propresult_batch<const C: usize>(
    res: &PropagationResult<C>,
    times: &[Instant],
) -> Result<Vec<StateType<C>>> {
    use crate::orbitprop::Integrator;

    let xs: Vec<f64> = times
        .iter()
        .map(|t| (*t - res.time_begin).as_seconds())
        .collect();

    if res.integrator == Integrator::GaussJackson8 {
        let dense = res
            .gj_dense
            .as_ref()
            .ok_or(Error::NoDenseOutputInSolution)?;
        let pairs = crate::orbitprop::ode::GaussJackson8::interpolate_batch(&xs, dense)?;
        return Ok(pairs
            .into_iter()
            .map(|(r, v)| {
                let mut out: StateType<C> = Matrix::<6, C>::zeros();
                let mut rv: numeris::Vector<f64, 6> = numeris::Vector::<f64, 6>::zeros();
                rv.set_block(0, 0, &r);
                rv.set_block(3, 0, &v);
                out.set_block(0, 0, &rv);
                out
            })
            .collect());
    }

    let sol = res
        .odesol
        .as_ref()
        .filter(|s| s.dense.is_some())
        .ok_or(Error::NoDenseOutputInSolution)?;

    interp_rk_batch(res.integrator, &xs, sol)
}

// Use the same integrator and step selection for full and projected solutions.
#[inline]
fn interp_rk_batch<const C: usize>(
    integrator: super::Integrator,
    xs: &[f64],
    sol: &ode::Solution<f64, 6, C>,
) -> Result<Vec<StateType<C>>> {
    use super::Integrator;
    let results = match integrator {
        Integrator::RKV98 => ode::RKV98::interpolate_batch(xs, sol),
        Integrator::RKV98NoInterp => ode::RKV98NoInterp::interpolate_batch(xs, sol),
        Integrator::RKV87 => ode::RKV87::interpolate_batch(xs, sol),
        Integrator::RKV65 => ode::RKV65::interpolate_batch(xs, sol),
        Integrator::RKTS54 => ode::RKTS54::interpolate_batch(xs, sol),
        Integrator::RODAS4 => {
            return Err(Error::NoDenseOutputInSolution);
        }
        Integrator::GaussJackson8 => unreachable!("handled above"),
    };
    Ok(results?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::earthgravity::GravityModel;
    use crate::{consts, orbitprop::SatPropertiesSimple};
    use std::f64::consts::PI;

    use std::fs::File;

    use crate::Duration;
    use std::io::{self, BufRead};

    // Tests use anyhow::Result so we can `?`-convert errors from various
    // crates (parse, Instant::from_datetime, etc.) that aren't part of
    // orbitprop::Error.
    use anyhow::Result;

    #[test]
    fn test_invalid_state_columns_errors() -> Result<()> {
        // A propagate instantiation with C not in {1, 7} used to compile and
        // then panic on the first force evaluation; it must error up front
        let t0 = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let t1 = t0 + Duration::from_seconds(60.0);
        let state = Matrix::<6, 3>::zeros();
        assert!(matches!(
            propagate::<3, _>(&state, &t0, &t1, &PropSettings::default(), None),
            Err(Error::InvalidStateColumns { c: 3 })
        ));
        Ok(())
    }

    /// Cannonball SRP: 1 AU reference pressure along −(satellite→Sun),
    /// falling off as the inverse square of the satellite–Sun distance.
    #[test]
    fn test_solar_pressure_inverse_square() {
        let cr_a_over_m = 0.02;
        let pos: Vector3 = numeris::vector![7.0e6, 0.0, 0.0];
        let at_1au = solar_pressure_accel(
            &(pos + numeris::vector![0.0, consts::AU, 0.0]),
            &pos,
            1.0,
            cr_a_over_m,
        );
        let expected: Vector3 =
            numeris::vector![0.0, -consts::SOLAR_PRESSURE_1AU * cr_a_over_m, 0.0];
        assert!((at_1au - expected).norm() < 1e-22, "{at_1au:?}");

        // Perihelion (1 − e) and aphelion (1 + e): ±3.4 % around the 1 AU value.
        let e: f64 = 0.0167;
        for (d, ratio) in [
            (1.0 - e, 1.0 / (1.0 - e).powi(2)),
            (1.0 + e, 1.0 / (1.0 + e).powi(2)),
        ] {
            let a = solar_pressure_accel(
                &(pos + numeris::vector![0.0, d * consts::AU, 0.0]),
                &pos,
                0.5,
                cr_a_over_m,
            );
            assert!((a.norm() / (0.5 * at_1au.norm()) - ratio).abs() < 1e-12);
        }
    }

    /// `require_eop_coverage` turns a span past the EOP table end, or before
    /// its start, into an error; the default keeps the (warned) constant
    /// extrapolation and zero EOP.
    #[test]
    fn test_require_eop_coverage() -> Result<()> {
        let cov = crate::earth_orientation_params::coverage().expect("EOP loaded in tests");
        let begin = cov.last + Duration::from_days(30.0);
        let end = begin + Duration::from_seconds(600.0);
        let mut state = SimpleState::zeros();
        state[0] = 6_878e3;
        state[4] = 7_612.0;
        let strict = PropSettings {
            require_eop_coverage: true,
            ..Default::default()
        };
        match propagate(&state, &begin, &end, &strict, None) {
            Err(Error::EopCoverage {
                span_end,
                table_end,
                ..
            }) => {
                assert_eq!(table_end, cov.last);
                assert!(span_end >= end);
            }
            other => panic!("expected EopCoverage, got {other:?}"),
        }
        // Before the start of the table (1973-01-02) too: zero EOP there
        // used to pass the check silently.
        let early = Instant::from_rfc3339("1970-06-01T00:00:00Z").unwrap();
        match propagate(
            &state,
            &early,
            &(early + Duration::from_seconds(600.0)),
            &strict,
            None,
        ) {
            Err(e @ Error::EopCoverage { .. }) => {
                let Error::EopCoverage {
                    span_start,
                    table_start,
                    ..
                } = &e
                else {
                    unreachable!()
                };
                assert_eq!(*table_start, cov.first);
                assert!(*span_start <= early);
                assert!(e.to_string().contains("before"), "{e}");
            }
            other => panic!("expected EopCoverage, got {other:?}"),
        }
        // A span ending exactly at the first row is still before it.
        let before_first = cov.first - Duration::from_seconds(600.0);
        assert!(matches!(
            propagate(&state, &before_first, &cov.first, &strict, None),
            Err(Error::EopCoverage { .. })
        ));
        // Inside coverage the flag is inert.
        let inside = cov.last - Duration::from_days(30.0);
        propagate(
            &state,
            &inside,
            &(inside + Duration::from_seconds(600.0)),
            &strict,
            None,
        )?;
        // Default: extrapolates.
        propagate(&state, &begin, &end, &PropSettings::default(), None)?;
        Ok(())
    }

    #[test]
    fn test_gravity_degree_above_max_errors() -> Result<()> {
        // Struct-literal settings bypass `set_gravity`; propagate must still
        // refuse a degree the evaluator would otherwise silently clamp to 40.
        let t0 = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let t1 = t0 + Duration::from_seconds(60.0);
        let mut state = SimpleState::zeros();
        state[0] = 7000.0e3;
        state[4] = 7.5e3;
        let settings = PropSettings {
            gravity_degree: 71,
            gravity_order: 71,
            ..Default::default()
        };
        assert!(matches!(
            propagate(&state, &t0, &t1, &settings, None),
            Err(Error::InvalidGravityDegree {
                degree: 71,
                max: 70
            })
        ));
        Ok(())
    }

    #[test]
    fn test_short_propagate() -> Result<()> {
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_seconds(0.1);

        let mut state: SimpleState = SimpleState::zeros();

        state[0] = consts::GEO_R;
        state[4] = (consts::MU_EARTH / consts::GEO_R).sqrt();

        let settings = PropSettings {
            abs_error: 1.0e-9,
            rel_error: 1.0e-14,
            gravity_degree: 4,
            ..Default::default()
        };

        let _res1 = propagate(&state, &starttime, &stoptime, &settings, None)?;

        Ok(())
    }

    #[test]
    fn test_propagate() -> Result<()> {
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_days(0.25);

        let mut state: SimpleState = SimpleState::zeros();

        state[0] = consts::GEO_R;
        state[4] = (consts::MU_EARTH / consts::GEO_R).sqrt();

        let mut settings = PropSettings {
            abs_error: 1.0e-9,
            rel_error: 1.0e-14,
            gravity_degree: 4,
            ..Default::default()
        };
        settings.precompute_terms(&starttime, &stoptime)?;

        let res1 = propagate(&state, &starttime, &stoptime, &settings, None)?;
        // Try to propagate back to original time
        let res2 = propagate(&res1.state_end, &stoptime, &starttime, &settings, None)?;
        // See if propagating back to original time matches
        for ix in 0..6_usize {
            assert!((res2.state_end[ix] - state[ix]).abs() < 1.0)
        }

        Ok(())
    }

    #[test]
    fn test_interp() -> Result<()> {
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_days(1.0);

        let mut state: SimpleState = SimpleState::zeros();

        state[0] = consts::GEO_R;
        state[4] = (consts::MU_EARTH / consts::GEO_R).sqrt();

        let settings = PropSettings {
            abs_error: 1.0e-9,
            rel_error: 1.0e-14,
            gravity_degree: 4,
            ..Default::default()
        };

        // Propagate forward
        let res = propagate(&state, &starttime, &stoptime, &settings, None)?;
        // propagate backward to original time
        let res2 = propagate(&res.state_end, &stoptime, &starttime, &settings, None)?;
        // Check that we recover the original state
        for ix in 0..6_usize {
            assert!((state[ix] - res2.state_end[ix]).abs() < 1.0e-3);
        }

        // Check interpolation forward and backward return the same result
        let newtime = starttime + Duration::from_days(0.45);
        let interp = res.interp(&newtime)?;
        let interp2 = res2.interp(&newtime)?;
        for ix in 0..6_usize {
            assert!((interp[ix] - interp2[ix]).abs() < 1e-3);
        }
        Ok(())
    }

    #[test]
    fn test_interp_states_batch() -> Result<()> {
        let start = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let mut state = CovState::zeros();
        state[(0, 0)] = consts::GEO_R;
        state[(4, 0)] = (consts::MU_EARTH / consts::GEO_R).sqrt();
        state.set_block(0, 1, &Matrix6::eye());
        let end = start + Duration::from_seconds(900.0);
        let result = propagate(&state, &start, &end, &PropSettings::default(), None)?;
        let times: Vec<_> = (0..=900)
            .map(|i| start + Duration::from_seconds(i as f64))
            .collect();
        for queries in [&times[..2], &times[..]] {
            let states = result.interp_states_batch(queries)?;
            let full = result.interp_batch(queries)?;
            assert_eq!(states.len(), queries.len());
            for (state, matrix) in states.iter().zip(full) {
                assert_eq!(*state, matrix.col(0));
            }
        }
        Ok(())
    }

    #[test]
    fn test_state_transition() -> Result<()> {
        // Check the state transition matrix:
        // Explicitly propagate two slightly different states,
        // separated by "dstate",
        // and compare with difference in final states as predicted
        // by state transition matrix
        // Note also: drag partials are very small relative to other terms,
        // making it difficult to confirm that calculations are correct.

        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_days(0.5);

        let mut state: CovState = CovState::zeros();

        let theta = PI / 6.0;
        state[(0, 0)] = consts::GEO_R * theta.cos();
        state[(2, 0)] = consts::GEO_R * theta.sin();
        state[(4, 0)] = (consts::MU_EARTH / consts::GEO_R).sqrt() * theta.cos();
        state[(5, 0)] = (consts::MU_EARTH / consts::GEO_R).sqrt() * theta.sin();
        state.set_block(0, 1, &Matrix6::eye());

        let settings = PropSettings {
            abs_error: 1.0e-9,
            rel_error: 1.0e-14,
            gravity_degree: 4,
            ..Default::default()
        };

        // Made-up small variations in the state
        let dstate = numeris::vector![6.0, -10.0, 120.5, 0.1, 0.2, -0.3];

        // Propagate state (and state-transition matrix)
        let res = propagate(&state, &starttime, &stoptime, &settings, None)?;

        // Explicitly propagate state + dstate
        let res2 = propagate(
            &(state.block::<6, 1>(0, 0) + dstate),
            &starttime,
            &stoptime,
            &settings,
            None,
        )?;

        // Difference in states from explicitly propagating with
        // "dstate" change in initial conditions
        let dstate_prop = res2.state_end - res.state_end.block::<6, 1>(0, 0);

        // Difference in states estimated from state transition matrix
        let dstate_phi = res.state_end.block::<6, 6>(0, 1) * dstate;
        for ix in 0..6_usize {
            assert!((dstate_prop[ix] - dstate_phi[ix]).abs() / dstate_prop[ix] < 1e-3);
        }

        Ok(())
    }

    #[test]
    fn test_state_transition_drag() -> Result<()> {
        // Check the state transition matrix:
        // Explicitly propagate two slightly different states,
        // separated by "dstate",
        // and compare with difference in final states as predicted
        // by state transition matrix
        // This version has a low-altitude satellite and we will
        // set a fininte cdaoverm value so that there is drag
        // and we can check drag partials

        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + crate::Duration::from_days(0.2);

        let mut state: CovState = CovState::zeros();

        let pgcrf = numeris::vector![3059573.85713792, 5855177.98848048, -7191.45042671];
        let vgcrf = numeris::vector![916.08123489, -468.22498656, 7700.48460839];

        // 30-deg inclination
        state.set_block(0, 0, &pgcrf);
        state.set_block(3, 0, &vgcrf);
        state.set_block(0, 1, &Matrix6::eye());

        let settings = PropSettings {
            abs_error: 1.0e-8,
            rel_error: 1.0e-8,
            gravity_degree: 4,
            ..Default::default()
        };

        let satprops: SatPropertiesSimple = SatPropertiesSimple::new(2.0 * 0.3 * 0.1 / 5.0, 0.0);

        // Made-up small variations in the state
        let dstate = numeris::vector![2.0, -4.0, 20.5, 0.05, 0.02, -0.01];

        // Propagate state (and state-transition matrix)

        let res = propagate(&state, &starttime, &stoptime, &settings, Some(&satprops))?;

        // Explicitly propagate state + dstate
        let res2 = propagate(
            &(state.block::<6, 1>(0, 0) + dstate),
            &starttime,
            &stoptime,
            &settings,
            Some(&satprops),
        )?;

        // Difference in states from explicitly propagating with
        // "dstate" change in initial conditions
        let dstate_prop = res2.state_end - res.state_end.block::<6, 1>(0, 0);

        let dstate_phi = res.state_end.block::<6, 6>(0, 1) * dstate;

        // Are differences within 1%?
        for ix in 0..6_usize {
            assert!((dstate_prop[ix] - dstate_phi[ix]).abs() / dstate_prop[ix] < 0.1);
        }

        Ok(())
    }

    #[test]
    fn test_gps() -> Result<()> {
        let testvecfile = crate::utils::test::get_testvec_dir()
            .unwrap()
            .join("orbitprop")
            .join("ESA0OPSFIN_20233640000_01D_05M_ORB.SP3");

        if !testvecfile.is_file() {
            anyhow::bail!(
                "Required GPS SP3 File: \"{}\" does not exist.
                Clone test vectors from:
                <https://storage.googleapis.com/satkit-testvecs/>
                or using python script in satkit repo: `python/test/download_testvecs.py`
                or set \"SATKIT_TESTVEC_ROOT\" to point to directory",
                testvecfile.to_string_lossy()
            );
        }
        let file: File = File::open(testvecfile.clone())?;

        let times: Vec<crate::Instant> = io::BufReader::new(file)
            .lines()
            .filter(|x: &Result<String, io::Error>| x.as_ref().unwrap().starts_with('*'))
            .map(|rline| -> Result<crate::Instant> {
                let line = rline.unwrap();
                let lvals: Vec<&str> = line.split_whitespace().collect();
                let year: i32 = lvals[1].parse()?;
                let mon: i32 = lvals[2].parse()?;
                let day: i32 = lvals[3].parse()?;
                let hour: i32 = lvals[4].parse()?;
                let min: i32 = lvals[5].parse()?;
                let sec: f64 = lvals[6].parse()?;
                // SP3 epochs are in GPS time (header `%c ... GPS`): GPST = UTC + 18 s
                // in 2023. Reading them as UTC rotates the ITRF→GCRF truth by
                // 18 s of Earth rotation (1.3e-3 rad) relative to the Sun/Moon
                // geometry and was the dominant error in this test until 0.21.
                Ok(Instant::from_datetime_with_scale(
                    year,
                    mon,
                    day,
                    hour,
                    min,
                    sec,
                    crate::TimeScale::GPS,
                )?)
            })
            .collect::<Result<Vec<crate::Instant>, _>>()?;

        let file: File = File::open(testvecfile)?;

        let satnum: usize = 20;
        let satstr = format!("PG{}", satnum);
        let pitrf: Vec<Vector3> = io::BufReader::new(file)
            .lines()
            .filter(|x| {
                let rline = &x.as_ref().unwrap()[0..4];
                rline == satstr
            })
            .map(|rline| -> Result<Vector3> {
                let line = rline.unwrap();
                let lvals: Vec<&str> = line.split_whitespace().collect();
                let px: f64 = lvals[1].parse()?;
                let py: f64 = lvals[2].parse()?;
                let pz: f64 = lvals[3].parse()?;
                Ok(numeris::vector![px, py, pz] * 1.0e3)
            })
            .collect::<Result<Vec<Vector3>>>()?;

        assert!(times.len() == pitrf.len());
        let pgcrf: Vec<Vector3> = pitrf
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let q = crate::frametransform::qitrf2gcrf(&times[idx]);
                q * p
            })
            .collect();

        // [vx, vy, vz, Cr*A/m]. Refitted against ESA SP3 truth (epochs in
        // GPS time) with the current default force model (degree-4 gravity,
        // solid Earth tides Step 1, full IERS 10.12 relativity, cannonball
        // SRP along the satellite→Sun line): least squares over the three
        // velocity components and Cr*A/m with absolute finite-difference
        // steps, initial position held at pgcrf[0] (SP3 truth at t=0).
        // Result: max per-axis residual 1.214 m with tides, 1.429 m without
        // (was 1.80 m with the epochs mis-read as UTC). When the force model
        // changes, refit using the same procedure.
        //
        // Cr*A/m was then divided by (AU / d)² = 1.03417 when the cannonball
        // pressure gained Sun-distance scaling (#206): this arc is at
        // perihelion, and over one day the factor is constant to 1e-5, so
        // the velocities carry over. Max per-axis residual 1.234 m with
        // tides, 1.406 m without (1.209 / 1.418 m before).
        let v0 = numeris::vector![
            2.47517168e+03,
            2.94357938e+03,
            -5.34181014e+02,
            2.24320920e-02,
        ];

        let state0 = numeris::vector![pgcrf[0][0], pgcrf[0][1], pgcrf[0][2], v0[0], v0[1], v0[2]];
        let satprops: SatPropertiesSimple = SatPropertiesSimple::new(0.0, v0[3]);

        let settings = PropSettings {
            enable_interp: true,
            ..Default::default()
        };
        // Tides-off twin propagation: lets the test confirm that enabling
        // solid Earth tides is a strict improvement on this real-data
        // trajectory, not just that the wiring runs.
        let settings_no_tides = PropSettings {
            tide_model: crate::orbitprop::TideModel::None,
            ..settings.clone()
        };

        let res = propagate(
            &state0,
            &times[0],
            &times[times.len() - 1],
            &settings,
            Some(&satprops),
        )?;
        let res_nt = propagate(
            &state0,
            &times[0],
            &times[times.len() - 1],
            &settings_no_tides,
            Some(&satprops),
        )?;

        let max_per_axis = |r: &super::PropagationResult<1>| -> Result<f64> {
            let mut m = 0.0_f64;
            for iv in 0..pgcrf.len() {
                let interp_state = r.interp(&times[iv])?;
                for ix in 0..3 {
                    m = m.max((pgcrf[iv][ix] - interp_state[ix]).abs());
                }
            }
            Ok(m)
        };
        let max_axis_err = max_per_axis(&res)?;
        let max_axis_err_nt = max_per_axis(&res_nt)?;
        println!(
            "GPS SP3 max per-axis residual: with tides = {:.4} m, no tides = {:.4} m",
            max_axis_err, max_axis_err_nt
        );

        // Threshold history: 8.0 m → 6.5 m (solid tides) → 2.5 m
        // (GR Schwarzschild + refitted v0). The v0 above was refitted
        // against SP3 truth with the current default force model; if
        // the model changes, residuals will grow until v0 is refitted
        // again.
        //
        // No strict with-vs-without-tides assertion here: once v0 is
        // fit to the *full* force model, the IC absorbs enough of the
        // (constant-shift) part of the tide signal that toggling tides
        // off can produce a smaller residual for this particular arc.
        // The independent `test_solid_tides_perturb_orbit` test still
        // guards that tides change the propagation at all.
        let _ = max_axis_err_nt; // kept for the diagnostic println above
        assert!(
            max_axis_err < 2.5,
            "Max per-axis residual = {} m exceeds 2.5 m threshold",
            max_axis_err
        );

        Ok(())
    }

    #[test]
    fn test_sun_moon_toggles() -> Result<()> {
        // Verify that disabling sun/moon gravity produces different results
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_days(0.5);

        let mut state: SimpleState = SimpleState::zeros();
        state[0] = consts::GEO_R;
        state[4] = (consts::MU_EARTH / consts::GEO_R).sqrt();

        let settings_all = PropSettings {
            abs_error: 1.0e-9,
            rel_error: 1.0e-14,
            gravity_degree: 4,
            ..Default::default()
        };

        let settings_no_sun = PropSettings {
            use_sun_gravity: false,
            ..settings_all.clone()
        };

        let settings_no_moon = PropSettings {
            use_moon_gravity: false,
            ..settings_all.clone()
        };

        let settings_no_both = PropSettings {
            use_sun_gravity: false,
            use_moon_gravity: false,
            ..settings_all.clone()
        };

        let res_all = propagate(&state, &starttime, &stoptime, &settings_all, None)?;
        let res_no_sun = propagate(&state, &starttime, &stoptime, &settings_no_sun, None)?;
        let res_no_moon = propagate(&state, &starttime, &stoptime, &settings_no_moon, None)?;
        let res_no_both = propagate(&state, &starttime, &stoptime, &settings_no_both, None)?;

        // All results should be different from each other
        let pos_all = res_all.state_end.block::<3, 1>(0, 0);
        let pos_no_sun = res_no_sun.state_end.block::<3, 1>(0, 0);
        let pos_no_moon = res_no_moon.state_end.block::<3, 1>(0, 0);
        let pos_no_both = res_no_both.state_end.block::<3, 1>(0, 0);

        let diff_sun = (pos_all - pos_no_sun).norm();
        let diff_moon = (pos_all - pos_no_moon).norm();
        let diff_both = (pos_all - pos_no_both).norm();

        // Sun and moon perturbations should be measurable over half a day at GEO
        assert!(
            diff_sun > 1.0,
            "Disabling sun gravity should matter, diff = {} m",
            diff_sun
        );
        assert!(
            diff_moon > 1.0,
            "Disabling moon gravity should matter, diff = {} m",
            diff_moon
        );
        assert!(
            diff_both > diff_sun,
            "Disabling both should differ more than just sun"
        );

        Ok(())
    }

    #[test]
    fn test_solid_tides_perturb_orbit() -> Result<()> {
        // Verify that enabling solid Earth tides actually changes the
        // propagated state. Expected magnitude: ~tens of cm to a few m
        // over half a day at GEO (M&G Table 3.1).
        use crate::orbitprop::TideModel;

        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_days(0.5);

        let mut state: SimpleState = SimpleState::zeros();
        state[0] = consts::GEO_R;
        state[4] = (consts::MU_EARTH / consts::GEO_R).sqrt();

        let settings_with = PropSettings {
            abs_error: 1.0e-10,
            rel_error: 1.0e-13,
            gravity_degree: 8,
            gravity_order: 8,
            tide_model: TideModel::SolidStep1,
            ..Default::default()
        };
        let settings_without = PropSettings {
            tide_model: TideModel::None,
            ..settings_with.clone()
        };

        let res_with = propagate(&state, &starttime, &stoptime, &settings_with, None)?;
        let res_without = propagate(&state, &starttime, &stoptime, &settings_without, None)?;

        let diff = (res_with.state_end.block::<3, 1>(0, 0)
            - res_without.state_end.block::<3, 1>(0, 0))
        .norm();
        println!("Tide-induced GEO position diff over 0.5d = {:.4} m", diff);
        // GEO half-day: tide-driven position drift should be roughly
        // 0.1 m to 10 m. Bounds are wide to absorb model & geometry effects.
        assert!(
            (0.05..50.0).contains(&diff),
            "Tide-induced GEO position diff over 0.5d = {} m (expected ~0.1-10)",
            diff
        );

        Ok(())
    }

    #[test]
    fn test_zero_tide_model_with_tides_matches_tide_free() -> Result<()> {
        // JGM3 is zero-tide (C20 carries the permanent tide, 4.2e-9 more
        // negative than EGM96's tide-free value). With Step 1 tides on, the
        // propagator removes the permanent part from the correction for
        // JGM3, so J2-only propagation with tides on must agree between the
        // two models to the level their C20 actually differ (2.5e-11):
        // well under 0.5 m over a day at 500 km. Before the fix the
        // permanent tide was counted twice for JGM3 and the two differed
        // by several metres.
        use crate::orbitprop::TideModel;
        assert_eq!(
            crate::earthgravity::egm96().tide_system,
            crate::earthgravity::TideSystem::TideFree
        );
        assert_eq!(
            crate::earthgravity::jgm3().tide_system,
            crate::earthgravity::TideSystem::ZeroTide
        );

        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_days(1.0);
        let r = consts::EARTH_RADIUS + 500.0e3;
        let v = (consts::MU_EARTH / r).sqrt();
        let inc: f64 = 51.6f64.to_radians();
        let mut state: SimpleState = SimpleState::zeros();
        state[0] = r;
        state[4] = v * inc.cos();
        state[5] = v * inc.sin();

        let base = PropSettings {
            abs_error: 1.0e-10,
            rel_error: 1.0e-12,
            gravity_degree: 2,
            gravity_order: 0,
            gravity_model: GravityModel::EGM96,
            tide_model: TideModel::SolidStep1,
            use_sun_gravity: false,
            use_moon_gravity: false,
            use_relativistic_correction: false,
            ..Default::default()
        };
        let jgm3 = PropSettings {
            gravity_model: GravityModel::JGM3,
            ..base.clone()
        };
        let no_tides = PropSettings {
            tide_model: TideModel::None,
            ..base.clone()
        };
        let jgm3_no_tides = PropSettings {
            tide_model: TideModel::None,
            ..jgm3.clone()
        };
        let pos = |s: &PropSettings| -> Result<Vector3> {
            Ok(propagate(&state, &starttime, &stoptime, s, None)?
                .state_end
                .block::<3, 1>(0, 0))
        };
        let with_tides = (pos(&base)? - pos(&jgm3)?).norm();
        let without = (pos(&no_tides)? - pos(&jgm3_no_tides)?).norm();
        println!("EGM96 vs JGM3 (J2 only, 1 day, 500 km): tides on {with_tides:.3} m, off {without:.3} m");
        // Tides off: the published C20 values differ by the permanent tide
        // → metres per day. Tides on: the correction absorbs it.
        assert!(
            without > 1.0,
            "expected the raw C20 mismatch to be visible: {without} m"
        );
        assert!(
            with_tides < 0.5,
            "zero-tide handling failed: {with_tides} m"
        );
        Ok(())
    }

    #[test]
    fn test_gravity_degree_order_in_propagator() -> Result<()> {
        // Verify that separate degree and order affect propagation results
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_days(0.25);

        let mut state: SimpleState = SimpleState::zeros();
        // Use an inclined orbit so tesseral harmonics matter
        let r = 7000.0e3;
        let v = (consts::MU_EARTH / r).sqrt();
        let inc: f64 = std::f64::consts::PI / 4.0;
        state[0] = r;
        state[4] = v * inc.cos();
        state[5] = v * inc.sin();

        let settings_full = PropSettings {
            abs_error: 1.0e-9,
            rel_error: 1.0e-14,
            gravity_degree: 8,
            gravity_order: 8,
            ..Default::default()
        };

        let settings_zonal = PropSettings {
            gravity_order: 0,
            ..settings_full.clone()
        };

        let res_full = propagate(&state, &starttime, &stoptime, &settings_full, None)?;
        let res_zonal = propagate(&state, &starttime, &stoptime, &settings_zonal, None)?;

        let pos_full = res_full.state_end.block::<3, 1>(0, 0);
        let pos_zonal = res_zonal.state_end.block::<3, 1>(0, 0);
        let diff = (pos_full - pos_zonal).norm();

        assert!(
            diff > 0.1,
            "degree=8,order=8 vs degree=8,order=0 should differ, diff = {} m",
            diff
        );

        Ok(())
    }

    #[test]
    fn test_state_transition_with_toggles() -> Result<()> {
        // Verify state transition matrix still works with sun/moon disabled
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_days(0.5);

        let mut state: CovState = CovState::zeros();
        let theta = PI / 6.0;
        state[(0, 0)] = consts::GEO_R * theta.cos();
        state[(2, 0)] = consts::GEO_R * theta.sin();
        state[(4, 0)] = (consts::MU_EARTH / consts::GEO_R).sqrt() * theta.cos();
        state[(5, 0)] = (consts::MU_EARTH / consts::GEO_R).sqrt() * theta.sin();
        state.set_block(0, 1, &Matrix6::eye());

        let settings = PropSettings {
            abs_error: 1.0e-9,
            rel_error: 1.0e-14,
            gravity_degree: 4,
            use_sun_gravity: false,
            use_moon_gravity: false,
            ..Default::default()
        };

        let dstate = numeris::vector![6.0, -10.0, 120.5, 0.1, 0.2, -0.3];

        let res = propagate(&state, &starttime, &stoptime, &settings, None)?;
        let res2 = propagate(
            &(state.block::<6, 1>(0, 0) + dstate),
            &starttime,
            &stoptime,
            &settings,
            None,
        )?;

        let dstate_prop = res2.state_end - res.state_end.block::<6, 1>(0, 0);
        let dstate_phi = res.state_end.block::<6, 6>(0, 1) * dstate;

        for ix in 0..6_usize {
            assert!(
                (dstate_prop[ix] - dstate_phi[ix]).abs() / dstate_prop[ix] < 1e-3,
                "State transition matrix mismatch at index {}",
                ix
            );
        }

        Ok(())
    }

    #[test]
    fn test_rodas4_low_orbit() -> Result<()> {
        // Propagate a low orbit (200 km) with drag using RODAS4.
        // Compare result with the default RKV98 integrator to verify consistency.
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_hours(2.0);

        let mut state: SimpleState = SimpleState::zeros();

        // ~200 km altitude circular orbit
        let r = consts::EARTH_RADIUS + 200.0e3;
        state[0] = r;
        state[4] = (consts::MU_EARTH / r).sqrt();

        // Typical small satellite: Cd=2.2, A=0.01 m^2, mass=1 kg
        let satprops = SatPropertiesSimple::new(2.2 * 0.01 / 1.0, 0.0);

        let settings_rodas4 = PropSettings {
            abs_error: 1.0e-8,
            rel_error: 1.0e-8,
            gravity_degree: 4,
            integrator: crate::orbitprop::Integrator::RODAS4,
            ..Default::default()
        };

        let settings_rkv98 = PropSettings {
            abs_error: 1.0e-8,
            rel_error: 1.0e-8,
            gravity_degree: 4,
            ..Default::default()
        };

        let res_rodas4 = propagate(
            &state,
            &starttime,
            &stoptime,
            &settings_rodas4,
            Some(&satprops),
        )?;
        let res_rkv98 = propagate(
            &state,
            &starttime,
            &stoptime,
            &settings_rkv98,
            Some(&satprops),
        )?;

        // Position agreement within 100 m over 2 hours at this altitude
        let pos_diff = (res_rodas4.state_end.block::<3, 1>(0, 0)
            - res_rkv98.state_end.block::<3, 1>(0, 0))
        .norm();
        assert!(
            pos_diff < 100.0,
            "RODAS4 vs RKV98 position diff = {} m (expected < 100 m)",
            pos_diff
        );

        Ok(())
    }

    #[test]
    fn test_rodas4_rejects_stm() {
        // RODAS4 should return an error when asked to propagate with STM
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0).unwrap();
        let stoptime = starttime + Duration::from_hours(1.0);

        let mut state: CovState = CovState::zeros();
        state[(0, 0)] = consts::EARTH_RADIUS + 400.0e3;
        state[(4, 0)] = (consts::MU_EARTH / state[(0, 0)]).sqrt();
        state.set_block(0, 1, &Matrix6::eye());

        let settings = PropSettings {
            integrator: crate::orbitprop::Integrator::RODAS4,
            ..Default::default()
        };

        let result = propagate(&state, &starttime, &stoptime, &settings, None);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("state transition matrix"),
            "Expected STM error, got: {}",
            err_msg
        );
    }

    #[test]
    fn test_initial_step_and_warm_start() -> Result<()> {
        // 550 km, 51.6° LEO at 1e-9 tolerances (the satkit #175 scenario).
        let r = 6_928_137.0_f64;
        let v = (crate::consts::MU_EARTH / r).sqrt();
        let inc = 51.6_f64.to_radians();
        let state: Vector6 = numeris::vector![r, 0.0, 0.0, 0.0, v * inc.cos(), v * inc.sin()];
        let t0 = Instant::from_datetime(2025, 1, 1, 12, 0, 0.0).unwrap();
        let t1 = t0 + Duration::from_seconds(3600.0);
        let t2 = t1 + Duration::from_seconds(3600.0);
        let base = PropSettings {
            abs_error: 1e-9,
            rel_error: 1e-9,
            gravity_degree: 8,
            gravity_order: 8,
            ..Default::default()
        };

        // The working stride of RKV98 at this altitude is a few hundred seconds.
        let seg1 = propagate(&state, &t0, &t1, &base, None)?;
        assert!(
            seg1.next_step_secs > 50.0 && seg1.next_step_secs < 1000.0,
            "next_step_secs = {}",
            seg1.next_step_secs
        );

        // An explicit hint is the first accepted step.
        let hinted = PropSettings {
            initial_step_secs: Some(60.0),
            ..base.clone()
        };
        let res = propagate(&state, &t0, &t1, &hinted, None)?;
        let first = res.odesol.as_ref().unwrap().dense.as_ref().unwrap().h[0];
        assert_eq!(first, 60.0);

        // Warm start ≲ tolerance-aware default < cold start (a tiny hint reproduces
        // the integrator's own heuristic), all landing at the same place.
        let cold = PropSettings {
            initial_step_secs: Some(1e-3),
            ..base.clone()
        };
        let warm = PropSettings {
            initial_step_secs: Some(seg1.next_step_secs),
            ..base.clone()
        };
        let r_cold = propagate(&seg1.state_end, &t1, &t2, &cold, None)?;
        let r_def = propagate(&seg1.state_end, &t1, &t2, &base, None)?;
        let r_warm = propagate(&seg1.state_end, &t1, &t2, &warm, None)?;
        // (a good default can tie the warm start to within one step)
        assert!(
            r_warm.num_eval <= r_def.num_eval + 21 && r_def.num_eval < r_cold.num_eval,
            "evals warm {} default {} cold {}",
            r_warm.num_eval,
            r_def.num_eval,
            r_cold.num_eval
        );
        assert!((r_warm.num_eval as f64) < 0.6 * r_cold.num_eval as f64);
        let pos_diff =
            (r_warm.state_end.block::<3, 1>(0, 0) - r_cold.state_end.block::<3, 1>(0, 0)).norm();
        assert!(pos_diff < 1e-2, "warm vs cold position diff = {pos_diff} m");

        // Backward propagation reports a negative stride; GJ8 its fixed step.
        let back = propagate(&seg1.state_end, &t1, &t0, &base, None)?;
        assert!(back.next_step_secs < 0.0);
        let gj = PropSettings {
            integrator: crate::orbitprop::Integrator::GaussJackson8,
            gj_step_seconds: 30.0,
            ..base.clone()
        };
        assert_eq!(propagate(&state, &t0, &t1, &gj, None)?.next_step_secs, 30.0);

        // Invalid hints fail instead of silently falling back.
        let bad = PropSettings {
            initial_step_secs: Some(0.0),
            ..base
        };
        assert!(propagate(&state, &t0, &t1, &bad, None).is_err());
        Ok(())
    }

    #[test]
    fn test_rkv98_uses_16_stage_tableau_without_interp() -> Result<()> {
        let r = 6_928_137.0_f64;
        let v = (crate::consts::MU_EARTH / r).sqrt();
        let state: Vector6 = numeris::vector![r, 0.0, 0.0, 0.0, 0.0, v];
        let t0 = Instant::from_datetime(2025, 1, 1, 12, 0, 0.0).unwrap();
        let t1 = t0 + Duration::from_seconds(3600.0);
        // A hint skips the heuristic's probe evaluations, so evals is exactly
        // stages × steps.
        let with = PropSettings {
            abs_error: 1e-9,
            rel_error: 1e-9,
            initial_step_secs: Some(100.0),
            enable_interp: true,
            ..Default::default()
        };
        let without = PropSettings {
            enable_interp: false,
            ..with.clone()
        };
        let a = propagate(&state, &t0, &t1, &with, None)?;
        let b = propagate(&state, &t0, &t1, &without, None)?;
        assert_eq!(a.num_eval, 21 * (a.accepted_steps + a.rejected_steps));
        assert_eq!(b.num_eval, 16 * (b.accepted_steps + b.rejected_steps));
        assert!(a.interp(&(t0 + Duration::from_seconds(1800.0))).is_ok());
        assert!(b.interp(&(t0 + Duration::from_seconds(1800.0))).is_err());
        assert_eq!(b.integrator, crate::orbitprop::Integrator::RKV98);
        let pos_diff = (a.state_end.block::<3, 1>(0, 0) - b.state_end.block::<3, 1>(0, 0)).norm();
        assert!(pos_diff < 1e-2, "position diff = {pos_diff} m");

        // `can_interp` says whether `interp` works: not without dense
        // output, not for the integrators that have no interpolant (whatever
        // `enable_interp` says), not for a zero-duration result
        assert!(a.can_interp());
        assert!(!b.can_interp());
        let tmid = t0 + Duration::from_seconds(1800.0);
        for integrator in [
            crate::orbitprop::Integrator::RKV98NoInterp,
            crate::orbitprop::Integrator::RODAS4,
        ] {
            let s = PropSettings {
                integrator,
                ..with.clone()
            };
            let c = propagate(&state, &t0, &t1, &s, None)?;
            assert!(!c.can_interp(), "{integrator}");
            assert!(c.interp(&tmid).is_err(), "{integrator}");
        }
        let gj = PropSettings {
            integrator: crate::orbitprop::Integrator::GaussJackson8,
            ..with.clone()
        };
        let c = propagate(&state, &t0, &t1, &gj, None)?;
        assert!(c.can_interp() && c.interp(&tmid).is_ok());
        let gj_no = PropSettings {
            enable_interp: false,
            ..gj
        };
        assert!(!propagate(&state, &t0, &t1, &gj_no, None)?.can_interp());
        assert!(!propagate(&state, &t0, &t0, &with, None)?.can_interp());
        Ok(())
    }

    #[test]
    fn test_gauss_jackson8_geo_matches_rkv98() -> Result<()> {
        // Propagate a GEO orbit for 2 hours with GJ8 and compare against
        // RKV98. For smooth high-altitude orbits the two should agree to
        // well within 1 m.
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_hours(2.0);

        let mut state: SimpleState = SimpleState::zeros();
        state[0] = consts::GEO_R;
        state[4] = (consts::MU_EARTH / consts::GEO_R).sqrt();

        let settings_gj8 = PropSettings {
            gravity_degree: 4,
            integrator: crate::orbitprop::Integrator::GaussJackson8,
            gj_step_seconds: 60.0,
            ..Default::default()
        };
        let settings_rkv98 = PropSettings {
            abs_error: 1.0e-11,
            rel_error: 1.0e-11,
            gravity_degree: 4,
            ..Default::default()
        };

        let res_gj8 = propagate(&state, &starttime, &stoptime, &settings_gj8, None)?;
        let res_rkv98 = propagate(&state, &starttime, &stoptime, &settings_rkv98, None)?;

        let pos_diff = (res_gj8.state_end.block::<3, 1>(0, 0)
            - res_rkv98.state_end.block::<3, 1>(0, 0))
        .norm();
        assert!(
            pos_diff < 1.0,
            "GJ8 vs RKV98 position diff = {:.3e} m (expected < 1 m)",
            pos_diff
        );

        Ok(())
    }

    #[test]
    fn test_gauss_jackson8_interp_matches_rkv98() -> Result<()> {
        // Propagate the same GEO orbit with GJ8 and RKV98, then interpolate
        // both at a grid of intermediate times. The interpolated positions
        // should agree to ~meter level (quintic Hermite is 5th-order, so we
        // won't match RKV98's 8th-order dense output perfectly, but for a
        // smooth GEO orbit the agreement should be excellent).
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_hours(2.0);

        let mut state: SimpleState = SimpleState::zeros();
        state[0] = consts::GEO_R;
        state[4] = (consts::MU_EARTH / consts::GEO_R).sqrt();

        let settings_gj8 = PropSettings {
            gravity_degree: 4,
            integrator: crate::orbitprop::Integrator::GaussJackson8,
            gj_step_seconds: 60.0,
            enable_interp: true,
            ..Default::default()
        };
        let settings_rkv98 = PropSettings {
            abs_error: 1.0e-11,
            rel_error: 1.0e-11,
            gravity_degree: 4,
            enable_interp: true,
            ..Default::default()
        };

        let res_gj8 = propagate(&state, &starttime, &stoptime, &settings_gj8, None)?;
        let res_rkv98 = propagate(&state, &starttime, &stoptime, &settings_rkv98, None)?;

        // Interpolate at 12 non-boundary times
        let dt_hours: Vec<f64> = (1..=12).map(|i| (i as f64) * 2.0 / 13.0).collect();
        for dt_h in &dt_hours {
            let t = starttime + Duration::from_hours(*dt_h);
            let s_gj8 = res_gj8.interp(&t)?;
            let s_rkv98 = res_rkv98.interp(&t)?;
            let pos_diff = (s_gj8.block::<3, 1>(0, 0) - s_rkv98.block::<3, 1>(0, 0)).norm();
            assert!(
                pos_diff < 10.0,
                "GJ8 vs RKV98 interp diff at dt={}h = {:.3e} m (expected < 10 m)",
                dt_h,
                pos_diff
            );
        }

        // Batch interp should match point-wise interp
        let times: Vec<Instant> = dt_hours
            .iter()
            .map(|dt_h| starttime + Duration::from_hours(*dt_h))
            .collect();
        let batch = res_gj8.interp_batch(&times)?;
        for (i, t) in times.iter().enumerate() {
            let single = res_gj8.interp(t)?;
            let diff = (batch[i].block::<3, 1>(0, 0) - single.block::<3, 1>(0, 0)).norm();
            assert!(diff < 1e-9, "batch vs single interp diff = {:.3e}", diff);
        }

        Ok(())
    }

    #[test]
    fn test_gauss_jackson8_precompute_bounds() -> Result<()> {
        // GJ8 with a step size larger than 60 s needs the precomputed interp
        // table extended beyond the default 240-s padding. Before the fix,
        // `settings.precompute_terms(begin, end)` produced a table that was
        // too narrow for the backward startup stencil, and propagation
        // failed with "time outside of precomputed range".
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_hours(2.0);

        let mut state: SimpleState = SimpleState::zeros();
        state[0] = consts::GEO_R;
        state[4] = (consts::MU_EARTH / consts::GEO_R).sqrt();

        // 120-second step — GJ8 startup goes to t0 - 480 s, beyond the
        // old 240-s default padding.
        let mut settings = PropSettings {
            integrator: crate::orbitprop::Integrator::GaussJackson8,
            gj_step_seconds: 120.0,
            ..Default::default()
        };

        // 1. Auto-constructed precomputed (no user call) should work.
        let res_auto = propagate(&state, &starttime, &stoptime, &settings, None)?;

        // 2. User-precomputed should also work — `precompute_terms` must
        //    pick up the integrator-specific padding.
        settings.precompute_terms(&starttime, &stoptime)?;
        let res_user = propagate(&state, &starttime, &stoptime, &settings, None)?;

        // Both should agree
        let diff = (res_auto.state_end.block::<3, 1>(0, 0)
            - res_user.state_end.block::<3, 1>(0, 0))
        .norm();
        assert!(
            diff < 1e-6,
            "Auto- and user-precomputed GJ8 propagation should agree: diff = {:.3e}",
            diff
        );

        // 3. Sanity: the precomputed table's begin must actually be at
        //    least 4·gj_step before starttime.
        let pc = settings.precomputed.as_ref().expect("should be set");
        let pad_needed = Duration::from_seconds(4.0 * 120.0);
        assert!(
            pc.begin <= starttime - pad_needed,
            "Precomputed begin {} should cover startup back to {}",
            pc.begin,
            starttime - pad_needed
        );

        Ok(())
    }

    #[test]
    fn test_gauss_jackson8_rejects_stm() {
        // GJ8 should return an error when asked to propagate with STM (C=7)
        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0).unwrap();
        let stoptime = starttime + Duration::from_hours(1.0);

        let mut state: CovState = CovState::zeros();
        state[(0, 0)] = consts::GEO_R;
        state[(4, 0)] = (consts::MU_EARTH / consts::GEO_R).sqrt();
        state.set_block(0, 1, &Matrix6::eye());

        let settings = PropSettings {
            integrator: crate::orbitprop::Integrator::GaussJackson8,
            gj_step_seconds: 60.0,
            ..Default::default()
        };

        let result = propagate(&state, &starttime, &stoptime, &settings, None);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("state transition matrix"),
            "Expected STM error, got: {}",
            err_msg
        );
    }

    #[test]
    fn test_continuous_thrust() -> Result<()> {
        use crate::orbitprop::{ContinuousThrust, ThrustProfile};
        use crate::Frame;

        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        let stoptime = starttime + Duration::from_hours(2.0);

        // Circular orbit at 500 km
        let r = consts::EARTH_RADIUS + 500.0e3;
        let v = (consts::MU_EARTH / r).sqrt();
        let mut state: SimpleState = SimpleState::zeros();
        state[0] = r;
        state[4] = v;

        let settings = PropSettings {
            gravity_degree: 4,
            ..Default::default()
        };

        // Propagate without thrust
        let res_no_thrust = propagate(&state, &starttime, &stoptime, &settings, None)?;

        // Propagate with in-track thrust in RIC
        let thrust = ThrustProfile::new(vec![ContinuousThrust::new(
            numeris::vector![0.0, 1.0e-4, 0.0], // 0.1 mm/s^2 in-track
            Frame::RTN,
            starttime,
            stoptime,
        )?]);
        let satprops = SatPropertiesSimple::default().with_thrust(thrust);

        let res_thrust = propagate(&state, &starttime, &stoptime, &settings, Some(&satprops))?;

        // Thrust should increase the orbit — final radius should be larger
        let r_no_thrust = res_no_thrust.state_end.block::<3, 1>(0, 0).norm();
        let r_thrust = res_thrust.state_end.block::<3, 1>(0, 0).norm();
        assert!(
            r_thrust > r_no_thrust,
            "Along-track thrust should raise orbit: r_thrust={}, r_no_thrust={}",
            r_thrust,
            r_no_thrust
        );

        // The states should differ meaningfully (thrust had an effect)
        let pos_diff = (res_thrust.state_end.block::<3, 1>(0, 0)
            - res_no_thrust.state_end.block::<3, 1>(0, 0))
        .norm();
        assert!(
            pos_diff > 100.0,
            "Thrust should produce significant position difference: {} m",
            pos_diff
        );

        Ok(())
    }

    #[test]
    fn test_continuous_thrust_gcrf() -> Result<()> {
        use crate::orbitprop::{ContinuousThrust, ThrustProfile};
        use crate::Frame;

        let starttime = Instant::from_datetime(2015, 3, 20, 0, 0, 0.0)?;
        // Short propagation to verify GCRF thrust direction is respected
        let stoptime = starttime + Duration::from_minutes(10.0);

        let r = consts::EARTH_RADIUS + 500.0e3;
        let v = (consts::MU_EARTH / r).sqrt();
        let mut state: SimpleState = SimpleState::zeros();
        state[0] = r;
        state[4] = v;

        let settings = PropSettings {
            gravity_degree: 4,
            ..Default::default()
        };

        // Thrust in +Z GCRF direction
        let thrust = ThrustProfile::new(vec![ContinuousThrust::new(
            numeris::vector![0.0, 0.0, 1.0e-3], // 1 mm/s^2 in +Z
            Frame::GCRF,
            starttime,
            stoptime,
        )?]);
        let satprops = SatPropertiesSimple::default().with_thrust(thrust);

        let res_no_thrust = propagate(&state, &starttime, &stoptime, &settings, None)?;
        let res_thrust = propagate(&state, &starttime, &stoptime, &settings, Some(&satprops))?;

        // Z component of position should be larger with +Z thrust
        let z_no_thrust = res_no_thrust.state_end[(2, 0)];
        let z_thrust = res_thrust.state_end[(2, 0)];
        assert!(
            z_thrust > z_no_thrust,
            "+Z thrust should increase Z position: z_thrust={}, z_no_thrust={}",
            z_thrust,
            z_no_thrust
        );

        Ok(())
    }
}
