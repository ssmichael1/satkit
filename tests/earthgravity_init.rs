//! Integration test for the earthgravity bytes-loading entry points.
//!
//! Lives in `tests/` (separate binary, fresh singleton state) so we can
//! exercise the init-before-anything-else path without contention from the
//! in-source tests that lazy-load via the per-model accessors.

use satkit::earthgravity::{self, GravityModel};
use satkit::utils::{datadir, embedded};

/// The full file from the data directory when one is present (disk wins over
/// the embedded copy at runtime too), otherwise the embedded degree-70 copy —
/// `init_from_bytes` accepts either, so the test never has to skip.
fn gravity_bytes(filename: &str) -> Vec<u8> {
    datadir()
        .ok()
        .and_then(|d| std::fs::read(d.join(filename)).ok())
        .or_else(|| embedded::get(filename))
        .unwrap_or_else(|| panic!("{filename} neither on disk nor embedded"))
}

#[test]
fn init_from_bytes_then_query_and_double_init_errors() {
    let bytes = gravity_bytes("EGM96.gfc");

    // 1. First init wins.
    earthgravity::init_from_bytes(GravityModel::EGM96, &bytes)
        .expect("init_from_bytes(EGM96) should succeed on first call");

    // 2. Acceleration query goes through the just-installed EGM96 singleton.
    //    Equatorial radius ≈ 6378 km; g ≈ 9.8 m/s² there.
    let pos = satkit::mathtypes::Vector3::from_array([6378.137e3, 0.0, 0.0]);
    let a = earthgravity::accel(&pos, 20, 20, GravityModel::EGM96);
    let g = a.norm();
    assert!(
        (9.5..10.0).contains(&g),
        "Equatorial gravity out of expected range: {g} m/s²"
    );

    // 3. Second init for the same model is rejected.
    let err = earthgravity::init_from_bytes(GravityModel::EGM96, &bytes)
        .expect_err("second init_from_bytes(EGM96) should return AlreadyInitialized");
    assert!(matches!(
        err,
        earthgravity::Error::AlreadyInitialized(GravityModel::EGM96)
    ));
}

#[test]
fn custom_coefficients_are_readable_and_evaluated_at_both_dispatch_sizes() {
    use satkit::{earthgravity::Gravity, Vector3};
    let text = "earth_gravity_constant 3.986004415e14
radius 6378136.3
max_degree 12
norm unnormalized
end_of_head
gfc 0 0 1 0
gfc 2 0 -0.001 0
gfc 2 2 0.000002 -0.000001";
    let g = Gravity::parse(text).unwrap();
    assert_eq!(g.coefficient(2, 0), Some((-0.001, 0.0)));
    assert_eq!(g.coefficient(2, 2), Some((2e-6, -1e-6)));
    assert_eq!(g.coefficient(12, 12), Some((0.0, 0.0)));
    assert_eq!(g.coefficient(1, 2), None);
    assert_eq!(g.coefficient(13, 0), None);
    let pos = Vector3::from_array([5000e3, -3000e3, 3500e3]);
    // Reparse after changing C20, C22 or S22 independently.
    for value in ["-0.001", "0.000002", "-0.000001"] {
        let changed = Gravity::parse(&text.replace(value, "0")).unwrap();
        for degree in [4, 12] {
            let (a, p) = g.accel_and_partials(&pos, degree, degree);
            let (b, q) = changed.accel_and_partials(&pos, degree, degree);
            assert!((a - b).norm() > 1e-7);
            assert!((p - q).norm_inf() > 1e-13);
            assert!((b - changed.accel(&pos, degree, degree)).norm() < 1e-13);
        }
    }
}
