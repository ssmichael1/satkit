//! The `mint` feature turns on numeris's `From` / `Into` conversions between
//! satkit's small vectors, matrices and quaternions and the `mint` exchange
//! types.
//!
//! ```text
//! cargo test --features mint --test mint_interop
//! cargo test --features mint,nalgebra --test mint_interop
//! ```
#![cfg(feature = "mint")]

use satkit::mathtypes::{Matrix3, Quaternion, Vector3};

#[test]
fn vector_round_trip() {
    let v = Vector3::from_array([6378137.0, -1.5, 2.25]);
    let m: mint::Vector3<f64> = v.into();
    assert_eq!([m.x, m.y, m.z], [6378137.0, -1.5, 2.25]);
    assert_eq!(Vector3::from(m), v);

    // satkit has no separate point type: a position can leave as a mint point
    let p: mint::Point3<f64> = v.into();
    assert_eq!([p.x, p.y, p.z], [6378137.0, -1.5, 2.25]);
    assert_eq!(Vector3::from(p), v);
}

#[test]
fn rotation_matrix_keeps_rows_and_columns() {
    // A rotation about z is not symmetric, so a transposed copy would differ
    let m: Matrix3 = Quaternion::rotz(0.3).to_rotation_matrix();

    // ColumnMatrix3 { x, y, z } holds the three columns
    let c: mint::ColumnMatrix3<f64> = m.into();
    assert_eq!([c.y.x, c.y.y, c.y.z], [m[(0, 1)], m[(1, 1)], m[(2, 1)]]);
    assert_eq!(Matrix3::from(c), m);

    // RowMatrix3 { x, y, z } holds the three rows
    let r: mint::RowMatrix3<f64> = m.into();
    assert_eq!([r.y.x, r.y.y, r.y.z], [m[(1, 0)], m[(1, 1)], m[(1, 2)]]);
    assert_eq!(Matrix3::from(r), m);
}

#[test]
fn quaternion_round_trip() {
    // satkit is scalar-first (w, x, y, z); mint is { v: {x, y, z}, s }
    let q = Quaternion::rotz(0.3) * Quaternion::rotx(-1.1);
    let m: mint::Quaternion<f64> = q.into();
    assert_eq!([m.s, m.v.x, m.v.y, m.v.z], [q.w, q.x, q.y, q.z]);
    assert_eq!(Quaternion::from(m), q);
}

/// Two hops to another library. With satkit's `nalgebra` feature also on,
/// numeris enables nalgebra's own mint conversions.
#[cfg(feature = "nalgebra")]
mod through_nalgebra {
    use super::*;

    #[test]
    fn vector_matches_the_direct_conversion() {
        let v = Vector3::from_array([6378137.0, -1.5, 2.25]);
        let hop: mint::Vector3<f64> = v.into();
        let na: nalgebra::Vector3<f64> = hop.into();
        assert_eq!(na, nalgebra::Vector3::from(v));

        let hop: mint::Vector3<f64> = na.into();
        assert_eq!(Vector3::from(hop), v);
    }

    /// The direct `nalgebra` feature has no quaternion conversion; mint does.
    #[test]
    fn quaternion_is_the_same_rotation() {
        let q = Quaternion::rotz(0.3) * Quaternion::rotx(-1.1);
        let hop: mint::Quaternion<f64> = q.into();
        let nq = nalgebra::UnitQuaternion::from_quaternion(hop.into());

        let v = Vector3::from_array([1.0, 2.0, 3.0]);
        let rotated: Vector3 = (nq * nalgebra::Vector3::from(v)).into();
        let expected = q * v;
        for k in 0..3 {
            assert!((rotated[k] - expected[k]).abs() < 1e-14);
        }

        let hop: mint::ColumnMatrix3<f64> = q.to_rotation_matrix().into();
        let dcm: nalgebra::Matrix3<f64> = hop.into();
        assert!((nq.to_rotation_matrix().matrix() - dcm).norm() < 1e-14);
    }
}
