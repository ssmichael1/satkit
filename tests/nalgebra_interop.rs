//! Exercise each enabled nalgebra adapter, including builds with several versions.

#[cfg(any(
    feature = "nalgebra-033",
    feature = "nalgebra-034",
    feature = "nalgebra-035"
))]
macro_rules! adapter_tests {
    ($adapter:ident) => {
        mod $adapter {
            use ::$adapter as nalgebra;
            use satkit::mathtypes::{Matrix3, Matrix6, Quaternion, Vector3, Vector6};

            #[test]
            fn vector_round_trip() {
                let v = Vector3::from_array([6378137.0, -1.5, 2.25]);
                let na: nalgebra::Vector3<f64> = v.into();
                assert_eq!([na.x, na.y, na.z], [6378137.0, -1.5, 2.25]);
                assert_eq!(Vector3::from(na), v);

                let state = Vector6::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
                let na: nalgebra::Vector6<f64> = (&state).into();
                assert_eq!(na[5], 6.0);
                assert_eq!(Vector6::from(&na), state);
            }

            #[test]
            fn matrix_keeps_rows_and_columns() {
                // A rotation about z: the nalgebra matrix rotates a vector the same way
                let q = Quaternion::rotz(0.3);
                let m: Matrix3 = q.to_rotation_matrix();
                let na: nalgebra::Matrix3<f64> = m.into();
                for r in 0..3 {
                    for c in 0..3 {
                        assert_eq!(na[(r, c)], m[(r, c)]);
                    }
                }
                let v = Vector3::from_array([1.0, 2.0, 3.0]);
                let rotated: Vector3 = (na * nalgebra::Vector3::from(v)).into();
                let expected = q * v;
                for k in 0..3 {
                    assert!((rotated[k] - expected[k]).abs() < 1e-14);
                }
                assert_eq!(Matrix3::from(na), m);
            }

            #[test]
            fn covariance_sized_matrix_round_trip() {
                let mut m = Matrix6::zeros();
                for r in 0..6 {
                    for c in 0..6 {
                        m[(r, c)] = (10 * r + c) as f64;
                    }
                }
                let na: nalgebra::Matrix6<f64> = m.into();
                assert_eq!(na[(4, 1)], 41.0);
                assert_eq!(Matrix6::from(na), m);
            }

            #[test]
            fn quaternion_conversion_preserves_rotation() {
                let q = Quaternion::rotz(0.3);
                let raw: nalgebra::Quaternion<f64> = q.into();
                assert_eq!(Quaternion::from(raw), q);
                let rotation = nalgebra::UnitQuaternion::try_from(q).unwrap();
                let v = Vector3::from_array([1.0, 2.0, 3.0]);
                let rotated: Vector3 = (rotation * nalgebra::Vector3::from(v)).into();
                assert!((rotated - q * v).norm() < 1e-14);
            }
        }
    };
}

#[cfg(feature = "nalgebra-033")]
adapter_tests!(nalgebra033);
#[cfg(feature = "nalgebra-034")]
adapter_tests!(nalgebra034);
#[cfg(feature = "nalgebra-035")]
adapter_tests!(nalgebra);
