use super::*;

use crate::consts::OMEGA_EARTH;
use crate::itrfcoord::ITRFCoord;
use crate::mathtypes::Vector3;
use approx::assert_relative_eq;

const TINY_MODEL: &str = "\
modelname test
earth_gravity_constant 3.986004415e14
radius 6378136.3
max_degree 4
end_of_head
gfc 0 0 1.0 0.0
gfc 2 0 -4.841653e-4 0.0
gfc 2 2 2.439383e-6 -1.400273e-6
";

#[test]
fn tide_system_from_header_spellings() {
    for (s, want) in [
        ("tide_free", TideSystem::TideFree),
        ("zero_tide", TideSystem::ZeroTide),
        ("zero tide", TideSystem::ZeroTide), // ITU_GRACE16 spelling
        ("Zero-Tide", TideSystem::ZeroTide),
        ("mean_tide", TideSystem::MeanTide),
        ("unknown", TideSystem::Unknown),
        ("", TideSystem::Unknown),
    ] {
        assert_eq!(TideSystem::from_header(s), want, "{s:?}");
    }
    let with = |v: &str| {
        TINY_MODEL.replacen(
            "max_degree 4\n",
            &format!("max_degree 4\ntide_system {v}\n"),
            1,
        )
    };
    assert_eq!(
        Gravity::parse(&with("zero tide")).unwrap().tide_system,
        TideSystem::ZeroTide
    );
    assert_eq!(
        Gravity::parse(&with("tide_free")).unwrap().tide_system,
        TideSystem::TideFree
    );
    assert_eq!(
        Gravity::parse(&with("mean_tide")).unwrap().tide_system,
        TideSystem::MeanTide
    );
    assert!(TideSystem::MeanTide.includes_permanent_tide());
    assert!(TideSystem::ZeroTide.includes_permanent_tide());
    assert!(!TideSystem::TideFree.includes_permanent_tide());
    assert!(!TideSystem::Unknown.includes_permanent_tide());
}

#[test]
fn tide_system_classified_from_c20_without_header() {
    // TINY_MODEL has no tide_system line and EGM96's C20 → tide-free.
    assert_eq!(
        Gravity::parse(TINY_MODEL).unwrap().tide_system,
        TideSystem::TideFree
    );
    // JGM3's C20 (4.2e-9 more negative) → zero-tide.
    let zt = TINY_MODEL.replace("-4.841653e-4", "-4.841695e-4");
    assert_eq!(
        Gravity::parse(&zt).unwrap().tide_system,
        TideSystem::ZeroTide
    );
    // A C20 that is not Earth's (a synthetic or non-Earth body) → unknown.
    let other = TINY_MODEL.replace("-4.841653e-4", "-2.0e-4");
    assert_eq!(
        Gravity::parse(&other).unwrap().tide_system,
        TideSystem::Unknown
    );
    // A model that stops below degree 2 has no C20 to classify.
    let deg1 = "modelname t\nearth_gravity_constant 3.986e14\nradius 6378136.3\nmax_degree 1\nend_of_head\ngfc 0 0 1.0 0.0\n";
    assert_eq!(
        Gravity::parse(deg1).unwrap().tide_system,
        TideSystem::Unknown
    );
    assert_eq!(
        TideSystem::classify_c20(-4.84165371736e-4),
        TideSystem::TideFree
    );
    assert_eq!(
        TideSystem::classify_c20(-4.84169548456e-4),
        TideSystem::ZeroTide
    );
}

/// A `tide_system` header value that is not recognised is treated like
/// no header: the model is classified from C̄20 (it used to stay
/// `Unknown`, skipping the permanent-tide handling of a zero-tide model).
#[test]
fn unrecognised_tide_header_falls_back_to_c20() {
    let with = |v: &str, c20: &str| {
        TINY_MODEL
            .replacen(
                "max_degree 4\n",
                &format!("max_degree 4\ntide_system {v}\n"),
                1,
            )
            .replace("-4.841653e-4", c20)
    };
    for v in ["unknown", "conventional", "zero-ish"] {
        assert_eq!(
            Gravity::parse(&with(v, "-4.841653e-4"))
                .unwrap()
                .tide_system,
            TideSystem::TideFree,
            "{v}"
        );
        assert_eq!(
            Gravity::parse(&with(v, "-4.841695e-4"))
                .unwrap()
                .tide_system,
            TideSystem::ZeroTide,
            "{v}"
        );
        assert_eq!(
            Gravity::parse(&with(v, "-2.0e-4")).unwrap().tide_system,
            TideSystem::Unknown,
            "{v}"
        );
    }
}

/// An ICGEM `norm unnormalized` file holds the coefficients as used and
/// is not de-normalized a second time (it used to be, scaling C22 by
/// ~0.26); an unknown `norm` value is refused.
#[test]
fn unnormalized_header_is_honoured() {
    let g = Gravity::parse(TINY_MODEL).unwrap();
    let unnorm = format!(
        "modelname test\nearth_gravity_constant 3.986004415e14\nradius 6378136.3\n\
             max_degree 4\nnorm unnormalized\nend_of_head\n\
             gfc 0 0 {:e} 0.0\ngfc 2 0 {:e} 0.0\ngfc 2 2 {:e} {:e}\n",
        g.coeffs[(0, 0)],
        g.coeffs[(2, 0)],
        g.coeffs[(2, 2)],
        g.coeffs[(1, 2)],
    );
    let u = Gravity::parse(&unnorm).unwrap();
    for (n, m) in [(0, 0), (2, 0), (2, 2), (1, 2)] {
        assert_relative_eq!(u.coeffs[(n, m)], g.coeffs[(n, m)], max_relative = 1e-14);
    }
    // Classified from the normalized C̄20 it corresponds to.
    assert_eq!(u.tide_system, g.tide_system);
    let pos = numeris::vector![7.0e6, 1.0e6, 2.0e6];
    let (au, ag) = (u.accel(&pos, 4, 4), g.accel(&pos, 4, 4));
    assert!((au - ag).norm() / ag.norm() < 1e-13);

    let explicit =
        TINY_MODEL.replacen("max_degree 4\n", "max_degree 4\nnorm fully_normalized\n", 1);
    assert_eq!(Gravity::parse(&explicit).unwrap().coeffs, g.coeffs);
    let bogus = TINY_MODEL.replacen("max_degree 4\n", "max_degree 4\nnorm geodesy\n", 1);
    assert!(matches!(Gravity::parse(&bogus), Err(Error::InvalidLine(_))));
}

/// A header without a positive GM or radius is refused at parse time
/// (a missing radius used to give NaN accelerations, a missing GM a
/// zero field).
#[test]
fn missing_gm_or_radius_is_an_error() {
    for (from, to) in [
        ("earth_gravity_constant 3.986004415e14\n", ""),
        ("radius 6378136.3\n", ""),
        (
            "earth_gravity_constant 3.986004415e14",
            "earth_gravity_constant 0.0",
        ),
        ("radius 6378136.3", "radius -6378136.3"),
    ] {
        let txt = TINY_MODEL.replacen(from, to, 1);
        assert_ne!(txt, TINY_MODEL);
        assert!(
            matches!(Gravity::parse(&txt), Err(Error::InvalidLine(_))),
            "{from:?} -> {to:?}"
        );
    }
}

#[test]
fn builtin_models_tide_systems() {
    // Header-declared: EGM96 / EGM2008 tide_free. Headerless, by value:
    // JGM2 tide-free, JGM3 zero-tide. (The forces guide once listed
    // JGM2 as zero-tide; its C20 says otherwise.)
    assert_eq!(egm96().tide_system, TideSystem::TideFree);
    assert_eq!(egm2008().tide_system, TideSystem::TideFree);
    assert_eq!(jgm2().tide_system, TideSystem::TideFree);
    assert_eq!(jgm3().tide_system, TideSystem::ZeroTide);
    // ITU_GRACE16 is downloaded on demand; only check it when available.
    if let Ok(g) = ensure_loaded(GravityModel::ITUGrace16) {
        assert_eq!(g.tide_system, TideSystem::ZeroTide);
        assert!(is_loaded(GravityModel::ITUGrace16));
    }
}

#[test]
fn parse_fortran_d_exponents() {
    // EGM2008 writes its C00 row as `1.0d0`; GGM05 uses D in the header.
    let txt = TINY_MODEL
        .replace(
            "earth_gravity_constant 3.986004415e14",
            "earth_gravity_constant 0.3986004415D+15",
        )
        .replace("gfc 0 0 1.0 0.0", "gfc 0 0 1.0d0 0.0d0");
    let g = Gravity::parse(&txt).unwrap();
    assert_eq!(g.gravity_constant, 3.986004415e14);
    assert_eq!(g.coeffs[(0, 0)], 1.0);
    assert!(Gravity::parse(&TINY_MODEL.replace("gfc 0 0 1.0 0.0", "gfc 0 0 abc 0.0")).is_err());
}

#[test]
fn parse_icgem2_time_variable_rows() {
    // `gfct` is the static part (read); trnd/asin/acos describe the
    // time variation (skipped); anything else is an error.
    let txt = format!(
        "{TINY_MODEL}gfct 3 0 9.5e-7 0.0 0.0 0.0 20050101.0000\n\
             trnd 3 0 1.0e-11 0.0 0.0 0.0\n\
             asin 3 0 2.0e-11 0.0 0.0 0.0 1.0\n\
             acos 3 0 3.0e-11 0.0 0.0 0.0 1.0\n\n"
    );
    let g = Gravity::parse(&txt).unwrap();
    let g0 = Gravity::parse(TINY_MODEL).unwrap();
    assert!(g.coeffs[(3, 0)] != 0.0, "gfct row read as a coefficient");
    assert_eq!(g.coeffs[(2, 0)], g0.coeffs[(2, 0)], "static rows untouched");
    let bad = format!("{TINY_MODEL}bogus 3 0 1.0 0.0\n");
    assert!(matches!(Gravity::parse(&bad), Err(Error::InvalidLine(_))));
}

#[test]
fn from_bytes_tolerates_latin1_header() {
    // EIGEN-6C4's header carries a Latin-1 author name; only the ASCII
    // keywords matter.
    let mut bytes = b"modelname t\xe9st\n".to_vec();
    bytes.extend_from_slice(TINY_MODEL.as_bytes());
    assert!(Gravity::from_bytes(&bytes).is_ok());
}

#[test]
fn egm2008_agrees_with_egm96_at_low_degree() {
    // The two NGA models agree at the 1e-9 level in the low-degree
    // coefficients; at 400 km the degree-20 accelerations differ by
    // well under 1e-6 relative.
    let coord = ITRFCoord::from_geodetic_deg(35.0, -100.0, 400.0e3);
    let a96 = egm96().accel(&coord.itrf, 20, 20);
    let a08 = egm2008().accel(&coord.itrf, 20, 20);
    let rel = (a96 - a08).norm() / a96.norm();
    assert!(rel < 1.0e-6, "EGM96 vs EGM2008 relative difference {rel:e}");
    assert!(rel > 0.0, "the two models are not identical");
    assert_eq!(egm2008().name, "EGM2008");
    assert_eq!(GravityModel::EGM2008.to_string(), "EGM2008");
}

/// Textbook reference for the tests below: the potential
/// V = μ/r Σₙ (R/r)ⁿ Σₘ Pₙₘ(sin φ)(Cₙₘ cos mλ + Sₙₘ sin mλ) with
/// *unnormalised* Pₙₘ from the forward-column recursion and the stored
/// (de-normalised) coefficients, differentiated by central differences.
/// It shares nothing with the Cunningham V/W recursion the evaluator uses.
fn reference_accel(g: &Gravity, pos: &Vector3, nmin: usize, nmax: usize, mmax: usize) -> Vector3 {
    let potential = |p: &Vector3| -> f64 {
        let r = p.norm();
        let t = p[2] / r;
        let u = (p[0] * p[0] + p[1] * p[1]).sqrt() / r;
        let lam = p[1].atan2(p[0]);
        let dim = nmax + 1;
        let mut pnm = vec![0.0_f64; dim * dim];
        pnm[0] = 1.0;
        for m in 1..=nmax {
            pnm[m * dim + m] = (2 * m - 1) as f64 * u * pnm[(m - 1) * dim + (m - 1)];
        }
        for m in 0..nmax {
            pnm[(m + 1) * dim + m] = (2 * m + 1) as f64 * t * pnm[m * dim + m];
            for n in (m + 2)..=nmax {
                pnm[n * dim + m] = ((2 * n - 1) as f64 * t * pnm[(n - 1) * dim + m]
                    - (n + m - 1) as f64 * pnm[(n - 2) * dim + m])
                    / (n - m) as f64;
            }
        }
        let mut v = 0.0;
        for n in nmin..=nmax {
            let mut sum = 0.0;
            for m in 0..=n.min(mmax) {
                let c = g.coeffs[(n, m)];
                let s = if m > 0 { g.coeffs[(m - 1, n)] } else { 0.0 };
                let ml = m as f64 * lam;
                sum += pnm[n * dim + m] * (c * ml.cos() + s * ml.sin());
            }
            v += (g.radius / r).powi(n as i32) * sum;
        }
        g.gravity_constant / r * v
    };
    let h = 1.0;
    let mut a = Vector3::zeros();
    for i in 0..3 {
        let mut pp = *pos;
        pp[i] += h;
        let mut pm = *pos;
        pm[i] -= h;
        a[i] = (potential(&pp) - potential(&pm)) / (2.0 * h);
    }
    a
}

#[test]
fn embedded_models_hold_degree_70() {
    // The compiled-in files hold every coefficient up to MAX_GRAVITY_DEGREE
    // (EGM96/EGM2008 truncated to it, JGM2/JGM3 natively degree 70).
    for g in [egm96(), egm2008(), jgm2(), jgm3()] {
        let n = MAX_GRAVITY_DEGREE as usize;
        assert!(
            g.coeffs.nrows() > n,
            "{}: {} rows",
            g.name,
            g.coeffs.nrows()
        );
        assert!(g.coeffs[(n, 0)] != 0.0, "{}: C(70,0) missing", g.name);
        assert!(g.coeffs[(n, n)] != 0.0, "{}: C(70,70) missing", g.name);
        assert!(g.coeffs[(n - 1, n)] != 0.0, "{}: S(70,70) missing", g.name);
    }
}

#[test]
fn degree_70_matches_reference_potential() {
    // Degrees 41–70 were never exercised before the cap was raised (0.23);
    // check the full field, the new band alone and an order truncation
    // against the finite-difference reference at LEO, near the pole and
    // at GEO. The finite-difference floor is ~1e-9 relative.
    let pts = [
        ITRFCoord::from_geodetic_deg(35.0, -100.0, 400.0e3).itrf,
        ITRFCoord::from_geodetic_deg(89.0, 20.0, 400.0e3).itrf,
        ITRFCoord::from_geodetic_deg(0.0, 137.0, 400.0e3).itrf,
        ITRFCoord::from_geodetic_deg(-60.0, 45.0, 800.0e3).itrf,
    ];
    for g in [egm96(), egm2008(), jgm3()] {
        for pos in &pts {
            let a70 = g.accel(pos, 70, 70);
            let full = reference_accel(g, pos, 0, 70, 70);
            let rel = (a70 - full).norm() / full.norm();
            assert!(rel < 1.0e-7, "{} full field rel err {rel:e}", g.name);

            // Degrees 41–70 alone: a linear difference on both sides.
            let band = a70 - g.accel(pos, 40, 40);
            let band_ref = reference_accel(g, pos, 41, 70, 70);
            let rel = (band - band_ref).norm() / band_ref.norm();
            assert!(rel < 1.0e-6, "{} band 41–70 rel err {rel:e}", g.name);
            // ...and it is a real signal, not zeros from a short table.
            assert!(
                band_ref.norm() > 1.0e-7 && band_ref.norm() < 1.0e-4,
                "{} band 41–70 magnitude {:e}",
                g.name,
                band_ref.norm()
            );

            let a70o30 = g.accel(pos, 70, 30);
            let o30 = reference_accel(g, pos, 0, 70, 30);
            let rel = (a70o30 - o30).norm() / o30.norm();
            assert!(
                rel < 1.0e-7,
                "{} degree 70 / order 30 rel err {rel:e}",
                g.name
            );

            let (a2, p2) = g.accel_and_partials(pos, 70, 70);
            assert_eq!(a2, a70);
            assert!(p2.as_slice().iter().all(|v| v.is_finite()));
        }
    }
    // GEO: the band is ~1e-40 m/s²; only the full field is meaningful.
    let geo = numeris::vector![42164.0e3 * 0.985, 42164.0e3 * 0.174, 0.0];
    let full = reference_accel(egm2008(), &geo, 0, 70, 70);
    let rel = (egm2008().accel(&geo, 70, 70) - full).norm() / full.norm();
    assert!(rel < 1.0e-7, "GEO rel err {rel:e}");
}

#[test]
fn test_parse_rejects_order_above_degree() {
    // m > n would index outside the triangular coefficient layout
    // (panic for large m, silent aliasing for moderate m)
    let bad = format!("{}gfc 2 3 1.0 1.0\n", TINY_MODEL);
    assert!(matches!(Gravity::parse(&bad), Err(Error::InvalidLine(_))));
    // A large m used to panic on the flat matrix index
    let bad = format!("{}gfc 2 100 1.0 1.0\n", TINY_MODEL);
    assert!(Gravity::parse(&bad).is_err());
}

#[test]
fn test_custom_model_degree_clamped() {
    // Requesting a degree beyond a custom low-degree model's table used
    // to index past the table (panic) or silently read S as C. It must
    // clamp to the stored degree instead.
    let g = Gravity::parse(TINY_MODEL).unwrap();
    let pos = numeris::vector![7000.0e3, 1000.0e3, 3000.0e3];
    let a_clamped = g.accel(&pos, 16, 16);
    let a_max = g.accel(&pos, 4, 4);
    assert_relative_eq!(a_clamped.norm(), a_max.norm(), max_relative = 1.0e-12);
    let (a2, p2) = g.accel_and_partials(&pos, 16, 16);
    assert!(a2.norm().is_finite());
    assert!(p2.as_slice().iter().all(|v| v.is_finite()));
    // Degree 0 no longer falls into the top dispatch arm
    let a0 = g.accel(&pos, 0, 0);
    assert!(a0.norm().is_finite());
}

#[test]
fn test_gravity_order_1() {
    // Order 1 = point mass: accel should be μ/r², radially inward
    let r = 7000.0e3; // 7000 km
    let pos = numeris::vector![r, 0.0, 0.0];
    let accel = jgm3().accel(&pos, 1, 1);
    let expected_mag = crate::consts::MU_EARTH / (r * r);
    assert_relative_eq!(accel.norm(), expected_mag, max_relative = 1.0e-6);
    // Should point radially inward (negative x)
    assert!(accel[0] < 0.0);
    assert!(accel[1].abs() < 1.0e-10);
    assert!(accel[2].abs() < 1.0e-10);
}

#[test]
fn test_gravity_models_agree_order1() {
    // At order 1 (point mass), all models should agree closely
    let pos = numeris::vector![7000.0e3, 1000.0e3, 3000.0e3];
    let a_jgm3 = jgm3().accel(&pos, 1, 1);
    let a_jgm2 = jgm2().accel(&pos, 1, 1);
    let a_egm96 = egm96().accel(&pos, 1, 1);
    let a_grace = itu_grace16().accel(&pos, 1, 1);
    // All should be very close (small differences due to different GM values)
    assert!((a_jgm3 - a_jgm2).norm() < 1.0e-6 * a_jgm3.norm().max(a_jgm2.norm()));
    assert!((a_jgm3 - a_egm96).norm() < 1.0e-6 * a_jgm3.norm().max(a_egm96.norm()));
    assert!((a_jgm3 - a_grace).norm() < 1.0e-6 * a_jgm3.norm().max(a_grace.norm()));
}

#[test]
fn test_gravity_increases_with_order() {
    // Off-equator point: higher-order (J2 effect) should differ from order 1
    let coord = ITRFCoord::from_geodetic_deg(60.0, 30.0, 300.0e3);
    let a1 = jgm3().accel(&coord.itrf, 1, 1);
    let a16 = jgm3().accel(&coord.itrf, 16, 16);
    // They should differ (J2 effect is ~1e-3 relative)
    let diff = (a16 - a1).norm() / a1.norm();
    assert!(
        diff > 1.0e-4,
        "Order 16 vs 1 relative difference is {}, expected > 1e-4",
        diff
    );
}

#[test]
fn test_gravity2() {
    // Lexington, ma
    let latitude: f64 = 42.4473;
    let longitude: f64 = -71.2272;
    let altitude: f64 = 0.0;
    let coord = ITRFCoord::from_geodetic_deg(latitude, longitude, altitude);
    let gaccel: Vector3 = jgm3().accel(&coord.itrf, 6, 6);
    let gaccel_truth =
        numeris::vector![-2.3360599811572618, 6.8730769266931615, -6.616497962860285];
    assert!((gaccel - gaccel_truth).norm() < 1.0e-6 * gaccel.norm().max(gaccel_truth.norm()));
}

#[test]
fn test_gravity() {
    // Lexington, ma
    let latitude: f64 = 42.4473;
    let longitude: f64 = -71.2272;
    let altitude: f64 = 0.0;

    // reference gravity computations, using
    // JGM3 model, with 16 terms, found at:
    // http://icgem.gfz-potsdam.de/calcstat/
    // Outputs from above web page below:
    let reference_gravitation: f64 = 9.822206169031;
    // "gravity" includes centrifugal force, "gravitation" does not
    let reference_gravity: f64 = 9.803696372738;
    // Gravity deflections from normal along east-west and north-south
    // direction, in arcseconds
    let reference_ew_deflection_asec: f64 = -1.283542043355E+00;
    let reference_ns_deflection_asec: f64 = -1.311709802440E+00;

    let g = Gravity::from_file("JGM3.gfc").unwrap();
    let coord = ITRFCoord::from_geodetic_deg(latitude, longitude, altitude);
    let gravitation: Vector3 = g.accel(&coord.itrf, 16, 16);
    let centrifugal: Vector3 =
        numeris::vector![coord.itrf[0], coord.itrf[1], 0.0] * OMEGA_EARTH * OMEGA_EARTH;
    let gravity = gravitation + centrifugal;

    // Check gravitation matches the reference value
    // from http://icgem.gfz-potsdam.de/calcstat/
    assert!(f64::abs(gravitation.norm() / reference_gravitation - 1.0) < 1.0E-9);
    // Check that gravity matches reference value
    assert!(f64::abs(gravity.norm() / reference_gravity - 1.0) < 1.0E-9);

    // Rotate to ENU coordinate frame
    let g_enu: Vector3 = coord.q_enu2itrf().conjugate() * gravity;

    // Compute East/West and North/South deflections, in arcsec
    let ew_deflection: f64 = (-f64::atan2(g_enu[0], -g_enu[2])).to_degrees() * 3600.0;
    let ns_deflection: f64 = (-f64::atan2(g_enu[1], -g_enu[2])).to_degrees() * 3600.0;

    // Compare with reference values
    assert_relative_eq!(
        ew_deflection,
        reference_ew_deflection_asec,
        max_relative = 1.0e-5
    );
    assert_relative_eq!(
        ns_deflection,
        reference_ns_deflection_asec,
        max_relative = 1.0e-5
    );
}

#[test]
fn test_partials() {
    use rand::random;
    let g = Gravity::from_file("JGM3.gfc").unwrap();

    for _idx in 0..100 {
        // Generate a random coordinate
        let latitude = random::<f64>() * 360.0;
        let longitude = random::<f64>().mul_add(180.0, -90.0);
        let altitude = random::<f64>().mul_add(100.0, 500.0);
        let coord = ITRFCoord::from_geodetic_deg(latitude, longitude, altitude);

        // generate a random shift
        let dpos = numeris::vector![
            random::<f64>() * 100.0,
            random::<f64>() * 100.0,
            random::<f64>() * 100.0,
        ];

        // get acceleration and partials at coordinate
        let (accel1, partials) = g.accel_and_partials(&coord.itrf, 6, 6);

        // apply (small) random shift
        let v2 = coord.itrf + dpos;

        // get gravity accelaration at new coordinate
        let accel2 = g.accel(&v2, 6, 6);

        // Get what would be expected from partial derivative
        let accel3 = accel1 + partials * dpos;

        // show that they are approximately equal
        assert!((accel2 - accel3).norm() < 1.0e-4 * accel2.norm().max(accel3.norm()));
    }
}

#[test]
fn test_zonal_only_differs_from_full() {
    // order=0 means zonal harmonics only (m=0 terms).
    // This should give a different result than order=degree for
    // a position that is off the polar axis.
    let coord = ITRFCoord::from_geodetic_deg(45.0, 30.0, 400.0e3);
    let a_full = jgm3().accel(&coord.itrf, 8, 8);
    let a_zonal = jgm3().accel(&coord.itrf, 8, 0);

    // They must differ (tesseral terms are non-zero off-axis)
    let diff = (a_full - a_zonal).norm();
    assert!(
        diff > 1.0e-6,
        "Zonal-only and full gravity should differ, got diff = {:e}",
        diff
    );

    // But both should be reasonable gravity magnitudes
    assert!(a_full.norm() > 5.0);
    assert!(a_zonal.norm() > 5.0);
}

#[test]
fn test_order_less_than_degree() {
    // Verify that order < degree gives intermediate results
    let coord = ITRFCoord::from_geodetic_deg(45.0, 30.0, 400.0e3);
    let a_order0 = jgm3().accel(&coord.itrf, 8, 0);
    let a_order4 = jgm3().accel(&coord.itrf, 8, 4);
    let a_order8 = jgm3().accel(&coord.itrf, 8, 8);

    // All three should be distinct
    let diff_04 = (a_order4 - a_order0).norm();
    let diff_48 = (a_order8 - a_order4).norm();
    let diff_08 = (a_order8 - a_order0).norm();
    assert!(
        diff_04 > 1.0e-7,
        "order=4 and order=0 should differ, diff = {:e}",
        diff_04
    );
    assert!(
        diff_48 > 1.0e-7,
        "order=8 and order=4 should differ, diff = {:e}",
        diff_48
    );
    assert!(
        diff_08 > 1.0e-7,
        "order=8 and order=0 should differ, diff = {:e}",
        diff_08
    );
}

#[test]
fn test_order_equals_degree_matches_legacy() {
    // When order == degree, results should be identical to the old behavior
    // (which implicitly set order = degree).
    // We verify this by comparing degree=6,order=6 against the known truth value.
    let latitude: f64 = 42.4473;
    let longitude: f64 = -71.2272;
    let coord = ITRFCoord::from_geodetic_deg(latitude, longitude, 0.0);
    let gaccel = jgm3().accel(&coord.itrf, 6, 6);
    let gaccel_truth =
        numeris::vector![-2.3360599811572618, 6.8730769266931615, -6.616497962860285];
    assert!((gaccel - gaccel_truth).norm() < 1.0e-6 * gaccel.norm().max(gaccel_truth.norm()));
}

#[test]
fn test_partials_with_order_less_than_degree() {
    // Verify partials are consistent when order < degree
    let g = Gravity::from_file("JGM3.gfc").unwrap();
    let coord = ITRFCoord::from_geodetic_deg(45.0, 30.0, 400.0e3);
    let dpos = numeris::vector![50.0, -30.0, 80.0];

    // Use degree=6, order=2
    let (accel1, partials) = g.accel_and_partials(&coord.itrf, 6, 2);
    let v2 = coord.itrf + dpos;
    let accel2 = g.accel(&v2, 6, 2);
    let accel3 = accel1 + partials * dpos;

    assert!((accel2 - accel3).norm() < 1.0e-4 * accel2.norm().max(accel3.norm()));
}

/// Textbook column-major Cunningham reference implementation (Montenbruck & Gill
/// Eqs. 3.28–3.33 and 7.65–7.69), using the unpacked coefficients
/// and computing recurrence factors independently of the optimized paths.
fn cunningham_reference(
    g: &Gravity,
    pos: &Vector3,
    degree: usize,
    order: usize,
) -> (Vector3, Matrix3) {
    let max_deg = g
        .coeffs
        .nrows()
        .saturating_sub(1)
        .min(MAX_GRAVITY_DEGREE as usize);
    let n_max = degree.clamp(1, max_deg);
    let m_max = order.min(n_max);
    let dim = n_max + 4;

    let rsq = pos.norm_squared();
    let scale = g.radius / rsq;
    let xfac = pos[0] * scale;
    let yfac = pos[1] * scale;
    let zfac = pos[2] * scale;
    let rfac = g.radius * scale;

    let mut v = vec![0.0_f64; dim * dim];
    let mut w = vec![0.0_f64; dim * dim];
    let idx = |n: usize, m: usize| m * dim + n;

    v[idx(0, 0)] = g.radius / rsq.sqrt();
    w[idx(0, 0)] = 0.0;
    for m in 0..dim {
        if m > 0 {
            let d = (2 * m - 1) as f64;
            let vm1 = v[idx(m - 1, m - 1)];
            let wm1 = w[idx(m - 1, m - 1)];
            v[idx(m, m)] = d * (xfac * vm1 - yfac * wm1);
            w[idx(m, m)] = d * (xfac * wm1 + yfac * vm1);
        }
        if m + 1 >= dim {
            continue;
        }
        let d = (2 * m + 1) as f64 * zfac;
        v[idx(m + 1, m)] = d * v[idx(m, m)];
        w[idx(m + 1, m)] = d * w[idx(m, m)];
        for n in (m + 2)..dim {
            let d1 = (2 * n - 1) as f64 / (n - m) as f64 * zfac;
            let d2 = (n + m - 1) as f64 / (n - m) as f64 * rfac;
            v[idx(n, m)] = d1 * v[idx(n - 1, m)] - d2 * v[idx(n - 2, m)];
            w[idx(n, m)] = d1 * w[idx(n - 1, m)] - d2 * w[idx(n - 2, m)];
        }
    }

    let mut ax = 0.0;
    let mut ay = 0.0;
    let mut az = 0.0;
    let mut daxdx = 0.0;
    let mut daxdy = 0.0;
    let mut daxdz = 0.0;
    let mut daydz = 0.0;
    let mut dazdz = 0.0;

    for n in 0..=n_max {
        let cnm = g.coeffs[(n, 0)];
        ax -= cnm * v[idx(n + 1, 1)];
        ay -= cnm * w[idx(n + 1, 1)];
        az -= (n + 1) as f64 * cnm * v[idx(n + 1, 0)];

        let np2 = n + 2;
        let fnp1 = (n + 1) as f64;
        let fnp21 = ((n + 2) * (n + 1)) as f64;
        let vnp2m = v[idx(np2, 0)];
        daxdx += 0.5 * cnm * (-fnp21 * vnp2m + v[idx(np2, 2)]);
        daxdy += 0.5 * cnm * w[idx(np2, 2)];
        daxdz += fnp1 * cnm * v[idx(np2, 1)];
        daydz += fnp1 * cnm * w[idx(np2, 1)];
        dazdz += fnp21 * cnm * vnp2m;
    }

    for m in 1..=m_max {
        for n in m..=n_max {
            let cnm = g.coeffs[(n, m)];
            let snm = g.coeffs[(m - 1, n)];
            let f1 = (n - m + 1) as f64;
            let f21 = (f1 + 1.0) * f1;
            let f31 = (f1 + 2.0) * f21;

            ax += 0.5
                * (f21 * (cnm * v[idx(n + 1, m - 1)] + snm * w[idx(n + 1, m - 1)])
                    - (cnm * v[idx(n + 1, m + 1)] + snm * w[idx(n + 1, m + 1)]));
            ay += 0.5
                * (f21 * (-cnm * w[idx(n + 1, m - 1)] + snm * v[idx(n + 1, m - 1)])
                    + (-cnm * w[idx(n + 1, m + 1)] + snm * v[idx(n + 1, m + 1)]));
            az -= f1 * (cnm * v[idx(n + 1, m)] + snm * w[idx(n + 1, m)]);

            let np2 = n + 2;
            let vnp2mm1 = v[idx(np2, m - 1)];
            let wnp2mm1 = w[idx(np2, m - 1)];
            let vnp2m = v[idx(np2, m)];
            let wnp2m = w[idx(np2, m)];
            let vnp2mp1 = v[idx(np2, m + 1)];
            let wnp2mp1 = w[idx(np2, m + 1)];
            let vnp2mp2 = v[idx(np2, m + 2)];
            let wnp2mp2 = w[idx(np2, m + 2)];

            if m == 1 {
                daxdx += 0.25
                    * (f21 * -(3.0 * cnm * vnp2m + snm * wnp2m) + (cnm * vnp2mp2 + snm * wnp2mp2));
                daxdy +=
                    0.25 * (f21 * -(cnm * wnp2m + snm * vnp2m) + (cnm * wnp2mp2 - snm * vnp2mp2));
            } else {
                let f41 = (f1 + 3.0) * f31;
                let vnp2mm2 = v[idx(np2, m - 2)];
                let wnp2mm2 = w[idx(np2, m - 2)];
                daxdx += 0.25
                    * (f41 * (cnm * vnp2mm2 + snm * wnp2mm2)
                        - 2.0 * f21 * (cnm * vnp2m + snm * wnp2m)
                        + (cnm * vnp2mp2 + snm * wnp2mp2));
                daxdy += 0.25
                    * (f41 * -(cnm * wnp2mm2 - snm * vnp2mm2) + (cnm * wnp2mp2 - snm * vnp2mp2));
            }
            daxdz += 0.5
                * (f1 * (cnm * vnp2mp1 + snm * wnp2mp1) - f31 * (cnm * vnp2mm1 + snm * wnp2mm1));
            daydz += 0.5
                * (f1 * (cnm * wnp2mp1 - snm * vnp2mp1) + f31 * (cnm * wnp2mm1 - snm * vnp2mm1));
            dazdz += f21 * (cnm * vnp2m + snm * wnp2m);
        }
    }

    let accel = numeris::vector![ax, ay, az] * g.gravity_constant / g.radius / g.radius;
    let daydy = -daxdx - dazdz;
    let partials = Matrix3::new([
        [daxdx, daxdy, daxdz],
        [daxdy, daydy, daydz],
        [daxdz, daydz, dazdz],
    ]) * g.gravity_constant
        / g.radius.powi(3);
    (accel, partials)
}

fn matrix3_rel_err(a: &Matrix3, b: &Matrix3) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in a.as_slice().iter().zip(b.as_slice().iter()) {
        num += (x - y) * (x - y);
        den += y * y;
    }
    (num / den.max(1e-300)).sqrt()
}

#[test]
fn parity_against_cunningham_reference_across_regimes_and_degrees() {
    let positions = [
        // North and South poles (x = y = 0; W vanishes)
        ("north_pole", numeris::vector![0.0, 0.0, 6800.0e3]),
        ("south_pole", numeris::vector![0.0, 0.0, -6800.0e3]),
        // Near-pole
        (
            "near_pole",
            ITRFCoord::from_geodetic_deg(89.95, 42.0, 450.0e3).itrf,
        ),
        // Equator (z = 0) at 0°, 90°, -135°
        ("equator_x", numeris::vector![6778.0e3, 0.0, 0.0]),
        ("equator_y", numeris::vector![0.0, 6778.0e3, 0.0]),
        ("equator_diag", numeris::vector![-4800.0e3, -4800.0e3, 0.0]),
        // General LEO, MEO (GPS), GEO, HEO
        (
            "leo",
            ITRFCoord::from_geodetic_deg(35.0, -100.0, 400.0e3).itrf,
        ),
        (
            "meo",
            ITRFCoord::from_geodetic_deg(-48.0, 127.0, 20200.0e3).itrf,
        ),
        (
            "geo",
            numeris::vector![42164.0e3 * 0.985, 42164.0e3 * 0.174, 15.0e3],
        ),
        ("heo", numeris::vector![-25000.0e3, 41000.0e3, -32000.0e3]),
    ];

    // Covers every small specialization (through 12 on Apple Silicon), the AVX2 dispatch threshold (6 -> 7),
    // SIMD tail lengths 0/1/2/3, zonal-only (order=0), m=1-only (order=1), m=2, and full deg 70.
    let deg_ord_cases = [
        (1, 0),
        (1, 1),
        (2, 0),
        (2, 2),
        (3, 1),
        (4, 0),
        (4, 2),
        (4, 4),
        (5, 5),
        (6, 3),
        (6, 6),
        (7, 7),
        (8, 8),
        (9, 9),
        (10, 10),
        (10, 6),
        (11, 11),
        (12, 12),
        (13, 13),
        (12, 5),
        (16, 16),
        (20, 10),
        (20, 20),
        (40, 40),
        (70, 0),
        (70, 1),
        (70, 2),
        (70, 5),
        (70, 6),
        (70, 30),
        (70, 70),
    ];

    for g in [egm2008(), egm96(), jgm3(), jgm2()] {
        for &(label, pos) in &positions {
            for &(deg, ord) in &deg_ord_cases {
                let (ref_a, ref_p) = cunningham_reference(g, &pos, deg, ord);

                let a = g.accel(&pos, deg, ord);
                let (ap, p) = g.accel_and_partials(&pos, deg, ord);

                // Portable scalar path checked directly alongside dispatched path.
                let a_scalar = g.accel_dispatch::<false>(&pos, deg, ord);
                let (ap_scalar, p_scalar) = g.accel_and_partials_dispatch::<false>(&pos, deg, ord);

                // The NEON path preserves the portable order of addition and
                // the fused multiply-add operands, including odd-length tails.
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                for (actual, expected) in [
                    (a.as_slice(), a_scalar.as_slice()),
                    (ap.as_slice(), ap_scalar.as_slice()),
                    (p.as_slice(), p_scalar.as_slice()),
                ] {
                    for (x, y) in actual.iter().zip(expected) {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "{} {label} ({deg},{ord}) NEON {x} vs scalar {y}",
                            g.name
                        );
                    }
                }

                let rel_a = (a - ref_a).norm() / ref_a.norm();
                let rel_ap = (ap - ref_a).norm() / ref_a.norm();
                let rel_p = matrix3_rel_err(&p, &ref_p);
                let rel_as = (a_scalar - ref_a).norm() / ref_a.norm();
                let rel_aps = (ap_scalar - ref_a).norm() / ref_a.norm();
                let rel_ps = matrix3_rel_err(&p_scalar, &ref_p);

                assert!(
                    rel_a < 1.0e-13,
                    "{} {label} ({deg},{ord}) accel rel err {rel_a:e}",
                    g.name
                );
                assert!(
                    rel_ap < 1.0e-13,
                    "{} {label} ({deg},{ord}) accel_and_partials.accel rel err {rel_ap:e}",
                    g.name
                );
                assert!(
                    rel_p < 1.0e-13,
                    "{} {label} ({deg},{ord}) partials rel err {rel_p:e}",
                    g.name
                );
                assert!(
                        rel_as < 1.0e-13 && rel_aps < 1.0e-13 && rel_ps < 1.0e-13,
                        "{} {label} ({deg},{ord}) scalar path rel err ({rel_as:e}, {rel_aps:e}, {rel_ps:e})",
                        g.name
                    );

                // Gravity gradient tensor must be symmetric and traceless (Laplace equation).
                let sym_err = matrix3_rel_err(&p, &p.transpose());
                assert!(
                    sym_err < 1.0e-14,
                    "{} {label} ({deg},{ord}) partials symmetry err {sym_err:e}",
                    g.name
                );
                let trace = (p[(0, 0)] + p[(1, 1)] + p[(2, 2)]).abs();
                let p_scale = p.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt();
                assert!(
                    trace / p_scale < 1.0e-14,
                    "{} {label} ({deg},{ord}) Laplacian trace/norm = {:e}",
                    g.name,
                    trace / p_scale
                );
            }
        }
    }
}

#[test]
fn partials_match_central_differences_high_degree() {
    let g = egm2008();
    let pts = [
        ITRFCoord::from_geodetic_deg(35.0, -100.0, 400.0e3).itrf,
        ITRFCoord::from_geodetic_deg(-60.0, 45.0, 800.0e3).itrf,
        numeris::vector![0.0, 0.0, 6900.0e3],
        numeris::vector![6778.0e3, 0.0, 0.0],
    ];
    let h = 1.0; // 1 meter central difference
    for pos in &pts {
        for &(deg, ord) in &[(4, 4), (16, 16), (40, 40), (70, 70), (70, 30)] {
            let (_a, p) = g.accel_and_partials(pos, deg, ord);
            let mut fd = Matrix3::zeros();
            for col in 0..3 {
                let mut pp = *pos;
                pp[col] += h;
                let mut pm = *pos;
                pm[col] -= h;
                let da = (g.accel(&pp, deg, ord) - g.accel(&pm, deg, ord)) / (2.0 * h);
                for row in 0..3 {
                    fd[(row, col)] = da[row];
                }
            }
            let rel = matrix3_rel_err(&p, &fd);
            assert!(
                rel < 1.0e-7,
                "central-diff partials mismatch at ({deg},{ord}): rel={rel:e}"
            );
        }
    }
}

#[test]
fn edge_clamping_degree_zero_above_max_and_order_above_degree() {
    let g = egm2008();
    let pos = ITRFCoord::from_geodetic_deg(28.5, -80.6, 500.0e3).itrf;

    // degree 0 clamps to 1
    assert_eq!(g.accel(&pos, 0, 0), g.accel(&pos, 1, 0));
    assert_eq!(
        g.accel_and_partials(&pos, 0, 0),
        g.accel_and_partials(&pos, 1, 0)
    );
    // degree above MAX_GRAVITY_DEGREE clamps to 70
    assert_eq!(g.accel(&pos, 120, 120), g.accel(&pos, 70, 70));
    assert_eq!(
        g.accel_and_partials(&pos, 120, 120),
        g.accel_and_partials(&pos, 70, 70)
    );
    // order above degree clamps to degree
    for deg in [1, 4, 6, 16, 40] {
        assert_eq!(g.accel(&pos, deg, deg + 10), g.accel(&pos, deg, deg));
        assert_eq!(
            g.accel_and_partials(&pos, deg, deg + 10),
            g.accel_and_partials(&pos, deg, deg)
        );
    }
}
