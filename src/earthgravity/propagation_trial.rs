//! Benchmark the public propagator, changing only the gravity kernel on this test thread.
use crate::{
    consts,
    mathtypes::{Matrix6, Matrix67, Vector6},
    orbitprop::{Integrator, SatPropertiesSimple},
    propagate, Duration, Instant, PropSettings,
};
use std::cell::Cell;

#[derive(Clone, Copy)]
pub(super) enum Kernel {
    Current,
    Ordered,
    Portable,
}
thread_local! {
    pub(super) static KERNEL: Cell<Kernel> = const { Cell::new(Kernel::Current) };
}

fn delta(a: &[f64], b: &[f64]) -> String {
    let norm = |i| {
        (i..i + 3usize)
            .map(|j: usize| (a[j] - b[j]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    format!("{:.7e}/{:.7e}", norm(0), norm(3))
}

#[test]
#[ignore = "requires native AVX2, FMA and satellite data"]
fn benchmark_avx2_propagation() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let t0 = Instant::from_rfc3339("2024-01-01T00:00:00Z").unwrap();
    let r = consts::WGS84_A + 500e3;
    let v = (consts::MU_EARTH / r).sqrt();
    let i = 51.6_f64.to_radians();
    let leo = Vector6::from_array([r, 0., 0., 0., v * i.cos(), v * i.sin()]);
    let sp = SatPropertiesSimple::new(0.02, 0.01);
    let mut stm = Matrix67::zeros();
    stm.set_block(0, 0, &leo);
    stm.set_block(0, 1, &Matrix6::eye());
    let mut s = PropSettings::default();
    s.precompute_terms(&t0, &(t0 + Duration::from_days(7.)))
        .unwrap();
    for (d, days) in [(16, 1), (40, 1), (70, 1), (16, 7), (40, 7), (70, 7)] {
        s.set_gravity(d, d).unwrap();
        let t1 = t0 + Duration::from_days(days as f64);
        KERNEL.set(Kernel::Portable);
        let mut reference = |integrator, tol| {
            s.integrator = integrator;
            s.abs_error = tol;
            s.rel_error = tol;
            propagate(&leo, &t0, &t1, &s, Some(&sp)).unwrap().state_end
        };
        let coarse = reference(Integrator::RKV98, 1e-13);
        let fine = reference(Integrator::RKV98, 1e-14);
        let check = reference(Integrator::RKV87, 1e-14);
        println!(
            "REF {d} {days} {} {}",
            delta(coarse.as_slice(), fine.as_slice()),
            delta(check.as_slice(), fine.as_slice())
        );
        s.integrator = Integrator::RKV98;
        for (tol, partials) in [(1e-8, false), (1e-8, true), (1e-12, false)] {
            s.abs_error = tol;
            s.rel_error = tol;
            let mut times: [Vec<f64>; 3] = Default::default();
            let mut states: [Vec<f64>; 3] = Default::default();
            let mut evals = [0; 3];
            // Warm each path, then use all six permutations to balance timing order.
            for (round, order) in [
                [0, 1, 2],
                [0, 1, 2],
                [2, 1, 0],
                [1, 2, 0],
                [0, 2, 1],
                [2, 0, 1],
                [1, 0, 2],
            ]
            .into_iter()
            .enumerate()
            {
                for k in order {
                    KERNEL.set([Kernel::Current, Kernel::Ordered, Kernel::Portable][k]);
                    macro_rules! run {
                        ($input:expr) => {{
                            let start = std::time::Instant::now();
                            let a = propagate($input, &t0, &t1, &s, Some(&sp)).unwrap();
                            let ms = start.elapsed().as_secs_f64() * 1000.;
                            let end = a.state_end.as_slice();
                            if round == 0 {
                                states[k] = end.to_vec();
                                evals[k] = a.num_eval;
                            } else {
                                assert_eq!(states[k], end);
                                times[k].push(ms);
                            }
                        }};
                    }
                    if partials {
                        run!(&stm)
                    } else {
                        run!(&leo)
                    }
                }
            }
            let ms = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[2] + t[3]) / 2.
            });
            let [a, b, c] = &states;
            assert!(b.iter().zip(c).all(|(x, y)| x.to_bits() == y.to_bits()));
            println!("ORBIT {d} {days} {tol:e} stm={partials} ms={ms:.3?} evals={evals:?} diff={} current={} ordered={} cross_current={} cross_ordered={}",delta(a,b),delta(a,fine.as_slice()),delta(b,fine.as_slice()),delta(a,check.as_slice()),delta(b,check.as_slice()));
        }
    }
    KERNEL.set(Kernel::Current);
}

// ESA OPSFIN, 2023 days 364-365. Freeze the day-one SP3 fit across all
// implementations. Rows: PRN, degree, GCRF state (SI), Cr*A/m, NTW (nm/s²).
#[test]
#[ignore = "manual GPS benchmark requires satellite data"]
fn benchmark_gps_kernels() {
    use crate::orbitprop::{ContinuousThrust, ThrustProfile};
    use crate::{mathtypes::Vector3, Frame, TimeScale};
    use std::io::Write;
    #[cfg(target_arch = "x86_64")]
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let start = Instant::from_datetime_with_scale(2023, 12, 30, 0, 0, 0., TimeScale::GPS).unwrap();
    let times: Vec<_> = (0..=576)
        .map(|i| start + Duration::from_seconds(f64::from(i) * 300.))
        .collect();
    let end = times[576];
    let mut settings = PropSettings::default();
    settings.precompute_terms(&start, &end).unwrap();
    let mut out = std::io::BufWriter::new(std::fs::File::create("gps-results.csv").unwrap());
    writeln!(out, "sat,degree,tol,kernel,ms,evals,index,x,y,z,vx,vy,vz").unwrap();
    for line in include_str!("gpsfits.txt").lines() {
        let mut fields = line.split_whitespace();
        let sat = fields.next().unwrap();
        let degree = fields.next().unwrap().parse().unwrap();
        let p: Vec<f64> = fields.map(|f| f.parse().unwrap()).collect();
        assert_eq!(p.len(), 10);
        let state = Vector6::from_array(p[..6].try_into().unwrap());
        let arc = ContinuousThrust::new(
            Vector3::from_array(p[7..].try_into().unwrap()) * 1e-9,
            Frame::NTW,
            start,
            times[288],
        )
        .unwrap();
        let satprops =
            SatPropertiesSimple::new(0., p[6]).with_thrust(ThrustProfile::new(vec![arc]));
        settings.set_gravity(degree, degree).unwrap();
        for tol in [1e-8, 1e-10, 1e-12, 1e-14] {
            settings.rel_error = tol;
            settings.abs_error = tol;
            let mut samples: [Vec<f64>; 3] = Default::default();
            let mut tracks: [Vec<Vector6>; 3] = Default::default();
            let mut evals = [0; 3];
            for (round, order) in [
                [0, 1, 2],
                [0, 1, 2],
                [2, 1, 0],
                [1, 2, 0],
                [0, 2, 1],
                [2, 0, 1],
                [1, 0, 2],
            ]
            .into_iter()
            .enumerate()
            {
                for k in order {
                    KERNEL.set([Kernel::Current, Kernel::Ordered, Kernel::Portable][k]);
                    let timer = std::time::Instant::now();
                    let result =
                        propagate(&state, &start, &end, &settings, Some(&satprops)).unwrap();
                    let ms = timer.elapsed().as_secs_f64() * 1000.;
                    if round == 0 {
                        tracks[k] = times.iter().map(|t| result.interp(t).unwrap()).collect();
                        evals[k] = result.num_eval;
                    } else {
                        samples[k].push(ms);
                        assert_eq!(evals[k], result.num_eval);
                    }
                }
            }
            let ms = samples.map(|mut t| {
                t.sort_by(f64::total_cmp);
                (t[2] + t[3]) / 2.
            });
            for (a, b) in tracks[1].iter().zip(&tracks[2]) {
                assert!(a
                    .as_slice()
                    .iter()
                    .zip(b.as_slice())
                    .all(|(x, y)| x.to_bits() == y.to_bits()));
            }
            for (k, name) in ["unordered", "ordered", "portable"].iter().enumerate() {
                for (i, state) in tracks[k].iter().enumerate() {
                    write!(
                        out,
                        "{sat},{degree},{tol:e},{name},{},{},{i}",
                        ms[k], evals[k]
                    )
                    .unwrap();
                    for x in state.as_slice() {
                        write!(out, ",{x}").unwrap();
                    }
                    writeln!(out).unwrap();
                }
            }
            println!("GPS {sat} {degree} {tol:e} {ms:.3?} {evals:?}");
        }
    }
    out.flush().unwrap();
    KERNEL.set(Kernel::Current);
}

// CNES POE-G. Fit only the first day, score the following seven days.
// The runner prepares both inputs before timing. Neither is checked in.
#[test]
#[ignore = "native AVX2/FMA and tools/jason3_reference.py required"]
fn benchmark_jason3_kernels() {
    use crate::TimeScale;
    use std::io::Write;
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let start = Instant::from_datetime_with_scale(2025, 5, 20, 0, 0, 41., TimeScale::GPS).unwrap();
    let epoch = |i: usize| start + Duration::from_seconds(60. * i as f64);
    let end = epoch(11519);
    let mut settings = PropSettings {
        use_spaceweather: false,
        require_eop_coverage: true,
        ..Default::default()
    };
    settings.precompute_terms(&start, &end).unwrap();
    let bytes = std::fs::read("jason3-gcrf.bin").unwrap();
    assert_eq!(bytes.len(), 10080 * 24);
    let reference: Vec<_> = bytes
        .chunks_exact(8)
        .map(|x| f64::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let mut out = std::fs::File::create("jason3-results.csv").unwrap();
    writeln!(
        out,
        "degree,tol,kernel,median_ms,evals,day1_m,day3_m,day7_m,max7_m,pair_rms_m"
    )
    .unwrap();
    let fits = std::fs::read_to_string("jason3-fits.txt").unwrap();
    assert_eq!(fits.lines().count(), 3);
    for line in fits.lines() {
        let mut fields = line.split_whitespace();
        let d: u16 = fields.next().unwrap().parse().unwrap();
        assert!([16, 40, 70].contains(&d));
        settings.set_gravity(d, d).unwrap();
        let p: Vec<f64> = fields.map(|x| x.parse().unwrap()).collect();
        assert_eq!(p.len(), 7);
        let x = Vector6::from_array(p[..6].try_into().unwrap());
        let sp = SatPropertiesSimple::new(0., p[6]);
        for tol in [1e-8, 1e-10, 1e-12, 1e-14] {
            settings.abs_error = tol;
            settings.rel_error = tol;
            let mut samples = [Vec::new(), Vec::new()];
            let mut tracks = [Vec::new(), Vec::new()];
            let mut evals = [0; 2];
            // Discard warm-up. Balance first/second place in each timed pair.
            for round in 0..=6 {
                for k in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                    KERNEL.set([Kernel::Current, Kernel::Ordered][k]);
                    let timer = std::time::Instant::now();
                    let r = propagate(&x, &start, &end, &settings, Some(&sp)).unwrap();
                    let ms = timer.elapsed().as_secs_f64() * 1000.;
                    if round == 0 {
                        evals[k] = r.num_eval;
                        for i in 1440..11520 {
                            tracks[k]
                                .extend_from_slice(&r.interp(&epoch(i)).unwrap().as_slice()[..3]);
                        }
                    } else {
                        assert_eq!(evals[k], r.num_eval);
                        samples[k].push(ms);
                    }
                }
            }
            let rms = |a: &[f64], b: &[f64], n: usize| {
                (a[..3 * n]
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    / n as f64)
                    .sqrt()
            };
            let pair = rms(&tracks[0], &tracks[1], 10080);
            for (k, name) in ["unordered", "ordered"].into_iter().enumerate() {
                samples[k].sort_by(f64::total_cmp);
                let ms = (samples[k][2] + samples[k][3]) / 2.;
                let score = |days: usize| rms(&tracks[k], &reference, 1440 * days);
                let max = tracks[k]
                    .chunks_exact(3)
                    .zip(reference.chunks_exact(3))
                    .map(|(a, b)| rms(a, b, 1))
                    .fold(0., f64::max);
                assert!(score(7).is_finite());
                let row = format!(
                    "{d},{tol:e},{name},{ms:.6},{},{:.8},{:.8},{:.8},{max:.8},{pair:.8}",
                    evals[k],
                    score(1),
                    score(3),
                    score(7)
                );
                println!("JASON3 {row} samples={:.3?}", samples[k]);
                writeln!(out, "{row}").unwrap();
            }
        }
    }
    KERNEL.set(Kernel::Current);
}
