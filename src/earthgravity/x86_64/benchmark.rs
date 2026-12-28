//! Native A/B trial. Both kernels use the same compiler, process and inputs.
use crate::earthgravity::egm2008;
use crate::Vector3;
use std::{hint::black_box, time::Instant};

fn timed<T>(f: &impl Fn(&Vector3) -> T, points: &[Vector3], n: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..n {
        for pos in points {
            black_box(f(black_box(pos)));
        }
    }
    start.elapsed().as_secs_f64() * 1e9 / (points.len() * n) as f64
}

fn compare<T>(
    label: &str,
    points: &[Vector3],
    n: usize,
    fast: impl Fn(&Vector3) -> T,
    ordered: impl Fn(&Vector3) -> T,
    portable: impl Fn(&Vector3) -> T,
) {
    let mut times = [[0.; 15]; 3];
    let fs: [&dyn Fn(&Vector3) -> T; 3] = [&fast, &ordered, &portable];
    for i in 0..18 {
        for j in 0..3 {
            let k = if i % 2 == 0 {
                (i + j) % 3
            } else {
                (i + 3 - j) % 3
            };
            let t = timed(&fs[k], points, n);
            if i >= 3 {
                times[k][i - 3] = t;
            }
        }
    }
    for t in &mut times {
        t.sort_by(f64::total_cmp);
    }
    let [a, b, c] = times.map(|t| t[7]);
    println!(
        "BENCH {label} {a:.2} {b:.2} {c:.2} overhead={:.1}% vs_portable={:.2}x",
        100. * (b / a - 1.),
        c / b
    );
}

#[test]
#[ignore = "manual benchmark requires native AVX2 and FMA"]
fn benchmark_ordered_avx2() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    let g = egm2008();
    let points = [
        [5e6, -3e6, 3.5e6],
        [6.778e6, 1e6, 2e6],
        [-4.8e6, -4.8e6, 0.],
        [2e7, -3.1e7, 8e6],
        [1e5, 2e5, 6.9e6],
    ]
    .map(Vector3::from_array);
    let mut count = 0;
    let mut changed = [0; 2];
    let mut worst = [0.0f64; 2];
    // SAFETY: both CPU features verified above. EGM2008 stores all degrees
    // through 70. The trial covers the runtime AVX2 dispatch range.
    unsafe {
        for d in 7..=70 {
            for m in 6..=d {
                for p in &points {
                    let a = g.accel_dispatch::<false>(p, d, m);
                    let (b, t) = g.accel_and_partials_dispatch::<false>(p, d, m);
                    let fast = g.accel_avx2_fma::<false>(p, d, m);
                    let (fb, ft) = g.accel_and_partials_avx2_fma::<false>(p, d, m);
                    let ordered = g.accel_avx2_fma::<true>(p, d, m);
                    let (ob, ot) = g.accel_and_partials_avx2_fma::<true>(p, d, m);
                    for (i, (x, y, z)) in [(fast, fb, ft), (ordered, ob, ot)].iter().enumerate() {
                        let diff = [
                            (x.as_slice(), a.as_slice()),
                            (y.as_slice(), b.as_slice()),
                            (z.as_slice(), t.as_slice()),
                        ]
                        .iter()
                        .any(|(v, w)| {
                            v.iter()
                                .zip(w.iter())
                                .any(|(u, v)| u.to_bits() != v.to_bits())
                        });
                        changed[i] += usize::from(diff);
                        worst[i] = worst[i]
                            .max((*x - a).norm() / a.norm())
                            .max((*y - b).norm() / b.norm())
                            .max((*z - t).norm_inf() / t.norm_inf());
                    }
                    count += 1;
                }
            }
        }
        println!("PARITY {count} cases, changed [current, ordered]={changed:?} max relative errors={worst:?}");
        for (d, m) in [
            (7, 7),
            (10, 10),
            (16, 16),
            (20, 20),
            (30, 30),
            (40, 40),
            (50, 50),
            (70, 70),
            (70, 30),
            (70, 10),
            (70, 6),
        ] {
            let n = 2_000_000 / (d * (m + 3));
            compare(
                &format!("accel {d}/{m}"),
                &points,
                n,
                |p| g.accel_avx2_fma::<false>(p, d, m),
                |p| g.accel_avx2_fma::<true>(p, d, m),
                |p| g.accel_scalar_avx2_fma(p, d, m),
            );
            compare(
                &format!("partials {d}/{m}"),
                &points,
                n,
                |p| g.accel_and_partials_avx2_fma::<false>(p, d, m),
                |p| g.accel_and_partials_avx2_fma::<true>(p, d, m),
                |p| g.accel_and_partials_scalar_avx2_fma(p, d, m),
            );
        }
    }
    assert_eq!(changed[1], 0);
}
