//! Two adjacent orders per vector. Keep the same fused operations and add
//! the low lane first so that adaptive propagation sees the same rounding
//! as the portable evaluator.

use core::arch::aarch64::*;

#[inline(always)]
fn pair(x: &[f64; 2]) -> float64x2_t {
    // SAFETY: the module requires NEON and the array holds exactly two doubles.
    unsafe { vld1q_f64(x.as_ptr()) }
}

/// Accumulate complete pairs. The caller handles an odd last order.
#[inline(always)]
pub(super) fn pairs<const PARTIALS: bool>(
    c: &[f64],
    s: &[f64],
    (vm, wm): (&[f64], &[f64]),
    (vp, wp): (&[f64], &[f64]),
    mid: Option<(&[f64], &[f64])>,
) -> [f64; 5] {
    let mut out = [0.; 5];
    // SAFETY: this module is built only with AArch64 NEON enabled. Both
    // lane indices are in range and all slice accesses are bounds checked.
    unsafe {
        let add = |acc: &mut f64, x| {
            *acc += vgetq_lane_f64::<0>(x);
            *acc += vgetq_lane_f64::<1>(x);
        };
        for i in 0..c.len() / 2 {
            let load = |x: &[f64]| pair(&x.as_chunks::<2>().0[i]);
            let (c, s) = (load(c), load(s));
            let (vm, wm, vp, wp) = (load(vm), load(wm), load(vp), load(wp));
            let dot = |v, w| vfmaq_f64(vmulq_f64(s, w), c, v);
            let sw = |v, w| vfmaq_f64(vnegq_f64(vmulq_f64(c, w)), s, v);
            let cw = |v, w| vfmaq_f64(vnegq_f64(vmulq_f64(s, v)), c, w);
            add(&mut out[0], dot(vm, wm));
            add(&mut out[1], dot(vp, wp));
            add(
                &mut out[2],
                if mid.is_some() {
                    sw(vm, wm)
                } else {
                    cw(vm, wm)
                },
            );
            add(&mut out[3], if PARTIALS { cw(vp, wp) } else { sw(vp, wp) });
            if let Some((v, w)) = mid {
                add(&mut out[4], dot(load(v), load(w)));
            }
        }
    }
    out
}

/// The two input rows and output row have even capacity. The last pair
/// may write one extra lane beyond the requested order, never read as a
/// coefficient. Both input rows are initialized through the entire pair.
#[inline(always)]
pub(super) fn row<const R: usize, const B: usize>(
    v: &mut [[f64; B]; R],
    w: &mut [[f64; B]; R],
    [a, b, c]: [usize; 3],
    k: usize,
    lim: usize,
    zk: f64,
    rk: f64,
) {
    debug_assert!(lim < B && B.is_multiple_of(2));
    // SAFETY: NEON is enabled and as_chunks_mut provides two writable doubles.
    unsafe {
        let mut twice_m = pair(&[0., 2.]);
        let step = vdupq_n_f64(4.);
        let f = vdupq_n_f64((2 * k - 1) as f64);
        let g = vdupq_n_f64((k - 1) as f64);
        for i in 0..=lim / 2 {
            let d = vmulq_n_f64(vaddq_f64(twice_m, f), zk);
            let e = vmulq_n_f64(vaddq_f64(twice_m, g), -rk);
            let update = |r: &mut [[f64; B]; R]| {
                let x = pair(&r[a].as_chunks::<2>().0[i]);
                let y = pair(&r[b].as_chunks::<2>().0[i]);
                let z = vfmaq_f64(vmulq_f64(e, x), d, y);
                vst1q_f64(r[c].as_chunks_mut::<2>().0[i].as_mut_ptr(), z);
            };
            update(v);
            update(w);
            twice_m = vaddq_f64(twice_m, step);
        }
    }
}
