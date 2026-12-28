//! Ordered AVX2 experiment. Four independent products, added in increasing m.
use std::arch::x86_64::*;

type Row = (*const f64, *const f64);

/// The caller guarantees AVX2/FMA and n initialized doubles at each pointer
/// (the middle row is unused for the odd derivatives).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn sums<const MID: bool, const PARTIALS: bool>(
    n: usize,
    (c, s): Row,
    (vm, wm): Row,
    (vp, wp): Row,
    (v, w): Row,
) -> [f64; 5] {
    let mut sum = _mm256_setzero_pd();
    let mut center = 0.;
    let mut i = 0;
    while i + 4 <= n {
        let load = |p: *const f64| _mm256_loadu_pd(p.add(i));
        let (c, s) = (load(c), load(s));
        let (vm, wm, vp, wp) = (load(vm), load(wm), load(vp), load(wp));
        let dot = |v, w| _mm256_fmadd_pd(c, v, _mm256_mul_pd(s, w));
        let sw = |v, w| _mm256_fmsub_pd(s, v, _mm256_mul_pd(c, w));
        let cw = |v, w| _mm256_fmsub_pd(c, w, _mm256_mul_pd(s, v));
        let a = dot(vm, wm);
        let b = dot(vp, wp);
        let d = if MID { sw(vm, wm) } else { cw(vm, wm) };
        let e = if PARTIALS { cw(vp, wp) } else { sw(vp, wp) };
        // Transpose so each lane holds a distinct sum, never a partial reduction.
        let ab0 = _mm256_unpacklo_pd(a, b);
        let ab1 = _mm256_unpackhi_pd(a, b);
        let de0 = _mm256_unpacklo_pd(d, e);
        let de1 = _mm256_unpackhi_pd(d, e);
        sum = _mm256_add_pd(sum, _mm256_permute2f128_pd::<0x20>(ab0, de0));
        sum = _mm256_add_pd(sum, _mm256_permute2f128_pd::<0x20>(ab1, de1));
        sum = _mm256_add_pd(sum, _mm256_permute2f128_pd::<0x31>(ab0, de0));
        sum = _mm256_add_pd(sum, _mm256_permute2f128_pd::<0x31>(ab1, de1));
        if MID {
            let mut lane = [0.; 4];
            _mm256_storeu_pd(lane.as_mut_ptr(), dot(load(v), load(w)));
            for x in lane {
                center += x;
            }
        }
        i += 4;
    }
    let mut out = [0.; 5];
    _mm256_storeu_pd(out.as_mut_ptr(), sum);
    out[4] = center;
    for j in i..n {
        let (c, s) = (*c.add(j), *s.add(j));
        let (vm, wm, vp, wp) = (*vm.add(j), *wm.add(j), *vp.add(j), *wp.add(j));
        out[0] += c.mul_add(vm, s * wm);
        out[1] += c.mul_add(vp, s * wp);
        out[2] += if MID {
            s.mul_add(vm, -c * wm)
        } else {
            c.mul_add(wm, -s * vm)
        };
        out[3] += if PARTIALS {
            c.mul_add(wp, -s * vp)
        } else {
            s.mul_add(vp, -c * wp)
        };
        if MID {
            out[4] += c.mul_add(*v.add(j), s * *w.add(j));
        }
    }
    out
}
