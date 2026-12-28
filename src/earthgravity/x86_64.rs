//! Runtime-dispatched FMA and AVX2 kernels.
//!
//! The caller checks the CPU features and clamps order <= degree <= degree_limit.
//! Packed row k has degree_limit - k + 1 elements. Each summation stops at
//! min(order, degree - k), so its coefficient loads stay in that row.
//! The Legendre rows include one extra order for acceleration or two for
//! partials. Their lengths never increase, and the first row is padded to
//! four lanes before any vector load. Rotation always overwrites the oldest
//! row after its last use.

#[cfg(test)]
mod benchmark;
mod ordered;

use super::{Gravity, Matrix3, Vector3, INV_K, MAX_COEFF_DIM};

/// Padded row length for 32-byte-aligned AVX2 Legendre ring buffers (`76 * 8 = 608`, divisible by 32).
const AVX2_RING_LEN: usize = (MAX_COEFF_DIM + 3) & !3;

#[repr(C, align(32))]
struct AlignedRows<const ROWS: usize>([[f64; AVX2_RING_LEN]; ROWS]);

impl Gravity {
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn accel_scalar_avx2_fma(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> Vector3 {
        self.accel_dispatch::<false>(pos, degree, max_order)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn accel_and_partials_scalar_avx2_fma(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        self.accel_and_partials_dispatch::<false>(pos, degree, max_order)
    }

    #[target_feature(enable = "fma")]
    pub(super) unsafe fn accel_fma(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> Vector3 {
        self.accel_dispatch::<false>(pos, degree, max_order)
    }

    #[target_feature(enable = "fma")]
    pub(super) unsafe fn accel_and_partials_fma(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        self.accel_and_partials_dispatch::<false>(pos, degree, max_order)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum256_pd(v: std::arch::x86_64::__m256d) -> f64 {
        use std::arch::x86_64::*;
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum2 = _mm_add_pd(lo, hi);
        let high64 = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_sd(sum2, high64))
    }

    /// Fill sub-diagonal `k = 1` for `m = 0..=m_lim` using 4-wide aligned AVX2.
    ///
    /// # Safety
    /// Caller must ensure `avx2` is enabled, all pointers are 32-byte aligned into
    /// `AVX2_RING_LEN`-element rows, and `v0`/`w0` are initialized through the 4-element
    /// block covering `m_lim`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn legendre_row1_avx2<const ORDERED: bool>(
        zfac: f64,
        m_lim: usize,
        v0: *const f64,
        w0: *const f64,
        v1: *mut f64,
        w1: *mut f64,
    ) {
        use std::arch::x86_64::*;
        let vstep = _mm256_set1_pd(8.0 * zfac);
        let mut vdz = _mm256_mul_pd(_mm256_setr_pd(1.0, 3.0, 5.0, 7.0), _mm256_set1_pd(zfac));
        let mut m = 0usize;
        while m <= m_lim {
            if ORDERED {
                let factors = _mm256_add_pd(
                    _mm256_setr_pd(1., 3., 5., 7.),
                    _mm256_set1_pd((2 * m) as f64),
                );
                vdz = _mm256_mul_pd(factors, _mm256_set1_pd(zfac));
            }
            let vv0 = _mm256_load_pd(v0.add(m));
            let vw0 = _mm256_load_pd(w0.add(m));
            _mm256_store_pd(v1.add(m), _mm256_mul_pd(vdz, vv0));
            _mm256_store_pd(w1.add(m), _mm256_mul_pd(vdz, vw0));
            vdz = _mm256_add_pd(vdz, vstep);
            m += 4;
        }
    }

    /// Fill sub-diagonal `k >= 2` for `m = 0..=m_lim` using 4-wide aligned AVX2+FMA.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` are enabled, `k < MAX_COEFF_DIM`,
    /// all pointers are 32-byte aligned into `AVX2_RING_LEN`-element rows, and
    /// `v_m2`/`w_m2`/`v_m1`/`w_m1` are initialized through the 4-element block covering `m_lim`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn legendre_row_k_avx2<const ORDERED: bool>(
        k: usize,
        zfac: f64,
        rfac: f64,
        m_lim: usize,
        v_m2: *const f64,
        w_m2: *const f64,
        v_m1: *const f64,
        w_m1: *const f64,
        v_cur: *mut f64,
        w_cur: *mut f64,
    ) {
        use std::arch::x86_64::*;
        let inv_k = *INV_K.get_unchecked(k);
        let zk = zfac * inv_k;
        let rk = rfac * inv_k;
        let two_k_m1 = (2 * k - 1) as f64;
        let k_m1 = (k - 1) as f64;

        let vbase = _mm256_setr_pd(0.0, 2.0, 4.0, 6.0);
        let mut vd = _mm256_mul_pd(
            _mm256_add_pd(vbase, _mm256_set1_pd(two_k_m1)),
            _mm256_set1_pd(zk),
        );
        let mut vd2 = _mm256_mul_pd(
            _mm256_add_pd(vbase, _mm256_set1_pd(k_m1)),
            _mm256_set1_pd(rk),
        );
        let vstep_z = _mm256_set1_pd(8.0 * zk);
        let vstep_r = _mm256_set1_pd(8.0 * rk);

        let mut m = 0usize;
        while m <= m_lim {
            if ORDERED {
                let twice_m = _mm256_add_pd(vbase, _mm256_set1_pd((2 * m) as f64));
                vd = _mm256_mul_pd(
                    _mm256_add_pd(twice_m, _mm256_set1_pd(two_k_m1)),
                    _mm256_set1_pd(zk),
                );
                vd2 = _mm256_mul_pd(
                    _mm256_add_pd(twice_m, _mm256_set1_pd(k_m1)),
                    _mm256_set1_pd(rk),
                );
            }
            let vm1 = _mm256_load_pd(v_m1.add(m));
            let vm2 = _mm256_load_pd(v_m2.add(m));
            let wm1 = _mm256_load_pd(w_m1.add(m));
            let wm2 = _mm256_load_pd(w_m2.add(m));

            let vres = _mm256_fmsub_pd(vd, vm1, _mm256_mul_pd(vd2, vm2));
            let wres = _mm256_fmsub_pd(vd, wm1, _mm256_mul_pd(vd2, wm2));
            _mm256_store_pd(v_cur.add(m), vres);
            _mm256_store_pd(w_cur.add(m), wres);

            vd = _mm256_add_pd(vd, vstep_z);
            vd2 = _mm256_add_pd(vd2, vstep_r);
            m += 4;
        }
    }

    /// Accumulate `m = m_start..=m_hi` acceleration terms for sub-diagonal `k` using AVX2+FMA.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn accel_m_range_avx2(
        m_start: usize,
        m_hi: usize,
        f1: f64,
        f21: f64,
        c_ptr: *const f64,
        s_ptr: *const f64,
        v0: *const f64,
        w0: *const f64,
        v1: *const f64,
        w1: *const f64,
        v2: *const f64,
        w2: *const f64,
        vax: &mut std::arch::x86_64::__m256d,
        vay: &mut std::arch::x86_64::__m256d,
        vaz: &mut std::arch::x86_64::__m256d,
        ax_m: &mut f64,
        ay_m: &mut f64,
        az: &mut f64,
    ) {
        use std::arch::x86_64::*;
        let mut m = m_start;
        if m + 3 <= m_hi {
            let mut s_cvm1 = _mm256_setzero_pd();
            let mut s_cvp1 = _mm256_setzero_pd();
            let mut s_svm1 = _mm256_setzero_pd();
            let mut s_svp1 = _mm256_setzero_pd();
            let mut s_cv0 = _mm256_setzero_pd();

            while m + 3 <= m_hi {
                let c = _mm256_loadu_pd(c_ptr.add(m));
                let s = _mm256_loadu_pd(s_ptr.add(m));

                let vm1 = _mm256_loadu_pd(v2.add(m - 1));
                let wm1 = _mm256_loadu_pd(w2.add(m - 1));
                let vm = _mm256_loadu_pd(v1.add(m));
                let wm = _mm256_loadu_pd(w1.add(m));
                let vp1 = _mm256_loadu_pd(v0.add(m + 1));
                let wp1 = _mm256_loadu_pd(w0.add(m + 1));

                s_cvm1 = _mm256_add_pd(s_cvm1, _mm256_fmadd_pd(c, vm1, _mm256_mul_pd(s, wm1)));
                s_cvp1 = _mm256_add_pd(s_cvp1, _mm256_fmadd_pd(c, vp1, _mm256_mul_pd(s, wp1)));
                s_svm1 = _mm256_add_pd(s_svm1, _mm256_fmsub_pd(s, vm1, _mm256_mul_pd(c, wm1)));
                s_svp1 = _mm256_add_pd(s_svp1, _mm256_fmsub_pd(s, vp1, _mm256_mul_pd(c, wp1)));
                s_cv0 = _mm256_add_pd(s_cv0, _mm256_fmadd_pd(c, vm, _mm256_mul_pd(s, wm)));

                m += 4;
            }

            let vf1 = _mm256_set1_pd(f1);
            let vf21 = _mm256_set1_pd(f21);
            *vax = _mm256_add_pd(*vax, _mm256_fmsub_pd(vf21, s_cvm1, s_cvp1));
            *vay = _mm256_add_pd(*vay, _mm256_fmadd_pd(vf21, s_svm1, s_svp1));
            *vaz = _mm256_fnmadd_pd(vf1, s_cv0, *vaz);
        }
        while m <= m_hi {
            let cnm = *c_ptr.add(m);
            let snm = *s_ptr.add(m);
            let vm1 = *v2.add(m - 1);
            let wm1 = *w2.add(m - 1);
            let vm = *v1.add(m);
            let wm = *w1.add(m);
            let vp1 = *v0.add(m + 1);
            let wp1 = *w0.add(m + 1);

            *ax_m += f21.mul_add(
                cnm.mul_add(vm1, snm * wm1),
                (-cnm).mul_add(vp1, -(snm * wp1)),
            );
            *ay_m += f21.mul_add(
                (-cnm).mul_add(wm1, snm * vm1),
                (-cnm).mul_add(wp1, snm * vp1),
            );
            *az -= f1 * cnm.mul_add(vm, snm * wm);
            m += 1;
        }
    }

    /// Accumulate `m = 2..=m_hi` partial-derivative terms for sub-diagonal `k` using two
    /// register-pressure-free AVX2+FMA passes (even-offset `r0/r2/r4` then odd-offset `r1/r3`).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn partials_m2_range_avx2(
        m_hi: usize,
        f1: f64,
        f21: f64,
        f31: f64,
        f41: f64,
        c_ptr: *const f64,
        s_ptr: *const f64,
        v0: *const f64,
        w0: *const f64,
        v1: *const f64,
        w1: *const f64,
        v2: *const f64,
        w2: *const f64,
        v3: *const f64,
        w3: *const f64,
        v4: *const f64,
        w4: *const f64,
        vdaxdx: &mut std::arch::x86_64::__m256d,
        vdaxdy: &mut std::arch::x86_64::__m256d,
        vdaxdz: &mut std::arch::x86_64::__m256d,
        vdaydz: &mut std::arch::x86_64::__m256d,
        vdazdz: &mut std::arch::x86_64::__m256d,
        daxdx_m: &mut f64,
        daxdy_m: &mut f64,
        daxdz_m: &mut f64,
        daydz_m: &mut f64,
        dazdz: &mut f64,
    ) {
        use std::arch::x86_64::*;
        let mut m = 2usize;
        if m + 3 <= m_hi {
            // Pass A: daxdx, daxdy, dazdz (rows r4[m-2], r2[m], r0[m+2]) — 5 accumulators, 0 spills.
            let mut s_cmm2 = _mm256_setzero_pd();
            let mut s_cm0 = _mm256_setzero_pd();
            let mut s_cmp2 = _mm256_setzero_pd();
            let mut s_smm2 = _mm256_setzero_pd();
            let mut s_smp2 = _mm256_setzero_pd();

            let mut m_a = m;
            while m_a + 3 <= m_hi {
                let c = _mm256_loadu_pd(c_ptr.add(m_a));
                let s = _mm256_loadu_pd(s_ptr.add(m_a));

                let vmm2 = _mm256_loadu_pd(v4.add(m_a - 2));
                let wmm2 = _mm256_loadu_pd(w4.add(m_a - 2));
                let vm = _mm256_loadu_pd(v2.add(m_a));
                let wm = _mm256_loadu_pd(w2.add(m_a));
                let vmp2 = _mm256_loadu_pd(v0.add(m_a + 2));
                let wmp2 = _mm256_loadu_pd(w0.add(m_a + 2));

                s_cmm2 = _mm256_add_pd(s_cmm2, _mm256_fmadd_pd(c, vmm2, _mm256_mul_pd(s, wmm2)));
                s_cm0 = _mm256_add_pd(s_cm0, _mm256_fmadd_pd(c, vm, _mm256_mul_pd(s, wm)));
                s_cmp2 = _mm256_add_pd(s_cmp2, _mm256_fmadd_pd(c, vmp2, _mm256_mul_pd(s, wmp2)));
                s_smm2 = _mm256_add_pd(s_smm2, _mm256_fmsub_pd(s, vmm2, _mm256_mul_pd(c, wmm2)));
                s_smp2 = _mm256_add_pd(s_smp2, _mm256_fmsub_pd(c, wmp2, _mm256_mul_pd(s, vmp2)));

                m_a += 4;
            }

            let vf21 = _mm256_set1_pd(f21);
            let vf41 = _mm256_set1_pd(f41);
            let daz_k = _mm256_mul_pd(vf21, s_cm0);
            *vdazdz = _mm256_add_pd(*vdazdz, daz_k);
            *vdaxdx = _mm256_add_pd(
                *vdaxdx,
                _mm256_fmadd_pd(
                    vf41,
                    s_cmm2,
                    _mm256_fnmadd_pd(_mm256_set1_pd(2.0), daz_k, s_cmp2),
                ),
            );
            *vdaxdy = _mm256_add_pd(*vdaxdy, _mm256_fmadd_pd(vf41, s_smm2, s_smp2));

            // Pass B: daxdz, daydz (rows r3[m-1], r1[m+1]) — 4 accumulators, 0 spills.
            let mut s_cmm1 = _mm256_setzero_pd();
            let mut s_cmp1 = _mm256_setzero_pd();
            let mut s_smm1 = _mm256_setzero_pd();
            let mut s_smp1 = _mm256_setzero_pd();

            let mut m_b = m;
            while m_b + 3 <= m_hi {
                let c = _mm256_loadu_pd(c_ptr.add(m_b));
                let s = _mm256_loadu_pd(s_ptr.add(m_b));

                let vmm1 = _mm256_loadu_pd(v3.add(m_b - 1));
                let wmm1 = _mm256_loadu_pd(w3.add(m_b - 1));
                let vmp1 = _mm256_loadu_pd(v1.add(m_b + 1));
                let wmp1 = _mm256_loadu_pd(w1.add(m_b + 1));

                s_cmm1 = _mm256_add_pd(s_cmm1, _mm256_fmadd_pd(c, vmm1, _mm256_mul_pd(s, wmm1)));
                s_cmp1 = _mm256_add_pd(s_cmp1, _mm256_fmadd_pd(c, vmp1, _mm256_mul_pd(s, wmp1)));
                s_smm1 = _mm256_add_pd(s_smm1, _mm256_fmsub_pd(c, wmm1, _mm256_mul_pd(s, vmm1)));
                s_smp1 = _mm256_add_pd(s_smp1, _mm256_fmsub_pd(c, wmp1, _mm256_mul_pd(s, vmp1)));

                m_b += 4;
            }

            let vf1 = _mm256_set1_pd(f1);
            let vf31 = _mm256_set1_pd(f31);
            *vdaxdz = _mm256_add_pd(
                *vdaxdz,
                _mm256_fmsub_pd(vf1, s_cmp1, _mm256_mul_pd(vf31, s_cmm1)),
            );
            *vdaydz = _mm256_add_pd(
                *vdaydz,
                _mm256_fmadd_pd(vf1, s_smp1, _mm256_mul_pd(vf31, s_smm1)),
            );

            m = m_a;
        }
        while m <= m_hi {
            let cnm = *c_ptr.add(m);
            let snm = *s_ptr.add(m);
            let vnp2mm2 = *v4.add(m - 2);
            let wnp2mm2 = *w4.add(m - 2);
            let vnp2mm1 = *v3.add(m - 1);
            let wnp2mm1 = *w3.add(m - 1);
            let vnp2m = *v2.add(m);
            let wnp2m = *w2.add(m);
            let vnp2mp1 = *v1.add(m + 1);
            let wnp2mp1 = *w1.add(m + 1);
            let vnp2mp2 = *v0.add(m + 2);
            let wnp2mp2 = *w0.add(m + 2);

            let cm_0 = cnm.mul_add(vnp2m, snm * wnp2m);
            let daz_term = f21 * cm_0;
            *dazdz += daz_term;

            *daxdx_m += f41.mul_add(
                cnm.mul_add(vnp2mm2, snm * wnp2mm2),
                2.0f64.mul_add(-daz_term, cnm.mul_add(vnp2mp2, snm * wnp2mp2)),
            );
            *daxdy_m += f41.mul_add(
                -cnm.mul_add(wnp2mm2, -(snm * vnp2mm2)),
                cnm.mul_add(wnp2mp2, -(snm * vnp2mp2)),
            );
            *daxdz_m += f1.mul_add(
                cnm.mul_add(vnp2mp1, snm * wnp2mp1),
                -(f31 * cnm.mul_add(vnp2mm1, snm * wnp2mm1)),
            );
            *daydz_m += f1.mul_add(
                cnm.mul_add(wnp2mp1, -(snm * vnp2mp1)),
                f31 * cnm.mul_add(wnp2mm1, -(snm * vnp2mm1)),
            );
            m += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn accel_avx2_fma<const ORDERED: bool>(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> Vector3 {
        use std::arch::x86_64::*;
        use std::mem::MaybeUninit;

        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = degree + 1;
        let m_lim = |r: usize| (max_order + 1).min(max_r - r);

        let mut v_ring = MaybeUninit::<AlignedRows<3>>::uninit();
        let mut w_ring = MaybeUninit::<AlignedRows<3>>::uninit();
        let vp = v_ring.as_mut_ptr() as *mut [f64; AVX2_RING_LEN];
        let wp = w_ring.as_mut_ptr() as *mut [f64; AVX2_RING_LEN];
        let row_v = |i: usize| vp.add(i).cast::<f64>();
        let row_w = |i: usize| wp.add(i).cast::<f64>();

        // Row 0 (diagonal k = 0)
        {
            let lim0 = m_lim(0);
            let mut vmm = self.radius / rsq.sqrt();
            let mut wmm = 0.0;
            let v0 = row_v(0);
            let w0 = row_w(0);
            *v0 = vmm;
            *w0 = wmm;
            for m in 1..=lim0 {
                let d = (2 * m - 1) as f64;
                let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
                let wn = d * xfac.mul_add(wmm, yfac * vmm);
                *v0.add(m) = vn;
                *w0.add(m) = wn;
                vmm = vn;
                wmm = wn;
            }
            let pad_end = (lim0 + 4) & !3;
            for m in (lim0 + 1)..pad_end {
                *v0.add(m) = 0.0;
                *w0.add(m) = 0.0;
            }
        }
        // Row 1 (k = 1)
        Self::legendre_row1_avx2::<ORDERED>(zfac, m_lim(1), row_v(0), row_w(0), row_v(1), row_w(1));
        // Row 2 (k = 2)
        Self::legendre_row_k_avx2::<ORDERED>(
            2,
            zfac,
            rfac,
            m_lim(2),
            row_v(0),
            row_w(0),
            row_v(1),
            row_w(1),
            row_v(2),
            row_w(2),
        );

        let (mut r0, mut r1, mut r2) = (0usize, 1usize, 2usize);
        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;
        let mut vax = _mm256_setzero_pd();
        let mut vay = _mm256_setzero_pd();
        let mut vaz = _mm256_setzero_pd();

        let c_base = self.c_diag.as_ptr();
        let s_base = self.s_diag.as_ptr();

        for k in 0..=degree {
            let off = *self.diag_offsets.get_unchecked(k);
            let c_ptr = c_base.add(off);
            let s_ptr = s_base.add(off);
            let m_hi = max_order.min(degree - k);

            let v0 = row_v(r0);
            let w0 = row_w(r0);
            let v1 = row_v(r1);
            let w1 = row_w(r1);

            let f1 = (k + 1) as f64;
            let c0 = *c_ptr;
            ax0 -= c0 * *v0.add(1);
            ay0 -= c0 * *w0.add(1);
            az -= f1 * c0 * *v1;

            if m_hi >= 1 {
                let f21 = ((k + 2) * (k + 1)) as f64;
                if ORDERED {
                    let [a, b, c, d, e] = ordered::sums::<true, false>(
                        m_hi,
                        (c_ptr.add(1), s_ptr.add(1)),
                        (row_v(r2), row_w(r2)),
                        (v0.add(2), w0.add(2)),
                        (v1.add(1), w1.add(1)),
                    );
                    ax_m += f21.mul_add(a, -b);
                    ay_m += f21.mul_add(c, d);
                    az -= f1 * e;
                } else {
                    Self::accel_m_range_avx2(
                        1,
                        m_hi,
                        f1,
                        f21,
                        c_ptr,
                        s_ptr,
                        v0,
                        w0,
                        v1,
                        w1,
                        row_v(r2),
                        row_w(r2),
                        &mut vax,
                        &mut vay,
                        &mut vaz,
                        &mut ax_m,
                        &mut ay_m,
                        &mut az,
                    );
                }
            }

            if k < degree {
                (r0, r1, r2) = (r1, r2, r0);
                let next_r = k + 3;
                if next_r <= max_r {
                    Self::legendre_row_k_avx2::<ORDERED>(
                        next_r,
                        zfac,
                        rfac,
                        m_lim(next_r),
                        row_v(r0),
                        row_w(r0),
                        row_v(r1),
                        row_w(r1),
                        row_v(r2),
                        row_w(r2),
                    );
                }
            }
        }

        if !ORDERED {
            ax_m += Self::hsum256_pd(vax);
            ay_m += Self::hsum256_pd(vay);
            az += Self::hsum256_pd(vaz);
        }
        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn accel_and_partials_avx2_fma<const ORDERED: bool>(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        use std::arch::x86_64::*;
        use std::mem::MaybeUninit;

        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = degree + 2;
        let m_lim = |r: usize| (max_order + 2).min(max_r - r);

        let mut v_ring = MaybeUninit::<AlignedRows<5>>::uninit();
        let mut w_ring = MaybeUninit::<AlignedRows<5>>::uninit();
        let vp = v_ring.as_mut_ptr() as *mut [f64; AVX2_RING_LEN];
        let wp = w_ring.as_mut_ptr() as *mut [f64; AVX2_RING_LEN];
        let row_v = |i: usize| vp.add(i).cast::<f64>();
        let row_w = |i: usize| wp.add(i).cast::<f64>();

        // Row 0 (diagonal k = 0)
        {
            let lim0 = m_lim(0);
            let mut vmm = self.radius / rsq.sqrt();
            let mut wmm = 0.0;
            let v0 = row_v(0);
            let w0 = row_w(0);
            *v0 = vmm;
            *w0 = wmm;
            for m in 1..=lim0 {
                let d = (2 * m - 1) as f64;
                let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
                let wn = d * xfac.mul_add(wmm, yfac * vmm);
                *v0.add(m) = vn;
                *w0.add(m) = wn;
                vmm = vn;
                wmm = wn;
            }
            let pad_end = (lim0 + 4) & !3;
            for m in (lim0 + 1)..pad_end {
                *v0.add(m) = 0.0;
                *w0.add(m) = 0.0;
            }
        }
        Self::legendre_row1_avx2::<ORDERED>(zfac, m_lim(1), row_v(0), row_w(0), row_v(1), row_w(1));
        let prefill_max = max_r.min(4);
        for r in 2..=prefill_max {
            Self::legendre_row_k_avx2::<ORDERED>(
                r,
                zfac,
                rfac,
                m_lim(r),
                row_v(r - 2),
                row_w(r - 2),
                row_v(r - 1),
                row_w(r - 1),
                row_v(r),
                row_w(r),
            );
        }

        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (0usize, 1usize, 2usize, 3usize, 4usize);
        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;
        let mut vax = _mm256_setzero_pd();
        let mut vay = _mm256_setzero_pd();
        let mut vaz = _mm256_setzero_pd();

        let mut daxdx0 = 0.0;
        let mut daxdy0 = 0.0;
        let mut daxdz0 = 0.0;
        let mut daydz0 = 0.0;
        let mut dazdz = 0.0;
        let mut daxdx_m = 0.0;
        let mut daxdy_m = 0.0;
        let mut daxdz_m = 0.0;
        let mut daydz_m = 0.0;
        let mut vdaxdx = _mm256_setzero_pd();
        let mut vdaxdy = _mm256_setzero_pd();
        let mut vdaxdz = _mm256_setzero_pd();
        let mut vdaydz = _mm256_setzero_pd();
        let mut vdazdz = _mm256_setzero_pd();

        let c_base = self.c_diag.as_ptr();
        let s_base = self.s_diag.as_ptr();

        for k in 0..=degree {
            let off = *self.diag_offsets.get_unchecked(k);
            let c_ptr = c_base.add(off);
            let s_ptr = s_base.add(off);
            let m_hi = max_order.min(degree - k);

            let v0 = row_v(r0);
            let w0 = row_w(r0);
            let v1 = row_v(r1);
            let w1 = row_w(r1);
            let v2 = row_v(r2);
            let w2 = row_w(r2);

            let f1 = (k + 1) as f64;
            let f21 = (f1 + 1.0) * f1;

            // m = 0 (accel + partials)
            let c0 = *c_ptr;
            ax0 -= c0 * *v0.add(1);
            ay0 -= c0 * *w0.add(1);
            az -= f1 * c0 * *v1;

            let v_np2_0 = *v2;
            daxdx0 += c0 * f21.mul_add(-v_np2_0, *v0.add(2));
            daxdy0 += c0 * *w0.add(2);
            daxdz0 += f1 * c0 * *v1.add(1);
            daydz0 += f1 * c0 * *w1.add(1);
            dazdz += f21 * c0 * v_np2_0;

            if m_hi >= 1 {
                let f31 = (f1 + 2.0) * f21;
                let v3 = row_v(r3);
                let w3 = row_w(r3);

                // Accel for m = 1..=m_hi
                if ORDERED {
                    let [a, b, c, d, e] = ordered::sums::<true, false>(
                        m_hi,
                        (c_ptr.add(1), s_ptr.add(1)),
                        (row_v(r2), row_w(r2)),
                        (v0.add(2), w0.add(2)),
                        (v1.add(1), w1.add(1)),
                    );
                    ax_m += f21.mul_add(a, -b);
                    ay_m += f21.mul_add(c, d);
                    az -= f1 * e;
                } else {
                    Self::accel_m_range_avx2(
                        1, m_hi, f1, f21, c_ptr, s_ptr, v0, w0, v1, w1, v2, w2, &mut vax, &mut vay,
                        &mut vaz, &mut ax_m, &mut ay_m, &mut az,
                    );
                }

                // Partials for m = 1
                {
                    let cnm = *c_ptr.add(1);
                    let snm = *s_ptr.add(1);
                    let vnp2mm1 = *v3;
                    let wnp2mm1 = *w3;
                    let vnp2m = *v2.add(1);
                    let wnp2m = *w2.add(1);
                    let vnp2mp1 = *v1.add(2);
                    let wnp2mp1 = *w1.add(2);
                    let vnp2mp2 = *v0.add(3);
                    let wnp2mp2 = *w0.add(3);

                    daxdx_m += f21.mul_add(
                        -(3.0 * cnm).mul_add(vnp2m, snm * wnp2m),
                        cnm.mul_add(vnp2mp2, snm * wnp2mp2),
                    );
                    daxdy_m += f21.mul_add(
                        -cnm.mul_add(wnp2m, snm * vnp2m),
                        cnm.mul_add(wnp2mp2, -(snm * vnp2mp2)),
                    );
                    daxdz_m += f1.mul_add(
                        cnm.mul_add(vnp2mp1, snm * wnp2mp1),
                        -(f31 * cnm.mul_add(vnp2mm1, snm * wnp2mm1)),
                    );
                    daydz_m += f1.mul_add(
                        cnm.mul_add(wnp2mp1, -(snm * vnp2mp1)),
                        f31 * cnm.mul_add(wnp2mm1, -(snm * vnp2mm1)),
                    );
                    dazdz += f21 * cnm.mul_add(vnp2m, snm * wnp2m);
                }

                // Partials for m = 2..=m_hi (4-wide AVX2+FMA)
                if m_hi >= 2 {
                    let f41 = (f1 + 3.0) * f31;
                    if ORDERED {
                        let coeff = (c_ptr.add(2), s_ptr.add(2));
                        let mid = (v2.add(2).cast_const(), w2.add(2).cast_const());
                        let [a, b, c, d, e] = ordered::sums::<true, true>(
                            m_hi - 1,
                            coeff,
                            (row_v(r4), row_w(r4)),
                            (v0.add(4), w0.add(4)),
                            mid,
                        );
                        let dz = f21 * e;
                        dazdz += dz;
                        daxdx_m += f41.mul_add(a, 2.0f64.mul_add(-dz, b));
                        daxdy_m += f41.mul_add(c, d);
                        let [a, b, c, d, _] = ordered::sums::<false, true>(
                            m_hi - 1,
                            coeff,
                            (v3.add(1), w3.add(1)),
                            (v1.add(3), w1.add(3)),
                            mid,
                        );
                        daxdz_m += f1.mul_add(b, -(f31 * a));
                        daydz_m += f1.mul_add(d, f31 * c);
                    } else {
                        Self::partials_m2_range_avx2(
                            m_hi,
                            f1,
                            f21,
                            f31,
                            f41,
                            c_ptr,
                            s_ptr,
                            v0,
                            w0,
                            v1,
                            w1,
                            v2,
                            w2,
                            v3,
                            w3,
                            row_v(r4),
                            row_w(r4),
                            &mut vdaxdx,
                            &mut vdaxdy,
                            &mut vdaxdz,
                            &mut vdaydz,
                            &mut vdazdz,
                            &mut daxdx_m,
                            &mut daxdy_m,
                            &mut daxdz_m,
                            &mut daydz_m,
                            &mut dazdz,
                        );
                    }
                }
            }

            if k < degree {
                (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r0);
                let next_r = k + 5;
                if next_r <= max_r {
                    Self::legendre_row_k_avx2::<ORDERED>(
                        next_r,
                        zfac,
                        rfac,
                        m_lim(next_r),
                        row_v(r2),
                        row_w(r2),
                        row_v(r3),
                        row_w(r3),
                        row_v(r4),
                        row_w(r4),
                    );
                }
            }
        }

        if !ORDERED {
            ax_m += Self::hsum256_pd(vax);
            ay_m += Self::hsum256_pd(vay);
            az += Self::hsum256_pd(vaz);

            daxdx_m += Self::hsum256_pd(vdaxdx);
            daxdy_m += Self::hsum256_pd(vdaxdy);
            daxdz_m += Self::hsum256_pd(vdaxdz);
            daydz_m += Self::hsum256_pd(vdaydz);
            dazdz += Self::hsum256_pd(vdazdz);
        }
        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        let accel =
            numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius;

        let daxdx = 0.5 * daxdx0 + 0.25 * daxdx_m;
        let daxdy = 0.5 * daxdy0 + 0.25 * daxdy_m;
        let daxdz = daxdz0 + 0.5 * daxdz_m;
        let daydz = daydz0 + 0.5 * daydz_m;
        let daydy = -daxdx - dazdz;
        let partials = Matrix3::new([
            [daxdx, daxdy, daxdz],
            [daxdy, daydy, daydz],
            [daxdz, daydz, dazdz],
        ]) * self.gravity_constant
            / self.radius.powi(3);

        (accel, partials)
    }
}
