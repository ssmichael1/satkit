//! Portable Cunningham recursion. Each row has constant k = n - m.
//! Acceleration needs three consecutive rows and its gradient needs five.

use super::{Gravity, Matrix3, Vector3, INV_K};

impl Gravity {
    /// Fill sub-diagonal `k = 0` (the diagonal `V_{m,m}, W_{m,m}`) for `m = 0..=m_lim`.
    #[inline(always)]
    fn legendre_diag(
        radius: f64,
        rsq: f64,
        xfac: f64,
        yfac: f64,
        m_lim: usize,
        v0: &mut [f64],
        w0: &mut [f64],
    ) {
        let mut vmm = radius / rsq.sqrt();
        let mut wmm = 0.0;
        v0[0] = vmm;
        w0[0] = wmm;
        for m in 1..=m_lim {
            let d = (2 * m - 1) as f64;
            let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
            let wn = d * xfac.mul_add(wmm, yfac * vmm);
            v0[m] = vn;
            w0[m] = wn;
            vmm = vn;
            wmm = wn;
        }
    }

    /// Fill sub-diagonal `k = 1` (`V_{m+1,m}, W_{m+1,m}`) for `m = 0..=m_lim` (scalar).
    #[inline(always)]
    fn legendre_row1_scalar(
        zfac: f64,
        m_lim: usize,
        v0: &[f64],
        w0: &[f64],
        v1: &mut [f64],
        w1: &mut [f64],
    ) {
        let len = m_lim + 1;
        let v0 = &v0[..len];
        let w0 = &w0[..len];
        let v1 = &mut v1[..len];
        let w1 = &mut w1[..len];
        for m in 0..len {
            let d = (2 * m + 1) as f64 * zfac;
            v1[m] = d * v0[m];
            w1[m] = d * w0[m];
        }
    }

    /// Fill sub-diagonal `k >= 2` (`V_{m+k,m}, W_{m+k,m}`) for `m = 0..=m_lim` (scalar).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn legendre_row_k_scalar(
        k: usize,
        zfac: f64,
        rfac: f64,
        m_lim: usize,
        v_m2: &[f64],
        w_m2: &[f64],
        v_m1: &[f64],
        w_m1: &[f64],
        v_cur: &mut [f64],
        w_cur: &mut [f64],
    ) {
        let len = m_lim + 1;
        let v_m2 = &v_m2[..len];
        let w_m2 = &w_m2[..len];
        let v_m1 = &v_m1[..len];
        let w_m1 = &w_m1[..len];
        let v_cur = &mut v_cur[..len];
        let w_cur = &mut w_cur[..len];
        let inv_k = INV_K[k];
        let zk = zfac * inv_k;
        let rk = rfac * inv_k;
        let two_k_m1 = (2 * k - 1) as f64;
        let k_m1 = (k - 1) as f64;
        for m in 0..len {
            let two_m = (2 * m) as f64;
            let d = (two_m + two_k_m1) * zk;
            let d2 = (two_m + k_m1) * rk;
            v_cur[m] = d.mul_add(v_m1[m], -(d2 * v_m2[m]));
            w_cur[m] = d.mul_add(w_m1[m], -(d2 * w_m2[m]));
        }
    }

    /// Portable scalar acceleration using a 3-row sub-diagonal (`k = n - m`) ring buffer
    /// and contiguous `c_diag` / `s_diag` tables. See Montenbruck & Gill Eq. 3.33.
    #[inline(always)]
    pub(super) fn accel_scalar<const BUF: usize>(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> Vector3 {
        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = degree + 1;
        let m_lim = |r: usize| (max_order + 1).min(max_r - r);

        let mut v_ring = [[0.0f64; BUF]; 3];
        let mut w_ring = [[0.0f64; BUF]; 3];

        // Row 0 (diagonal k = 0)
        Self::legendre_diag(
            self.radius,
            rsq,
            xfac,
            yfac,
            m_lim(0),
            &mut v_ring[0],
            &mut w_ring[0],
        );
        // Row 1 (k = 1)
        {
            let (v0, v_rest) = v_ring.split_at_mut(1);
            let (w0, w_rest) = w_ring.split_at_mut(1);
            Self::legendre_row1_scalar(
                zfac,
                m_lim(1),
                &v0[0],
                &w0[0],
                &mut v_rest[0],
                &mut w_rest[0],
            );
        }
        // Row 2 (k = 2)
        {
            let (v_prev, v_cur) = v_ring.split_at_mut(2);
            let (w_prev, w_cur) = w_ring.split_at_mut(2);
            Self::legendre_row_k_scalar(
                2,
                zfac,
                rfac,
                m_lim(2),
                &v_prev[0],
                &w_prev[0],
                &v_prev[1],
                &w_prev[1],
                &mut v_cur[0],
                &mut w_cur[0],
            );
        }

        let (mut r0, mut r1, mut r2) = (0usize, 1usize, 2usize);
        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;

        for k in 0..=degree {
            let off = self.diag_offsets[k];
            let m_hi = max_order.min(degree - k);
            let c_row = &self.c_diag[off..=off + m_hi];
            let s_row = &self.s_diag[off..=off + m_hi];

            let f1 = (k + 1) as f64;
            // m = 0
            let c0 = c_row[0];
            ax0 -= c0 * v_ring[r0][1];
            ay0 -= c0 * w_ring[r0][1];
            az -= f1 * c0 * v_ring[r1][0];

            // m >= 1
            if m_hi >= 1 {
                let f21 = ((k + 2) * (k + 1)) as f64;
                let c_m = &c_row[1..=m_hi];
                let s_m = &s_row[1..=m_hi];
                let v0_m = &v_ring[r0][2..m_hi + 2];
                let w0_m = &w_ring[r0][2..m_hi + 2];
                let v1_m = &v_ring[r1][1..=m_hi];
                let w1_m = &w_ring[r1][1..=m_hi];
                let v2_m = &v_ring[r2][..m_hi];
                let w2_m = &w_ring[r2][..m_hi];
                let mut s_cvm1 = 0.0;
                let mut s_cvp1 = 0.0;
                let mut s_svm1 = 0.0;
                let mut s_svp1 = 0.0;
                let mut s_cv0 = 0.0;
                for i in 0..m_hi {
                    let cnm = c_m[i];
                    let snm = s_m[i];
                    let vm1 = v2_m[i];
                    let wm1 = w2_m[i];
                    let vm = v1_m[i];
                    let wm = w1_m[i];
                    let vp1 = v0_m[i];
                    let wp1 = w0_m[i];

                    s_cvm1 += cnm.mul_add(vm1, snm * wm1);
                    s_cvp1 += cnm.mul_add(vp1, snm * wp1);
                    s_svm1 += snm.mul_add(vm1, -(cnm * wm1));
                    s_svp1 += snm.mul_add(vp1, -(cnm * wp1));
                    s_cv0 += cnm.mul_add(vm, snm * wm);
                }
                ax_m += f21.mul_add(s_cvm1, -s_cvp1);
                ay_m += f21.mul_add(s_svm1, s_svp1);
                az -= f1 * s_cv0;
            }

            if k < degree {
                (r0, r1, r2) = (r1, r2, r0);
                let next_r = k + 3;
                if next_r <= max_r {
                    let lim = m_lim(next_r);
                    let inv_k = INV_K[next_r];
                    let zk = zfac * inv_k;
                    let rk = rfac * inv_k;
                    let two_k_m1 = (2 * next_r - 1) as f64;
                    let k_m1 = (next_r - 1) as f64;
                    for m in 0..=lim {
                        let two_m = (2 * m) as f64;
                        let d = (two_m + two_k_m1) * zk;
                        let d2 = (two_m + k_m1) * rk;
                        v_ring[r2][m] = d.mul_add(v_ring[r1][m], -(d2 * v_ring[r0][m]));
                        w_ring[r2][m] = d.mul_add(w_ring[r1][m], -(d2 * w_ring[r0][m]));
                    }
                }
            }
        }

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius
    }

    /// Portable scalar acceleration and position partials using a 5-row sub-diagonal
    /// (`k = n - m`) ring buffer. See Montenbruck & Gill Eqs. 3.33 and 7.65–7.69.
    #[inline(always)]
    pub(super) fn accel_and_partials_scalar<const BUF: usize>(
        &self,
        pos: &Vector3,
        degree: usize,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = degree + 2;
        let m_lim = |r: usize| (max_order + 2).min(max_r - r);

        let mut v_ring = [[0.0f64; BUF]; 5];
        let mut w_ring = [[0.0f64; BUF]; 5];

        Self::legendre_diag(
            self.radius,
            rsq,
            xfac,
            yfac,
            m_lim(0),
            &mut v_ring[0],
            &mut w_ring[0],
        );
        {
            let (v0, v_rest) = v_ring.split_at_mut(1);
            let (w0, w_rest) = w_ring.split_at_mut(1);
            Self::legendre_row1_scalar(
                zfac,
                m_lim(1),
                &v0[0],
                &w0[0],
                &mut v_rest[0],
                &mut w_rest[0],
            );
        }
        let prefill_max = max_r.min(4);
        for r in 2..=prefill_max {
            let (v_prev, v_cur) = v_ring.split_at_mut(r);
            let (w_prev, w_cur) = w_ring.split_at_mut(r);
            Self::legendre_row_k_scalar(
                r,
                zfac,
                rfac,
                m_lim(r),
                &v_prev[r - 2],
                &w_prev[r - 2],
                &v_prev[r - 1],
                &w_prev[r - 1],
                &mut v_cur[0],
                &mut w_cur[0],
            );
        }

        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (0usize, 1usize, 2usize, 3usize, 4usize);
        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;

        let mut daxdx0 = 0.0;
        let mut daxdy0 = 0.0;
        let mut daxdz0 = 0.0;
        let mut daydz0 = 0.0;
        let mut dazdz = 0.0;
        let mut daxdx_m = 0.0;
        let mut daxdy_m = 0.0;
        let mut daxdz_m = 0.0;
        let mut daydz_m = 0.0;

        for k in 0..=degree {
            let off = self.diag_offsets[k];
            let m_hi = max_order.min(degree - k);
            let c_row = &self.c_diag[off..=off + m_hi];
            let s_row = &self.s_diag[off..=off + m_hi];

            let f1 = (k + 1) as f64;
            let f21 = (f1 + 1.0) * f1;

            // m = 0 (accel + partials)
            let c0 = c_row[0];
            ax0 -= c0 * v_ring[r0][1];
            ay0 -= c0 * w_ring[r0][1];
            az -= f1 * c0 * v_ring[r1][0];

            let v_np2_0 = v_ring[r2][0];
            daxdx0 += c0 * f21.mul_add(-v_np2_0, v_ring[r0][2]);
            daxdy0 += c0 * w_ring[r0][2];
            daxdz0 += f1 * c0 * v_ring[r1][1];
            daydz0 += f1 * c0 * w_ring[r1][1];
            dazdz += f21 * c0 * v_np2_0;

            if m_hi >= 1 {
                let f31 = (f1 + 2.0) * f21;
                let v0 = &v_ring[r0];
                let w0 = &w_ring[r0];
                let v1 = &v_ring[r1];
                let w1 = &w_ring[r1];
                let v2 = &v_ring[r2];
                let w2 = &w_ring[r2];
                let v3 = &v_ring[r3];
                let w3 = &w_ring[r3];

                // Accel for m = 1..=m_hi
                {
                    let c_m = &c_row[1..=m_hi];
                    let s_m = &s_row[1..=m_hi];
                    let v0_m = &v0[2..m_hi + 2];
                    let w0_m = &w0[2..m_hi + 2];
                    let v1_m = &v1[1..=m_hi];
                    let w1_m = &w1[1..=m_hi];
                    let v2_m = &v2[..m_hi];
                    let w2_m = &w2[..m_hi];
                    let mut sa_cvm1 = 0.0;
                    let mut sa_cvp1 = 0.0;
                    let mut sa_svm1 = 0.0;
                    let mut sa_svp1 = 0.0;
                    let mut sa_cv0 = 0.0;
                    for i in 0..m_hi {
                        let cnm = c_m[i];
                        let snm = s_m[i];
                        let avm1 = v2_m[i];
                        let awm1 = w2_m[i];
                        let avm = v1_m[i];
                        let awm = w1_m[i];
                        let avp1 = v0_m[i];
                        let awp1 = w0_m[i];
                        sa_cvm1 += cnm.mul_add(avm1, snm * awm1);
                        sa_cvp1 += cnm.mul_add(avp1, snm * awp1);
                        sa_svm1 += snm.mul_add(avm1, -(cnm * awm1));
                        sa_svp1 += snm.mul_add(avp1, -(cnm * awp1));
                        sa_cv0 += cnm.mul_add(avm, snm * awm);
                    }
                    ax_m += f21.mul_add(sa_cvm1, -sa_cvp1);
                    ay_m += f21.mul_add(sa_svm1, sa_svp1);
                    az -= f1 * sa_cv0;
                }

                // Partials for m = 1
                {
                    let cnm = c_row[1];
                    let snm = s_row[1];
                    let vnp2mm1 = v3[0];
                    let wnp2mm1 = w3[0];
                    let vnp2m = v2[1];
                    let wnp2m = w2[1];
                    let vnp2mp1 = v1[2];
                    let wnp2mp1 = w1[2];
                    let vnp2mp2 = v0[3];
                    let wnp2mp2 = w0[3];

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

                // Partials for m = 2..=m_hi (split into even/odd passes to avoid register spills)
                if m_hi >= 2 {
                    let f41 = (f1 + 3.0) * f31;
                    let len = m_hi - 1;
                    let c_m = &c_row[2..=m_hi];
                    let s_m = &s_row[2..=m_hi];
                    let v4_m = &v_ring[r4][..len];
                    let w4_m = &w_ring[r4][..len];
                    let v2_m = &v2[2..=m_hi];
                    let w2_m = &w2[2..=m_hi];
                    let v0_m = &v0[4..m_hi + 3];
                    let w0_m = &w0[4..m_hi + 3];

                    let mut sp_cmm2 = 0.0;
                    let mut sp_cm0 = 0.0;
                    let mut sp_cmp2 = 0.0;
                    let mut sp_smm2 = 0.0;
                    let mut sp_smp2 = 0.0;
                    for i in 0..len {
                        let cnm = c_m[i];
                        let snm = s_m[i];
                        let vmm2 = v4_m[i];
                        let wmm2 = w4_m[i];
                        let vm = v2_m[i];
                        let wm = w2_m[i];
                        let vmp2 = v0_m[i];
                        let wmp2 = w0_m[i];

                        sp_cmm2 += cnm.mul_add(vmm2, snm * wmm2);
                        sp_cm0 += cnm.mul_add(vm, snm * wm);
                        sp_cmp2 += cnm.mul_add(vmp2, snm * wmp2);
                        sp_smm2 += snm.mul_add(vmm2, -(cnm * wmm2));
                        sp_smp2 += cnm.mul_add(wmp2, -(snm * vmp2));
                    }
                    let daz_k = f21 * sp_cm0;
                    dazdz += daz_k;
                    daxdx_m += f41.mul_add(sp_cmm2, 2.0f64.mul_add(-daz_k, sp_cmp2));
                    daxdy_m += f41.mul_add(sp_smm2, sp_smp2);

                    let v3_m = &v3[1..=len];
                    let w3_m = &w3[1..=len];
                    let v1_m = &v1[3..m_hi + 2];
                    let w1_m = &w1[3..m_hi + 2];
                    let mut sp_cmm1 = 0.0;
                    let mut sp_cmp1 = 0.0;
                    let mut sp_smm1 = 0.0;
                    let mut sp_smp1 = 0.0;
                    for i in 0..len {
                        let cnm = c_m[i];
                        let snm = s_m[i];
                        let vmm1 = v3_m[i];
                        let wmm1 = w3_m[i];
                        let vmp1 = v1_m[i];
                        let wmp1 = w1_m[i];

                        sp_cmm1 += cnm.mul_add(vmm1, snm * wmm1);
                        sp_cmp1 += cnm.mul_add(vmp1, snm * wmp1);
                        sp_smm1 += cnm.mul_add(wmm1, -(snm * vmm1));
                        sp_smp1 += cnm.mul_add(wmp1, -(snm * vmp1));
                    }
                    daxdz_m += f1.mul_add(sp_cmp1, -(f31 * sp_cmm1));
                    daydz_m += f1.mul_add(sp_smp1, f31 * sp_smm1);
                }
            }

            if k < degree {
                (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r0);
                let next_r = k + 5;
                if next_r <= max_r {
                    let lim = m_lim(next_r);
                    let inv_k = INV_K[next_r];
                    let zk = zfac * inv_k;
                    let rk = rfac * inv_k;
                    let two_k_m1 = (2 * next_r - 1) as f64;
                    let k_m1 = (next_r - 1) as f64;
                    for m in 0..=lim {
                        let two_m = (2 * m) as f64;
                        let d = (two_m + two_k_m1) * zk;
                        let d2 = (two_m + k_m1) * rk;
                        v_ring[r4][m] = d.mul_add(v_ring[r3][m], -(d2 * v_ring[r2][m]));
                        w_ring[r4][m] = d.mul_add(w_ring[r3][m], -(d2 * w_ring[r2][m]));
                    }
                }
            }
        }

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        let accel =
            numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius;

        let daxdx = 0.5 * daxdx0 + 0.25 * daxdx_m;
        let daxdy = 0.5 * daxdy0 + 0.25 * daxdy_m;
        let daxdz = daxdz0 + 0.5 * daxdz_m;
        let daydz = daydz0 + 0.5 * daydz_m;
        // From fact that laplacian is zero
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
