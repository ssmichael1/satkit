//! Fixed-degree kernels for the small inline coefficient tables.

use super::{Gravity, Matrix3, Vector3, INV_K};

impl Gravity {
    /// Direct small-degree acceleration (`DEG <= SMALL_MAX_DEG`) using inline `c_low`/`s_low`
    /// and a tiny compile-time-sized sub-diagonal table (no ring rotation, no heap indirection).
    #[inline(always)]
    fn accel_small_core<const DEG: usize, const ROWS: usize>(
        &self,
        pos: &Vector3,
        max_order: usize,
    ) -> Vector3 {
        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = DEG + 1;
        let m_lim = |r: usize| (max_order + 1).min(max_r - r);

        let mut v = [[0.0f64; ROWS]; ROWS];
        let mut w = [[0.0f64; ROWS]; ROWS];

        // Row 0 (diagonal k = 0)
        {
            let mut vmm = self.radius / rsq.sqrt();
            let mut wmm = 0.0;
            v[0][0] = vmm;
            w[0][0] = wmm;
            let lim0 = m_lim(0);
            for m in 1..=lim0 {
                let d = (2 * m - 1) as f64;
                let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
                let wn = d * xfac.mul_add(wmm, yfac * vmm);
                v[0][m] = vn;
                w[0][m] = wn;
                vmm = vn;
                wmm = wn;
            }
        }
        // Row 1 (k = 1)
        {
            let lim1 = m_lim(1);
            for m in 0..=lim1 {
                let d = (2 * m + 1) as f64 * zfac;
                v[1][m] = d * v[0][m];
                w[1][m] = d * w[0][m];
            }
        }
        // Rows r = 2..=DEG+1
        for r in 2..=max_r {
            let lim = m_lim(r);
            let inv_k = INV_K[r];
            let zk = zfac * inv_k;
            let rk = rfac * inv_k;
            let two_k_m1 = (2 * r - 1) as f64;
            let k_m1 = (r - 1) as f64;
            for m in 0..=lim {
                let two_m = (2 * m) as f64;
                let d = (two_m + two_k_m1) * zk;
                let d2 = (two_m + k_m1) * rk;
                v[r][m] = d.mul_add(v[r - 1][m], -(d2 * v[r - 2][m]));
                w[r][m] = d.mul_add(w[r - 1][m], -(d2 * w[r - 2][m]));
            }
        }

        let mut ax0 = 0.0;
        let mut ay0 = 0.0;
        let mut az = 0.0;
        let mut ax_m = 0.0;
        let mut ay_m = 0.0;

        for k in 0..=DEG {
            let m_hi = max_order.min(DEG - k);
            let f1 = (k + 1) as f64;
            let c0 = self.c_low[k][0];
            ax0 -= c0 * v[k][1];
            ay0 -= c0 * w[k][1];
            az -= f1 * c0 * v[k + 1][0];

            if m_hi >= 1 {
                let f21 = ((k + 2) * (k + 1)) as f64;
                let mut s_cvm1 = 0.0;
                let mut s_cvp1 = 0.0;
                let mut s_svm1 = 0.0;
                let mut s_svp1 = 0.0;
                let mut s_cv0 = 0.0;
                for m in 1..=m_hi {
                    let cnm = self.c_low[k][m];
                    let snm = self.s_low[k][m];
                    let vm1 = v[k + 2][m - 1];
                    let wm1 = w[k + 2][m - 1];
                    let vm = v[k + 1][m];
                    let wm = w[k + 1][m];
                    let vp1 = v[k][m + 1];
                    let wp1 = w[k][m + 1];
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
        }

        let ax = ax0 + 0.5 * ax_m;
        let ay = ay0 + 0.5 * ay_m;
        numeris::vector![ax, ay, az] * self.gravity_constant / self.radius / self.radius
    }

    /// Direct small-degree acceleration and partials (`DEG <= SMALL_MAX_DEG`) using inline
    /// `c_low`/`s_low` and a tiny compile-time-sized sub-diagonal table.
    #[inline(always)]
    fn accel_and_partials_small_core<const DEG: usize, const ROWS: usize>(
        &self,
        pos: &Vector3,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        let rsq = pos.norm_squared();
        let scale = self.radius / rsq;
        let xfac = pos[0] * scale;
        let yfac = pos[1] * scale;
        let zfac = pos[2] * scale;
        let rfac = self.radius * scale;

        let max_r = DEG + 2;
        let m_lim = |r: usize| (max_order + 2).min(max_r - r);

        let mut v = [[0.0f64; ROWS]; ROWS];
        let mut w = [[0.0f64; ROWS]; ROWS];

        // Row 0
        {
            let mut vmm = self.radius / rsq.sqrt();
            let mut wmm = 0.0;
            v[0][0] = vmm;
            w[0][0] = wmm;
            let lim0 = m_lim(0);
            for m in 1..=lim0 {
                let d = (2 * m - 1) as f64;
                let vn = d * xfac.mul_add(vmm, -(yfac * wmm));
                let wn = d * xfac.mul_add(wmm, yfac * vmm);
                v[0][m] = vn;
                w[0][m] = wn;
                vmm = vn;
                wmm = wn;
            }
        }
        // Row 1
        {
            let lim1 = m_lim(1);
            for m in 0..=lim1 {
                let d = (2 * m + 1) as f64 * zfac;
                v[1][m] = d * v[0][m];
                w[1][m] = d * w[0][m];
            }
        }
        // Rows 2..=DEG+2
        for r in 2..=max_r {
            let lim = m_lim(r);
            let inv_k = INV_K[r];
            let zk = zfac * inv_k;
            let rk = rfac * inv_k;
            let two_k_m1 = (2 * r - 1) as f64;
            let k_m1 = (r - 1) as f64;
            let (v_prev, v_rest) = v.split_at_mut(r);
            let (w_prev, w_rest) = w.split_at_mut(r);
            let len = lim + 1;
            let vm2 = &v_prev[r - 2][..len];
            let wm2 = &w_prev[r - 2][..len];
            let vm1 = &v_prev[r - 1][..len];
            let wm1 = &w_prev[r - 1][..len];
            let vcur = &mut v_rest[0][..len];
            let wcur = &mut w_rest[0][..len];
            for m in 0..len {
                let two_m = (2 * m) as f64;
                let d = (two_m + two_k_m1) * zk;
                let d2 = (two_m + k_m1) * rk;
                vcur[m] = d.mul_add(vm1[m], -(d2 * vm2[m]));
                wcur[m] = d.mul_add(wm1[m], -(d2 * wm2[m]));
            }
        }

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

        for k in 0..=DEG {
            let m_hi = max_order.min(DEG - k);
            let f1 = (k + 1) as f64;
            let f21 = (f1 + 1.0) * f1;
            let c_k = &self.c_low[k];
            let s_k = &self.s_low[k];
            let v0 = &v[k];
            let w0 = &w[k];
            let v1 = &v[k + 1];
            let w1 = &w[k + 1];
            let v2 = &v[k + 2];
            let w2 = &w[k + 2];

            // m = 0
            let c0 = c_k[0];
            ax0 -= c0 * v0[1];
            ay0 -= c0 * w0[1];
            az -= f1 * c0 * v1[0];

            let v_np2_0 = v2[0];
            daxdx0 += c0 * f21.mul_add(-v_np2_0, v0[2]);
            daxdy0 += c0 * w0[2];
            daxdz0 += f1 * c0 * v1[1];
            daydz0 += f1 * c0 * w1[1];
            dazdz += f21 * c0 * v_np2_0;

            if m_hi >= 1 && k + 3 < ROWS {
                let f31 = (f1 + 2.0) * f21;
                let v3 = &v[k + 3];
                let w3 = &w[k + 3];
                // m = 1
                {
                    let cnm = c_k[1];
                    let snm = s_k[1];

                    ax_m += f21.mul_add(
                        cnm.mul_add(v2[0], snm * w2[0]),
                        (-cnm).mul_add(v0[2], -(snm * w0[2])),
                    );
                    ay_m += f21.mul_add(
                        (-cnm).mul_add(w2[0], snm * v2[0]),
                        (-cnm).mul_add(w0[2], snm * v0[2]),
                    );
                    az -= f1 * cnm.mul_add(v1[1], snm * w1[1]);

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

                // m >= 2
                if m_hi >= 2 && k + 4 < ROWS {
                    let f41 = (f1 + 3.0) * f31;
                    let v4 = &v[k + 4];
                    let w4 = &w[k + 4];
                    let len = m_hi - 1;
                    let c_m = &c_k[2..=m_hi];
                    let s_m = &s_k[2..=m_hi];
                    let v4_m = &v4[..len];
                    let w4_m = &w4[..len];
                    let v3_m = &v3[1..=len];
                    let w3_m = &w3[1..=len];
                    let v2_m1 = &v2[1..=len];
                    let w2_m1 = &w2[1..=len];
                    let v2_m = &v2[2..=m_hi];
                    let w2_m = &w2[2..=m_hi];
                    let v1_m = &v1[2..=m_hi];
                    let w1_m = &w1[2..=m_hi];
                    let v1_p1 = &v1[3..m_hi + 2];
                    let w1_p1 = &w1[3..m_hi + 2];
                    let v0_p1 = &v0[3..m_hi + 2];
                    let w0_p1 = &w0[3..m_hi + 2];
                    let v0_p2 = &v0[4..m_hi + 3];
                    let w0_p2 = &w0[4..m_hi + 3];

                    for i in 0..len {
                        let cnm = c_m[i];
                        let snm = s_m[i];

                        let avm1 = v2_m1[i];
                        let awm1 = w2_m1[i];
                        let avm = v1_m[i];
                        let awm = w1_m[i];
                        let avp1 = v0_p1[i];
                        let awp1 = w0_p1[i];
                        ax_m += f21.mul_add(
                            cnm.mul_add(avm1, snm * awm1),
                            (-cnm).mul_add(avp1, -(snm * awp1)),
                        );
                        ay_m += f21.mul_add(
                            (-cnm).mul_add(awm1, snm * avm1),
                            (-cnm).mul_add(awp1, snm * avp1),
                        );
                        az -= f1 * cnm.mul_add(avm, snm * awm);

                        let vnp2mm2 = v4_m[i];
                        let wnp2mm2 = w4_m[i];
                        let vnp2mm1 = v3_m[i];
                        let wnp2mm1 = w3_m[i];
                        let vnp2m = v2_m[i];
                        let wnp2m = w2_m[i];
                        let vnp2mp1 = v1_p1[i];
                        let wnp2mp1 = w1_p1[i];
                        let vnp2mp2 = v0_p2[i];
                        let wnp2mp2 = w0_p2[i];

                        let daz_term = f21 * cnm.mul_add(vnp2m, snm * wnp2m);
                        dazdz += daz_term;
                        daxdx_m += f41.mul_add(
                            cnm.mul_add(vnp2mm2, snm * wnp2mm2),
                            2.0f64.mul_add(-daz_term, cnm.mul_add(vnp2mp2, snm * wnp2mp2)),
                        );
                        daxdy_m += f41.mul_add(
                            -cnm.mul_add(wnp2mm2, -(snm * vnp2mm2)),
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
        let daydy = -daxdx - dazdz;
        let partials = Matrix3::new([
            [daxdx, daxdy, daxdz],
            [daxdy, daydy, daydz],
            [daxdz, daydz, dazdz],
        ]) * self.gravity_constant
            / self.radius.powi(3);

        (accel, partials)
    }

    #[inline(always)]
    pub(super) fn accel_fixed<const DEG: usize, const ROWS: usize>(
        &self,
        pos: &Vector3,
        max_order: usize,
    ) -> Vector3 {
        if DEG == 2 && max_order == 0 {
            self.accel_small_core::<DEG, ROWS>(pos, 0)
        } else if max_order == DEG {
            self.accel_small_core::<DEG, ROWS>(pos, DEG)
        } else {
            self.accel_small_core::<DEG, ROWS>(pos, max_order)
        }
    }

    #[inline(always)]
    pub(super) fn accel_and_partials_fixed<const DEG: usize, const ROWS: usize>(
        &self,
        pos: &Vector3,
        max_order: usize,
    ) -> (Vector3, Matrix3) {
        if DEG == 2 && max_order == 0 {
            self.accel_and_partials_small_core::<DEG, ROWS>(pos, 0)
        } else if max_order == DEG {
            self.accel_and_partials_small_core::<DEG, ROWS>(pos, DEG)
        } else {
            self.accel_and_partials_small_core::<DEG, ROWS>(pos, max_order)
        }
    }
}
