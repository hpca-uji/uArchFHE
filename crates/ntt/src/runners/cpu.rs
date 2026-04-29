use rayon::prelude::*;
use kernel::math::math::{mod_barrett, mod_barrett_64, mod_mul_barrett, mod_sub, montgomery_mul, ntt_butterfly_step};
use kernel::simd::simd_operations::SimdOperations;
use shared::ntt_params::NttParameters;
use shared::params::Params;
use crate::ntt_transformer::NttTransformer;

#[derive(Debug)]
pub struct NttCpu {
    pub params: NttParameters,
}

impl NttCpu {
    fn fast_reduce(&self, val: u128, idx: usize, is_p: bool) -> u64 {
        let (q, qr, twok) = if is_p {
            (self.params.p_vec[idx], self.params.pr_vec[idx], self.params.p_twok[idx])
        } else {
            (self.params.q_vec[idx], self.params.qr_vec[idx], self.params.q_twok[idx])
        };

        let q_val = ((val >> (twok - 64)) * qr as u128) >> 64;
        let res = (val as u64).wrapping_sub((q_val as u64).wrapping_mul(q));
        if res >= q { res - q } else { res }
    }
}

impl NttTransformer for NttCpu {
    fn ntt(&self, res: &mut [u64], a: &[u64], l: usize, k: usize) {
        let n = self.params.n;
        res.par_chunks_exact_mut(n)
            .zip(a.par_chunks_exact(n))
            .enumerate()
            .for_each(|(index, (resi, ai))| {
                if index < l {
                    self.qi_ntt(resi, ai, index);
                } else if index < l + k {
                    self.pi_ntt(resi, ai);
                    self.pi_ntt_and_equal(resi, index - l);
                }
            });
    }

    fn qi_ntt(&self, res: &mut [u64], a: &[u64], index: usize) {
        res[..self.params.n].copy_from_slice(&a[..self.params.n]);
        self.qi_ntt_and_equal(res, index);
    }

    fn pi_ntt(&self, res: &mut [u64], a: &[u64]) {
        res[..self.params.n].copy_from_slice(&a[..self.params.n]);
    }

    fn qi_ntt_and_equal(&self, a: &mut [u64], index: usize) {
        let n = self.params.n;
        let q = self.params.q_vec[index];
        let q_inv = self.params.q_inv_vec[index];
        let roots = &self.params.q_root_scale_pows[index];

        let mut t = n;
        let mut m = 1;

        while m < n {
            t >>= 1;
            for i in 0..m {
                let w = roots[m + i];
                let offset = i * 2 * t;
                let (prefix, suffix) = a.split_at_mut(offset + t);
                let u = &mut prefix[offset..offset + t];
                let v = &mut suffix[0..t];

                self.params.ntt_butterfly(u, v, w, q, q_inv);
            }
            m <<= 1;
        }
    }

    fn pi_ntt_and_equal(&self, a: &mut [u64], index: usize) {
        let n = self.params.n;
        let q = self.params.p_vec[index];
        let q_inv = self.params.p_inv_vec[index];
        let roots = &self.params.p_root_scale_pows[index];

        let mut t = n;
        let mut m = 1;
        while m < n {
            t >>= 1;
            for i in 0..m {
                let w = roots[m + i];
                let offset = i * 2 * t;
                let (prefix, suffix) = a.split_at_mut(offset + t);
                let u = &mut prefix[offset..offset + t];
                let v = &mut suffix[0..t];

                self.params.ntt_butterfly(u, v, w, q, q_inv);
            }
            m <<= 1;
        }
    }

    fn ntt_and_equal(&self, a: &mut [u64], l: usize, k: usize) {
        let n = self.params.n;
        a.par_chunks_exact_mut(n).enumerate().for_each(|(i, level_data)| {
            if i < l {
                self.qi_ntt_and_equal(level_data, i);
            } else if i < l + k {
                self.pi_ntt_and_equal(level_data, i - l);
            }
        });
    }

    fn qi_intt(&self, res: &mut [u64], a: &[u64], index: usize) {
        res[..self.params.n].copy_from_slice(&a[..self.params.n]);
        self.qi_intt_and_equal(res, index);
    }
    fn qi_intt_and_equal(&self, a: &mut [u64], index: usize) {
        let n = self.params.n;
        let q = self.params.q_vec[index];
        let qd = self.params.qd_vec[index];
        let q_inv = self.params.q_inv_vec[index];
        let roots_inv = &self.params.q_root_scale_pows_inv[index];

        let mut t = 1;
        let mut m = n;

        while m > 1 {
            let h = m >> 1;
            let chunk_size = 2 * t;

            if h > 32 {
                a.par_chunks_exact_mut(chunk_size)
                    .enumerate()
                    .for_each(|(i, chunk)| {
                        let w = roots_inv[h + i];
                        let (u_part, v_part) = chunk.split_at_mut(t);
                        self.params.intt_butterfly(u_part, v_part, w, q, q_inv, qd);
                    });
            } else {
                for i in 0..h {
                    let w = roots_inv[h + i];
                    let offset = i * chunk_size;
                    let (u_part, v_part) = a[offset..offset + chunk_size].split_at_mut(t);
                    self.params.intt_butterfly(u_part, v_part, w, q, q_inv, qd);
                }
            }
            t <<= 1;
            m >>= 1;
        }

        let n_inv = self.params.n_scale_inv_mod_q[index];
        a.par_chunks_mut(512).for_each(|chunk| {
            for val in chunk.iter_mut() {
                let t_val = if *val >= q { *val - q } else { *val };
                *val = montgomery_mul(t_val, n_inv, q, q_inv);
            }
        });
    }
    fn pi_intt_and_equal(&self, a: &mut [u64], index: usize) {
        let n = self.params.n;
        let p = self.params.p_vec[index];
        let pd = self.params.pd_vec[index];
        let p_inv = self.params.p_inv_vec[index];
        let roots_inv = &self.params.p_root_scale_pows_inv[index];

        let mut t = 1;
        let mut m = n;

        while m > 1 {
            let h = m >> 1;
            let chunk_size = 2 * t;

            if h > 32 {
                a.par_chunks_exact_mut(chunk_size)
                    .enumerate()
                    .for_each(|(i, chunk)| {
                        let w = roots_inv[h + i];
                        let (u_part, v_part) = chunk.split_at_mut(t);

                        self.params.intt_butterfly(u_part, v_part, w, p, p_inv, pd);
                    });
            } else {
                for i in 0..h {
                    let w = roots_inv[h + i];
                    let offset = i * chunk_size;
                    let (u_part, v_part) = a[offset..offset + chunk_size].split_at_mut(t);

                    self.params.intt_butterfly(u_part, v_part, w, p, p_inv, pd);
                }
            }
            t <<= 1;
            m >>= 1;
        }

        let n_inv = self.params.n_scale_inv_mod_p[index];

        a.par_chunks_mut(512).for_each(|chunk| {
            for val in chunk.iter_mut() {
                let t_val = if *val >= p { *val - p } else { *val };
                *val = montgomery_mul(t_val, n_inv, p, p_inv);
            }
        });
    }

    fn intt_and_equal(&self, a: &mut [u64], l: usize, k: usize) {
        let n = self.params.n;
        a.par_chunks_exact_mut(n).enumerate().for_each(|(i, level_data)| {
            if i < l {
                self.qi_intt_and_equal(level_data, i);
            } else if i < l + k {
                self.pi_intt_and_equal(level_data, i - l);
            }
        });
    }

    fn raise_basis(&self, a: &mut Vec<u64>, l: usize, k: usize) {
        let n = self.params.n;
        let log_n = self.params.log_n;
        let total_len = (l + k) << log_n;

        let mut ra = Vec::with_capacity(total_len);
        unsafe { ra.set_len(total_len); }

        ra[..(l << log_n)].copy_from_slice(&a[..(l << log_n)]);

        self.intt_and_equal(a, l, 0);

        for i in 0..l {
            let offset = i << log_n;
            let ai = &mut a[offset..offset + n];
            let q_hat_inv = self.params.q_hat_inv_mod_q[l - 1][i];

            self.params.mul_const_and_reduce(
                ai,
                q_hat_inv,
                self.params.q_vec[i],
                self.params.qr_vec[i],
                self.params.q_twok[i]
            );
        }

        let a_ref = &*a; // Shared reference for threads
        let p_vec = &self.params.p_vec;
        let pr_vec = &self.params.pr_vec;
        let p_twok = &self.params.p_twok;
        let q_hat_mod_p = &self.params.q_hat_mod_p[l - 1];

        ra[(l << log_n)..].par_chunks_exact_mut(n).enumerate().for_each(|(ki, rak)| {
            let pk = p_vec[ki];
            let prk = pr_vec[ki];
            let ptwok = p_twok[ki];

            for ni in 0..n {
                let mut sum = 0u128;
                for i in 0..l {
                    let val = a_ref[(i << log_n) + ni];
                    let weight = q_hat_mod_p[i][ki];
                    sum += (val as u128) * (weight as u128);

                }
                rak[ni] = mod_barrett(sum, pk, prk, ptwok);
            }
        });

        self.ntt_and_equal(&mut ra[(l << log_n)..], 0, k);

        *a = ra;
    }

    fn lower_basis_rescale(&self, a: &mut Vec<u64>, l: usize, k: usize) {
        let n = self.params.n;
        let log_n = self.params.log_n;

        self.intt_and_equal(a, l, k);

        let mut tmp3 = vec![0u64; k << log_n];
        for ki in 0..k {
            let offset = (l + ki) << log_n;
            let tmp_offset = ki << log_n;

            tmp3[tmp_offset..tmp_offset + n].copy_from_slice(&a[offset..offset + n]);

            self.params.mul_const_and_reduce(
                &mut tmp3[tmp_offset..tmp_offset + n],
                self.params.p_hat_inv_mod_p[ki],
                self.params.p_vec[ki],
                self.params.pr_vec[ki],
                self.params.p_twok[ki],
            );
        }

        let mut ra = Vec::with_capacity(l << log_n);
        unsafe { ra.set_len(l << log_n); }

        let tmp3_ref = &tmp3;
        let a_ref = &*a;

        ra.par_chunks_exact_mut(n).enumerate().for_each(|(i, rai)| {
            let qi = self.params.q_vec[i];
            let qri = self.params.qr_vec[i];
            let qtwoki = self.params.q_twok[i];
            let p_inv_mod_qi = self.params.p_inv_mod_q[i];
            let ai = &a_ref[i << log_n..(i + 1) << log_n];

            for ni in 0..n {
                let mut sum = 0u128;
                for ki in 0..k {
                    let val = tmp3_ref[(ki << log_n) + ni];
                    let weight = self.params.p_hat_mod_q[ki][i];
                    sum += (val as u128) * (weight as u128);
                }

                let extended_val = mod_barrett(sum, qi, qri, qtwoki);

                let diff = mod_sub(ai[ni], extended_val, qi);
                rai[ni] = mod_mul_barrett(diff, p_inv_mod_qi, qi, qri, qtwoki);
            }
        });

        self.ntt_and_equal(&mut ra, l, 0);
        *a = ra;
    }

    fn rescale_and_equal(&self, a: &mut Vec<u64>, l: usize) {
        let n = self.params.n;
        let log_n = self.params.log_n;
        let offset = (l - 1) << log_n;

        let (prefix, last_mod_slice) = a.split_at_mut(offset);

        let al_part = &mut last_mod_slice[..n];

        self.qi_intt_and_equal(al_part, l - 1);

        let al_coeffs: &[u64] = al_part;

        let mut ra = Vec::with_capacity(offset);
        unsafe { ra.set_len(offset); }

        ra.par_chunks_exact_mut(n)
            .enumerate()
            .for_each(|(i, rai)| {
                let qi = self.params.q_vec[i];
                let qri = self.params.qr_vec[i];
                let qtwoki = self.params.q_twok[i];
                let q_inv_last = self.params.q_inv_mod_q[l - 1][i];

                let ai = &prefix[i << log_n..(i << log_n) + n];

                for ni in 0..n {
                    rai[ni] = mod_barrett_64(al_coeffs[ni], qi, qri, qtwoki);
                }

                self.qi_ntt_and_equal(rai, i);

                for ni in 0..n {
                    let diff = if ai[ni] < rai[ni] {
                        ai[ni] + qi - rai[ni]
                    } else {
                        ai[ni] - rai[ni]
                    };
                    rai[ni] = diff;
                }

                self.params.mul_const_and_reduce(rai, q_inv_last, qi, qri, qtwoki);
            });

        *a = ra;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Instant;

    #[test]
    fn test_high_scale_comparison() {
        let log_n = 16;
        let n = 1 << log_n;

        let mut params = NttParameters::default_placeholder();
        params.n = n;
        params.log_n = log_n;
        params.q_vec = Arc::new(vec![12289]);
        params.q_inv_vec = Arc::new(vec![12287]);
        params.q_root_scale_pows = Arc::new(vec![vec![12345u64; n]]);

        let cpu_transformer = NttCpu { params: params.clone() };
        let mut cpu_data: Vec<u64> = (0..n as u64).map(|i| i % 12289).collect();

        println!("--- Starting CPU NTT (Rayon) N=2^{} ---", log_n);
        let start_cpu = Instant::now();
        cpu_transformer.qi_ntt_and_equal(&mut cpu_data, 0);
        println!("CPU Total: {:?}", start_cpu.elapsed());
    }
}