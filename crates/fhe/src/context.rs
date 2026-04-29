use rand_distr::{Normal};
use rand::distr::{Distribution, Uniform};
use std::collections::HashMap;
use std::ops::Deref;
use std::process::exit;
use std::sync::{Arc, Mutex};
use log::info;
use ndarray_linalg::Scalar;
use num::complex::Complex;
use num_traits::{One, ToPrimitive, WrappingAdd, WrappingMul, Zero};
use rand::Rng;
use rayon::prelude::*;
use common::math::barret::{mod_barrett, mod_barrett_64, mod_mul_barrett};
use common::math::big_int_mod::{right_rotate_and_equal, scale_up_to_big_int};
use common::math::modular::{bit_reverse, inv, mod_add, mod_inv, mod_mul, mod_q_and_equal, mod_sub};
use common::math::primes::{find_mth_root_of_unity, prime_test};
use common::math::shift::{left_shift, left_shift_and_equal, right_shift, right_shift_and_equal};
use ntt::ntt_transformer::NttTransformer;
#[cfg(not(feature = "cuda"))]
use ntt::runners::cpu::NttCpu;
use shared::ntt_params::NttParameters;
use crate::bootstrapping::BootContext;
use crate::constants::{M_PI, Q0_BIT_SIZE};
use crate::simd::simd_operations::SimdOperations;

#[derive(Debug)]
pub struct Context {
    pub log_n: usize, // Logarithm of the ring dimension
    pub log_nh: usize, // Logarithm of the ring dimension -1
    pub l: usize, // Maximum number of levels
    pub k: usize, // Number of special modulus
    pub is_complex: bool,
    
    pub n: u64, // Poly modulus degree
    pub m: u64, //
    pub n_h: u64, //

    // Bootstrapping
    pub log_big_q: usize,
    pub log_big_qq: usize,
    pub big_q: u64,
    pub big_qq: u128,
    pub big_q_pow_vec: Vec<u64>,
    
    pub boot_context_map: Mutex<HashMap<usize, BootContext>>,
    // End of bootstrapping

    pub log_p: usize, // Precision parameter (number of bits used for scaling).
    pub p: f64, //
    
    pub sigma: f64, // Standard deviation for the error distribution

    pub log_q_vec: Vec<usize>, // Logarithm of the ciphertext modulus primes
    pub q_vec: Arc<Vec<u64>>,
    pub p_vec: Arc<Vec<u64>>,

    pub qr_vec: Arc<Vec<u64>>,
    pub pr_vec: Arc<Vec<u64>>,

    pub q_twok: Arc<Vec<u64>>,
    pub p_twok: Arc<Vec<u64>>,

    pub qk_vec: Vec<u64>,
    pub pk_vec: Vec<u64>,

    pub qd_vec: Arc<Vec<u64>>,
    pub pd_vec: Arc<Vec<u64>>,

    pub q_inv_vec: Arc<Vec<u64>>,
    pub p_inv_vec: Arc<Vec<u64>>,

    pub q_roots: Vec<u64>,
    pub p_roots: Vec<u64>,

    pub q_roots_inv: Vec<u64>,
    pub p_roots_inv: Vec<u64>,

    pub q_root_pows: Vec<Vec<u64>>,
    pub p_root_pows: Vec<Vec<u64>>,

    pub q_root_pows_inv: Vec<Vec<u64>>,
    pub p_root_pows_inv: Vec<Vec<u64>>,

    pub n_inv_mod_q: Vec<u64>,
    pub n_inv_mod_p: Vec<u64>,

    pub q_root_scale_pows: Arc<Vec<Vec<u64>>>,
    pub p_root_scale_pows: Arc<Vec<Vec<u64>>>,

    pub q_root_scale_pows_over_q: Vec<Vec<u64>>,
    pub p_root_scale_pows_over_p: Vec<u64>,

    pub q_root_scale_pows_inv: Arc<Vec<Vec<u64>>>,
    pub p_root_scale_pows_inv: Arc<Vec<Vec<u64>>>,

    pub n_scale_inv_mod_q: Arc<Vec<u64>>,
    pub n_scale_inv_mod_p: Arc<Vec<u64>>,

    pub q_hat_mod_q: Vec<Vec<u64>>,
    pub p_hat_mod_p: Vec<u64>,

    pub q_hat_inv_mod_q: Arc<Vec<Vec<u64>>>,
    pub p_hat_inv_mod_p: Arc<Vec<u64>>,

    pub q_hat_mod_p: Arc<Vec<Vec<Vec<u64>>>>,

    pub p_hat_mod_q: Arc<Vec<Vec<u64>>>,

    pub p_mod_q: Vec<u64>,
    pub p_inv_mod_q: Arc<Vec<u64>>,

    pub q_inv_mod_q: Arc<Vec<Vec<u64>>>,

    pub q_mod_p: Arc<Vec<Vec<u64>>>,
    pub q_inv_mod_p: Vec<Vec<u64>>,

    pub rot_group: Vec<i64>,

    pub ksi_pows: Vec<Complex<f64>>,

    pub taylor_coeffs_map: HashMap<String, Vec<f64>>,

    pub p2_coeff: Vec<u64>,
    pub pc_coeff: Vec<u64>,
    pub p2h_coeff: Vec<u64>,
    // NTT Initialization
    pub ntt_engine: Arc<dyn NttTransformer>,

    pub fft_bit_rev: Vec<usize>,
}

impl Deref for Context {
    type Target = dyn NttTransformer;

    fn deref(&self) -> &Self::Target {
        &*self.ntt_engine
    }
}

impl Context {
    pub fn new(log_n: usize, l: usize, log_p: usize, log_big_q: usize, sigma: f64, is_complex: bool) -> Self {
        let n = 1 << log_n;
        let m = n << 1;
        let k = l + 1;
        
        let log_nh = log_n - 1;

        let log_big_qq = log_big_q << 1;
        let big_q = 1 << log_big_q;
        let big_qq = 1u128 << log_big_qq;

        let n_h = n >> 1;
        let p = (1u64 << log_p) as f64;

        info!("Summary: l: {}, log_n: {}, log_p: {}, log_big_q: {}, sigma: {}", l, log_n, log_p, log_big_q, sigma);
        info!("n: {}, m: {}, k: {}, log_nh: {}, p: {}, big_q: {}, big_qq: {}", n, m, k, log_nh, p, big_q, big_qq);

        let mut log_q_vec: Vec<usize> = Vec::with_capacity(l);
        let mut q_vec: Vec<u64> = Vec::with_capacity(l);
        let mut qr_vec: Vec<u64> = Vec::with_capacity(l);
        let mut q_twok: Vec<u64> = Vec::with_capacity(l);
        let mut qk_vec: Vec<u64> = Vec::with_capacity(l);
        let mut qd_vec: Vec<u64> = Vec::with_capacity(l);
        let mut q_inv_vec: Vec<u64> = Vec::with_capacity(l);
        let mut q_roots: Vec<u64> = Vec::with_capacity(l);
        let mut q_roots_inv: Vec<u64> = Vec::with_capacity(l);
        let mut q_root_pows: Vec<Vec<u64>> = vec![vec![0; n as usize]; l];
        let mut q_root_scale_pows: Vec<Vec<u64>> = vec![vec![0; n as usize]; l];
        let mut q_root_scale_pows_over_q: Vec<Vec<u64>> = vec![vec![0; n as usize]; l];
        let mut q_root_scale_pows_inv: Vec<Vec<u64>> = vec![vec![0; n as usize]; l];
        let mut q_root_pows_inv: Vec<Vec<u64>> = vec![vec![0; n as usize]; l];
        let mut n_inv_mod_q: Vec<u64> = Vec::with_capacity(l);
        let mut n_scale_inv_mod_q: Vec<u64> = Vec::with_capacity(l);

        let mut bnd = 1;
        let mut cnt = 1;

        loop {
            let prime = (1u64 << Q0_BIT_SIZE) + bnd * m + 1;
            if prime_test(prime) {
                log_q_vec.push(Q0_BIT_SIZE);
                q_vec.push(prime);
                break;
            }
            bnd += 1;
        }

        bnd = 1;
        while cnt < l {
            let prime1 = (1u64 << log_p) + bnd * m + 1;
            if prime_test(prime1) {
                log_q_vec.push(log_p);
                q_vec.push(prime1);
                cnt += 1;
            }
            let prime2 = (1u64 << log_p) - bnd * m + 1;
            if prime_test(prime2) {
                log_q_vec.push(log_p);
                q_vec.push(prime2);
                cnt += 1;
            }
            bnd += 1;
        }

        assert!(
            log_p - log_n - 1 - (bnd as f64).log2().ceil() as usize >= 10,
            "Too small number of precision. Try to use larger logp or smaller depth."
        );

        let mut bit_rev_indices = Vec::with_capacity(n as usize + 1);
        let shift_amt = 32 - log_n;
        for j in 0..=n as u32 {
            bit_rev_indices.push((bit_reverse(j) >> shift_amt) as usize);
        }

        for (i, q) in q_vec.iter().enumerate() {
            q_twok.push(((q.to_f64().unwrap().log2().floor() + 1.0) * 2.0) as u64);
            qr_vec.push(((1u128 << q_twok[i]) / *q as u128) as u64);
            qd_vec.push(q << 1);
            let inverse = mod_inv(1u64 << 62, *q).unwrap();
            let qk_val = ((((inverse as u128) << 62) - 1) / *q as u128) as u64;
            qk_vec.push(qk_val);

            q_roots.push(find_mth_root_of_unity(m, *q).expect("Root not found") );
            q_roots_inv.push( mod_inv(q_roots[i], *q).expect("Root inverse not found") );
            n_inv_mod_q.push( mod_inv(n, *q).unwrap() );
            n_scale_inv_mod_q.push( mod_mul(n_inv_mod_q[i], 1u64 << 32, q) );
            n_scale_inv_mod_q[i] = mod_mul(n_scale_inv_mod_q[i], 1u64 << 32, q);

            q_inv_vec.push( inv(*q) );

            let mut power = 1u64;
            let mut power_inv = 1u64;


            for j in 0..=n {
                let j_prime: usize = bit_rev_indices[j as usize];
                q_root_pows[i][j_prime] = power;
                let tmp: u128 = (power as u128) << 64;
                q_root_scale_pows_over_q[i][j_prime] = (tmp / *q as u128) as u64;
                q_root_scale_pows[i][j_prime] = mod_mul(q_root_pows[i][j_prime], 1u64 << 32, q);
                q_root_scale_pows[i][j_prime] = mod_mul(q_root_scale_pows[i][j_prime], 1u64 << 32, q);
                q_root_pows_inv[i][j_prime] = power_inv;
                q_root_scale_pows_inv[i][j_prime] = mod_mul(q_root_pows_inv[i][j_prime], 1u64 << 32, q);
                q_root_scale_pows_inv[i][j_prime] = mod_mul(q_root_scale_pows_inv[i][j_prime], 1u64 << 32, q);

                if j < n-1 {
                    power = mod_mul(power, q_roots[i], q);
                    power_inv = mod_mul(power_inv, q_roots_inv[i], q);
                }
            }
        }

        let mut p_vec: Vec<u64> = vec![0; k];
        let mut pr_vec: Vec<u64> = vec![0; k];
        let mut p_twok: Vec<u64> = vec![0; k];
        let mut pk_vec: Vec<u64> = vec![0; k];
        let mut pd_vec: Vec<u64> = vec![0; k];
        let mut p_inv_vec: Vec<u64> = vec![0; k];
        let mut p_roots: Vec<u64> = vec![0; k];
        let mut p_roots_inv: Vec<u64> = vec![0; k];
        let mut p_root_pows: Vec<Vec<u64>> = vec![vec![0; n as usize]; k];;
        let mut p_root_pows_inv: Vec<Vec<u64>> = vec![vec![0; n as usize]; k];;
        let mut p_root_scale_pows: Vec<Vec<u64>> = vec![vec![0; n as usize]; k];;
        let mut p_root_scale_pows_over_p: Vec<u64> = vec![0; k];
        let mut p_root_scale_pows_inv: Vec<Vec<u64>> = vec![vec![0; n as usize]; k];
        let mut n_inv_mod_p: Vec<u64> = vec![0; k];
        let mut n_scale_inv_mod_p: Vec<u64> = vec![0; k];

        let mut cnt: usize = 0;
        while cnt < k  {
            let prime1 = (1u64 << log_p) + bnd * m + 1;
            if prime_test(prime1) {
                p_vec[cnt] = prime1;
                cnt += 1;
            }
            if cnt == k  { break; }
            let prime2 = (1u64 << log_p) - bnd * m + 1;
            if prime_test(prime2) {
                p_vec[cnt] = prime2;
                cnt += 1;
            }
            bnd += 1;
        }

        for (i, p) in p_vec.iter().enumerate() {
            p_twok[i] = 2 * (p.to_f64().unwrap().log2().floor() as u64 + 1);
            pr_vec[i] = ((1u128 << p_twok[i]) / *p as u128) as u64;
            pk_vec[i] = ((((mod_inv(1u64 << 62, *p).unwrap() as u128) << 62) - 1)/ *p as u128) as u64;
            pd_vec[i] = p << 1;
            p_roots[i] = find_mth_root_of_unity(m, *p).unwrap();
            p_roots_inv[i] = mod_inv(p_roots[i], *p).unwrap();
            n_inv_mod_p[i] = mod_inv(n, *p).unwrap();
            n_scale_inv_mod_p[i] = mod_mul(n_inv_mod_p[i], 1u64 << 32, p);
            n_scale_inv_mod_p[i] = mod_mul(n_scale_inv_mod_p[i], 1u64 << 32, p);
            p_inv_vec[i] = inv(*p);
            let mut power = 1u64;
            let mut power_inv = 1u64;

            for j in 0..n {
                let j_prime: usize = bit_rev_indices[j as usize];
                p_root_pows[i][j_prime] = power;
                let tmp = (power as u128) << 64;
                p_root_scale_pows[i][j_prime] = mod_mul(p_root_pows[i][j_prime], 1u64 << 32, p);
                p_root_scale_pows[i][j_prime] = mod_mul(p_root_scale_pows[i][j_prime], 1u64 << 32, p);
                p_root_pows_inv[i][j_prime] = power_inv;
                p_root_scale_pows_inv[i][j_prime] = mod_mul(p_root_pows_inv[i][j_prime], 1u64 << 32, p);
                p_root_scale_pows_inv[i][j_prime] = mod_mul(p_root_scale_pows_inv[i][j_prime], 1u64 << 32, p);
                if j < n-1 {
                    power = mod_mul(power, p_roots[i], p);
                    power_inv = mod_mul(power_inv, p_roots_inv[i], p);
                }
            }
        }

        let mut q_hat_mod_q: Vec<Vec<u64>> = vec![Vec::new(); l];
        let mut q_hat_inv_mod_q: Vec<Vec<u64>> = vec![Vec::new(); l];

        for f in 0..l {
            q_hat_mod_q[f] = vec![0; f + 1];
            q_hat_inv_mod_q[f] = vec![0; f + 1];

            for i in 0..=f {
                let mut prod = 1;
                for j in 0..=f {
                    if i == j { continue; }
                    let tmp = q_vec[j] % q_vec[i];
                    prod = mod_mul(prod, tmp, &q_vec[i]);
                }
                q_hat_mod_q[f][i] = prod;
                q_hat_inv_mod_q[f][i] = mod_inv(prod, q_vec[i]).unwrap();
            }
        }

        let mut p_hat_mod_p: Vec<u64> = vec![0; k];
        let mut p_hat_inv_mod_p: Vec<u64> = vec![0; k];

        for f in 0..k {
            let mut prod = 1;
            for j in 0..k {
                if f == j { continue; }
                let tmp = p_vec[j] % p_vec[f];
                prod = mod_mul(prod, tmp, &p_vec[f]);
            }
            p_hat_mod_p[f] = prod;
            p_hat_inv_mod_p[f] = mod_inv(prod, p_vec[f]).unwrap();
        }

        let mut q_hat_mod_p: Vec<Vec<Vec<u64>>> = vec![vec![vec![0; k]; l + 1]; l];
        for f in 0..l {
            for i in 0..=f {
                for j in 0..k {
                    let mut prod = 1;
                    for x in 0..=f {
                        if i == x { continue; }
                        let tmp = q_vec[x] % p_vec[j];
                        prod = mod_mul(prod, tmp, &p_vec[j]);
                    }
                    q_hat_mod_p[f][i][j] = prod;
                }
            }
        }

        let mut p_hat_mod_q: Vec<Vec<u64>> = vec![vec![0; l]; k];
        for f in 0..k {
            for i in 0..l {
                let mut prod = 1;
                for s in 0..k {
                    if f == s { continue; }
                    let tmp = p_vec[s] % q_vec[i];
                    prod = mod_mul(prod, tmp, &q_vec[i]);
                }
                p_hat_mod_q[f][i] = prod;
            }
        }


        let mut p_mod_q = vec![0; l];
        let mut p_inv_mod_q = vec![0; l];
        for f in 0..l {
            let mut prod = 1;
            for j in 0..k {
                let tmp = p_vec[j] % q_vec[f];
                prod = mod_mul(prod, tmp, &q_vec[f]);
            }
            p_mod_q[f] = prod;
            p_inv_mod_q[f] = mod_inv(prod, q_vec[f]).unwrap();
        }

        let mut q_mod_p: Vec<Vec<u64>> = vec![vec![0; k]; l];
        let mut q_inv_mod_p: Vec<Vec<u64>> = vec![vec![0; k]; l];

        let mut running_products = vec![1u64; k];

        for f in 0..l {
            let q_f = q_vec[f];

            for i in 0..k {
                let p_i = p_vec[i];
                let tmp = q_f % p_i;

                running_products[i] = mod_mul(running_products[i], tmp, &p_i);

                q_mod_p[f][i] = running_products[i];
                q_inv_mod_p[f][i] = mod_inv(running_products[i], p_i).unwrap();
            }
        }

        let mut q_inv_mod_q: Vec<Vec<u64>> = vec![vec![0; l ]; l ];
        for f in 0..l  {
            q_inv_mod_q[f] = vec![0; l];
            for i in 0..f {
                q_inv_mod_q[f][i] = mod_inv(q_vec[f], q_vec[i]).unwrap();
            }
            for i in f + 1..l  {
                q_inv_mod_q[f][i] = mod_inv(q_vec[f], q_vec[i]).unwrap();
            }
        }

        let mut rot_group: Vec<i64> = vec![0; n_h as usize];
        let mut five_pows: i64 = 1;
        for i in 0..n_h as usize {
            rot_group[i] = five_pows;
            five_pows *= 5;
            five_pows %= m as i64;
        }

        let mut ksi_pows: Vec<Complex<f64>> = vec![Complex::new(0.0, 0.0); (m + 1) as usize];
        for i in 0..m as usize {
            let angle = 2.0 * M_PI * (i as f64) / (m as f64);
            ksi_pows[i] = Complex::new(angle.cos(), angle.sin());
        }

        ksi_pows[m as usize] = ksi_pows[0];

        let mut p2_coeff: Vec<u64> = vec![0; l << log_n];
        for i in 0..l {
            for j in 0..n as usize {
                p2_coeff[j + (i << log_n)] = mod_mul_barrett(p as u64, p as u64, q_vec[i], qr_vec[i], q_twok[i]);
            }
        }

        let mut p2h_coeff: Vec<u64> = vec![0; l << log_n];
        for i in 0..l {
            for j in 0..n as usize {
                p2h_coeff[j + (i << log_n)] = mod_mul_barrett(p as u64 >> 1, p as u64, q_vec[i], qr_vec[i], q_twok[i]);
            }
        }

        let mut pc_coeff: Vec<u64> = vec![0; l << log_n];
        for i in 0..l {
            for j in 0..n as usize {
                pc_coeff[j + (i << log_n)] = mod_mul_barrett((94.2372881 * (p as i64 >> 20) as f64) as u64, (1u64 << 20), q_vec[i], qr_vec[i], q_twok[i]);
            }
        }

        negate_and_equal(&mut pc_coeff, l, 0, log_n, n, &q_vec, &p_vec);

        let mut big_q_pow_vec: Vec<u64> = vec![0u64; log_big_qq + 1];
        info!("log_big_qq: {}", log_big_qq);
        big_q_pow_vec[0] = 1u64;
        for i in 1..(log_big_qq + 1) {
            big_q_pow_vec[i] = big_q_pow_vec[i - 1] << 1;
        }

        let mut fft_bit_rev = vec![0; n as usize];
        let mut j = 0;
        for i in 1..n as usize {
            let mut bit = n as usize >> 1;
            while j >= bit {
                j -= bit;
                bit >>= 1;
            }
            j += bit;
            fft_bit_rev[i] = j;
        }

        let mut taylor_coeffs_map: HashMap<String, Vec<f64>> = HashMap::new();
        taylor_coeffs_map.insert("LOGARITHM".into(), vec![
            0.0, 1.0, -0.5, 1.0/3.0, -1.0/4.0, 1.0/5.0, -1.0/6.0, 1.0/7.0, -1.0/8.0, 1.0/9.0, -1.0/10.0
        ]);

        taylor_coeffs_map.insert("EXPONENT".into(), vec![
            1.0, 1.0, 0.5, 1.0/6.0, 1.0/24.0, 1.0/120.0, 1.0/720.0, 1.0/5040.0,
            1.0/40320.0, 1.0/362880.0, 1.0/3628800.0
        ]);

        taylor_coeffs_map.insert("SIGMOID".into(), vec![
            1.0/2.0, 1.0/4.0, 0.0, -1.0/48.0, 0.0, 1.0/480.0, 0.0,
            -17.0/80640.0, 0.0, 31.0/1451520.0, 0.0
        ]);

        let q_vec = Arc::new(q_vec);
        let p_vec = Arc::new(p_vec);
        let q_inv_vec = Arc::new(q_inv_vec);
        let p_inv_vec = Arc::new(p_inv_vec);
        let qd_vec = Arc::new(qd_vec);
        let pd_vec = Arc::new(pd_vec);
        let q_root_scale_pows = Arc::new(q_root_scale_pows);
        let p_root_scale_pows = Arc::new(p_root_scale_pows);
        let q_root_scale_pows_inv = Arc::new(q_root_scale_pows_inv);
        let p_root_scale_pows_inv = Arc::new(p_root_scale_pows_inv);
        let n_scale_inv_mod_q = Arc::new(n_scale_inv_mod_q);

        let q_mod_p = Arc::new(q_mod_p);
        let qr_vec = Arc::new(qr_vec);
        let pr_vec = Arc::new(pr_vec);
        let q_twok = Arc::new(q_twok);
        let p_twok = Arc::new(p_twok);
        let q_inv_mod_q = Arc::new(q_inv_mod_q);
        let q_hat_inv_mod_q = Arc::new(q_hat_inv_mod_q);
        let p_inv_mod_q = Arc::new(p_inv_mod_q);
        let p_hat_mod_q = Arc::new(p_hat_mod_q);
        let q_hat_mod_p = Arc::new(q_hat_mod_p);
        let n_scale_inv_mod_p = Arc::new(n_scale_inv_mod_p);
        let p_hat_inv_mod_p = Arc::new(p_hat_inv_mod_p);

        let ntt_params = NttParameters {
            n: n as usize,
            log_n,
            q_vec: Arc::clone(&q_vec),
            p_vec: Arc::clone(&p_vec),
            q_inv_vec: Arc::clone(&q_inv_vec),
            p_inv_vec: Arc::clone(&p_inv_vec),
            qd_vec: Arc::clone(&qd_vec),
            pd_vec: Arc::clone(&pd_vec),
            q_root_scale_pows: Arc::clone(&q_root_scale_pows),
            p_root_scale_pows: Arc::clone(&p_root_scale_pows),
            q_root_scale_pows_inv: Arc::clone(&q_root_scale_pows_inv),
            p_root_scale_pows_inv: Arc::clone(&p_root_scale_pows_inv),
            n_scale_inv_mod_q: Arc::clone(&n_scale_inv_mod_q),
            n_scale_inv_mod_p: Arc::clone(&n_scale_inv_mod_p),
            qr_vec: Arc::clone(&qr_vec),
            pr_vec: Arc::clone(&pr_vec),
            q_twok: Arc::clone(&q_twok),
            p_twok: Arc::clone(&p_twok),
            q_inv_mod_q: Arc::clone(&q_inv_mod_q),
            q_hat_inv_mod_q: Arc::clone(&q_hat_inv_mod_q),
            p_inv_mod_q: Arc::clone(&p_inv_mod_q),
            p_hat_mod_q: Arc::clone(&p_hat_mod_q),
            q_hat_mod_p: Arc::clone(&q_hat_mod_p),
            p_hat_inv_mod_p: Arc::clone(&p_hat_inv_mod_p),
            q_mod_p: Arc::clone(&q_mod_p),
        };

        #[cfg(not(feature = "cuda"))]
        let ntt_engine: Arc<dyn NttTransformer> = Arc::new(NttCpu { params: ntt_params });

        Self{
            log_n,
            log_nh,
            l,
            k,
            is_complex,
            n,
            m,
            n_h,
            log_big_q,
            log_big_qq,
            big_q,
            big_qq,
            big_q_pow_vec,
            boot_context_map: Mutex::new(HashMap::new()),
            log_p,
            p,
            sigma,
            log_q_vec,
            q_vec,
            p_vec,
            qr_vec,
            pr_vec,
            q_twok,
            p_twok,
            qk_vec,
            pk_vec,
            qd_vec,
            pd_vec,
            q_inv_vec,
            p_inv_vec,
            q_roots,
            p_roots,
            q_roots_inv,
            p_roots_inv,
            q_root_pows,
            p_root_pows,
            q_root_pows_inv,
            p_root_pows_inv,
            n_inv_mod_q,
            n_inv_mod_p,
            q_root_scale_pows,
            p_root_scale_pows,
            q_root_scale_pows_over_q,
            p_root_scale_pows_over_p,
            q_root_scale_pows_inv,
            p_root_scale_pows_inv,
            n_scale_inv_mod_q,
            n_scale_inv_mod_p,
            q_hat_mod_q,
            p_hat_mod_p,
            q_hat_inv_mod_q,
            p_hat_inv_mod_p,
            q_hat_mod_p,
            p_hat_mod_q,
            p_mod_q,
            p_inv_mod_q,
            q_inv_mod_q,
            q_mod_p,
            q_inv_mod_p,
            rot_group,
            ksi_pows,
            taylor_coeffs_map,
            p2_coeff,
            pc_coeff,
            p2h_coeff,
            ntt_engine,
            fft_bit_rev,
        }
    }

    /// Standard FFT
    pub fn fft(&self, vals: &mut [Complex<f64>], size: usize) {
        self.fast_bit_reverse(vals, size);
        let m = self.m;

        let mut len = 2;
        while len <= size {
            let mover_len = m as usize / len;
            let lenh = len >> 1;
            for i in (0..size).step_by(len) {
                for j in 0..lenh {
                    let idx = j * mover_len;
                    let u = vals[i + j];
                    let mut v = vals[i + j + lenh];
                    v *= self.ksi_pows[idx];
                    vals[i + j] = u + v;
                    vals[i + j + lenh] = u - v;
                }
            }
            len <<= 1;
        }
    }
    
    /// Inverse FFT (lazy)
    pub fn fft_inv_lazy(&self, vals: &mut [Complex<f64>]) {
        let size = vals.len();
        self.fast_bit_reverse(vals, size);
        let m = self.m;

        let mut len = 2;
        while len <= size {
            let mover_len = m as usize / len;
            let lenh = len >> 1;
            for i in (0..size).step_by(len) {
                for j in 0..lenh {
                    let idx = (len - j) * mover_len;
                    let u = vals[i + j];
                    let mut v = vals[i + j + lenh];
                    v *= self.ksi_pows[idx];
                    vals[i + j] = u + v;
                    vals[i + j + lenh] = u - v;
                }
            }
            len <<= 1;
        }
    }

    /// Full inverse FFT (with scaling)
    pub fn fft_inv(&self, vals: &mut [Complex<f64>]) {
        self.fft_inv_lazy(vals);
        let size = vals.len() as f64;
        for v in vals.iter_mut() {
            *v /= size;
        }
    }

    /// FFT with special twiddle indexing
    pub fn fft_special(&self, vals: &mut [Complex<f64>], size: usize) {
        self.fast_bit_reverse(vals, size);
        let m = self.m;

        let mut len = 2;
        while len <= size {
            let lenh = len >> 1;
            let lenq = len << 2;
            for i in (0..size).step_by(len) {
                for j in 0..lenh {
                    let idx = (self.rot_group[j] as usize % lenq) * m as usize / lenq;
                    let u = vals[i + j];
                    let mut v = vals[i + j + lenh];
                    v *= self.ksi_pows[idx];
                    vals[i + j] = u + v;
                    vals[i + j + lenh] = u - v;
                }
            }
            len <<= 1;
        }
    }

    /// Inverse FFT (special, lazy)
    pub fn fft_special_inv_lazy(&self, vals: &mut [Complex<f64>], size: usize) {
        
        let mut len = size;
        while len >= 1 {
            let lenh = len >> 1;
            let lenq = len << 2;
            for i in (0..size).step_by(len) {
                for j in 0..lenh {
                    let idx = (lenq - (self.rot_group[j] as usize % lenq)) * self.m as usize / lenq;
                    let u = vals[i + j] + vals[i + j + lenh];
                    let mut v = vals[i + j] - vals[i + j + lenh];
                    v *= self.ksi_pows[idx];
                    vals[i + j] = u;
                    vals[i + j + lenh] = v;
                }
            }
            len >>= 1;
        }
        self.fast_bit_reverse(vals, size);
    }

    
    /// Full inverse FFT (special)
    pub fn fft_special_inv(&self, vals: &mut [Complex<f64>], size: usize) {
        self.fft_special_inv_lazy(vals, size);
        for v in vals.iter_mut() {
            *v /= size as f64;
        }
    }

    ///

    pub fn encode(&self, a: &mut [u64], v: &[Complex<f64>], slots: usize, l: usize) {
        let mut uvals = v.to_vec(); 
        let gap = self.n_h as usize / slots;

        self.fft_special_inv(&mut uvals, slots);

        for j in 0..slots {
            uvals[j] = uvals[j] * Complex::new(self.p, 0.0f64);
        }

        a[..l * self.n as usize]
            .par_chunks_exact_mut(self.n as usize)
            .enumerate()
            .for_each(|(i, mi)| {
                for (j, (jdx, idx)) in (0..slots)
                    .map(|j| (self.n_h as usize + j * gap, j * gap))
                    .enumerate()
                {
                    let mir = uvals[j].re as i64;
                    let mii = uvals[j].im as i64;
                    mi[idx] = if mir >= 0 { mir as u64 } else { (self.q_vec[i] as i64 + mir) as u64 };
                    mi[jdx] = if mii >= 0 { mii as u64 } else { (self.q_vec[i] as i64 + mii) as u64 };
                }

                // The NTT engine processes this specific channel entirely on one thread
                self.ntt_engine.qi_ntt_and_equal(mi, i);
            });
    }

    pub fn encode_real(&self, ax: &mut [u64], vals: &[f64], slots: usize, l: usize) {
        let tmp: Vec<Complex<f64>> = vals.iter().map(|&x| Complex::new(x, 0.0)).collect();
        self.encode(ax, &tmp, slots, l);
    }

    pub fn encode_single(&self, ax: &mut [u64], val: Complex<f64>, l: usize) {
        let vr = (val.re * self.p) as i64;
        let vi = (val.im * self.p) as i64;

        for i in 0..l {
            let ai = &mut ax[i * self.n as usize ..(i + 1) * self.n as usize];
            ai[0] = if vr >= 0 {
                vr as u64
            } else {
                (self.q_vec[i] as i64 + vr) as u64
            };
            ai[self.n_h as usize] = if vi >= 0 {
                vi as u64
            } else {
                (self.q_vec[i] as i64 + vi) as u64
            };
            self.ntt_engine.qi_ntt_and_equal(ai, i);
        }
    }

    pub fn decode(&self, a: &[u64], v: &mut [Complex<f64>], slots: usize, _l: usize) {
        let mut tmp = a[0..self.n as usize].to_vec();
        let gap = self.n_h as usize / slots;

        self.ntt_engine.qi_intt_and_equal(&mut tmp, 0);

        let pr = self.q_vec[0];
        let pr2 = pr / 2;

        for (j, (jdx, idx)) in (0..slots)
            .map(|j| (self.n_h as usize + j * gap, j * gap))
            .enumerate()
        {
            // Real part
            let mir = if tmp[idx] <= pr2 {
                (tmp[idx] as f64) / self.p
            } else {
                ((tmp[idx] as f64) - (pr as f64)) / self.p
            };
            // Imaginary part
            let mii = if tmp[jdx] <= pr2 {
                (tmp[jdx] as f64) / self.p
            } else {
                ((tmp[jdx] as f64) - (pr as f64)) / self.p
            };
            v[j] = Complex::new(mir, mii);
        }
        self.fft_special(v, slots);
    }

    pub fn decode_single(&self, ax: &[u64], val: &mut Complex<f64>, _l: usize) {
        let mut tmp = ax[0..self.n as usize].to_vec();
        self.ntt_engine.qi_intt_and_equal(&mut tmp, 0);

        let pr = self.q_vec[0];
        let pr2 = pr / 2;

        let vr = if tmp[0] <= pr2 {
            (tmp[0] as f64) / self.p
        } else {
            ((tmp[0] as f64) - (pr as f64)) / self.p
        };
        let vi = if tmp[self.n_h as usize] <= pr2 {
            (tmp[self.n_h as usize] as f64) / self.p
        } else {
            ((tmp[self.n_h as usize] as f64) - (pr as f64)) / self.p
        };

        *val = Complex::new(vr, vi);
    }
    
    /// res[i] = (a[i] == 0) ? 0 : qVec[index] - a[i]
    pub fn qi_negate(&self, res: &mut [u64], a: &[u64], index: usize) {
        let q = self.q_vec[index];
        for (ri, &ai) in res.iter_mut().zip(a.iter()) {
            *ri = if ai == 0 { 0 } else { q.wrapping_sub(ai) };
        }
    }

    /// res[i] = (a[i] == 0) ? 0 : pVec[index] - a[i]
    pub fn pi_negate(&self, res: &mut [u64], a: &[u64], index: usize) {
        let p = self.p_vec[index];
        for (ri, &ai) in res.iter_mut().zip(a.iter()) {
            *ri = if ai == 0 { 0 } else { p.wrapping_sub(ai) };
        }
    }

    /// Block-wise negate into `res`:
    /// - First `l` blocks of size `2^log_n` use qi_negate
    /// - Next `k` blocks use pi_negate
    pub fn negate(&self, res: &mut [u64], a: &[u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        assert!(res.len() >= (l + k) * block_size);
        assert!(a.len() >= (l + k) * block_size);

        for i in 0..l {
            let start = i * block_size;
            self.qi_negate(&mut res[start..start + block_size], &a[start..start + block_size], i);
        }

        for i in 0..k {
            let start = (l + i) * block_size;
            self.pi_negate(&mut res[start..start + block_size], &a[start..start + block_size], i);
        }
    }

    pub fn qi_add_const(&self, res: &mut [u64], a: &[u64], c: u64, index: usize) {
        let q = self.q_vec[index];
        let len = res.len().min(a.len());
        let res = &mut res[..len];
        let a = &a[..len];

        for (ri, &ai) in res.iter_mut().zip(a.iter()) {
            *ri = mod_add(ai, c, q);
        }
    }

    pub fn pi_add_const(&self, res: &mut [u64], a: &[u64], c: u64, index: usize) {
        let p = self.p_vec[index];
        for (ri, &ai) in res.iter_mut().zip(a.iter()) {
            *ri = mod_add(ai, c, p);
        }
    }

    pub fn add_const(&self, res: &mut [u64], a: &[u64], c: u64, l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        for i in 0..l {
            let start = i * block_size;
            self.qi_add_const(&mut res[start..start + block_size], &a[start..start + block_size], c, i);
        }
        for i in 0..k {
            let start = (l + i) * block_size;
            self.pi_add_const(&mut res[start..start + block_size], &a[start..start + block_size], c, i);
        }
    }

    pub fn qi_add_const_and_equal(&self, a: &mut [u64], c: u64, index: usize) {
        let q = self.q_vec[index];
        for ai in a.iter_mut() {
            *ai = mod_add(*ai, c, q);
        }
    }

    pub fn pi_add_const_and_equal(&self, a: &mut [u64], c: u64, index: usize) {
        let p = self.p_vec[index];
        for ai in a.iter_mut() {
            *ai = mod_add(*ai, c, p);
        }
    }

    pub fn add_const_and_equal(&self, a: &mut [u64], c: u64, l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        for i in 0..l {
            let start = i * block_size;
            self.qi_add_const_and_equal(&mut a[start..start + block_size], c, i);
        }
        for i in 0..k {
            let start = (l + i) * block_size;
            self.pi_add_const_and_equal(&mut a[start..start + block_size], c, i);
        }
    }

    pub fn qi_sub_const(&self, res: &mut [u64], a: &[u64], c: u64, index: usize) {
        let q = self.q_vec[index];
        for (ri, &ai) in res.iter_mut().zip(a.iter()) {
            *ri = mod_sub(ai, c, q);
        }
    }

    pub fn pi_sub_const(&self, res: &mut [u64], a: &[u64], c: u64, index: usize) {
        let p = self.p_vec[index];
        for (ri, &ai) in res.iter_mut().zip(a.iter()) {
            *ri = mod_sub(ai, c, p);
        }
    }

    pub fn sub_const(&self, res: &mut [u64], a: &[u64], c: u64, l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        for i in 0..l {
            let start = i * block_size;
            self.qi_sub_const(&mut res[start..start + block_size], &a[start..start + block_size], c, i);
        }
        for i in 0..k {
            let start = (l + i) * block_size;
            self.pi_sub_const(&mut res[start..start + block_size], &a[start..start + block_size], c, i);
        }
    }

    pub fn qi_sub_const_and_equal(&self, a: &mut [u64], c: u64, index: usize) {
        let q = self.q_vec[index];
        for ai in a.iter_mut() {
            *ai = mod_sub(*ai, c, q);
        }
    }

    pub fn pi_sub_const_and_equal(&self, a: &mut [u64], c: u64, index: usize) {
        let p = self.p_vec[index];
        for ai in a.iter_mut() {
            *ai = mod_sub(*ai, c, p);
        }
    }

    pub fn sub_const_and_equal(&self, a: &mut [u64], c: u64, l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        for i in 0..l {
            let start = i * block_size;
            self.qi_sub_const_and_equal(&mut a[start..start + block_size], c, i);
        }
        for i in 0..k {
            let start = (l + i) * block_size;
            self.pi_sub_const_and_equal(&mut a[start..start + block_size], c, i);
        }
    }

    pub fn qi_add(&self, res: &mut [u64], a: &[u64], b: &[u64], index: usize) {
        let q = self.q_vec[index];
        res.copy_from_slice(a);
        self.add_mod(res, b, q);
    }

    // --- Addition ---

    pub fn pi_add(&self, res: &mut [u64], a: &[u64], b: &[u64], index: usize) {
        let p = self.p_vec[index];
        res.copy_from_slice(a);
        self.add_mod(res, b, p);
    }

    pub fn add(&self, res: &mut [u64], a: &[u64], b: &[u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        for i in 0..l {
            let s = i * block_size;
            self.qi_add(&mut res[s..s + block_size], &a[s..s + block_size], &b[s..s + block_size], i);
        }
        for i in 0..k {
            let s = (l + i) * block_size;
            self.pi_add(&mut res[s..s + block_size], &a[s..s + block_size], &b[s..s + block_size], i);
        }
    }

    pub fn qi_add_and_equal(&self, a: &mut [u64], b: &[u64], index: usize) {
        let q = self.q_vec[index];
        self.add_mod(a, b, q);
    }

    pub fn pi_add_and_equal(&self, a: &mut [u64], b: &[u64], index: usize) {
        let p = self.p_vec[index];
        self.add_mod(a, b, p);
    }

    pub fn add_and_equal(&self, a: &mut [u64], b: &[u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        let total_blocks = l + k;

        a[..total_blocks * block_size]
            .par_chunks_exact_mut(block_size)
            .zip(b[..total_blocks * block_size].par_chunks_exact(block_size))
            .enumerate()
            .for_each(|(i, (a_chunk, b_chunk))| {
                if i < l {
                    self.qi_add_and_equal(a_chunk, b_chunk, i);
                } else {
                    self.pi_add_and_equal(a_chunk, b_chunk, i - l);
                }
            });
    }

    // --- Subtraction ---

    pub fn qi_sub(&self, res: &mut [u64], a: &[u64], b: &[u64], index: usize) {
        let q = self.q_vec[index];
        res.copy_from_slice(a);
        self.sub_mod(res,b, q);
    }

    pub fn pi_sub(&self, res: &mut [u64], a: &[u64], b: &[u64], index: usize) {
        let p = self.p_vec[index];
        res.copy_from_slice(a);
        self.sub_mod(res, b, p);
    }

    pub fn sub(&self, res: &mut [u64], a: &[u64], b: &[u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        let total_blocks = l + k;
        let total_len = total_blocks * block_size;

        res[..total_len]
            .par_chunks_exact_mut(block_size)
            .zip(a[..total_len].par_chunks_exact(block_size))
            .zip(b[..total_len].par_chunks_exact(block_size))
            .enumerate()
            .for_each(|(i, ((res_chunk, a_chunk), b_chunk))| {
                if i < l {
                    self.qi_sub(res_chunk, a_chunk, b_chunk, i);
                } else {
                    self.pi_sub(res_chunk, a_chunk, b_chunk, i - l);
                }
            });
    }

    pub fn qi_sub_and_equal(&self, a: &mut [u64], b: &[u64], index: usize) {
        let q = self.q_vec[index];
        self.sub_mod(a, b, q);
    }

    pub fn pi_sub_and_equal(&self, a: &mut [u64], b: &[u64], index: usize) {
        let p = self.p_vec[index];
        self.sub_mod(a, b, p);
    }

    pub fn sub_and_equal(&self, a: &mut [u64], b: &[u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        let total_blocks = l + k;
        let total_len = total_blocks * block_size;

        // Slice exactly to total_len to guarantee matching lengths
        a[..total_len]
            .par_chunks_exact_mut(block_size)
            .zip(b[..total_len].par_chunks_exact(block_size))
            .enumerate()
            .for_each(|(i, (a_chunk, b_chunk))| {
                if i < l {
                    self.qi_sub_and_equal(a_chunk, b_chunk, i);
                } else {
                    self.pi_sub_and_equal(a_chunk, b_chunk, i - l);
                }
            });
    }

    // --- Sub2 (write result into b) ---

    pub fn qi_sub2_and_equal(&self, a: &[u64], b: &mut [u64], index: usize) {
        let q = self.q_vec[index];
        for (bi, &ai) in b.iter_mut().zip(a.iter()) {
            *bi = mod_sub(ai, *bi, q);
        }
    }

    pub fn pi_sub2_and_equal(&self, a: &[u64], b: &mut [u64], index: usize) {
        let p = self.p_vec[index];
        for (bi, &ai) in b.iter_mut().zip(a.iter()) {
            *bi = mod_sub(ai, *bi, p);
        }
    }

    pub fn sub2_and_equal(&self, a: &[u64], b: &mut [u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        let total_blocks = l + k;
        let total_len = total_blocks * block_size;

        b[..total_len]
            .par_chunks_exact_mut(block_size)
            .zip(a[..total_len].par_chunks_exact(block_size))
            .enumerate()
            .for_each(|(i, (b_chunk, a_chunk))| {
                if i < l {
                    self.qi_sub2_and_equal(a_chunk, b_chunk, i);
                } else {
                    self.pi_sub2_and_equal(a_chunk, b_chunk, i - l);
                }
            });
    }

    pub fn qi_mul_const(&self, res: &mut [u64], a: &[u64], cnst: u64, index: usize) {
        let q = self.q_vec[index];
        let qr = self.qr_vec[index];
        let twok = self.q_twok[index];

        for (ri, &ai) in res.iter_mut().zip(a.iter()) {
            *ri = mod_mul_barrett(ai, cnst, q, qr, twok);
        }
    }

    pub fn pi_mul_const(&self, res: &mut [u64], a: &[u64], cnst: u64, index: usize) {
        let p = self.p_vec[index];
        let pr = self.pr_vec[index];
        let twok = self.p_twok[index];

        for (ri, &ai) in res.iter_mut().zip(a.iter()) {
            *ri = mod_mul_barrett(ai, cnst, p, pr, twok);
        }
    }

    pub fn mul_const(&self, res: &mut [u64], a: &[u64], cnst: u64, l: usize, k: usize) {
        let block_size = 1 << self.log_n; // This is equivalent to self.n as usize
        let total_blocks = l + k;
        let total_len = total_blocks * block_size;

        res[..total_len]
            .par_chunks_exact_mut(block_size)
            .zip(a[..total_len].par_chunks_exact(block_size))
            .enumerate()
            .for_each(|(i, (res_chunk, a_chunk))| {
                if i < l {
                    self.qi_mul_const(res_chunk, a_chunk, cnst, i);
                } else {
                    self.pi_mul_const(res_chunk, a_chunk, cnst, i - l);
                }
            });
    }

    pub fn qi_mul_const_and_equal(&self, a: &mut [u64], cnst: u64, index: usize) {
        let q = self.q_vec[index];
        let qr = self.qr_vec[index];
        let twok = self.q_twok[index];
        for x in a.iter_mut() {
            *x = mod_mul_barrett(*x, cnst, q, qr, twok);
        }
    }

    pub fn pi_mul_const_and_equal(&self, a: &mut [u64], cnst: u64, index: usize) {
        let p = self.p_vec[index];
        let pr = self.pr_vec[index];
        let twok = self.p_twok[index];
        for x in a.iter_mut() {
            *x = mod_mul_barrett(*x, cnst, p, pr, twok);
        }
    }

    pub fn mul_const_and_equal(&self, a: &mut [u64], cnst: u64, l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        let total_blocks = l + k;
        let total_len = total_blocks * block_size;

        // Just chunk the single array and iterate
        a[..total_len]
            .par_chunks_exact_mut(block_size)
            .enumerate()
            .for_each(|(i, a_chunk)| {
                if i < l {
                    self.qi_mul_const_and_equal(a_chunk, cnst, i);
                } else {
                    self.pi_mul_const_and_equal(a_chunk, cnst, i - l);
                }
            });
    }

    pub fn qi_mul(&self, res: &mut [u64], a: &[u64], b: &[u64], index: usize) {
        let q = self.q_vec[index];
        let qr = self.qr_vec[index];
        let twok = self.q_twok[index];
        for (r, (&ai, &bi)) in res.iter_mut().zip(a.iter().zip(b.iter())) {
            *r = mod_mul_barrett(ai, bi, q, qr, twok);
        }
    }

    pub fn pi_mul(&self, res: &mut [u64], a: &[u64], b: &[u64], index: usize) {
        let p = self.p_vec[index];
        let pr = self.pr_vec[index];
        let twok = self.p_twok[index];
        for (r, (&ai, &bi)) in res.iter_mut().zip(a.iter().zip(b.iter())) {
            *r = mod_mul_barrett(ai, bi, p, pr, twok);
        }
    }

    pub fn mul(&self, res: &mut [u64], a: &[u64], b: &[u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        let total_blocks = l + k;
        let total_len = total_blocks * block_size;

        res[..total_len]
            .par_chunks_exact_mut(block_size)
            .zip(a[..total_len].par_chunks_exact(block_size))
            .zip(b[..total_len].par_chunks_exact(block_size))
            .enumerate()
            .for_each(|(i, ((res_chunk, a_chunk), b_chunk))| {
                if i < l {
                    self.qi_mul(res_chunk, a_chunk, b_chunk, i);
                } else {
                    self.pi_mul(res_chunk, a_chunk, b_chunk, i - l);
                }
            });
    }

    pub fn mul_key(&self, res: &mut [u64], a: &[u64], key: &[u64], l: usize) {
        let block_size = 1 << self.log_n;
        let total_blocks = l + self.k;
        let total_len = total_blocks * block_size;

        // Zip res and a together, but leave key out of the zip
        res[..total_len]
            .par_chunks_exact_mut(block_size)
            .zip(a[..total_len].par_chunks_exact(block_size))
            .enumerate()
            .for_each(|(i, (res_chunk, a_chunk))| {
                if i < l {
                    // For the 'l' blocks, key maps 1:1
                    let key_start = i * block_size;
                    let key_chunk = &key[key_start..key_start + block_size];

                    self.qi_mul(res_chunk, a_chunk, key_chunk, i);
                } else {
                    // For the 'k' blocks, the key skips ahead to self.l
                    let k_idx = i - l;
                    let key_start = (k_idx + self.l) * block_size;
                    let key_chunk = &key[key_start..key_start + block_size];

                    self.pi_mul(res_chunk, a_chunk, key_chunk, k_idx);
                }
            });
    }

    pub fn qi_mul_and_equal(&self, a: &mut [u64], b: &[u64], index: usize) {
        let q = self.q_vec[index];
        let qr = self.qr_vec[index];
        let twok = self.q_twok[index];
        self.mul_and_reduce(a, b, q, qr, twok);
    }

    pub fn pi_mul_and_equal(&self, a: &mut [u64], b: &[u64], index: usize) {
        let p = self.p_vec[index];
        let pr = self.pr_vec[index];
        let twok = self.p_twok[index];
        self.mul_and_reduce(a, b, p, pr, twok);
    }

    pub fn mul_and_equal(&self, a: &mut [u64], b: &[u64], l: usize, k: usize) {
        let n_usize = self.n as usize;
        let total_blocks = l + k;

        a[..total_blocks * n_usize]
            .par_chunks_exact_mut(n_usize)
            .zip(b[..total_blocks * n_usize].par_chunks_exact(n_usize))
            .enumerate()
            .for_each(|(i, (a_chunk, b_chunk))| {
                if i < l {
                    self.qi_mul_and_equal(a_chunk, b_chunk, i);
                } else {
                    self.pi_mul_and_equal(a_chunk, b_chunk, i - l);
                }
            });
    }

    pub fn qi_square(&self, res: &mut [u64], a: &[u64], index: usize) {
        let q = self.q_vec[index];
        let qr = self.qr_vec[index];
        let twok = self.q_twok[index];
        for (r, &ai) in res.iter_mut().zip(a.iter()) {
            *r = mod_mul_barrett(ai, ai, q, qr, twok);
        }
    }

    pub fn pi_square(&self, res: &mut [u64], a: &[u64], index: usize) {
        let p = self.p_vec[index];
        let pr = self.pr_vec[index];
        let twok = self.p_twok[index];
        for (r, &ai) in res.iter_mut().zip(a.iter()) {
            *r = mod_mul_barrett(ai, ai, p, pr, twok);
        }
    }

    pub fn square(&self, res: &mut [u64], a: &[u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n; // Same as self.n as usize
        let total_blocks = l + k;
        let total_len = total_blocks * block_size;

        res[..total_len]
            .par_chunks_exact_mut(block_size)
            .zip(a[..total_len].par_chunks_exact(block_size))
            .enumerate()
            .for_each(|(i, (res_chunk, a_chunk))| {
                if i < l {
                    self.qi_square(res_chunk, a_chunk, i);
                } else {
                    self.pi_square(res_chunk, a_chunk, i - l);
                }
            });
    }

    pub fn qi_square_and_equal(&self, a: &mut [u64], index: usize) {
        let q = self.q_vec[index];
        let qr = self.qr_vec[index];
        let twok = self.q_twok[index];
        for ai in a.iter_mut() {
            *ai = mod_mul_barrett(*ai, *ai, q, qr, twok);
        }
    }

    pub fn pi_square_and_equal(&self, a: &mut [u64], index: usize) {
        let p = self.p_vec[index];
        let pr = self.pr_vec[index];
        let twok = self.p_twok[index];
        for ai in a.iter_mut() {
            *ai = mod_mul_barrett(*ai, *ai, p, pr, twok);
        }
    }

    pub fn square_and_equal(&self, a: &mut [u64], l: usize, k: usize) {
        let block_size = 1 << self.log_n;
        let total_blocks = l + k;
        let total_len = total_blocks * block_size;

        a[..total_len]
            .par_chunks_exact_mut(block_size)
            .enumerate()
            .for_each(|(i, chunk)| {
                if i < l {
                    self.qi_square_and_equal(chunk, i);
                } else {
                    self.pi_square_and_equal(chunk, i - l);
                }
            });
    }

    pub fn eval_and_equal(&self, a: &mut [u64], l: usize) {
        self.intt_and_equal(a, l, 0);

        for i in 0..l {
            let offset = i << self.log_n;
            let ai = &mut a[offset..offset + self.n as usize];
            self.mul_const_and_reduce(ai, self.p_mod_q[i], self.q_vec[i], self.qr_vec[i], self.q_twok[i]);
        }
        self.ntt_and_equal(a, l, 0);
    }

    pub fn raise_and_equal(&self, a: &mut Vec<u64>, l: usize) {
        let n = self.n as usize;
        let k = self.k;

        let required_len = (l + k) * n;

        if a.len() < required_len {
            a.resize(required_len, 0);
        }

        self.ntt_engine.raise_basis(a, l, self.k);
    }

    pub fn back(&self, res: &mut [u64], a: &[u64], l: usize) {
        let total_len = (l + self.k) << self.log_n;
        let mut tmp = vec![0u64; total_len];
        tmp.copy_from_slice(&a[..total_len]);

        self.intt_and_equal(&mut tmp, l, self.k);

        let mut tmp3 = vec![0u64; self.k << self.log_n];

        for k in 0..self.k {
            let tmpk = &tmp[(k + l) << self.log_n..(k + l + 1) << self.log_n];
            let tmp3k = &mut tmp3[k << self.log_n..(k + 1) << self.log_n];

            tmp3k.copy_from_slice(tmpk);

            self.mul_const_and_reduce(
                tmp3k,
                self.p_hat_inv_mod_p[k],
                self.p_vec[k],
                self.pr_vec[k],
                self.p_twok[k],
            );
        }

        for i in 0..l {
            let resi = &mut res[i << self.log_n..(i + 1) << self.log_n];
            let tmpi = &tmp[i << self.log_n..(i + 1) << self.log_n];

            for n in 0..self.n as usize {
                let mut sum = (tmp3[n] as u128) * (self.p_hat_mod_q[0][i] as u128);
                for k in 1..self.k {
                    sum += (tmp3[n + (k << self.log_n)] as u128) * (self.p_hat_mod_q[k][i] as u128);
                }

                resi[n] = mod_barrett(sum, self.q_vec[i], self.qr_vec[i], self.q_twok[i]);
                resi[n] = mod_sub(tmpi[n], resi[n], self.q_vec[i]);
            }

            self.mul_const_and_reduce(
                resi,
                self.p_inv_mod_q[i],
                self.q_vec[i],
                self.qr_vec[i],
                self.q_twok[i]
            );
        }

        self.ntt_and_equal(res, l, 0);
    }

    pub fn back_and_equal(&self, a: &mut Vec<u64>, l: usize) {
        self.ntt_engine.lower_basis_rescale(a, l, self.k);
    }

    pub fn re_scale_and_equal(&self, a: &mut Vec<u64>, l: usize) {
        self.ntt_engine.rescale_and_equal(a, l);
    }


    pub fn mod_down_and_equal(&self, a: &mut Vec<u64>, l: usize, dl: usize) {
        let mut ra = vec![0u64; (l - dl) << self.log_n];
        ra.copy_from_slice(&a[..(l - dl) << self.log_n]);
        *a = ra;
    }

    pub fn mod_down(&self, a: &[u64], l: usize, dl: usize) -> Vec<u64> {
        let mut ra = vec![0u64; (l - dl) << self.log_n];
        ra.copy_from_slice(&a[..(l - dl) << self.log_n]);
        ra
    }

    pub fn left_rot(&self, res: &mut [u64], a: &[u64], l: usize, rot_slots: usize) {
        let mut tmp = vec![0u64; l << self.log_n];
        tmp.copy_from_slice(&a[..l << self.log_n]);
        self.ntt_engine.intt_and_equal(&mut tmp, l, 0);
        
        let pow = self.rot_group[rot_slots];
        for i in 0..l {
            let resi = &mut res[i << self.log_n..(i + 1) << self.log_n];
            let tmpi = &tmp[i << self.log_n..(i + 1) << self.log_n];
            for n in 0..self.n as usize {
                let npow = n as i64 * pow;
                let shift = npow % self.m as i64;
                if shift < self.n as i64 {
                    resi[shift as usize] = tmpi[n];
                } else {
                    resi[shift as usize - self.n as usize] = self.q_vec[i] - tmpi[n];
                }
            }
        }

        self.ntt_engine.ntt_and_equal(res, l, 0);
    }

    pub fn left_rot_and_equal(&self, a: &mut Vec<u64>, l: usize, rot_slots: usize) {
        let mut tmp = vec![0u64; l << self.log_n];
        tmp.copy_from_slice(&a[..l << self.log_n]);

        let idx = rot_slots % self.n_h as usize;
        for n in 0..self.n {
            let reversed = bit_reverse(n as u32) >> (32 - self.log_n);
            let mut index_raw = self.rot_group[idx] * (2 * reversed as usize + 1) as i64;
            index_raw &= (self.m - 1) as i64;
            let index = bit_reverse(((index_raw - 1) >> 1) as u32) >> (32 - self.log_n);
            for i in 0..l {
                a[n as usize + (i << self.log_n)] = tmp[index as usize + (i << self.log_n)];
            }
        }
    }

    pub fn conjugate(&self, res: &mut [u64], a: &[u64], l: usize) {
        for i in 0..l {
            let resi = &mut res[i << self.log_n..(i + 1) << self.log_n];
            let ai = &a[i << self.log_n..(i + 1) << self.log_n];
            for n in 0..self.n as usize {
                resi[n] = ai[self.n as usize - 1 - n];
            }
        }
    }

    pub fn conjugate_and_equal(&self, a: &mut [u64], l: usize) {
        let n = self.n as usize;
        assert!(a.len() >= n * l);
        a[..l * n].par_chunks_exact_mut(n).for_each(|ai| {
            let half = n / 2;
            for j in 0..half {
                ai.swap(j, n - 1 - j);
            }
        });
    }

    pub fn mul_by_monomial(&self, res: &mut [u64], a: &[u64], l: usize, _mdeg: usize) {
        for i in 0..l {
            let resi = &mut res[i << self.log_n..(i + 1) << self.log_n];
            let ai = &a[i << self.log_n..(i + 1) << self.log_n];
            for n in 0..self.n as usize {
                resi[n] = mod_mul_barrett(
                    ai[n],
                    self.q_root_pows[i][n],
                    self.q_vec[i],
                    self.qr_vec[i],
                    self.q_twok[i],
                );
            }
        }
    }
    
    pub fn mul_by_monomial_and_equal(&self, a: &mut [u64], l: usize, _mdeg: usize) {
        for i in 0..l {
            let ai = &mut a[i << self.log_n..(i + 1) << self.log_n];
            for n in 0..self.n as usize {
                ai[n] = mod_mul_barrett(
                    ai[n],
                    self.q_root_pows[i][n],
                    self.q_vec[i],
                    self.qr_vec[i],
                    self.q_twok[i],
                );
            }
        }
    }

    pub fn bootstrapping(&self, log_slots: usize, log_p: usize) {
        let mut boot_context_map: HashMap<usize, BootContext> = HashMap::new();
        {
            let map = self.boot_context_map.lock().unwrap();
            if map.contains_key(&log_slots) {
                return;
            }
        }

        let slots = 1 << log_slots;
        let d_slots = slots << 1;
        let gap = self.n_h as usize >> log_slots;
        let log_k = log_slots >> 1;
        let k = 1 << log_k;

        let mut boot_p_vec: Vec<Vec<u64>> = vec![vec![0u64; self.n as usize]; slots];
        let mut boot_p_inv_vec: Vec<Vec<u64>> = vec![vec![0u64; self.n as usize]; slots];
        let mut p1: Vec<u64> = vec![0u64; self.n as usize];
        let mut p2: Vec<u64> = vec![0u64; self.n as usize];

        let mut p_vals: Vec<Complex<f64>> = vec![Complex::new(0.0, 0.0); d_slots];
        let c = 0.25/ M_PI;
        if log_slots < self.log_nh {
            let d_gap = gap >> 1;
            for ki in (0..slots).step_by(k) {
                for pos in ki..(ki + k) {
                    for i in 0..(slots - pos) {
                        let deg = ((self.m as i64 - self.rot_group[i + pos]) * (i as i64) * gap as i64).rem_euclid(self.m as i64);
                        p_vals[i] = self.ksi_pows[deg as usize];
                        p_vals[i + slots].re = -p_vals[i].im;
                        p_vals[i + slots].im = p_vals[i].re;
                    }

                    for i in (slots - pos)..slots {
                        let deg = ((self.m as i64 - self.rot_group[i + pos - slots]) * (i as i64) * gap as i64).rem_euclid(self.m as i64);
                        p_vals[i] = self.ksi_pows[deg as usize];
                        p_vals[i + slots].re = -p_vals[i].im;
                        p_vals[i + slots].im = p_vals[i].re;
                    }

                    right_rotate_and_equal(&mut p_vals, d_slots, ki);
                    self.fft_special_inv(&mut p_vals, d_slots);
                    // Fill coefficients
                    let mut jdx = self.n_h as usize;
                    let mut idx = 0;
                    for i in 0..d_slots {
                        boot_p_vec[pos][idx] = scale_up_to_big_int(p_vals[i].re, log_p);
                        boot_p_vec[pos][jdx] = scale_up_to_big_int(p_vals[i].im, log_p);
                        jdx += d_gap;
                        idx += d_gap;
                    }
                }
            }

            for i in 0..slots {
                p_vals[i] = Complex::new(0.0, 0.0);
                p_vals[i + slots] = Complex::new(0.0, -c);
            }

            self.fft_special_inv(&mut p_vals, slots);

            for i in 0..d_slots {
                let jdx = self.n_h as usize + i * d_gap;
                let idx = i * d_gap;
                p1[idx] = scale_up_to_big_int(p_vals[i].re, log_p);
                p1[jdx] = scale_up_to_big_int(p_vals[i].im, log_p);
            }

            for i in 0..slots {
                p_vals[i] = Complex::new(c,0.0);
                p_vals[i + slots] = Complex::new(0.0, 0.0);
            }
            self.fft_special_inv(&mut p_vals, slots);

            for i in 0..d_slots {
                let jdx = self.n_h as usize + i * d_gap;
                let idx = i * d_gap;
                p2[idx] = scale_up_to_big_int(p_vals[i].re, log_p);
                p2[jdx] = scale_up_to_big_int(p_vals[i].im, log_p);
            }
        }
        else {
            for ki in (0..slots).step_by(k) {
                for pos in ki..(ki + k) {
                    // First loop
                    for i in 0..(slots - pos) {
                        let deg = ((self.m as i64 - self.rot_group[i + pos]) * (i as i64) * (gap as i64)).rem_euclid(self.m as i64);
                        p_vals[i] = self.ksi_pows[deg as usize];
                    }
                    // Second loop
                    for i in (slots - pos)..slots {
                        let deg = ((self.m as i64 - self.rot_group[i + pos - slots]) * (i as i64) * (gap as i64)).rem_euclid(self.m as i64);
                        p_vals[i] = self.ksi_pows[deg as usize];
                    }
                    right_rotate_and_equal(&mut p_vals, slots, ki);
                    self.fft_special_inv(&mut p_vals, slots);
                    let mut jdx = self.n_h as usize;
                    let mut idx = 0;
                    for i in 0..slots {
                        boot_p_vec[pos][idx] = scale_up_to_big_int(p_vals[i].re, log_p);
                        boot_p_vec[pos][jdx] = scale_up_to_big_int(p_vals[i].im, log_p);
                        jdx += gap;
                        idx += gap;
                    }
                }
            }
        }

        for ki in (0..slots).step_by(k) {
            for pos in ki..(ki + k) {
                // First loop
                for i in 0..(slots - pos) {
                    let deg = (self.rot_group[i] * ((i + pos) as i64) * (gap as i64)).rem_euclid(self.m as i64);
                    p_vals[i] = self.ksi_pows[deg as usize];
                }
                for i in (slots - pos)..slots {
                    let deg = (self.rot_group[i] * ((i + pos - slots) as i64) * (gap as i64)).rem_euclid(self.m as i64);
                    p_vals[i] = self.ksi_pows[deg as usize];
                }
                right_rotate_and_equal(&mut p_vals, slots, ki);
                self.fft_special_inv(&mut p_vals, slots);

                let mut jdx = self.n_h as usize;
                let mut idx = 0;
                for i in 0..slots {
                    boot_p_inv_vec[pos][idx] = scale_up_to_big_int(p_vals[i].re, log_p);
                    boot_p_inv_vec[pos][jdx] = scale_up_to_big_int(p_vals[i].im, log_p);
                    jdx += gap;
                    idx += gap;
                }
            }
        }
        let boot_context = BootContext{
            log_big_q: self.log_big_q,
            boot_p_vec,
            boot_p_inv_vec,
            boot_p1: p1,
            boot_p2: p2,
            boot_log_p: log_p,
        };
        let mut map = self.boot_context_map.lock().unwrap();
        map.insert(log_slots, boot_context);
    }


    pub fn mult_by_monomial_and_equal(p: &mut Vec<u64>, monomial_deg: usize, degree: usize) {
        let mut shift = monomial_deg % (2 * degree);
        if shift == 0 {
            return;
        }

        let mut tmpx = vec![0u64; degree];
        if shift < degree {
            tmpx.copy_from_slice(&p[..degree]);
        } else {
            // tmpx = -p (using wrapping negation)
            for i in 0..degree {
                tmpx[i] = 0u64.wrapping_sub(p[i]);
            }
        }

        shift %= degree;
        let shift_usize = shift;

        for i in 0..shift_usize {
            tmpx[i] = tmpx[degree - shift_usize + i].wrapping_neg(); // tmpx temporary negation
        }

        for i in 0..shift_usize {
            p[i] = tmpx[i];
        }

        for i in shift_usize..degree {
            p[i] = tmpx[i];
        }
    }

    #[inline(always)]
    pub fn fast_bit_reverse(&self, vals: &mut [Complex<f64>], size: usize) {
        if size <= 1 {
            return;
        }
        let shift = usize::BITS - size.trailing_zeros();

        for i in 1..size {
            let j = i.reverse_bits() >> shift;

            if i < j {
                vals.swap(i, j);
            }
        }
    }

    pub fn sample_gauss(&self, res: &mut [u64], l: usize, k: usize) {
        let n = self.n as usize;
        let chunk_size = 1 << self.log_n;
        let mut rng = rand::thread_rng();

        let mut gauss_samples = vec![0i64; n];

        for i in (0..n).step_by(2) {
            let r1 = 1.0 - rng.random::<f64>();
            let r2 = 1.0 - rng.random::<f64>();

            let theta = 2.0 * std::f64::consts::PI * r1;
            let rr = (-2.0 * r2.ln()).sqrt() * self.sigma;

            let g1 = (rr * theta.cos()).round() as i64;
            let g2 = (rr * theta.sin()).round() as i64;

            gauss_samples[i] = g1;
            if i + 1 < n {
                gauss_samples[i + 1] = g2;
            }
        }

        let mut chunks = res.chunks_exact_mut(chunk_size);

        for j in 0..l {
            if let Some(chunk) = chunks.next() {
                let q = self.q_vec[j];

                for (val, &g) in chunk.iter_mut().zip(&gauss_samples) {
                    let sign_mask = (g >> 63) as u64;
                    *val = (q & sign_mask).wrapping_add(g as u64);
                }
            }
        }

        // 4. Process next `k` segments
        for j in 0..k {
            if let Some(chunk) = chunks.next() {
                let p = self.p_vec[j];

                for (val, &g) in chunk.iter_mut().zip(&gauss_samples) {
                    let sign_mask = (g >> 63) as u64;
                    *val = (p & sign_mask).wrapping_add(g as u64);
                }
            }
        }
    }

    pub fn sample_zo(&self, res: &mut [u64], l: usize, k: usize) {
        let n = self.n as usize;
        let chunk_size = 1 << self.log_n;

        let num_words = (n + 63) / 64;
        let mut rand_words = vec![0u64; num_words];
        let mut rng = rand::thread_rng();
        for word in &mut rand_words {
            *word = rng.random::<u64>();
        }

        let mut chunks = res.chunks_exact_mut(chunk_size);

        for j in 0..l {
            if let Some(chunk) = chunks.next() {
                let q_val = self.q_vec[j].wrapping_sub(1);
                let mut i = 0;

                for &word in &rand_words {
                    let mut bits = word;
                    let end = (i + 64).min(n);
                    while i < end {
                        chunk[i] = if (bits & 1) == 1 { 1 } else { q_val };
                        bits >>= 1;
                        i += 1;
                    }
                }
            }
        }

        for j in 0..k {
            if let Some(chunk) = chunks.next() {
                let p_val = self.p_vec[j].wrapping_sub(1);
                let mut i = 0;

                for &word in &rand_words {
                    let mut bits = word;
                    let end = (i + 64).min(n);
                    while i < end {
                        chunk[i] = if (bits & 1) == 1 { 1 } else { p_val };
                        bits >>= 1;
                        i += 1;
                    }
                }
            }
        }
    }

    pub fn sample_uniform(&self, res: &mut [u64], l: usize, k: usize) {
        let chunk_size = 1 << self.log_n;

        let mut rng = rand::rng();

        let mut chunks = res.chunks_exact_mut(chunk_size);

        for j in 0..l {
            if let Some(chunk) = chunks.next() {
                let dist = Uniform::new(0, self.q_vec[j]).unwrap();

                for val in chunk.iter_mut() {
                    *val = dist.sample(&mut rng);
                }
            }
        }

        for j in 0..k {
            if let Some(chunk) = chunks.next() {
                let dist = Uniform::new(0, self.p_vec[j]).unwrap();

                for val in chunk.iter_mut() {
                    *val = dist.sample(&mut rng);
                }
            }
        }
    }

    pub fn sample_hwt(&self, res: &mut [u64], l: usize, k: usize, h: usize) {
        let n = self.n as usize;
        let chunk_size = 1 << self.log_n;
        let mut rng = rand::thread_rng();

        let index_dist = Uniform::new(0, n).unwrap();

        let mut idx = 0;

        let mut sign_bits = 0u64;
        let mut bits_left = 0;

        while idx < h {
            let i = index_dist.sample(&mut rng);

            if res[i] == 0 {
                if bits_left == 0 {
                    sign_bits = rng.random::<u64>();
                    bits_left = 64;
                }

                let is_positive = (sign_bits & 1) == 1;
                sign_bits >>= 1;
                bits_left -= 1;

                for j in 0..l {
                    let val = if is_positive {
                        1
                    } else {
                        self.q_vec[j].wrapping_sub(1)
                    };
                    res[j * chunk_size + i] = val;
                }

                for j in 0..k {
                    let val = if is_positive {
                        1
                    } else {
                        self.p_vec[j].wrapping_sub(1)
                    };
                    res[(j + l) * chunk_size + i] = val;
                }

                idx += 1;
            }
        }
    }
    
    pub fn left_shift(&self, res: &mut [u64], a: &[u64], bits: i64, q: u64) {
        for i in 0..self.n as usize {
            left_shift(&mut res[i], a[i], bits);
            mod_q_and_equal(&mut res[i], q);
        }
    }
    
    pub fn left_shift_and_equal(&self, a: &mut [u64], bits: i64, q: u64) {
        for i in 0..self.n as usize {
            left_shift_and_equal(&mut a[i], bits);
            mod_q_and_equal(&mut a[i], q);
        }
    }
    
    pub fn right_shift(&self, res: &mut [u64], a: &[u64], bits: i64) {
        for i in 0..self.n as usize {
            right_shift(&mut res[i], a[i], bits);
        }
    }
    
    pub fn right_shift_and_equal(&self, a: &mut [u64], bits: i64) {
        for i in 0..self.n as usize {
            right_shift_and_equal(&mut a[i], bits);
        }
    }

}

pub fn array_bit_reverse(vals: &mut [Complex<f64>], size: usize) {
    if size <= 1 {
        return;
    }

    let mut j = 0;
    for i in 1..size {
        let mut bit = size >> 1;

        while j >= bit {
            j -= bit;
            bit >>= 1;
        }
        j += bit;

        if i < j {
            unsafe {
                std::ptr::swap(&mut vals[i], &mut vals[j]);
            }
        }
    }
}

pub fn qi_negate_and_equal(a: &mut [u64], index: usize, n: u64, q_vec: &Vec<u64>) {
    for ai in a.iter_mut().take(n as usize) {
        *ai = if *ai == 0 { 0 } else { q_vec[index].wrapping_sub(*ai) };
    }
}

pub fn pi_negate_and_equal(a: &mut [u64], index: usize, n: u64, p_vec: &Vec<u64>) {
    for ai in a.iter_mut().take(n as usize) {
        *ai = if *ai == 0 { 0 } else { p_vec[index] - *ai };
    }
}

pub fn negate_and_equal(a: &mut [u64], l: usize, k: usize, log_n: usize, n: u64,
                        q_vec: &Vec<u64>, p_vec: &Vec<u64>) {
    let block_size = 1 << log_n;

    for i in 0..l {
        let start = i * block_size;
        let end = start + block_size;
        qi_negate_and_equal(&mut a[start..end], i, n, q_vec);
    }

    for i in l..(l + k) {
        let start = i * block_size;
        let end = start + block_size;
        pi_negate_and_equal(&mut a[start..end], i - l, n, p_vec);
    }
}

#[cfg(test)]
mod tests {
    use crate::context::Context;

    #[test]
    fn test_ntt() {
        let ctx = Context::new(15, 4, 55, 620,3.3, true);

    }
}