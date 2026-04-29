use std::f64::consts::PI;
use std::process::exit;
use std::rc::Rc;
use std::sync::Arc;
use log::info;
use num::Complex;
use rayon::prelude::*;
use common::math::modular::mod_q;
use crate::ciphertext::Ciphertext;
use crate::context::{negate_and_equal, qi_negate_and_equal, Context};
use crate::keygen::{Keychain};
use crate::plaintext::Plaintext;

pub struct CKKS{
    pub ctx: Arc<Context>,
    pub keys: Arc<Keychain>,
}

impl CKKS {
    pub fn new(ctx: Arc<Context>, keys: Arc<Keychain>) -> Self {
        CKKS { ctx, keys }
    }
    
    pub fn encode(&self, m: &[Complex<f64>], slots: usize) -> Plaintext
    {
        let mut mx: Vec<u64> = vec![0u64; self.ctx.l << self.ctx.log_n];
        self.ctx.encode(&mut mx, &m, slots, self.ctx.l);

        Plaintext { 
            m: mx,
            n: self.ctx.n as usize,
            slots,
            level: self.ctx.l,
        }
    }
    
    pub fn decode(&self, pt: &Plaintext) -> Vec<Complex<f64>> {
        let mut mx: Vec<Complex<f64>> =  vec![Complex::new(0.0, 0.0); pt.slots];
        self.ctx.decode(&pt.m, &mut mx, pt.slots, pt.level);
        mx
    }
    
    pub fn encrypt<T>(&self, m: &[T], slots: usize) -> Ciphertext
    where T: Into<Complex<f64>> + Copy + std::fmt::Debug
    {
        let mx: Vec<Complex<f64>> = m.iter().map(|x| (*x).into()).collect();
        let plaintext = self.encode(&mx, slots);
        
        let length = self.ctx.l << self.ctx.log_n;
        let mut ex1 = vec![0u64; length];
        let mut ex2 = vec![0u64; length];
        let mut ax = vec![0u64; length];
        let mut bx = vec![0u64; length];
        let mut vx = vec![0u64; length];

        self.ctx.sample_zo(&mut vx, self.ctx.l, 0);
        self.ctx.ntt_and_equal(&mut vx, self.ctx.l, 0);
        self.ctx.mul(&mut ax, &vx, &self.keys.public.k0, self.ctx.l, 0);

        self.ctx.sample_gauss(&mut ex1, self.ctx.l,0);
        self.ctx.ntt_and_equal(&mut ex1, self.ctx.l, 0);

        self.ctx.add_and_equal(&mut ax, &mut ex1, self.ctx.l, 0);

        self.ctx.mul(&mut bx, &vx, &self.keys.public.k1, self.ctx.l, 0);

        self.ctx.sample_gauss(&mut ex2, self.ctx.l,0);
        self.ctx.ntt_and_equal(&mut ex2, self.ctx.l, 0);

        self.ctx.add_and_equal(&mut bx, &mut ex2, self.ctx.l, 0);
        self.ctx.add_and_equal(&mut bx, &plaintext.m, self.ctx.l, 0);

        Ciphertext {
            ax,
            bx,
            n: self.ctx.n as usize,
            slots,
            l: self.ctx.l,
            log_q: self.ctx.log_big_q,
            log_p: self.ctx.log_p,
            is_complex: self.ctx.is_complex,
        }
    }
    
    pub fn decrypt_complex(&self, cipher1: &Ciphertext) -> Vec<Complex<f64>> {
        let mut mx: Vec<u64> = vec![0u64; self.ctx.n as usize];

        self.ctx.mul(&mut mx, &cipher1.ax, &self.keys.secret.sk, 1, 0);
        self.ctx.add_and_equal(&mut mx, &cipher1.bx, 1, 0);
        
        let pt = Plaintext {
            m: mx,
            n: self.ctx.n as usize,
            slots: cipher1.slots,
            level: 1,
        };
        
        self.decode(&pt)
    }
    
    pub fn decrypt_real(&self, cipher1: &Ciphertext) -> Vec<f64> {
        let complex_vals = self.decrypt_complex(cipher1);
        complex_vals.iter().map(|c| c.re).collect()
    }

    // Ciphertext operations
    pub fn negate(&self, cipher1: Ciphertext) -> Ciphertext {
        let len = cipher1.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.negate(&mut ax, &cipher1.ax, self.ctx.l, 0);
        self.ctx.negate(&mut bx, &cipher1.bx, self.ctx.l, 0);

        Ciphertext{
            ax,
            bx,
            n: cipher1.n,
            slots: cipher1.slots,
            l: cipher1.l,
            log_q: cipher1.log_q,
            log_p: cipher1.log_p,
            is_complex: cipher1.is_complex,
        }
    }

    pub fn negate_and_equal(&self, cipher: &mut Ciphertext) {
        for i in 0..cipher.l {
            let start = i * self.ctx.n as usize;
            let end = start + self.ctx.n as usize;

            qi_negate_and_equal(&mut cipher.ax[start..end], i, self.ctx.n, &self.ctx.q_vec);
            qi_negate_and_equal(&mut cipher.bx[start..end], i, self.ctx.n, &self.ctx.q_vec);
        }
    }

    pub fn add(&self, cipher1: Ciphertext, cipher2: Ciphertext) -> Ciphertext {
        let len = cipher1.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.add(&mut ax, &cipher1.ax, &cipher2.ax, self.ctx.l, 0);
        self.ctx.add(&mut bx, &cipher1.bx, &cipher2.bx, self.ctx.l, 0);
        Ciphertext{
            ax,
            bx,
            n: cipher1.n,
            slots: cipher1.slots,
            l: cipher1.l,
            log_q: cipher1.log_q,
            log_p: cipher1.log_p,
            is_complex: cipher1.is_complex,
        }
    }

    pub fn add_and_equal(&self, cipher1: &mut Ciphertext, cipher2: &Ciphertext) {
        assert_eq!(cipher1.l, cipher2.l, "Ciphertexts must have the same number of levels");
        self.ctx.add_and_equal(&mut cipher1.ax, &cipher2.ax, cipher1.l, 0);
        self.ctx.add_and_equal(&mut cipher1.bx, &cipher2.bx, cipher1.l, 0);
    }

    pub fn add_const(&self, cipher: &Ciphertext, cnst: f64) -> Ciphertext {
        let tmpr = (cnst.abs() * self.ctx.p) as u64;
        let size = cipher.l << self.ctx.log_n;

        let ax = cipher.ax.clone();

        let mut bx = vec![0u64; size];

        if cnst >= 0.0 {
            self.ctx.add_const(&mut bx, &cipher.bx, tmpr, cipher.l, 0);
        } else {
            self.ctx.add_const(&mut bx, &cipher.bx, tmpr, cipher.l, 0);
        }

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }
    
    pub fn add_const_and_equal(&self, cipher: &mut Ciphertext, cnst: f64) {
        let tmpr = (cnst.abs() * self.ctx.p) as u64;

        if cnst >= 0.0 {
            self.ctx.add_const_and_equal(&mut cipher.bx, tmpr, cipher.l, 0);
        } else {
            self.ctx.add_const_and_equal(&mut cipher.bx, tmpr, cipher.l, 0);
        }
    }

    pub fn sub(&self, cipher1: &Ciphertext, cipher2: &Ciphertext) -> Ciphertext {
        let len = cipher1.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.sub(&mut ax, &cipher1.ax, &cipher2.ax, self.ctx.l, 0);
        self.ctx.sub(&mut bx, &cipher1.bx, &cipher2.bx, self.ctx.l, 0);
        Ciphertext{
            ax,
            bx,
            n: cipher1.n,
            slots: cipher1.slots,
            l: cipher1.l,
            log_q: cipher1.log_q,
            log_p: cipher1.log_p,
            is_complex: cipher1.is_complex,
        }
    }

    pub fn sub_and_equal(&self, cipher1: &mut Ciphertext, b: &Ciphertext) {
        assert_eq!(cipher1.l, b.l, "Ciphertexts must have the same number of levels");
        self.ctx.sub_and_equal(&mut cipher1.ax, &b.ax, cipher1.l, 0);
        self.ctx.sub_and_equal(&mut cipher1.bx, &b.bx, cipher1.l, 0);
    }

    pub fn sub2_and_equal(&self, cipher1: &mut Ciphertext, cipher2: &mut Ciphertext) {
        assert_eq!(cipher1.l, cipher2.l, "Ciphertexts must have the same number of levels");
        self.ctx.sub2_and_equal(&mut cipher1.ax, &mut cipher2.ax, cipher1.l, 0);
        self.ctx.sub2_and_equal(&mut cipher1.bx, &mut cipher2.bx, cipher1.l, 0);
    }

    pub fn mult(&self, cipher1: Ciphertext, cipher2: Ciphertext) -> Ciphertext {
        
        let len = cipher1.l << self.ctx.log_n;
        let mut axax: Vec<u64> = vec![0; len];
        let mut bxbx: Vec<u64> = vec![0; len];
        let mut axbx1: Vec<u64> = vec![0; len];
        let mut axbx2: Vec<u64> = vec![0; len];
        
        let mult_len = (cipher1.l + self.ctx.k) << self.ctx.log_n;
        let mut ax_mult: Vec<u64> =  vec![0; mult_len];
        let mut bx_mult: Vec<u64> =  vec![0; mult_len];

        self.ctx.add(&mut axbx1, &cipher1.ax, &cipher1.bx, cipher1.l, 0);
        self.ctx.add(&mut axbx2, &cipher2.ax, &cipher2.bx, cipher2.l, 0);

        self.ctx.mul_and_equal(&mut axbx1, &axbx2, cipher1.l, 0);

        self.ctx.mul(&mut bxbx, &cipher1.bx, &cipher2.bx, cipher1.l, 0);
        self.ctx.mul(&mut axax, &cipher1.ax, &cipher2.ax, cipher1.l, 0);

        self.ctx.raise_and_equal(&mut axax, cipher1.l);

        self.ctx.mul_key(&mut ax_mult, &axax, &self.keys.clone().mult.k0, cipher1.l);
        self.ctx.mul_key(&mut bx_mult, &axax, &self.keys.clone().mult.k1, cipher1.l);

        self.ctx.back_and_equal(&mut ax_mult, cipher1.l);
        self.ctx.back_and_equal(&mut bx_mult, cipher1.l);

        self.ctx.add_and_equal(&mut ax_mult, &axbx1, cipher1.l, 0);
        self.ctx.sub_and_equal(&mut ax_mult, &bxbx, cipher1.l, 0);
        self.ctx.sub_and_equal(&mut ax_mult, &axax, cipher1.l, 0);
        self.ctx.add_and_equal(&mut bx_mult, &bxbx, cipher1.l, 0);
        
        Ciphertext{
            ax: ax_mult,
            bx: bx_mult,
            n: cipher1.n,
            slots: cipher1.slots,
            l: cipher1.l,
            log_q: cipher1.log_q,
            log_p: cipher1.log_p,
            is_complex: cipher1.is_complex,
        }
    }
    
    pub fn mult_and_equal(&self, cipher1: &mut Ciphertext, cipher2: &Ciphertext) {
        let len = cipher1.ax.len();
        let mut axax: Vec<u64> = vec![0; len];
        let mut bxbx: Vec<u64> = vec![0; len];
        let mut axbx1: Vec<u64> = vec![0; len];
        let mut axbx2: Vec<u64> = vec![0; len];

        self.ctx.add(&mut axbx1, &cipher1.ax, &cipher1.bx, cipher1.l, 0);
        self.ctx.add(&mut axbx2, &cipher2.ax, &cipher2.bx, cipher2.l, 0);
        self.ctx.mul_and_equal(&mut axbx1, &axbx2, cipher1.l, 0);
        self.ctx.mul(&mut bxbx, &cipher1.bx, &cipher2.bx, cipher1.l, 0);
        self.ctx.mul(&mut axax, &cipher1.ax, &cipher2.ax, cipher1.l, 0);

        self.ctx.raise_and_equal(&mut axax, cipher1.l);
        
        cipher1.ax = vec![0; len];
        cipher1.bx = vec![0; len];
        
        self.ctx.mul_key(&mut cipher1.ax, &axax, &self.keys.clone().mult.k0, cipher1.l);
        self.ctx.mul_key(&mut cipher1.bx, &axax, &self.keys.clone().mult.k1, cipher1.l);

        self.ctx.back_and_equal(&mut cipher1.ax, cipher1.l);
        self.ctx.back_and_equal(&mut cipher1.bx, cipher1.l);

        self.ctx.add_and_equal(&mut cipher1.ax, &axbx1, cipher1.l, 0);
        self.ctx.sub_and_equal(&mut cipher1.ax, &bxbx, cipher1.l, 0);
        self.ctx.sub_and_equal(&mut cipher1.ax, &axax, cipher1.l, 0);
        self.ctx.add_and_equal(&mut cipher1.bx, &bxbx, cipher1.l, 0);
    }

    pub fn mult_by_const(&self, cipher: &Ciphertext, cnst: f64) -> Ciphertext {
        let tmpr = (cnst.abs() * self.ctx.p) as u64;
        let len = cipher.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.mul_const(&mut ax, &cipher.ax, tmpr, cipher.l, 0);
        self.ctx.mul_const(&mut bx, &cipher.bx, tmpr, cipher.l, 0);

        if cnst < 0.0 {
            negate_and_equal(&mut ax, cipher.l, self.ctx.k, self.ctx.log_n, self.ctx.n,
                             &self.ctx.q_vec, &self.ctx.p_vec );
            negate_and_equal(&mut bx, cipher.l, self.ctx.k, self.ctx.log_n, self.ctx.n,
                             &self.ctx.q_vec, &self.ctx.p_vec );
        }

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn mult_by_const_complex(&self, cipher: &Ciphertext, cnst: Complex<f64>) -> Ciphertext {
        let tmpr = (cnst.re.abs() * self.ctx.p) as u64;
        let tmpi = (cnst.im.abs() * self.ctx.p) as u64;

        let len = cipher.ax.len();
        let mut ax_re = vec![0; len];
        let mut ax_im = vec![0; len];
        let mut bx_re = vec![0; len];
        let mut bx_im = vec![0; len];

        self.ctx.mul_by_monomial(&mut ax_im, &cipher.ax, self.ctx.l, self.ctx.n_h as usize);
        self.ctx.mul_by_monomial(&mut bx_im, &cipher.bx, self.ctx.l, self.ctx.n_h as usize);

        self.ctx.mul_const(&mut ax_re, &cipher.ax, tmpr, cipher.l, 0);
        self.ctx.mul_const(&mut bx_re, &cipher.bx, tmpr, cipher.l, 0);

        self.ctx.mul_const_and_equal(&mut ax_im, tmpi, cipher.l, 0);
        self.ctx.mul_const_and_equal(&mut bx_im, tmpi, cipher.l, 0);

        self.ctx.add_and_equal(&mut ax_re, &ax_im, cipher.l, 0);
        self.ctx.add_and_equal(&mut bx_re, &bx_im, cipher.l, 0);

        Ciphertext {
            ax: ax_re,
            bx: bx_re,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn mult_by_const_vec(&self, cipher: &Ciphertext, cnst: &[f64]) -> Ciphertext {
        assert_eq!(cnst.len(), cipher.slots, "Constant vector length must match the number of slots in the ciphertext");

        let mut cnst_encoded: Vec<u64> = vec![0; self.ctx.l << self.ctx.log_n];
        self.ctx.encode(&mut cnst_encoded, &cnst.iter().map(|&x| Complex::new(x, 0.0)).collect::<Vec<_>>(), cipher.slots, self.ctx.l);

        let len = cipher.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.mul(&mut ax, &cipher.ax, &cnst_encoded, cipher.l, 0);
        self.ctx.mul(&mut bx, &cipher.bx, &cnst_encoded, cipher.l, 0);

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn mult_by_const_vec_complex(&self, cipher: &Ciphertext, cnst: &[Complex<f64>]) -> Ciphertext {
        assert_eq!(cnst.len(), cipher.slots, "Constant vector length must match the number of slots in the ciphertext");

        let mut cnst_encoded: Vec<u64> = vec![0; self.ctx.l << self.ctx.log_n];

        self.ctx.encode(&mut cnst_encoded, &cnst, cipher.slots, self.ctx.l);

        let len = cipher.ax.len();
        let mut ax = vec![0; len];
        let mut bx = vec![0; len];

        self.ctx.mul(&mut ax, &cipher.ax, &cnst_encoded, cipher.l, 0);
        self.ctx.mul(&mut bx, &cipher.bx, &cnst_encoded, cipher.l, 0);

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn mult_by_const_and_equal(&self, cipher: &mut Ciphertext, cnst: f64) {
        let tmpr = (cnst.abs() * self.ctx.p) as u64;

        self.ctx.mul_const_and_equal(&mut cipher.ax, tmpr, cipher.l, 0);
        self.ctx.mul_const_and_equal(&mut cipher.bx, tmpr, cipher.l, 0);

        if cnst < 0.0 {
            negate_and_equal(&mut cipher.ax, cipher.l, self.ctx.k, self.ctx.log_n, self.ctx.n,
                             &self.ctx.q_vec, &self.ctx.p_vec );
            negate_and_equal(&mut cipher.bx, cipher.l, self.ctx.k, self.ctx.log_n, self.ctx.n,
                             &self.ctx.q_vec, &self.ctx.p_vec );
        }
    }

    pub fn mult_by_const_and_equal_complex(&self, cipher: &mut Ciphertext, cnst: Complex<f64>) {
        let tmpr = (cnst.re.abs() * self.ctx.p) as u64;
        let tmpi = (cnst.im.abs() * self.ctx.p) as u64;

        let len = cipher.ax.len();
        let mut ax_im = vec![0; len];
        let mut bx_im = vec![0; len];

        self.ctx.mul_by_monomial(&mut ax_im, &cipher.ax, cipher.l, self.ctx.n_h as usize);
        self.ctx.mul_by_monomial(&mut bx_im, &cipher.bx, cipher.l, self.ctx.n_h as usize);

        self.ctx.mul_const_and_equal(&mut cipher.ax, tmpr, cipher.l, 0);
        self.ctx.mul_const_and_equal(&mut cipher.bx, tmpr, cipher.l, 0);

        self.ctx.mul_const_and_equal(&mut ax_im, tmpi, cipher.l, 0);
        self.ctx.mul_const_and_equal(&mut bx_im, tmpi, cipher.l, 0);

        self.ctx.add_and_equal(&mut cipher.ax, &ax_im, cipher.l, 0);
        self.ctx.add_and_equal(&mut cipher.bx, &bx_im, cipher.l, 0);
    }

    pub fn mult_by_poly(&self, cipher: &Ciphertext, poly: &[u64]) -> Ciphertext {
        let len = cipher.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.mul(&mut ax, &cipher.ax, poly, cipher.l, 0);
        self.ctx.mul(&mut bx, &cipher.bx, poly, cipher.l, 0);

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn mult_by_poly_and_equal(&self, cipher: &mut Ciphertext, poly: &[u64]) {
        self.ctx.mul_and_equal(&mut cipher.ax, poly, cipher.l, 0);
        self.ctx.mul_and_equal(&mut cipher.bx, poly, cipher.l, 0);
    }

    pub fn mult_by_monomial(&self, cipher: &Ciphertext, poly: &[u64]) -> Ciphertext {
        let len = cipher.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.mul_by_monomial(&mut ax, &cipher.ax, cipher.l, self.ctx.n_h as usize);
        self.ctx.mul_by_monomial(&mut bx, &cipher.bx, cipher.l, self.ctx.n_h as usize);

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn mult_py_po2(&self, cipher: &Ciphertext, deg: usize) -> Ciphertext {
        
        let q = self.ctx.big_q_pow_vec[cipher.log_q];
        let len = cipher.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.left_shift(&mut ax, &cipher.ax, deg as i64, q);
        self.ctx.left_shift(&mut bx, &cipher.bx, deg as i64, q);

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }
    
    pub fn mult_by_po2_and_equal(&self, cipher: &mut Ciphertext, deg: usize) {
        let q = self.ctx.big_q_pow_vec[cipher.log_q];
        self.ctx.left_shift_and_equal(&mut cipher.ax, deg as i64, q);
        self.ctx.left_shift_and_equal(&mut cipher.bx, deg as i64, q);
    }

    pub fn mult_by_monomial_and_equal(&self, cipher: &mut Ciphertext, poly: &[u64]) {
        self.ctx.mul_by_monomial_and_equal(&mut cipher.ax, cipher.l, self.ctx.n_h as usize);
        self.ctx.mul_by_monomial_and_equal(&mut cipher.bx, cipher.l, self.ctx.n_h as usize);
    }

    pub fn imult(&self, cipher: &Ciphertext, poly: &[u64]) -> Ciphertext {
        let len = cipher.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.mul_by_monomial(&mut ax, &cipher.ax, cipher.l, self.ctx.n_h as usize);
        self.ctx.mul_by_monomial(&mut bx, &cipher.bx, cipher.l, self.ctx.n_h as usize);

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }
    pub fn imult_and_equal(&self, cipher: &mut Ciphertext) {
        self.ctx.mul_by_monomial_and_equal(&mut cipher.ax, cipher.l, self.ctx.n_h as usize);
        self.ctx.mul_by_monomial_and_equal(&mut cipher.bx, cipher.l, self.ctx.n_h as usize);
    }

    pub fn idiv(&self, cipher: &Ciphertext) -> Ciphertext {
        let len = cipher.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.mul_by_monomial(&mut ax, &cipher.ax, 3 * cipher.l, self.ctx.n_h as usize);
        self.ctx.mul_by_monomial(&mut bx, &cipher.bx, 3 * cipher.l, self.ctx.n_h as usize);

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn idiv_and_equal(&self, cipher: &mut Ciphertext) {
        self.ctx.mul_by_monomial_and_equal(&mut cipher.ax, 3 * cipher.l, self.ctx.n_h as usize);
        self.ctx.mul_by_monomial_and_equal(&mut cipher.bx, 3 * cipher.l, self.ctx.n_h as usize);
    }
    
    pub fn div_by_po2(&self, cipher: &Ciphertext, deg: usize) -> Ciphertext {
        let len = cipher.ax.len();
        let mut ax: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        self.ctx.right_shift(&mut ax, &cipher.ax, deg as i64);
        self.ctx.right_shift(&mut bx, &cipher.bx, deg as i64);

        Ciphertext {
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }
    
    pub fn div_by_po2_and_equal(&self, cipher: &mut Ciphertext, deg: usize) {
        self.ctx.right_shift_and_equal(&mut cipher.ax, deg as i64);
        self.ctx.right_shift_and_equal(&mut cipher.bx, deg as i64);
    }

    pub fn square(&self, cipher: Ciphertext) -> Ciphertext {
        
        let len = cipher.ax.len();
        let mut axbx: Vec<u64> = vec![0; len];
        let mut axax: Vec<u64> = vec![0; len];
        let mut bxbx: Vec<u64> = vec![0; len];

        let mult_len = (cipher.l + self.ctx.k) << self.ctx.log_n;
        let mut ax_mult: Vec<u64> =  vec![0; mult_len];
        let mut bx_mult: Vec<u64> =  vec![0; mult_len];

        let mult_key = &self.keys.mult;

        self.ctx.add(&mut axbx, &cipher.ax, &cipher.bx, cipher.l, 0);
        
        self.ctx.square_and_equal(&mut axbx, cipher.l, 0);
        self.ctx.square(&mut bxbx, &cipher.bx, cipher.l, 0);
        self.ctx.square(&mut axax, &cipher.ax, cipher.l, 0);
        
        self.ctx.raise_and_equal(&mut axax, cipher.l);
        
        self.ctx.mul_key(&mut ax_mult, &axax, &mult_key.k0, cipher.l);
        self.ctx.mul_key(&mut bx_mult, &axax, &mult_key.k1, cipher.l);
        
        self.ctx.back_and_equal(&mut ax_mult, cipher.l);
        self.ctx.back_and_equal(&mut bx_mult, cipher.l);

        self.ctx.add_and_equal(&mut ax_mult, &axbx, cipher.l, 0);
        self.ctx.sub_and_equal(&mut ax_mult, &bxbx, cipher.l, 0);
        self.ctx.sub_and_equal(&mut ax_mult, &axax, cipher.l, 0);
        self.ctx.add_and_equal(&mut bx_mult, &bxbx, cipher.l, 0);

        Ciphertext{
            ax: axax,
            bx: bxbx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }
    
    pub fn square_and_equal(&self, cipher: &mut Ciphertext) {
        let len = cipher.ax.len();
        let mut axbx: Vec<u64> = vec![0; len];
        let mut axax: Vec<u64> = vec![0; len];
        let mut bxbx: Vec<u64> = vec![0; len];
        
        self.ctx.add(&mut axbx, &cipher.ax, &cipher.bx, cipher.l, 0);

        self.ctx.square_and_equal(&mut axbx, cipher.l, 0);
        self.ctx.square(&mut bxbx, &cipher.bx, cipher.l, 0);
        self.ctx.square(&mut axax, &cipher.ax, cipher.l, 0);

        self.ctx.raise_and_equal(&mut axax, cipher.l);

        self.ctx.mul_key(&mut cipher.ax, &axax, &self.keys.clone().mult.k0, cipher.l);
        self.ctx.mul_key(&mut cipher.bx, &axax, &self.keys.clone().mult.k1, cipher.l);

        self.ctx.back_and_equal(&mut cipher.ax, cipher.l);
        self.ctx.back_and_equal(&mut cipher.bx, cipher.l);

        self.ctx.add_and_equal(&mut cipher.ax, &axbx, cipher.l, 0);
        self.ctx.sub_and_equal(&mut cipher.ax, &bxbx, cipher.l, 0);
        self.ctx.sub_and_equal(&mut cipher.ax, &axax, cipher.l, 0);
        self.ctx.add_and_equal(&mut cipher.bx, &bxbx, cipher.l, 0);
    }

    pub fn re_scale_by_and_equal(&self, cipher: &mut Ciphertext, dl: usize) {
        for i in 0..dl {
            self.ctx.re_scale_and_equal(&mut cipher.ax, cipher.l);
            self.ctx.re_scale_and_equal(&mut cipher.bx, cipher.l);
            cipher.l -= 1;
        }
    }

    pub fn re_scale_by_log_q_and_equal(&self, cipher: &mut Ciphertext, dlogq: usize) {
        self.ctx.right_shift_and_equal(&mut cipher.ax, dlogq as i64);
        self.ctx.right_shift_and_equal(&mut cipher.bx, dlogq as i64);

        // TODO(DQ) Commented for now but is should be used to reduce the level
        // cipher.log_p -=  dlogq;
        // cipher.log_q -=  dlogq;
    }

    pub fn re_scale_to_and_equal(&self, cipher: &mut Ciphertext, l: usize){
        let  dl = cipher.l - l;
        self.re_scale_by_and_equal(cipher, dl);
    }

    pub fn re_scale_to(&self, cipher: &mut Ciphertext, l: usize){
        // TODO: Implement this function
        let dl = cipher.l - l;
    }

    pub fn mod_down_by(&self, cipher: &Ciphertext, dl: usize) -> Ciphertext{
        let ax = self.ctx.mod_down(&cipher.ax, cipher.l, dl);
        let bx = self.ctx.mod_down(&cipher.bx, cipher.l, dl);
        Ciphertext{
            ax,
            bx,
            n: 0,
            slots: 0,
            l: 0,
            log_q: self.ctx.log_big_q,
            log_p: self.ctx.log_p,
            is_complex: self.ctx.is_complex,
        }
    }

    pub fn mod_down_by_and_equal(&self, cipher: &mut Ciphertext, dl: usize) {
        cipher.ax = self.ctx.mod_down(&cipher.ax, cipher.l, dl);
        cipher.bx = self.ctx.mod_down(&cipher.bx, cipher.l, dl);
        cipher.l -= dl;
    }

    pub fn mod_down_to(&self, cipher: &Ciphertext, l: usize) -> Ciphertext {
        let dl = cipher.l - l;
        self.mod_down_by(cipher, dl)
    }

    pub fn mod_down_to_and_equal(&self, cipher: &mut Ciphertext, l: usize) {
        let dl = cipher.l - l;
        self.mod_down_by_and_equal(cipher, dl);
    }

    pub fn mod_down_to_v2(&self, cipher: &mut Ciphertext, log_q: usize) -> Ciphertext{
        let q = self.ctx.big_q_pow_vec[log_q];
        let ax = cipher.ax.clone().into_iter().map(|x| mod_q(x, q)).collect();
        let bx = cipher.bx.clone().into_iter().map(|x| mod_q(x, q)).collect();
        Ciphertext{
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q,
            log_p: self.ctx.log_p,
            is_complex: self.ctx.is_complex,
        }
    }

    pub fn mod_down_to_and_equal_v2(&self, cipher: &mut Ciphertext, log_q: usize) {
        let q = self.ctx.big_q_pow_vec[log_q];
        for i in 0..cipher.ax.len() {
            cipher.ax[i] = mod_q(cipher.ax[i], q);
            cipher.bx[i] = mod_q(cipher.bx[i], q);
        }
        cipher.log_q = log_q;
    }

    pub fn normalize_and_equal(&self, cipher: &mut Ciphertext) {
        let q = self.ctx.big_q_pow_vec[cipher.log_q];

        for j in 0..cipher.ax.len() {
            if cipher.ax[j] >= q / 2 {
                cipher.ax[j] = cipher.ax[j].wrapping_sub(q);
            }
            if cipher.bx[j] >= q / 2 {
                cipher.bx[j] = cipher.bx[j].wrapping_sub(q);
            }
        }
    }

    pub fn left_rotate_fast(&self, cipher: &Ciphertext, rot_slots: usize) -> Ciphertext {
        let len = cipher.l << self.ctx.log_n;
        let mut ax: Vec<u64> = vec![0; (cipher.l << self.ctx.k) << self.ctx.log_n];
        let mut bx: Vec<u64> = vec![0; len];
        let mut bx_rot: Vec<u64> = vec![0; len];

        let rot_key = self.keys.left_rot.as_ref()
            .expect("Rotation key not found")
            .get(&rot_slots)
            .expect(&format!("Rotation key not found for rot_slots = {}", rot_slots));

        self.ctx.left_rot(&mut bx_rot, &cipher.bx, cipher.l, rot_slots);
        self.ctx.left_rot(&mut bx, &cipher.ax, cipher.l, rot_slots);

        self.ctx.raise_and_equal(&mut bx, cipher.l);

        let bx_copy = bx.clone();

        self.ctx.mul_key(&mut ax, &bx, &rot_key.k0, cipher.l);
        self.ctx.mul_key(&mut bx, &bx_copy, &rot_key.k1, cipher.l);

        self.ctx.back_and_equal(&mut ax, cipher.l);
        self.ctx.back_and_equal(&mut bx, cipher.l);

        self.ctx.add_and_equal(&mut bx, &bx_rot, cipher.l, 0);

        Ciphertext{
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn left_rotate_fast_and_equal(&self, cipher: &mut Ciphertext, rot_slots: usize) {
        let len = cipher.l << self.ctx.log_n;
        let mut bx_rot: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];
        let mut ax: Vec<u64> =  vec![0; (cipher.l + self.ctx.k) << self.ctx.log_n];

        let rot_key = self.keys.left_rot.as_ref()
            .expect("Rotation key not found")
            .get(&rot_slots)
            .expect("Rotation key not found");

        self.ctx.left_rot(&mut bx_rot, &cipher.bx, cipher.l, rot_slots);
        self.ctx.left_rot(&mut bx, &cipher.ax, cipher.l, rot_slots);

        self.ctx.raise_and_equal(&mut bx, cipher.l);

        let bx_copy = bx.clone();
        self.ctx.mul_key(&mut ax, &bx, &rot_key.k0, cipher.l);
        self.ctx.mul_key(&mut bx, &bx_copy, &rot_key.k1, cipher.l);

        self.ctx.back(&mut cipher.ax, &ax, cipher.l);
        self.ctx.back(&mut cipher.bx, &bx, cipher.l);

        self.ctx.add_and_equal(&mut cipher.bx, &bx_rot, cipher.l, 0);
    }

    pub fn left_rotate_by_po2(&self, cipher: &Ciphertext, log_rot_slots: usize) -> Ciphertext {
        let rot_slots = 1 << log_rot_slots;
        self.left_rotate_fast(cipher, rot_slots)
    }

    pub fn left_rotate_by_po2_and_equal(&self, cipher: &mut Ciphertext, log_rot_slots: usize) {
        let rot_slots = 1 << log_rot_slots;
        self.left_rotate_fast_and_equal(cipher, rot_slots);
    }

    pub fn right_rotate_fast(&self, cipher: &Ciphertext, log_rot_slots: usize) -> Ciphertext {
        let rot_slots = self.ctx.n_h as usize - (1 << log_rot_slots);
        self.left_rotate_fast(cipher, rot_slots)
    }

    pub fn right_rotate_fast_and_equal(&self, cipher: &mut Ciphertext, log_rot_slots: usize) {
        let rot_slots = self.ctx.n_h as usize - (1 << log_rot_slots);
        self.left_rotate_fast_and_equal(cipher, rot_slots);
    }

    pub fn left_rotate(&self, cipher: &Ciphertext, rot_slots: usize) -> Ciphertext {
        let mut cipher_copy = cipher.clone();
        self.left_rotate_fast_and_equal(&mut cipher_copy, rot_slots);
        cipher_copy
    }

    pub fn left_rotate_and_equal(&self, cipher: &mut Ciphertext, rot_slots: usize) {
        let rem_rot_slots = rot_slots % cipher.slots;
        let log_rot_slots = (rem_rot_slots as f64).log2() as usize + 1;
        for i in 0..log_rot_slots {
            if rem_rot_slots & (1 << i) != 0 {
                self.left_rotate_by_po2_and_equal(cipher, i);
            }
        }
    }

    pub fn right_rotate_by_po2_and_equal(&self, cipher: &mut Ciphertext, log_rot_slots: usize) {
        let rot_slots = self.ctx.n_h as usize - (1 << log_rot_slots);
        self.left_rotate_fast_and_equal(cipher, rot_slots);
    }

    pub fn right_rotate(&self, cipher: &Ciphertext, rot_slots: usize) -> Ciphertext {
        let mut cipher_copy = cipher.clone();
        self.right_rotate_fast_and_equal(&mut cipher_copy, rot_slots);
        cipher_copy
    }

    pub fn right_rotate_and_equal(&self, cipher: &mut Ciphertext, rot_slots: usize) {
        let rem_rot_slots = rot_slots % cipher.slots;
        let log_rot_slots = (rem_rot_slots as f64).log2() as usize + 1;
        for i in 0..log_rot_slots {
            if rem_rot_slots & (1 << i) != 0 {
                self.right_rotate_by_po2_and_equal(cipher, i);
            }
        }
    }

    pub fn conjugate(&self, cipher: &Ciphertext) -> Ciphertext {
        println!("Level: {}", cipher.l );
        let len = cipher.l * self.ctx.n as usize;
        let mut ax: Vec<u64> =  vec![0; (cipher.l + self.ctx.k) * self.ctx.n as usize];
        let mut bx: Vec<u64> =  vec![0; len];
        let mut bx_conj: Vec<u64> =  vec![0; len];

        let conj_key = self.keys.conj.as_ref()
            .expect("Conjugation key not found");

        self.ctx.conjugate(&mut bx_conj, &cipher.bx, cipher.l);
        
        self.ctx.raise_and_equal(&mut bx, cipher.l);

        let mut shift = 0;
        for i in 0..cipher.l {
            self.ctx.qi_mul(
                &mut ax[shift..],
                &bx[shift..],
                &conj_key.k0[shift..],
                i
            );
            self.ctx.qi_mul_and_equal(
                &mut bx[shift..],
                &conj_key.k1[shift..],
                i
            );
            shift += self.ctx.n as usize;
        }

        let mut ms_shift = self.ctx.n as usize * self.ctx.l;
        for i in 0..self.ctx.k {
            self.ctx.pi_mul(
                &mut ax[shift..],
                &bx[shift..],
                &conj_key.k0[ms_shift..],
                i
            );
            self.ctx.pi_mul_and_equal(
                &mut bx[shift..],
                &conj_key.k1[ms_shift..],
                i
            );
            shift += self.ctx.n as usize;
            ms_shift += self.ctx.n as usize;
        }

        self.ctx.back_and_equal(&mut ax, cipher.l);
        self.ctx.back_and_equal(&mut bx, cipher.l);

        self.ctx.add_and_equal(&mut bx, &bx_conj, cipher.l, 0);

        Ciphertext{
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn conjugate_v2(&self, cipher: &Ciphertext) -> Ciphertext {
        let len = cipher.l * self.ctx.n as usize;
        let mut ax: Vec<u64> =  vec![0; (cipher.l + self.ctx.k) * self.ctx.n as usize];
        let mut bx: Vec<u64> =  vec![0; len];
        let mut bx_conj: Vec<u64> =  vec![0; len];

        let conj_key = self.keys.conj.as_ref()
            .expect("Conjugation key not found");

        self.ctx.conjugate(&mut bx_conj, &cipher.bx, cipher.l);
        self.ctx.conjugate(&mut bx, &cipher.ax, cipher.l);

        self.ctx.raise_and_equal(&mut bx, cipher.l);

        let mut shift = 0;
        for i in 0..self.ctx.l {
            self.ctx.qi_mul(
                &mut ax[shift..],
                &bx[shift..],
                &conj_key.k0[shift..],
                i
            );
            self.ctx.qi_mul_and_equal(
                &mut bx[shift..],
                &conj_key.k1[shift..],
                i
            );
            shift += self.ctx.n as usize;
        }

        let mut ms_shift = self.ctx.n as usize * self.ctx.l;
        for i in 0..self.ctx.k {
            self.ctx.pi_mul(
                &mut ax[shift..],
                &bx[shift..],
                &conj_key.k0[ms_shift..],
                i
            );
            self.ctx.pi_mul_and_equal(
                &mut bx[shift..],
                &conj_key.k1[ms_shift..],
                i
            );
            shift += self.ctx.n as usize;
            ms_shift += self.ctx.n as usize;
        }

        self.ctx.back_and_equal(&mut ax, cipher.l);
        self.ctx.back_and_equal(&mut bx, cipher.l);

        self.ctx.add_and_equal(&mut bx, &bx_conj, cipher.l, 0);

        Ciphertext{
            ax,
            bx,
            n: cipher.n,
            slots: cipher.slots,
            l: cipher.l,
            log_q: cipher.log_q,
            log_p: cipher.log_p,
            is_complex: cipher.is_complex,
        }
    }

    pub fn conjugate_and_equal(&self, cipher: &mut Ciphertext) {
        let len = cipher.l * self.ctx.n as usize;
        let mut bx_conj: Vec<u64> =  vec![0; len];
        let mut bx: Vec<u64> =  vec![0; len];

        let conj_key = self.keys.conj.as_ref()
            .expect("Conjugation key not found");

        self.ctx.conjugate(&mut bx_conj, &cipher.bx, cipher.l);
        self.ctx.conjugate(&mut bx, &cipher.ax, cipher.l);

        self.ctx.raise_and_equal(&mut bx, cipher.l);

        let mut shift = 0;
        for i in 0..self.ctx.l {
            self.ctx.qi_mul(
                &mut cipher.ax[shift..shift + self.ctx.n as usize],
                &bx[shift..shift + self.ctx.n as usize],
                &conj_key.k0[shift..shift + self.ctx.n as usize],
                i
            );
            self.ctx.qi_mul_and_equal(
                &mut bx[shift..shift + self.ctx.n as usize],
                &conj_key.k1[shift..shift + self.ctx.n as usize],
                i
            );
            shift += self.ctx.n as usize;
        }

        let mut ms_shift = self.ctx.n as usize * self.ctx.l;
        for i in 0..self.ctx.k {
            self.ctx.pi_mul(
                &mut cipher.ax[shift..shift + self.ctx.n as usize],
                &bx[shift..shift + self.ctx.n as usize],
                &conj_key.k0[ms_shift..ms_shift + self.ctx.n as usize],
                i
            );
            self.ctx.pi_mul_and_equal(
                &mut bx[shift..shift + self.ctx.n as usize],
                &conj_key.k1[ms_shift..ms_shift + self.ctx.n as usize],
                i
            );
            shift += self.ctx.n as usize;
            ms_shift += self.ctx.n as usize;
        }

        self.ctx.back_and_equal(&mut cipher.ax, cipher.l);
        self.ctx.back_and_equal(&mut cipher.bx, cipher.l);

        self.ctx.add_and_equal(&mut cipher.bx, &bx_conj, cipher.l, 0);
    }

    // Bootstrapping
    pub fn coeff_to_slots_and_equal(&self, cipher: &mut Ciphertext) {
        let slots = cipher.slots;
        let log_slots = (slots as f64).log2() as usize;
        let log_k = log_slots / 2;
        let k = 1 << log_k;

        info!("slots: {}, log_slots: {}, k:{}, nh:{}, n:{}", slots, log_slots, self.ctx.k, self.ctx.n_h, self.ctx.n);
        info!("Second k: {}", k);

        let mut rot_vec = Vec::with_capacity(k);
        rot_vec.push(cipher.clone());

        let additional_rotations: Vec<Ciphertext> = (1..k)
            .into_iter()
            .map(|j| self.left_rotate_fast(&rot_vec[0], j))
            .collect();

        rot_vec.extend(additional_rotations);

        // Bootstrapping context
        let boot_context = {
            self.ctx
                .boot_context_map
                .lock()
                .unwrap()
                .get(&log_slots)
                .expect("bootContext not found for given logSlots")
                .clone()
        };

        let mut tmp_vec: Vec<Ciphertext> = (0..k)
            .into_iter()
            .map(|j| self.mult_by_poly(&rot_vec[j], &boot_context.boot_p_vec[j]))
            .collect();
        
        let mut result = tmp_vec.remove(0);
        for ct in tmp_vec {
            self.add_and_equal(&mut result, &ct);
        }

        for ki in (k..slots).step_by(k) {
            let mut block_results: Vec<Ciphertext> = (0..k)
                .into_iter()
                .map(|j| {
                    self.mult_by_poly(
                        &rot_vec[j],
                        &boot_context.boot_p_vec[j + ki]
                    )
                })
                .collect();

            let mut block_result = block_results.remove(0);
            for ct in block_results {
                self.add_and_equal(&mut block_result, &ct);
            }

            self.left_rotate_fast_and_equal(&mut block_result, ki);
            self.add_and_equal(&mut result, &block_result);
        }

        // TODO(DQ) Re-scaling commented for now
        // self.re_scale_by_and_equal(&mut result, cipher.l);
        *cipher = result;
    }

    pub fn slot_to_coeff_and_equal(&self, cipher: &mut Ciphertext) {
        let slots = cipher.slots;
        let log_slots = (slots as f64).log2() as usize;
        let log_k = log_slots / 2;
        let k = 1 << log_k;

        let mut rot_vec = Vec::with_capacity(k);
        rot_vec.push(cipher.clone());

        let additional_rotations: Vec<Ciphertext> = (1..k)
            .into_iter()
            .map(|j| self.left_rotate_fast(&rot_vec[0], j))
            .collect();

        rot_vec.extend(additional_rotations);

        let boot_context = {
            self.ctx
                .boot_context_map
                .lock()
                .unwrap()
                .get(&log_slots)
                .expect("bootContext not found for given logSlots")
                .clone()
        };

        // First block
        let mut tmp_vec: Vec<Ciphertext> = (0..k)
            .into_iter()
            .map(|j| {
                self.mult_by_poly(&rot_vec[j], &boot_context.boot_p_inv_vec[j])
            })
            .collect();

        let mut result = tmp_vec.remove(0);
        for ct in tmp_vec {
            self.add_and_equal(&mut result, &ct);
        }
        *cipher = result.clone();

        // Remaining blocks
        for ki in (k..slots).step_by(k) {
            let mut block_results: Vec<Ciphertext> = (0..k)
                .into_iter()
                .map(|j| {
                    self.mult_by_poly(&rot_vec[j], &boot_context.boot_p_inv_vec[j + ki])
                })
                .collect();

            let mut block_result = block_results.remove(0);
            for ct in block_results {
                self.add_and_equal(&mut block_result, &ct);
            }

            self.left_rotate_fast_and_equal(&mut block_result, ki);
            self.add_and_equal(cipher, &block_result);
        }

        // self.re_scale_by_and_equal(cipher, self.ctx.log_p);
    }

    pub fn exp2_pi_and_equal(&self, cipher: &mut Ciphertext, log_p: usize) {
        let mut cipher2 = self.square(cipher.clone());
        self.re_scale_by_log_q_and_equal(&mut cipher2, log_p);

        let mut cipher4 = self.square(cipher2.clone());
        self.re_scale_by_log_q_and_equal(&mut cipher4, log_p);

        let c = 1.0 /(2.0 * PI);
        let mut cipher01 = self.add_const(cipher, c);

        let c = 2.0 * PI;
        self.mult_by_const_and_equal(&mut cipher01, c);
        self.re_scale_by_log_q_and_equal(&mut cipher01, log_p);

        let c = 3.0/(2.0 * PI);
        let mut cipher23 = self.add_const(cipher, c);

        let c = 4.0 * PI * PI * PI / 3.0;
        self.mult_by_const_and_equal(&mut cipher23, c);
        self.re_scale_by_log_q_and_equal(&mut cipher23, log_p);

        self.mult_and_equal(&mut cipher23, &cipher2);
        self.re_scale_by_log_q_and_equal(&mut cipher23, log_p);

        self.add_and_equal(&mut cipher23, &cipher01);

        let c = 5.0 / (2.0 * PI);
        let mut cipher45 = self.add_const(cipher, c);

        let c = 4.0 * PI* PI* PI* PI* PI / 15.0;
        self.mult_by_const_and_equal(&mut cipher45, c);
        self.re_scale_by_log_q_and_equal(&mut cipher45, log_p);

        let c = 7.0 / (2.0 * PI);
        self.add_const_and_equal(cipher, c);

        let c = 8.0 * PI * PI * PI * PI * PI * PI * PI / 315.0;
        self.mult_by_const_and_equal(cipher, c);
        self.re_scale_by_log_q_and_equal(cipher, log_p);

        self.mult_and_equal(cipher, &cipher2);
        self.re_scale_by_log_q_and_equal(cipher, log_p);

        self.mod_down_by_and_equal(&mut cipher45, log_p);
        self.add_and_equal(cipher, &cipher45);

        self.mult_and_equal(cipher, &cipher4);
        self.re_scale_by_log_q_and_equal(cipher, log_p);

        self.mod_down_by_and_equal(&mut cipher23, log_p);
        self.add_and_equal(cipher, &cipher23);
    }

    pub fn eval_exp_and_equal(&self, cipher: &mut Ciphertext, log_t: usize, log_i: usize) {
        let slots = cipher.slots;
        let log_slots = (slots as f64).log2() as usize;

        let boot_context = {
            self.ctx
                .boot_context_map
                .lock()
                .unwrap()
                .get(&log_slots)
                .expect("bootContext not found for given logSlots")
                .clone()
        };

        if log_slots < self.ctx.log_nh {
            // Case 1
            let mut tmp = self.conjugate(cipher);
            self.sub_and_equal(cipher, &tmp);
            self.div_by_po2_and_equal(cipher, log_t + 1);
            //TODO(DQ) Commented for now
            /*self.exp2_pi_and_equal(cipher, boot_context.boot_log_p);
            for _ in 0..(log_i + log_t) {
                self.square_and_equal(cipher);
                self.re_scale_by_and_equal(cipher, boot_context.boot_log_p);
            }*/

            tmp = self.conjugate(cipher);
            self.sub_and_equal(cipher, &tmp);

            tmp = self.mult_by_poly(cipher, &boot_context.boot_p1);
            let tmprot = self.left_rotate_fast(&tmp, slots);
            self.add_and_equal(&mut tmp, &tmprot);

            self.mult_by_poly_and_equal(cipher, &boot_context.boot_p2);
            let tmprot = self.left_rotate_fast(cipher, slots);
            self.add_and_equal(cipher, &tmprot);
            self.add_and_equal(cipher, &tmp);

        } else {
            // Case 2
            let tmp = self.conjugate(cipher);
            let mut c2 = self.sub(cipher, &tmp);
            self.add_and_equal(cipher, &tmp);

            self.imult_and_equal(cipher);
            self.div_by_po2_and_equal(cipher, log_t + 1);
            self.re_scale_by_and_equal(&mut c2, log_t + 1);

            self.exp2_pi_and_equal(cipher, boot_context.boot_log_p);
            self.exp2_pi_and_equal(&mut c2, boot_context.boot_log_p);

            for _ in 0..(log_i + log_t) {
                self.square_and_equal(&mut c2);
                self.square_and_equal(cipher);
                self.re_scale_by_and_equal(&mut c2, boot_context.boot_log_p);
                self.re_scale_by_and_equal(cipher, boot_context.boot_log_p);
            }

            let tmp = self.conjugate(&c2);
            self.sub_and_equal(&mut c2, &tmp);

            let tmp = self.conjugate(cipher);
            self.sub_and_equal(cipher, &tmp);

            self.imult_and_equal(cipher);
            self.sub2_and_equal(&mut c2, cipher);

            let c = 0.25 / PI;
            self.mult_by_const_and_equal(cipher, c);
        }
        //TODO(DQ) Commented for now
        // self.re_scale_by_and_equal(cipher, boot_context.boot_log_p + log_i);
    }

    /*pub fn eval_exp_and_equal(&self, cipher: &mut Ciphertext, log_t: usize, log_i: usize) {
        let slots = cipher.slots;
        let log_slots = (slots as f64).log2() as usize;

        let boot_context = self.ctx.boot_context_map
            .get(&log_slots)
            .expect("Bootstrapping context not found").clone();

        if log_slots == 0 && !cipher.is_complex {
            // Case 1
            self.imult_and_equal(cipher);
            self.div_by_po2_and_equal(cipher, log_t);
            self.exp2_pi_and_equal(cipher, boot_context.boot_log_p);

            for _ in 0..(log_i + log_t) {
                self.square_and_equal(cipher);
                self.re_scale_by_and_equal(cipher, boot_context.boot_log_p);
            }

            let tmp = self.conjugate(cipher);
            self.sub_and_equal(cipher, &tmp);
            self.idiv_and_equal(cipher);

            let c = 0.25 / PI;
            self.mult_by_const_and_equal(cipher, c);

        } else if log_slots < self.ctx.log_nh {
            // Case 2
            let mut tmp = self.conjugate(cipher);
            self.sub_and_equal(cipher, &tmp);
            self.div_by_po2_and_equal(cipher, log_t + 1);
            self.exp2_pi_and_equal(cipher, boot_context.boot_log_p);

            for _ in 0..(log_i + log_t) {
                self.square_and_equal(cipher);
                self.re_scale_by_and_equal(cipher, boot_context.boot_log_p);
            }

            tmp = self.conjugate(cipher);
            self.sub_and_equal(cipher, &tmp);

            tmp = self.mult_by_poly(cipher, &boot_context.boot_p1);
            let tmprot = self.left_rotate_fast(&tmp, slots);
            self.add_and_equal(&mut tmp, &tmprot);

            self.mult_by_poly_and_equal(cipher, &boot_context.boot_p2);
            let tmprot = self.left_rotate_fast(cipher, slots);
            self.add_and_equal(cipher, &tmprot);
            self.add_and_equal(cipher, &tmp);

        } else {
            // Case 3
            let tmp = self.conjugate(cipher);
            let mut c2 = self.sub(cipher, &tmp);
            self.add_and_equal(cipher, &tmp);

            self.imult_and_equal(cipher);
            self.div_by_po2_and_equal(cipher, log_t + 1);
            self.re_scale_by_and_equal(&mut c2, log_t + 1);

            self.exp2_pi_and_equal(cipher, boot_context.boot_log_p);
            self.exp2_pi_and_equal(&mut c2, boot_context.boot_log_p);

            for _ in 0..(log_i + log_t) {
                self.square_and_equal(&mut c2);
                self.square_and_equal(cipher);
                self.re_scale_by_and_equal(&mut c2, boot_context.boot_log_p);
                self.re_scale_by_and_equal(cipher, boot_context.boot_log_p);
            }

            let tmp = self.conjugate(&c2);
            self.sub_and_equal(&mut c2, &tmp);

            let tmp = self.conjugate(cipher);
            self.sub_and_equal(cipher, &tmp);

            self.imult_and_equal(cipher);
            self.sub2_and_equal(&mut c2, cipher);

            let c = 0.25 / PI;
            self.mult_by_const_and_equal(cipher, c);
        }

        self.re_scale_by_and_equal(cipher, boot_context.boot_log_p + log_i);
    }*/

    pub fn bootstrap_and_equal(
        &self,
        cipher: &mut Ciphertext,
        log_q: usize,
        log_Q: usize,
        log_T: usize,
        log_I: usize,
    ) {
        let log_slots = (cipher.slots as f64).log2() as usize;
        let log_p_saved = cipher.log_p;

        self.mod_down_to_and_equal(cipher, log_q);
        self.normalize_and_equal(cipher);

        cipher.log_q = log_Q;
        cipher.log_p = log_q + 4;

        for i in log_slots..self.ctx.log_nh {
            let rot = self.left_rotate_by_po2(cipher, i);
            self.add_and_equal(cipher, &rot);
        }

        if log_slots == 0 && !cipher.is_complex {
            let cconj = self.conjugate(cipher);
            self.add_and_equal(cipher, &cconj);

            self.div_by_po2_and_equal(cipher, self.ctx.log_n);
            self.eval_exp_and_equal(cipher, log_T, log_I);

        } else {
            self.div_by_po2_and_equal(cipher, self.ctx.log_nh);
            self.coeff_to_slots_and_equal(cipher);
            self.eval_exp_and_equal(cipher, log_T, log_I);
            self.slot_to_coeff_and_equal(cipher);
        }

        cipher.log_p = log_p_saved;
    }
}