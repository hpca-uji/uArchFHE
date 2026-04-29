use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use num::Complex;
use common::math::shift::{left_rotate_and_equal, right_rotate_and_equal};
use fhe::ckks::CKKS;
use fhe::context::Context;
use fhe::keygen::KeyGen;

pub fn example_rotation() {

    let log_n = 15;
    let log_rot_slots = 1;
    let rot_slots = 1 << log_rot_slots;
    let is_left = false;
    let levels = 2;
    let nu = 4;
    let log_t = 2;
    let log_p = 50;
    let log_big_q = 30;
    let sigma = 3.2;
    let is_complex = true;
    let log_slots = 3;
    let slots = 1 << log_slots;

    let ctx = Arc::new(Context::new(log_n, levels, log_p, log_big_q, sigma, is_complex));

    let mut kgen = KeyGen::new(Arc::clone(&ctx));
    let mut keys = kgen.gen_keys();
    kgen.add_left_rot_keys(&mut keys);
    kgen.add_right_rot_keys(&mut keys);


    let keygen_shared = Arc::new(keys);
    let mut ckks = CKKS::new(Arc::clone(&ctx), Arc::clone(&keygen_shared));

    let mut vec1: Vec<Complex<f64>> = vec![Complex::new(0.0370666, 0.664054), Complex::new(0.22808, 0.710907),
                                           Complex::new(0.940453,0.365328), Complex::new(0.506225,0.554519),
                                           Complex::new(0.786672,0.279601), Complex::new(0.950344,0.650551),
                                           Complex::new(0.504608,0.0447797), Complex::new(0.935072,0.00904299)];
    
    let mut enc_vec1 = ckks.encrypt(&vec1, slots);
    
    if is_left {
        ckks.left_rotate_by_po2_and_equal(&mut enc_vec1, log_rot_slots);
    }else {
        ckks.right_rotate_by_po2_and_equal(&mut enc_vec1, log_rot_slots);
    }

    let dec_vec = ckks.decrypt_complex(&mut enc_vec1);
    
    if is_left {
        left_rotate_and_equal(&mut vec1, slots, rot_slots)
    }else {
        right_rotate_and_equal(&mut vec1, slots, rot_slots)
    }
}