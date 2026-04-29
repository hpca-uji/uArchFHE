use std::cell::RefCell;
use std::process::exit;
use std::rc::Rc;
use std::sync::Arc;
use log::{info, log};
use num::Complex;
use common::util::timer::timer;
use fhe::ckks::CKKS;
use fhe::context::Context;
use fhe::keygen::KeyGen;

pub fn example_bootstrapping() {

    let log_n = 15;
    let levels = 2;
    let nu = 4;
    let log_t = 2;
    let log_p = 40;
    let log_big_q = 20;
    let sigma = 3.2;
    let is_complex = true;
    let log_slots = 3;
    let slots = 1 << log_slots;

    let ctx = Arc::new(Context::new(log_n, levels, log_p, log_big_q, sigma, is_complex));

    let mut kgen = KeyGen::new(Arc::clone(&ctx));
    let mut keys = timer("Time to generate Keys", true, || {
        kgen.gen_keys()
    });

    timer("Time to generate bootstrapping keys", true, || {
        kgen.add_boot_key(&mut keys, 3, log_p);
    });

    let keygen_shared = Arc::new(keys);
    let mut ckks = CKKS::new(Arc::clone(&ctx), Arc::clone(&keygen_shared));

    let vec1: Vec<Complex<f64>> = vec![Complex::new(0.0370666,0.664054), Complex::new(0.22808,0.710907),
                                       Complex::new(0.940453,0.365328), Complex::new(0.506225,0.554519),
                                       Complex::new(0.786672,0.279601), Complex::new(0.950344,0.650551),
                                       Complex::new(0.504608,0.0447797), Complex::new(0.935072,0.00904299)];

    let mut enc_vec1 = ckks.encrypt(&vec1, slots);
    
    ckks.mod_down_by_and_equal(&mut enc_vec1, levels - 1);
    
    info!("cipher ax: {}", enc_vec1.ax.len());
    info!("cipher bx: {}", enc_vec1.bx.len());
    
    ckks.normalize_and_equal(&mut enc_vec1);
    enc_vec1.log_q = 70;
    enc_vec1.log_p = log_p + 4;

    // Sub sum
    for i in log_slots..ctx.log_nh {
        let rot = ckks.left_rotate_by_po2(&mut enc_vec1, i);
        ckks.add_and_equal(&mut enc_vec1, &rot);
    }
    ckks.div_by_po2_and_equal(&mut enc_vec1, ctx.log_nh);
    // End sub sum
    
    // Start CoeffToSlots
    timer("Time to convert to slots", true, || {
        ckks.coeff_to_slots_and_equal(&mut enc_vec1);    
    });
    // End CoeffToSlots

    timer("Time to evaluate", true, || {
        ckks.eval_exp_and_equal(&mut enc_vec1, log_t, 1);
    });
    
    // Slots to Coeff
    timer("Time to convert to coeffs", true, || {
        ckks.slot_to_coeff_and_equal(&mut enc_vec1);
    });
    
    enc_vec1.log_p = log_p;
    info!("Cipher log_q after: {}", enc_vec1.log_q);
    
    let dec_vec1 = timer("Time to decrypt", true, || {
        ckks.decrypt_complex(&enc_vec1)
    });
    println!("Decoded after bootstrapping: \n{:?}", dec_vec1.to_vec());

    println!("*********************************************");
    let dec = ckks.decrypt_complex(&enc_vec1);
    println!("Decrypted: {:?}", dec[0..4].to_vec());
    println!("*********************************************");
}