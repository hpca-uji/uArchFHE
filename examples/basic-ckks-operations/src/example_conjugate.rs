use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use log::info;
use num::{Complex, ToPrimitive};
use common::math::shift::{left_rotate_and_equal, right_rotate_and_equal};
use common::util::error_metric::{Errors};
use common::util::timer::timer;
use fhe::ckks::CKKS;
use fhe::context::Context;
use fhe::keygen::KeyGen;

pub fn example_conjugate(){
    let log_n = 15;
    let log_q = 30;
    let log_p = 50;
    let log_slots = 3;
    let log_t = 3;
    let slots = 1 << log_slots;
    let l = 2;
    let sigma = 3.2;

    let ctx = Arc::new(Context::new(log_n, l, log_p,log_q, sigma, true));

    let mut kgen = KeyGen::new(Arc::clone(&ctx.clone()));
    let mut keys = kgen.gen_keys();
    kgen.add_conj_key(&mut keys);

    let keygen_shared = Arc::new(keys);
    let mut ckks = CKKS::new(Arc::clone(&ctx), Arc::clone(&keygen_shared));

    let mut vec1: Vec<Complex<f64>> = vec![Complex::new(0.0370666, 0.664054), Complex::new(0.22808, 0.710907),
                                           Complex::new(0.940453,0.365328), Complex::new(0.506225,0.554519),
                                           Complex::new(0.786672,0.279601), Complex::new(0.950344,0.650551),
                                           Complex::new(0.504608,0.0447797), Complex::new(0.935072,0.00904299)];

    let mut enc_vec1 = ckks.encrypt(&vec1, slots);

    let cconj = vec1.iter().map(|x| x.conj()).collect::<Vec<Complex<f64>>>();
    info!("conjugate: {:?}", cconj);

    let enc_conv_vec = timer("Decryption time: ",true, || {
        ckks.conjugate(&mut enc_vec1)
    });
    let dec_conj = ckks.decrypt_complex(&enc_conv_vec);

    let metrics = Errors::calculate(&vec1, &dec_conj, |o, r| {
        let o_real = o.re.to_f64().expect("o_real err");
        let o_imag = o.im.to_f64().expect("o_imag err");

        let r_real = r.re.to_f64().expect("r_real err");
        let r_imag = r.im.to_f64().expect("r_imag err");

        (o_real - r_real).hypot(o_imag - r_imag)
    });

    info!("metrics: {:?}", metrics);

    info!("Dec. conjugate: {:?}", dec_conj);
}