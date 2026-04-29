use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use log::info;
use num::{Complex, ToPrimitive};
use common::util::error_metric::{Errors};
use common::util::timer::timer;
use fhe::ckks::CKKS;
use fhe::context::Context;
use fhe::keygen::KeyGen;

pub fn example_sum(){
    let log_n = 15;
    let log_q = 30;
    let log_p = 50;
    let log_slots = 3;
    let log_t = 3;
    let slots = 1 << log_slots;
    let l = 2;
    let sigma = 3.2;

    let ctx = timer("Context time",true, || {
        Arc::new(Context::new(log_n, l, log_p,log_q, sigma, true))
    });

    info!("Slots: {:?}", slots);
    let mut kgen = KeyGen::new(Arc::clone(&ctx));
    let mut keys = timer("Keygen time",true, || {
        Arc::new(kgen.gen_keys())
    });
    // kgen.add_conj_key(&mut keys);

    let ckks = CKKS::new(Arc::clone(&ctx), Arc::clone(&keys));

    let vec1: Vec<Complex<f64>> = vec![Complex::new(0.0370666,0.664054), Complex::new(0.22808,0.710907),
                                       Complex::new(0.940453,0.365328), Complex::new(0.506225,0.554519),
                                       Complex::new(0.786672,0.279601), Complex::new(0.950344,0.650551),
                                       Complex::new(0.504608,0.0447797), Complex::new(0.935072,0.00904299)];
    let vec2: Vec<Complex<f64>> = vec![Complex::new(0.926473,0.705327), Complex::new(0.464614,0.210116),
                                       Complex::new(0.329452,0.891212), Complex::new(0.955697,0.27531),
                                       Complex::new(0.625002,0.0141866), Complex::new(0.129611,0.686748),
                                       Complex::new(0.273551,0.537292), Complex::new(0.686341,0.310618)];

    let csum = vec1.iter().zip(vec2.iter()).map(|(x,y)| x + y).collect::<Vec<Complex<f64>>>();

    info!("Plain sum: \n{:?}", csum);

    let enc_vec1 = timer("Encryption time: ",true, || {
        ckks.encrypt(&vec1, slots)
    });

    let enc_vec2 = ckks.encrypt(&vec2, slots);

    // Sum
    let sum = timer("Sum time",true, || {
        ckks.add(enc_vec1.clone(), enc_vec2.clone())
    });
    let dec_sum = timer("Decryption time",true, || {
        ckks.decrypt_complex(&sum)
    });

    let metrics = Errors::calculate(&csum, &dec_sum, |o, r| {
        let o_real = o.re.to_f64().expect("o_real err");
        let o_imag = o.im.to_f64().expect("o_imag err");

        let r_real = r.re.to_f64().expect("r_real err");
        let r_imag = r.im.to_f64().expect("r_imag err");

        (o_real - r_real).hypot(o_imag - r_imag)
    });

    info!("metrics: {:?}", metrics);
    info!("Decrypted: \n{:?}", dec_sum.to_vec());
}