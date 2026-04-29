use num::Complex;
use num_bigint::BigUint;
use num_integer::Integer;
use num_traits::ToPrimitive;

pub fn scale_up_to_big_int(x: f64, logp: usize) -> u64 {
    let scale_factor = 2.0_f64.powi(logp as i32);
    let scaled_x = x * scale_factor;
    scaled_x as u64
}
pub fn scale_down_to_real(x: &u128, logp: i64) -> f64 {
    let x_f64 = x.to_f64().unwrap_or(0.0);

    let scale_factor = 2.0_f64.powi(logp as i32);
    x_f64 / scale_factor
}
pub fn left_rotate_and_equal(vals: &mut [Complex<f64>], rot_size: usize) { 
    let size = vals.len(); 
    let rem_rot_size = rot_size % size; 
    if rem_rot_size != 0 { 
        let divisor = rem_rot_size.gcd(&size); 
        let steps = size / divisor; 
        for i in 0..divisor { 
            let tmp = vals[i]; 
            let mut idx = i; 
            for _ in 0..(steps - 1) { 
                let next_idx = (idx + rem_rot_size) % size; 
                vals[idx] = vals[next_idx]; 
                idx = next_idx; 
            } 
            vals[idx] = tmp; 
        } 
    } 
}
pub fn right_rotate_and_equal(vals: &mut [Complex<f64>], size: usize, rot_size: usize) { 
    let rem_rot_size = rot_size % size; 
    let left_rem_rot_size = (size - rem_rot_size) % size; 
    
    left_rotate_and_equal(vals, left_rem_rot_size); 
}