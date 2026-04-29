use num::Complex;
use num::complex::Complex64;
use num_integer::Integer;
use crate::math::modular::gcd;

#[inline]
pub fn left_shift(x: &mut u64, a: u64, k: i64) {
    if k >= 0 {
        *x = a.wrapping_shl(k as u32);
    } else {
        *x = a.wrapping_shr((-k) as u32);
    }
}

#[inline]
pub fn left_shift_and_equal(a: &mut u64, k: i64) {
    if k >= 0 {
        *a = a.wrapping_shl(k as u32);
    } else {
        *a = a.wrapping_shr((-k) as u32);
    }
}

#[inline]
pub fn left_shift_val(a: u64, k: i64) -> u64 {
    if k >= 0 {
        a.wrapping_shl(k as u32)
    } else {
        a.wrapping_shr((-k) as u32)
    }
}

#[inline]
pub fn right_shift(x: &mut u64, a: u64, k: i64) {
    if k >= 0 {
        *x = a.wrapping_shr(k as u32);
    } else {
        *x = a.wrapping_shl((-k) as u32);
    }
}

#[inline]
pub fn right_shift_and_equal(a: &mut u64, k: i64) {
    if k >= 0 {
        *a = a.wrapping_shr(k as u32);
    } else {
        *a = a.wrapping_shl((-k) as u32);
    }
}

pub fn left_rotate_and_equal(res: &mut Vec<Complex<f64>>, size: usize, rot_size: usize) {
    let rem_rot_size = rot_size.rem_euclid(size);

    if rem_rot_size != 0 {
        let divisor = rem_rot_size.gcd(&size);
        let steps = size / divisor;

        for i in 0..divisor {
            let mut tmp = res[i];
            let mut idx = i;
            for _ in 0..(steps - 1) {
                let next_idx = (idx + rem_rot_size) % size;
                res[idx] = res[next_idx];
                idx = next_idx;
            }
            res[idx] = tmp;
        }
    }
}

pub fn right_rotate_and_equal(res: &mut Vec<Complex<f64>>, size: usize, rot_size: usize) {
    if size == 0 {
        return;
    }

    let rem_rot_size = rot_size.rem_euclid(size);
    let left_rem_rot_size = (size - rem_rot_size).rem_euclid(size);

    left_rotate_and_equal(res, size, left_rem_rot_size);
}