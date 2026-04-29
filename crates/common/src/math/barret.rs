use num_traits::{One, Zero};

/// Direct Barrett reduction function
#[inline(always)]
pub fn mod_barrett(a: u128, m: u64, mr: u64, twok: u64) -> u64 {
    let abot = a as u64;
    let atop = (a >> 64) as u64;

    let mut q = (abot as u128 * mr as u128) >> 64;
    q += atop as u128 * mr as u128;
    q >>= twok - 64;

    let r = (a as u64).wrapping_sub((q as u64).wrapping_mul(m));

    if r >= m {
        r - m
    } else {
        r
    }
}

#[inline(always)]
pub fn mod_barrett_64(a: u64, m: u64, mr: u64, twok: u64) -> u64 {
    let q = ((a as u128) * (mr as u128)) >> twok;

    let r = a.wrapping_sub((q as u64).wrapping_mul(m));

    if r >= m {
        r - m
    } else {
        r
    }
}

/// Modular multiplication with Barrett reduction
#[inline(always)]
pub fn mod_mul_barrett(a: u64, b: u64, p: u64, pr: u64, twok: u64) -> u64 {
    let mul = a as u128 * b as u128;
    mod_barrett(mul, p, pr, twok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mod_mul_barrett() {
        let a = 36028797018963968u64;
        let b = 36028797018963968u64;
        let p = 2305843009214414849u64;
        let pr = 9223372036851892220u64;
        let twok = 124;

        let mult = mod_mul_barrett(a, b, p, pr, twok);
        assert_eq!(mult, 562949953421312); // Expected result
        println!("mult: {}", mult);
    }
}