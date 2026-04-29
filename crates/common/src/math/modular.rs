/// Module
pub fn mod_q(a: u64, q: u64) -> u64 {
    a % q
}

pub fn mod_q_and_equal(a: &mut u64, q: u64) {
    *a %= q;
}

/// Modular addition
#[inline(always)]
pub fn mod_add(a: u64, b: u64, q: u64) -> u64 {
    let sum = a + b;
    if sum >= q { sum - q } else { sum }
}

/// Modular subtraction
#[inline(always)]
pub fn mod_sub(a: u64, b: u64, q: u64) -> u64 {
    let (diff, borrow) = a.overflowing_sub(b);
    diff.wrapping_add(q & (borrow as u64).wrapping_neg())
}

/// Modular multiplication
pub fn mod_mul(a: u64, b: u64, q: &u64) -> u64 {
    let mut mul = (a % *q) as u128 * (b % *q) as u128;
    mul = mul % *q as u128;
    mul as u64
}

/// Modular exponentiation (base^exp) % q
pub fn mod_pow(mut base: u64, mut exp: u64, q: &u64) -> u64 {
    let mut result = 1u64;
    base = (base % q);

    while exp > 0 {
        if &exp & &1 == 1 {
            result = mod_mul(result.clone(), base.clone(), q);
        }
        exp = exp >> 1;
        base = mod_mul(base.clone(), base, &q);
    }
    result
}

/// Inverse module 
pub fn mod_inv(a: u64, q: u64) -> Option<u64> {
    let tmp = a % q;
    let x = gcd(tmp, q);
    if x != 1 {
        None
    } else {
        Some(mod_pow(tmp, q - 2, &q))
    }
}

/// Fast exponentiation by squaring for BigInt
pub fn pow(mut base: u64, mut exp: u64) -> u64 {
    let mut res = 1u64;
    while exp > 0 {
        if (&exp & 1) == 1 {
            res = res.wrapping_mul(base);
        }
        exp >>= 1;
        base = base.wrapping_mul(base);
    }
    res
}

pub fn inv(x: u64) -> u64 {
    pow(x, u64::MAX)
}

pub fn bit_reverse(mut x: u32) -> u32 {
    x = ((x & 0xaaaaaaaa) >> 1) | ((x & 0x55555555) << 1);
    x = ((x & 0xcccccccc) >> 2) | ((x & 0x33333333) << 2);
    x = ((x & 0xf0f0f0f0) >> 4) | ((x & 0x0f0f0f0f) << 4);
    x = ((x & 0xff00ff00) >> 8) | ((x & 0x00ff00ff) << 8);
    (x >> 16) | (x << 16)
}

pub fn gcd(mut n: u64, mut m: u64) -> u64 {
    assert!(n != 0 && m != 0);
    while m != 0 {
        if m < n {
            std::mem::swap(&mut m, &mut n);
        }
        m %= n;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_mod_add() {
        let result = mod_add(15, 20, 12);
        assert_eq!(result, 11);
    }

    #[test]
    fn test_mod_sub() {
        let result = mod_sub(15, 20, 12);
        assert_eq!(result, 7);
    }

    #[test]
    fn test_mod_mul() {
        let result = mod_mul(10, 20, &7);
        assert_eq!(result, 4);
    }

    #[test]
    fn test_mod_exp() {
        let base = 123456789u64;
        let exp = 987654321u64;
        let modulus = 99991u64;

        let result = mod_pow(base, exp, &modulus);
        assert!(result < modulus);
    }
}
