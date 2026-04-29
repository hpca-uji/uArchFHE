use std::collections::BTreeSet;
use num_traits::{One, ToPrimitive};
use rand::Rng;
use crate::math::modular::{mod_mul, mod_pow};


/// Returns the set of prime factors of `n`.
///
/// # Arguments
/// * `n` - The number to factorize.
///
/// # Example
/// ```
/// let factors = prime_factors(315); // returns {3, 5, 7}
/// ```
pub fn prime_factors(mut n: u64) -> BTreeSet<u64> {
    let mut factors = BTreeSet::new();

    while n % 2 == 0 {
        factors.insert(2);
        n /= 2;
    }

    let mut i = 3;
    while i * i <= n {
        while n % i == 0 {
            factors.insert(i);
            n /= i;
        }
        i += 2;
    }

    if n > 2 {
        factors.insert(n);
    }

    factors
}

/// Finds a primitive root modulo `modulus`.
///
/// A primitive root \( r \) modulo `modulus` is an integer such that
/// for every integer \( k \) with \( 1 \leq k < modulus-1 \),
/// \( r^k \not\equiv 1 \pmod{modulus} \), and \( r^{modulus-1} \equiv 1 \pmod{modulus} \).
///
/// Returns `Some(r)` if a primitive root exists, otherwise `None`.
pub fn find_primitive_root(modulus: u64) -> Option<u64> {
    if modulus == 2 {
        return Some(1);
    }

    let phi = modulus - 1;
    let factors = prime_factors(phi);

    for r in 2..=phi {
        let mut flag = false;
        for &factor in &factors {
            if mod_pow(r, phi / factor, &modulus) == 1 {
                flag = true;
                break;
            }
        }
        if !flag {
            return Some(r);
        }
    }
    None
}

/// Finds an m-th root of unity modulo `modulus`, if it exists.
///
/// Returns `Some(root)` where `root^m ≡ 1 (mod modulus)` and `m` divides `modulus - 1`.
/// Returns `None` if no such root exists.
///
/// # Arguments
/// * `m` - The order of the root of unity.
/// * `modulus` - The modulus (should be prime for primitive roots).
pub fn find_mth_root_of_unity(m: u64, modulus: u64) -> Option<u64> {
    let g = find_primitive_root(modulus)?;
    if (modulus - 1) % m == 0 {
        let factor = (modulus - 1) / m;
        Some(mod_pow(g, factor, &modulus))
    } else {
        None
    }
}

pub fn prime_test(p: u64) -> bool {
    if p < 2 {
        return false;
    }
    if p != 2 && p % 2 == 0 {
        return false;
    }
    if p == 2 {
        return true;
    }

    let mut d = p - 1;
    while d % 2 == 0 {
        d /= 2;
    }

    let mut rng = rand::thread_rng();

    for _ in 0..200 {
        let a = loop {
            let temp1: u32 = rng.random();
            let temp2: u32 = rng.random();
            let candidate = (temp1 as u64) | ((temp2 as u64) << 32);
            let candidate = (candidate % (p - 1)) + 1;
            if candidate < p && candidate >= 2 {
                break candidate;
            }
        };

        let mut mod_val = mod_pow(a, d, &p);
        let mut temp2 = d;

        while temp2 != p - 1 && mod_val != 1 && mod_val != p - 1 {
            mod_val = mod_mul(mod_val, mod_val, &p);
            temp2 *= 2;
        }

        if mod_val != p - 1 && temp2 % 2 == 0 {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn test_prime_factors() {
        let n = 315u64; // 315 = 3^2 * 5 * 7
        let expected: BTreeSet<u64> = [3, 5, 7].iter().copied().collect();
        let result = prime_factors(n);
        assert_eq!(result, expected);

        let n2 = 2u64.pow(6); // 64 = 2^6
        let expected2: BTreeSet<u64> = [2].iter().copied().collect();
        assert_eq!(prime_factors(n2), expected2);

        let n3 = 97u64; // prime
        let expected3: BTreeSet<u64> = [97].iter().copied().collect();
        assert_eq!(prime_factors(n3), expected3);
    }

    #[test]
    fn test_find_primitive_root() {
        let p = 17u64; // prime
        let r = find_primitive_root(p).unwrap();
        assert!(r > 1 && r < p);

        // Check that r is indeed a primitive root: r^k != 1 for k < p-1
        let mut pow = 1;
        for k in 1..p-1 {
            pow = mod_pow(r, k, &p);
            assert_ne!(pow, 1);
        }
        // r^(p-1) % p == 1
        let pow_final = mod_pow(r, p-1, &p);
        assert_eq!(pow_final, 1);
    }

    #[test]
    fn test_find_mth_root_of_unity() {
        let p = 17u64;
        let m = 8u64;
        let root = find_mth_root_of_unity(m, p).unwrap();

        // Check that root^m % p == 1
        let check = mod_pow(root, m, &p);
        assert_eq!(check, 1);

        // Check that no smaller power equals 1
        for k in 1..m {
            let pow_k = mod_pow(root, k, &p);
            assert_ne!(pow_k, 1);
        }

        // Test a case where M does not divide p-1
        let invalid = find_mth_root_of_unity(6, p);
        assert!(invalid.is_none());
    }
}