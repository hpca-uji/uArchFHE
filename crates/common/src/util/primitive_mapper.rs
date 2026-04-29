use num_bigint::BigInt;
use num_traits::ToPrimitive;

pub trait ToBigInt {
    fn to_bigint(&self) -> BigInt;
}

// Implement for primitive integer types
macro_rules! impl_to_bigint {
    ($($t:ty),*) => {
        $(
            impl ToBigInt for $t {
                fn to_bigint(&self) -> BigInt {
                    BigInt::from(*self)
                }
            }
        )*
    };
}

impl_to_bigint!(i8, i16, i32, i64, i128, isize,
                u8, u16, u32, u64, u128, usize);

// Implement for BigInt itself
impl ToBigInt for BigInt {
    fn to_bigint(&self) -> BigInt {
        self.clone()
    }
}