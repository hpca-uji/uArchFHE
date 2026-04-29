use std::sync::OnceLock;
use shared::ntt_params::NttParameters;
use crate::math::math::{mod_mul_barrett, montgomery_mul};

#[cfg(target_arch = "x86_64")]
use crate::simd::avx::avx::{intt_butterfly_avx2, intt_butterfly_avx512,
                            ntt_butterfly_avx2, ntt_butterfly_avx512,
                            mul_const_and_reduce_avx2, mul_const_and_reduce_avx512};

#[cfg(target_arch = "aarch64")]
use crate::simd::neon::neon::{ntt_butterfly_neon, intt_butterfly_neon, mul_const_and_reduce_neon};

#[cfg(target_arch = "aarch64")]
use crate::simd::sve2::sve2::{ntt_butterfly_sve2, intt_butterfly_sve2, mul_const_and_reduce_sve2};

#[cfg(target_arch = "riscv64")]
use crate::simd::rvv::rvv::{ntt_butterfly_rvv, intt_butterfly_rvv, mul_const_and_reduce_rvv};

#[cfg(target_arch = "x86_64")]
const L1_BLOCK_SIZE: usize = 512;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
const L1_BLOCK_SIZE: usize = 2048;
#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
const L1_BLOCK_SIZE: usize = 1024;
#[cfg(target_arch = "riscv64")]
const L1_BLOCK_SIZE: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimdBackend { Avx2, Avx512, Neon, Sve2, Rvv, Scalar }

static BACKEND: OnceLock<SimdBackend> = OnceLock::new();

fn get_backend() -> SimdBackend {
    *BACKEND.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512dq") { return SimdBackend::Avx512; }
            if std::is_x86_feature_detected!("avx2") { return SimdBackend::Avx2; }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("sve2") {
                return SimdBackend::Neon;
            }
            return SimdBackend::Neon;
        }

        #[cfg(target_arch = "riscv64")]
        return SimdBackend::Rvv;

        #[allow(unreachable_code)]
        SimdBackend::Scalar
    })
}

pub trait SimdOperations {
    fn ntt_butterfly(&self, u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64);
    fn intt_butterfly(&self, u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64, qd: u64);
    fn mul_const_and_reduce(&self, a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64);
}

impl SimdOperations for NttParameters {
    fn ntt_butterfly(&self, u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64) {
        match get_backend() {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx512 => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    ntt_butterfly_avx512(u_c, v_c, w, q, q_inv);
                }
                core::arch::x86_64::_mm256_zeroupper();
            },
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2 => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    ntt_butterfly_avx2(u_c, v_c, w, q, q_inv);
                }
                core::arch::x86_64::_mm256_zeroupper();
            },

            #[cfg(target_arch = "aarch64")]
            SimdBackend::Sve2 => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    ntt_butterfly_sve2(u_c, v_c, w, q, q_inv);
                }
            },
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    ntt_butterfly_neon(u_c, v_c, w, q, q_inv);
                }
            },
            #[cfg(target_arch = "riscv64")]
            SimdBackend::Rvv => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    ntt_butterfly_rvv(u_c, v_c, w, q, q_inv);
                }
            },
            _ => {
                for (ui, vi) in u.iter_mut().zip(v.iter_mut()) {
                    let v_res = montgomery_mul(*vi, w, q, q_inv);
                    let u_val = *ui;
                    let (diff, borrow) = u_val.overflowing_sub(v_res);
                    *vi = diff.wrapping_add(if borrow { q } else { 0 });
                    let sum = u_val + v_res;
                    *ui = if sum >= q { sum - q } else { sum };
                }
            }
        }
    }

    fn intt_butterfly(&self, u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64, qd: u64) {
        match get_backend() {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx512 => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    intt_butterfly_avx512(u_c, v_c, w, q, qd, q_inv);
                }
                core::arch::x86_64::_mm256_zeroupper();
            },
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2 => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    intt_butterfly_avx2(u_c, v_c, w, q, qd, q_inv);
                }
                core::arch::x86_64::_mm256_zeroupper();
            },
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Sve2 => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    intt_butterfly_sve2(u_c, v_c, w, q, qd, q_inv);
                }
            },
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    intt_butterfly_neon(u_c, v_c, w, q, qd, q_inv);
                }
            },
            #[cfg(target_arch = "riscv64")]
            SimdBackend::Rvv => unsafe {
                for (u_c, v_c) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
                    intt_butterfly_rvv(u_c, v_c, w, q, qd, q_inv);
                }
            },
            _ => {
                for (ui, vi) in u.iter_mut().zip(v.iter_mut()) {
                    let u_val = *ui;
                    let v_val = *vi;
                    let sum = u_val + v_val;
                    *ui = if sum >= qd { sum - qd } else { sum };
                    let (diff, borrow) = u_val.overflowing_sub(v_val);
                    let diff_res = diff.wrapping_add(if borrow { qd } else { 0 });
                    *vi = montgomery_mul(diff_res, w, q, q_inv);
                }
            }
        }
    }

    fn mul_const_and_reduce(&self, a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64) {
        match get_backend() {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx512 => unsafe {
                mul_const_and_reduce_avx512(a, constant, q, qr, twok);
                core::arch::x86_64::_mm256_zeroupper();
            },
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2 => unsafe {
                mul_const_and_reduce_avx2(a, constant, q, qr, twok);
                core::arch::x86_64::_mm256_zeroupper();
            },

            #[cfg(target_arch = "aarch64")]
            SimdBackend::Sve2 => unsafe {
                mul_const_and_reduce_sve2(a, constant, q, qr, twok);
            },
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => unsafe {
                mul_const_and_reduce_neon(a, constant, q, qr, twok);
            },
            #[cfg(target_arch = "riscv64")]
            SimdBackend::Rvv => unsafe {
                mul_const_and_reduce_rvv(a, constant, q, qr, twok);
            },
            _ => {
                for x in a.iter_mut() {
                    *x = mod_mul_barrett(*x, constant, q, qr, twok);
                }
            }
        }
    }
}