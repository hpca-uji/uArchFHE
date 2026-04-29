use std::sync::OnceLock;
use common::math::barret::{mod_mul_barrett};
use common::math::modular::{mod_add, mod_sub};
use crate::context::Context;
#[cfg(target_arch = "x86_64")]
use crate::simd::avx::avx::{add_mod_avx2_u64, add_mod_avx512_u64, fused_mul_add_i64_avx2,
                            fused_mul_add_i64_avx512, mul_and_reduce_avx2, mul_and_reduce_avx512,
                            mul_const_and_reduce_avx2, mul_const_and_reduce_avx512,
                            ntt_butterfly_avx2, sub_mod_avx2_u64, sub_mod_avx512_u64};
#[cfg(target_arch = "aarch64")]
use crate::simd::neon::neon::{add_mod_neon_u64, sub_mod_neon_u64, mul_and_reduce_neon,
                              mul_const_and_reduce_neon,fused_mul_add_i64_neon};

#[cfg(target_arch = "riscv64")]
use crate::simd::rvv::rvv::{add_mod_rvv_u64, sub_mod_rvv_u64, mul_and_reduce_rvv,
                            mul_const_and_reduce_rvv, fused_mul_add_rvv};
#[cfg(target_arch = "x86_64")]
const L1_BLOCK_SIZE: usize = 512;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
const L1_BLOCK_SIZE: usize = 2048;
#[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
const L1_BLOCK_SIZE: usize = 1024;
#[cfg(target_arch = "riscv64")]
const L1_BLOCK_SIZE: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimdBackend {
    Avx2,
    Avx512,
    Neon,
    Rvv,
    Scalar,
}

static BACKEND: OnceLock<SimdBackend> = OnceLock::new();

fn get_backend() -> SimdBackend {
    *BACKEND.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512dq") {
                return SimdBackend::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") {
                return SimdBackend::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        return SimdBackend::Neon;
        #[cfg(target_arch = "riscv64")]
        return SimdBackend::Rvv;
        SimdBackend::Scalar
    })
}

pub trait SimdOperations {
    fn add_mod(&self, a: &mut [u64], b: &[u64], q: u64);
    fn sub_mod(&self, a: &mut [u64], b: &[u64], q: u64);
    fn mul_and_reduce(&self, a: &mut [u64], b: &[u64], q: u64, qr: u64, twok: u64);
    fn mul_const_and_reduce(&self, a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64);
    fn fused_mul_add_rescale(&self, c0: &[u64], d0: &[u64], c1: &[u64], d1: &[u64], scale: u64,
                             t0: &mut [u64], t1: &mut [u64], t2: &mut [u64]);
    // fn ntt_butterfly(&self, u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64);
    // fn intt_butterfly(&self, u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64, qd: u64);
}

impl SimdOperations for Context {
    fn add_mod(&self, a: &mut [u64], b: &[u64], q: u64) {
        let backend = get_backend();
        // Tiling/Cache Blocking loop
        for (a_chunk, b_chunk) in a.chunks_mut(L1_BLOCK_SIZE).zip(b.chunks(L1_BLOCK_SIZE)) {
            match backend {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx512 => unsafe { add_mod_avx512_u64(a_chunk, b_chunk, q); },
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2 => unsafe { add_mod_avx2_u64(a_chunk, b_chunk, q); },
                #[cfg(target_arch = "aarch64")]
                SimdBackend::Neon => unsafe { add_mod_neon_u64(a_chunk, b_chunk, q); },
                #[cfg(target_arch = "riscv64")]
                SimdBackend::Rvv => unsafe {
                    // println!("Using RISCV - add_mod_rvv");
                    add_mod_rvv_u64(a_chunk, b_chunk, q);
                },
                _ => {
                    for (ai, &bi) in a_chunk.iter_mut().zip(b_chunk.iter()) {
                        *ai = mod_add(*ai, bi, q);
                    }
                }
            }
        }
    }

    fn sub_mod(&self, a: &mut [u64], b: &[u64], q: u64) {
        let backend = get_backend();
        for (a_chunk, b_chunk) in a.chunks_mut(L1_BLOCK_SIZE).zip(b.chunks(L1_BLOCK_SIZE)) {
            match backend {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx512 => unsafe { sub_mod_avx512_u64(a_chunk, b_chunk, q); },
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2 => unsafe { sub_mod_avx2_u64(a_chunk, b_chunk, q); },
                #[cfg(target_arch = "aarch64")]
                SimdBackend::Neon => unsafe { sub_mod_neon_u64(a_chunk, b_chunk, q); },
                #[cfg(target_arch = "riscv64")]
                SimdBackend::Rvv => unsafe {
                    // println!("Using RISCV - sub_mod_rvv");
                    sub_mod_rvv_u64(a_chunk, b_chunk, q);
                },
                _ => {
                    for (ai, &bi) in a_chunk.iter_mut().zip(b_chunk.iter()) {
                        *ai = mod_sub(*ai, bi, q);
                    }
                }
            }
        }
    }

    fn mul_and_reduce(&self, a: &mut [u64], b: &[u64], q: u64, qr: u64, twok: u64) {
        let backend = get_backend();
        for (a_chunk, b_chunk) in a.chunks_mut(L1_BLOCK_SIZE).zip(b.chunks(L1_BLOCK_SIZE)) {
            match backend {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx512 => unsafe { mul_and_reduce_avx512(a_chunk, b_chunk, q, qr, twok); },
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2 => unsafe { mul_and_reduce_avx2(a_chunk, b_chunk, q, qr, twok); },
                #[cfg(target_arch = "aarch64")]
                SimdBackend::Neon => unsafe { mul_and_reduce_neon(a_chunk, b_chunk, q, qr, twok); },
                #[cfg(target_arch = "riscv64")]
                SimdBackend::Rvv => unsafe {
                    // println!("Using RISCV - mul_and_reduce_rvv");
                    mul_and_reduce_rvv(a_chunk, b_chunk, q, qr, twok);
                },
                _ => {
                    for (ai, &bi) in a_chunk.iter_mut().zip(b_chunk.iter()) {
                        *ai = mod_mul_barrett(*ai, bi, q, qr, twok);
                    }
                }
            }
        }
    }

    fn mul_const_and_reduce(&self, a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64) {
        let backend = get_backend();
        for a_chunk in a.chunks_mut(L1_BLOCK_SIZE) {
            match backend {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx512 => unsafe { mul_const_and_reduce_avx512(a_chunk, constant, q, qr, twok); },
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2 => unsafe { mul_const_and_reduce_avx2(a_chunk, constant, q, qr, twok); },
                #[cfg(target_arch = "aarch64")]
                SimdBackend::Neon => unsafe { mul_const_and_reduce_neon(a_chunk, constant, q, qr, twok); },
                #[cfg(target_arch = "riscv64")]
                SimdBackend::Rvv => unsafe {
                    // println!("Using RISCV - mul_const_and_reduce_rvv");
                    mul_const_and_reduce_rvv(a_chunk, constant, q, qr, twok);
                },
                _ => {
                    for x in a_chunk.iter_mut() {
                        *x = mod_mul_barrett(*x, constant, q, qr, twok);
                    }
                }
            }
        }
    }

    fn fused_mul_add_rescale(&self, c0: &[u64], d0: &[u64], c1: &[u64], d1: &[u64], scale: u64,
                             t0: &mut [u64], t1: &mut [u64], t2: &mut [u64]) {
        let backend = get_backend();
        let len = c0.len();
        let inv_scale = 1.0 / (scale as f64);

        for i in (0..len).step_by(L1_BLOCK_SIZE) {
            let chunk_size = (len - i).min(L1_BLOCK_SIZE);

            // Create sub-slices for this specific cache-sized tile
            let c0_c = &c0[i..i + chunk_size];
            let d0_c = &d0[i..i + chunk_size];
            let c1_c = &c1[i..i + chunk_size];
            let d1_c = &d1[i..i + chunk_size];

            let t0_c = &mut t0[i..i + chunk_size];
            let t1_c = &mut t1[i..i + chunk_size];
            let t2_c = &mut t2[i..i + chunk_size];

            match backend {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx512 => unsafe {
                    fused_mul_add_i64_avx512(
                        std::mem::transmute(c0_c.as_ptr()),
                        std::mem::transmute(d0_c.as_ptr()),
                        std::mem::transmute(c1_c.as_ptr()),
                        std::mem::transmute(d1_c.as_ptr()),
                        scale as i64,
                        t0_c.as_mut_ptr(),
                        t1_c.as_mut_ptr(),
                        t2_c.as_mut_ptr(),
                        chunk_size
                    );
                },
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2 => unsafe {
                    fused_mul_add_i64_avx2(
                        std::mem::transmute(c0_c.as_ptr()),
                        std::mem::transmute(d0_c.as_ptr()),
                        std::mem::transmute(c1_c.as_ptr()),
                        std::mem::transmute(d1_c.as_ptr()),
                        scale as i64,
                        t0_c.as_mut_ptr(),
                        t1_c.as_mut_ptr(),
                        t2_c.as_mut_ptr(),
                        chunk_size
                    );
                },
                #[cfg(target_arch = "aarch64")]
                SimdBackend::Neon => unsafe {
                    fused_mul_add_i64_neon(
                        std::mem::transmute(c0_c.as_ptr()),
                        std::mem::transmute(d0_c.as_ptr()),
                        std::mem::transmute(c1_c.as_ptr()),
                        std::mem::transmute(d1_c.as_ptr()),
                        scale as i64,
                        t0_c.as_mut_ptr(),
                        t1_c.as_mut_ptr(),
                        t2_c.as_mut_ptr(),
                        chunk_size
                    );
                },
                #[cfg(target_arch = "riscv64")]
                SimdBackend::Rvv => unsafe {
                    // println!("Using RISCV - fused_mul_add_rvv");
                    fused_mul_add_rvv(
                        std::mem::transmute(c0_c.as_ptr()),
                        std::mem::transmute(d0_c.as_ptr()),
                        std::mem::transmute(c1_c.as_ptr()),
                        std::mem::transmute(d1_c.as_ptr()),
                        scale as i64,
                        t0_c.as_mut_ptr(),
                        t1_c.as_mut_ptr(),
                        t2_c.as_mut_ptr(),
                        chunk_size
                    );
                },
                _ => {
                    // Scalar Fallback - still benefits from Tiling!
                    for j in 0..chunk_size {
                        let c0_val = c0_c[j];
                        let d0_val = d0_c[j];
                        let c1_val = c1_c[j];
                        let d1_val = d1_c[j];

                        // Intermediate values are kept in CPU registers
                        t1_c[j] = (c0_val.wrapping_mul(d1_val).wrapping_add(c1_val.wrapping_mul(d0_val))) / scale;
                        t0_c[j] = (c0_val as f64 * (c1_val as f64 * inv_scale)) as u64;
                        t2_c[j] = (d0_val as f64 * (d1_val as f64 * inv_scale)) as u64;
                    }
                }
            }
        }
    }

    /*fn ntt_butterfly(&self, u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64) {
        let backend = get_backend();
        // Butterfly access is usually non-contiguous in higher stages,
        // so tiling depends on the caller. However, for the contiguous base case:
        for (u_chunk, v_chunk) in u.chunks_mut(L1_BLOCK_SIZE).zip(v.chunks_mut(L1_BLOCK_SIZE)) {
            match backend {
                #[cfg(target_arch = "x86_64")]
                SimdBackend::Avx2 => unsafe {
                    ntt_butterfly_avx2(u_chunk, v_chunk, w, q, q_inv);
                },
                _ => {
                    for (ui, vi) in u_chunk.iter_mut().zip(v_chunk.iter_mut()) {
                        let u_val = *ui;
                        let v_val = *vi;
                        let prod = (v_val as u128) * (w as u128);
                        let prod0 = prod as u64;
                        let prod1 = (prod >> 64) as u64;
                        let q_val = prod0.wrapping_mul(q_inv);
                        let hx = (q_val as u128).wrapping_mul(q as u128);
                        let h = (hx >> 64) as u64;
                        let v_res = if prod1 < h { prod1.wrapping_add(q).wrapping_sub(h) } else { prod1.wrapping_sub(h) };
                        *vi = if u_val < v_res { u_val.wrapping_add(q).wrapping_sub(v_res) } else { u_val.wrapping_sub(v_res) };
                        let sum = u_val + v_res;
                        *ui = if sum >= q { sum - q } else { sum };
                    }
                }
            }
        }
    }

    fn intt_butterfly(&self, _u: &mut [u64], _v: &mut [u64], _w: u64, _q: u64, _q_inv: u64, _qd: u64) {
        todo!("Implement inverse butterfly with similar tiling")
    }*/
}