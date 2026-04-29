#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{int64x2_t, uint64x2_t};
use crate::math::math::mod_mul_barrett;

#[cfg(target_arch = "aarch64")]
pub unsafe fn ntt_butterfly_neon(u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64) {
    let len = u.len();

    let mut chunks = u.chunks_exact_mut(4).zip(v.chunks_exact_mut(4));

    for (u_chunk, v_chunk) in chunks {
        // We write this branchless to ensure zero pipeline flushes
        for i in 0..4 {
            let u_val = u_chunk[i];
            let v_val = v_chunk[i];

            // Montgomery Multiply (Compiles directly to ARM's `mul` and `umulh`)
            let prod = v_val as u128 * w as u128;
            let prod_lo = prod as u64;
            let prod_hi = (prod >> 64) as u64;

            let m = prod_lo.wrapping_mul(q_inv);
            let h_hi = ((m as u128 * q as u128) >> 64) as u64;

            let (v_res_tmp, borrow1) = prod_hi.overflowing_sub(h_hi);
            let v_res = v_res_tmp.wrapping_add(if borrow1 { q } else { 0 });

            // Butterfly Arithmetic
            let sum = u_val + v_res;
            u_chunk[i] = if sum >= q { sum - q } else { sum };

            let (diff, borrow2) = u_val.overflowing_sub(v_res);
            v_chunk[i] = diff.wrapping_add(if borrow2 { q } else { 0 });
        }
    }

    // Scalar Epilogue for arrays not perfectly divisible by 4
    let processed = (len / 4) * 4;
    for i in processed..len {
        let u_val = u[i];
        let v_val = v[i];

        let prod = v_val as u128 * w as u128;
        let prod_lo = prod as u64;
        let prod_hi = (prod >> 64) as u64;

        let m = prod_lo.wrapping_mul(q_inv);
        let h_hi = ((m as u128 * q as u128) >> 64) as u64;

        let (v_res_tmp, borrow1) = prod_hi.overflowing_sub(h_hi);
        let v_res = v_res_tmp.wrapping_add(if borrow1 { q } else { 0 });

        let sum = u_val + v_res;
        u[i] = if sum >= q { sum - q } else { sum };

        let (diff, borrow2) = u_val.overflowing_sub(v_res);
        v[i] = diff.wrapping_add(if borrow2 { q } else { 0 });
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn intt_butterfly_neon(u: &mut [u64], v: &mut [u64], w: u64, q: u64, qd: u64, q_inv: u64) {
    let len = u.len();

    // Unroll by 4
    let mut chunks = u.chunks_exact_mut(4).zip(v.chunks_exact_mut(4));

    for (u_chunk, v_chunk) in chunks {
        for i in 0..4 {
            let u_val = u_chunk[i];
            let v_val = v_chunk[i];

            // Butterfly Arithmetic
            let sum = u_val + v_val;
            u_chunk[i] = if sum >= qd { sum - qd } else { sum };

            let (diff, borrow1) = u_val.overflowing_sub(v_val);
            let diff_res = diff.wrapping_add(if borrow1 { qd } else { 0 });

            // Montgomery Multiply
            let prod = diff_res as u128 * w as u128;
            let prod_lo = prod as u64;
            let prod_hi = (prod >> 64) as u64;

            let m = prod_lo.wrapping_mul(q_inv);
            let h_hi = ((m as u128 * q as u128) >> 64) as u64;

            let (v_res, borrow2) = prod_hi.overflowing_sub(h_hi);
            v_chunk[i] = v_res.wrapping_add(if borrow2 { q } else { 0 });
        }
    }

    // Scalar Epilogue
    let processed = (len / 4) * 4;
    for i in processed..len {
        let u_val = u[i];
        let v_val = v[i];

        let sum = u_val + v_val;
        u[i] = if sum >= qd { sum - qd } else { sum };

        let (diff, borrow1) = u_val.overflowing_sub(v_val);
        let diff_res = diff.wrapping_add(if borrow1 { qd } else { 0 });

        let prod = diff_res as u128 * w as u128;
        let prod_lo = prod as u64;
        let prod_hi = (prod >> 64) as u64;

        let m = prod_lo.wrapping_mul(q_inv);
        let h_hi = ((m as u128 * q as u128) >> 64) as u64;

        let (v_res, borrow2) = prod_hi.overflowing_sub(h_hi);
        v[i] = v_res.wrapping_add(if borrow2 { q } else { 0 });
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn mul_const_and_reduce_neon(
    a: &mut [u64],
    constant: u64,
    q: u64,
    qr: u64,
    twok: u64,
) {
    use core::arch::aarch64::*;

    let chunks = a.len() / 2;
    let processed = chunks * 2;
    let shift_val = (twok - 64) as i32;
    let inv_shift_val = (64 - (twok - 64)) as i32;

    let v_const = vdupq_n_u64(constant);
    let v_q = vdupq_n_u64(q);
    let v_qr = vdupq_n_u64(qr);

    let mut i = 0;
    while i < processed {
        let v_a = vld1q_u64(a.as_ptr().add(i));

        let (v_abot, v_atop) = mul64x64_to_128(v_a, v_const);
        let (_, v_abot_mr_hi) = mul64x64_to_128(v_abot, v_qr);
        let (v_atop_mr_lo, v_atop_mr_hi) = mul64x64_to_128(v_atop, v_qr);

        let v_tmp_lo = vaddq_u64(v_abot_mr_hi, v_atop_mr_lo);
        let v_carry_mask = vcltq_u64(v_tmp_lo, v_abot_mr_hi);
        let v_tmp_hi = vsubq_u64(v_atop_mr_hi, v_carry_mask);

        let part1 = vshlq_u64(v_tmp_lo, vdupq_n_s64(-shift_val as i64));
        let part2 = vshlq_u64(v_tmp_hi, vdupq_n_s64(inv_shift_val as i64));
        let v_q_approx = vorrq_u64(part1, part2);

        let v_prod_low = vmulq_u64_compat(v_q_approx, v_q);
        let mut v_res = vsubq_u64(v_abot, v_prod_low);

        let v_mask = vcgeq_u64(v_res, v_q);
        let v_sub_val = vandq_u64(v_mask, v_q);
        v_res = vsubq_u64(v_res, v_sub_val);

        vst1q_u64(a.as_mut_ptr().add(i), v_res);
        i += 2;
    }

    for j in processed..a.len() {
        a[j] = mod_mul_barrett(a[j], constant, q, qr, twok);
    }
}

/// Helper: 64x64 -> 64-bit Multiply
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vmulq_u64_compat(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    use core::arch::aarch64::*;
    let a_lo = vmovn_u64(a);
    let b_lo = vmovn_u64(b);
    let mut res = vmull_u32(a_lo, b_lo);

    let a_hi = vshrn_n_u64(a, 32);
    let b_hi = vshrn_n_u64(b, 32);

    let cross1 = vmul_u32(a_hi, b_lo);
    let cross2 = vmul_u32(a_lo, b_hi);

    let cross_sum = vshll_n_u32(vadd_u32(cross1, cross2), 32);
    vaddq_u64(res, cross_sum)
}

/// Helper: Full 64x64 -> 128-bit Multiply
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mul64x64_to_128(
    a: uint64x2_t,
    b: uint64x2_t
) -> (uint64x2_t, uint64x2_t) {
    use core::arch::aarch64::*;

    let a32 = vreinterpretq_u32_u64(a);
    let b32 = vreinterpretq_u32_u64(b);

    // Extract 32-bit halves
    let a_lo = vuzp1q_u32(a32, a32);
    let a_hi = vuzp2q_u32(a32, a32);
    let b_lo = vuzp1q_u32(b32, b32);
    let b_hi = vuzp2q_u32(b32, b32);

    let ll = vmull_u32(vget_low_u32(a_lo), vget_low_u32(b_lo));
    let lh = vmull_u32(vget_low_u32(a_lo), vget_low_u32(b_hi));
    let hl = vmull_u32(vget_low_u32(a_hi), vget_low_u32(b_lo));
    let hh = vmull_u32(vget_low_u32(a_hi), vget_low_u32(b_hi));

    let mid = vaddq_u64(lh, hl);
    let mid_carry_mask = vcltq_u64(mid, lh);

    let carry_val = vandq_u64(mid_carry_mask, vdupq_n_u64(1 << 32));
    let mid_hi = vaddq_u64(vshrq_n_u64(mid, 32), carry_val);
    let mid_lo = vshll_n_u32(vmovn_u64(mid), 32);

    let lo = vaddq_u64(ll, mid_lo);
    let lo_carry_mask = vcltq_u64(lo, ll);

    let hi_tmp = vaddq_u64(hh, mid_hi);

    let hi = vsubq_u64(hi_tmp, lo_carry_mask);

    (lo, hi)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn fused_mul_add_i64_neon(
    c0: *const i64, d0: *const i64, c1: *const i64, d1: *const i64, scale: i64,
    t0: *mut u64, t1: *mut u64, t2: *mut u64, len: usize
) {
    use core::arch::aarch64::*;

    let chunks = len / 2;
    let processed = chunks * 2;
    let inv_scale = 1.0 / (scale as f64);
    let v_inv_scale = vdupq_n_f64(inv_scale);

    for i in (0..processed).step_by(2) {
        let v_c0 = vld1q_s64(c0.add(i));
        let v_d1 = vld1q_s64(d1.add(i));
        let v_c1 = vld1q_s64(c1.add(i));
        let v_d0 = vld1q_s64(d0.add(i));

        // T1
        let p1 = vmulq_s64_compat(v_c0, v_d1);
        let p2 = vmulq_s64_compat(v_c1, v_d0);
        let sum = vaddq_s64(p1, p2);

        let sum_f64 = vcvtq_f64_s64(sum);
        let t1_f64 = vmulq_f64(sum_f64, v_inv_scale);
        let t1_s64 = vcvtq_s64_f64(t1_f64);
        vst1q_u64(t1.add(i), vreinterpretq_u64_s64(t1_s64));

        // T0
        let f_c0 = vcvtq_f64_s64(v_c0);
        let f_c1 = vcvtq_f64_s64(v_c1);
        let t0_f64 = vmulq_f64(vmulq_f64(f_c0, f_c1), v_inv_scale);
        let t0_s64 = vcvtq_s64_f64(t0_f64);
        vst1q_u64(t0.add(i), vreinterpretq_u64_s64(t0_s64));

        // T2
        let f_d0 = vcvtq_f64_s64(v_d0);
        let f_d1 = vcvtq_f64_s64(v_d1);
        let t2_f64 = vmulq_f64(vmulq_f64(f_d0, f_d1), v_inv_scale);
        // FIX: Cast to signed i64 first
        let t2_s64 = vcvtq_s64_f64(t2_f64);
        vst1q_u64(t2.add(i), vreinterpretq_u64_s64(t2_s64));
    }

    // Scalar remainder logic
    if processed < len {
        for i in processed..len {
            let c0_v = *c0.add(i);
            let d0_v = *d0.add(i);
            let c1_v = *c1.add(i);
            let d1_v = *d1.add(i);

            *t1.add(i) = (((c0_v.wrapping_mul(d1_v) as f64 + c1_v.wrapping_mul(d0_v) as f64) * inv_scale) as i64) as u64;
            *t0.add(i) = ((c0_v as f64 * c1_v as f64 * inv_scale) as i64) as u64;
            *t2.add(i) = ((d0_v as f64 * d1_v as f64 * inv_scale) as i64) as u64;
        }
    }
}

/// Helper: Signed 64x64 -> 64-bit Vector Multiply
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vmulq_s64_compat(a: int64x2_t, b: int64x2_t) -> int64x2_t {
    use core::arch::aarch64::*;

    let a_u = vreinterpretq_u64_s64(a);
    let b_u = vreinterpretq_u64_s64(b);

    let a_lo = vmovn_u64(a_u);
    let b_lo = vmovn_u64(b_u);
    let res = vmull_u32(a_lo, b_lo);

    let a_hi = vshrn_n_u64(a_u, 32);
    let b_hi = vshrn_n_u64(b_u, 32);

    let cross1 = vmul_u32(a_hi, b_lo);
    let cross2 = vmul_u32(a_lo, b_hi);

    let cross_sum = vshll_n_u32(vadd_u32(cross1, cross2), 32);
    let final_u = vaddq_u64(res, cross_sum);

    vreinterpretq_s64_u64(final_u)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn mul_and_reduce_neon(a: &mut [u64], b: &[u64], q: u64, qr: u64, twok: u64) {
    use core::arch::aarch64::*;

    let len = a.len();
    let chunks = len / 2;
    let processed = chunks * 2;

    let shift_val = (twok - 64) as i32;
    let inv_shift_val = (64 - (twok - 64)) as i32;

    let v_q = vdupq_n_u64(q);
    let v_qr = vdupq_n_u64(qr);

    let mut i = 0;
    while i < processed {
        let v_a = vld1q_u64(a.as_ptr().add(i));
        let v_b = vld1q_u64(b.as_ptr().add(i));

        let (v_abot, v_atop) = mul64x64_to_128(v_a, v_b);
        let (_, v_abot_mr_hi) = mul64x64_to_128(v_abot, v_qr);
        let (v_atop_mr_lo, v_atop_mr_hi) = mul64x64_to_128(v_atop, v_qr);

        let v_tmp_lo = vaddq_u64(v_abot_mr_hi, v_atop_mr_lo);
        let v_carry_mask = vcltq_u64(v_tmp_lo, v_abot_mr_hi);
        let v_tmp_hi = vsubq_u64(v_atop_mr_hi, v_carry_mask);

        let part1 = vshlq_u64(v_tmp_lo, vdupq_n_s64(-shift_val as i64));
        let part2 = vshlq_u64(v_tmp_hi, vdupq_n_s64(inv_shift_val as i64));
        let v_q_approx = vorrq_u64(part1, part2);

        let v_prod_low = vmulq_u64_compat(v_q_approx, v_q);
        let mut v_res = vsubq_u64(v_abot, v_prod_low);

        let v_mask = vcgeq_u64(v_res, v_q);
        let v_sub_val = vandq_u64(v_mask, v_q);
        v_res = vsubq_u64(v_res, v_sub_val);

        vst1q_u64(a.as_mut_ptr().add(i), v_res);
        i += 2;
    }

    for i in processed..len {
        a[i] = mod_mul_barrett(a[i], b[i], q, qr, twok);
    }
}