#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use common::math::barret::mod_mul_barrett;

#[cfg(target_arch = "aarch64")]
pub unsafe fn add_mod_neon_u64(a: &mut [u64], b: &[u64], q: u64) {
    let len = a.len();
    let mut a_ptr = a.as_mut_ptr();
    let mut b_ptr = b.as_ptr();
    let v_q = vdupq_n_u64(q);

    // Process 2 elements per iteration (128-bit)
    let chunks = len / 2;
    for _ in 0..chunks {
        let va = vld1q_u64(a_ptr);
        let vb = vld1q_u64(b_ptr);

        let sum = vaddq_u64(va, vb);

        // k = (sum >= q)
        let mask = vcgeq_u64(sum, v_q);

        // result = sum - (mask ? q : 0)
        let to_sub = vandq_u64(mask, v_q);
        let res = vsubq_u64(sum, to_sub);

        vst1q_u64(a_ptr, res);
        a_ptr = a_ptr.add(2);
        b_ptr = b_ptr.add(2);
    }

    // Scalar epilogue
    for i in (chunks * 2)..len {
        let sum = a[i].wrapping_add(b[i]);
        a[i] = if sum >= q { sum - q } else { sum };
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn sub_mod_neon_u64(a: &mut [u64], b: &[u64], q: u64) {
    let len = a.len();
    let mut a_ptr = a.as_mut_ptr();
    let mut b_ptr = b.as_ptr();
    let v_q = vdupq_n_u64(q);

    let chunks = len / 2;
    for _ in 0..chunks {
        let va = vld1q_u64(a_ptr);
        let vb = vld1q_u64(b_ptr);

        let diff = vsubq_u64(va, vb);

        // mask = (a < b)
        let mask = vcltq_u64(va, vb);

        // result = diff + (mask ? q : 0)
        let to_add = vandq_u64(mask, v_q);
        let res = vaddq_u64(diff, to_add);

        vst1q_u64(a_ptr, res);
        a_ptr = a_ptr.add(2);
        b_ptr = b_ptr.add(2);
    }

    for i in (chunks * 2)..len {
        a[i] = if a[i] < b[i] { a[i].wrapping_add(q) - b[i] } else { a[i] - b[i] };
    }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn ntt_butterfly_neon(u: &mut [u64], v: &mut [u64], w: u64, w_ratio: u64, q: u64) {
    let len = u.len();
    let v_q = vdupq_n_u64(q);
    let v_w = vdupq_n_u64(w);
    let v_wr = vdupq_n_u64(w_ratio);

    for i in (0..len).step_by(2) {
        let mut vu = vld1q_u64(u.as_ptr().add(i));
        let vv = vld1q_u64(v.as_ptr().add(i));

        // Shoup multiplication on ARM is typically done via scalar or
        // specialized widening multiplications. For portability:
        for j in 0..2 {
            let v_val = v[i + j];
            let q_approx = ((v_val as u128 * w_ratio as u128) >> 64) as u64;
            let v_low = v_val.wrapping_mul(w);
            let mut v_res = v_low.wrapping_sub(q_approx.wrapping_mul(q));
            if v_res >= q { v_res -= q; }

            let u_val = u[i + j];
            let mut sum = u_val + v_res;
            if sum >= q { sum -= q; }
            u[i + j] = sum;

            let mut diff = if u_val < v_res { u_val + q - v_res } else { u_val - v_res };
            v[i + j] = diff;
        }
    }
}
#[cfg(target_arch = "aarch64")]
pub unsafe fn fused_mul_add_neon(
    c0: &[i64], d0: &[i64], c1: &[i64], d1: &[i64], scale: i64,
    t0: &mut [u64], t1: &mut [u64], t2: &mut [u64]
) {
    use core::arch::aarch64::*;

    let len = c0.len();
    let chunks = len / 2;
    let processed = chunks * 2;
    let inv_scale = 1.0 / (scale as f64);
    let v_inv_scale = vdupq_n_f64(inv_scale);

    for i in (0..processed).step_by(2) {
        // Load as integers
        let vc0_i = vld1q_s64(c0.as_ptr().add(i));
        let vd0_i = vld1q_s64(d0.as_ptr().add(i));
        let vc1_i = vld1q_s64(c1.as_ptr().add(i));
        let vd1_i = vld1q_s64(d1.as_ptr().add(i));

        // t1 = (c0*d1 + c1*d0) * inv_scale (Fully vectorized using a compat helper)
        let p1 = vmulq_s64_compat(vc0_i, vd1_i);
        let p2 = vmulq_s64_compat(vc1_i, vd0_i);
        let sum = vaddq_s64(p1, p2);
        let t1_f64 = vmulq_f64(vcvtq_f64_s64(sum), v_inv_scale);
        vst1q_u64(t1.as_mut_ptr().add(i), vcvtq_u64_f64(t1_f64));

        // Convert safely to floats for t0 and t2
        let vc0_f = vcvtq_f64_s64(vc0_i);
        let vd0_f = vcvtq_f64_s64(vd0_i);
        let vc1_f = vcvtq_f64_s64(vc1_i);
        let vd1_f = vcvtq_f64_s64(vd1_i);

        // t0 = (c0 * c1) * inv_scale
        let rt0 = vmulq_f64(vc0_f, vmulq_f64(vc1_f, v_inv_scale));
        vst1q_u64(t0.as_mut_ptr().add(i), vcvtq_u64_f64(rt0));

        // t2 = (d0 * d1) * inv_scale
        let rt2 = vmulq_f64(vd0_f, vmulq_f64(vd1_f, v_inv_scale));
        vst1q_u64(t2.as_mut_ptr().add(i), vcvtq_u64_f64(rt2));
    }

    // Scalar fallback for remaining elements (prevents out-of-bounds panics)
    for i in processed..len {
        t1[i] = ((c0[i].wrapping_mul(d1[i]) + c1[i].wrapping_mul(d0[i])) as f64 * inv_scale) as u64;
        t0[i] = (c0[i] as f64 * c1[i] as f64 * inv_scale) as u64;
        t2[i] = (d0[i] as f64 * d1[i] as f64 * inv_scale) as u64;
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

    // ADDED: Scalar remainder logic so odd-length arrays don't drop the last element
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