use crate::math::math::{mod_mul_barrett, montgomery_mul};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq")]
pub unsafe fn ntt_butterfly_avx512(u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64) {
    let len = u.len();
    let mut chunks = len / 8;
    let mut u_ptr = u.as_mut_ptr();
    let mut v_ptr = v.as_mut_ptr();

    if chunks > 0 {
        core::arch::asm!(
        "vpbroadcastq zmm2, {w_reg}",
        "vpbroadcastq zmm3, {q_reg}",
        "vpbroadcastq zmm4, {q_inv_reg}",
        "2:",
        "vmovdqu64 zmm0, [{u}]",
        "vmovdqu64 zmm1, [{v}]",

        // prod_lo = V * W
        "vpmullq zmm5, zmm1, zmm2",
        // prod_hi = mulhi(V, W)
        "vpsrlq zmm10, zmm1, 32",
        "vpsrlq zmm11, zmm2, 32",
        "vpmuludq zmm12, zmm1, zmm2",
        "vpmuludq zmm13, zmm10, zmm2",
        "vpmuludq zmm14, zmm1, zmm11",
        "vpmuludq zmm6, zmm10, zmm11",
        "vpsrlq zmm12, zmm12, 32",
        "vpaddq zmm12, zmm12, zmm13",
        "vpaddq zmm12, zmm12, zmm14",
        "vpsrlq zmm12, zmm12, 32",
        "vpaddq zmm6, zmm6, zmm12",

        // Montgomery Reduction: res = prod_hi - floor( (prod_lo * q_inv) * q / 2^64 )
        "vpmullq zmm7, zmm5, zmm4", // m = prod_lo * q_inv

        // h_hi = mulhi(m, q)
        "vpsrlq zmm10, zmm7, 32",
        "vpsrlq zmm11, zmm3, 32",
        "vpmuludq zmm12, zmm7, zmm3",
        "vpmuludq zmm13, zmm10, zmm3",
        "vpmuludq zmm14, zmm7, zmm11",
        "vpmuludq zmm8, zmm10, zmm11",
        "vpsrlq zmm12, zmm12, 32",
        "vpaddq zmm12, zmm12, zmm13",
        "vpaddq zmm12, zmm12, zmm14",
        "vpsrlq zmm12, zmm12, 32",
        "vpaddq zmm8, zmm8, zmm12",

        // Corrected Montgomery Subtraction: V_res = prod_hi - h_hi
        "vpsubq zmm9, zmm6, zmm8",             // V_res = prod_hi - h_hi
        "vpcmpuq k1, zmm6, zmm8, 1",           // k1 = (prod_hi < h_hi)
        "vpaddq zmm9 {{k1}}, zmm9, zmm3",      // if borrow occurred, add q

        // Standard Butterfly: U = u + v_res, V = u - v_res
        "vpaddq zmm10, zmm0, zmm9",
        "vpcmpuq k2, zmm10, zmm3, 5",       // k2 = sum >= q
        "vpsubq zmm10 {{k2}}, zmm10, zmm3",
        "vmovdqu64 [{u}], zmm10",

        "vpsubq zmm11, zmm0, zmm9",
        "vpcmpuq k3, zmm0, zmm9, 1",       // k3 = u < v_res
        "vpaddq zmm11 {{k3}}, zmm11, zmm3",
        "vmovdqu64 [{v}], zmm11",

        "add {u}, 64", "add {v}, 64", "dec {count}", "jnz 2b",
        u = inout(reg) u_ptr => _,
        v = inout(reg) v_ptr => _,
        w_reg = in(reg) w, q_reg = in(reg) q, q_inv_reg = in(reg) q_inv,
        count = inout(reg) chunks => _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _,
        out("k1") _, out("k2") _, out("k3") _,
        options(preserves_flags, nostack)
        );
    }

    // Scalar Epilogue
    let processed = (len / 8) * 8;
    for i in processed..len {
        let v_val = montgomery_mul(v[i], w, q, q_inv);
        let u_val = u[i];

        let (diff, borrow) = u_val.overflowing_sub(v_val);
        v[i] = diff.wrapping_add(if borrow { q } else { 0 });

        let sum = u_val + v_val;
        u[i] = if sum >= q { sum - q } else { sum };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq")]
pub unsafe fn intt_butterfly_avx512(u: &mut [u64], v: &mut [u64], w: u64, q: u64, qd: u64, q_inv: u64) {
    let len = u.len();
    let mut chunks = len / 8;

    let mut u_ptr = u.as_mut_ptr();
    let mut v_ptr = v.as_mut_ptr();

    if chunks > 0 {
        core::arch::asm!(
        "vpbroadcastq zmm2, {w_reg}",
        "vpbroadcastq zmm3, {q_reg}",
        "vpbroadcastq zmm4, {q_inv_reg}",
        "vpbroadcastq zmm15, {qd_reg}",
        "2:",
        "vmovdqu64 zmm0, [{u}]",
        "vmovdqu64 zmm1, [{v}]",

        // Butterfly Arithmetic (Sum & Diff)
        // U_out = U + V
        "vpaddq zmm5, zmm0, zmm1",             // sum = U + V
        "vpcmpuq k1, zmm5, zmm15, 5",          // k1 = sum >= qd (5 is GE)
        "vpsubq zmm5 {{k1}}, zmm5, zmm15",     // if sum >= qd, sum -= qd
        "vmovdqu64 [{u}], zmm5",               // Store U_out immediately

        // Diff = U - V
        "vpcmpuq k2, zmm0, zmm1, 1",           // k2 = U < V (1 is LT)
        "vpsubq zmm6, zmm0, zmm1",             // diff = U - V
        "vpaddq zmm6 {{k2}}, zmm6, zmm15",     // if U < V, diff += qd (diff is now in zmm6)

        // Montgomery Multiply: V_out = (Diff * W)
        // prod_lo = diff * W
        "vpmullq zmm5, zmm6, zmm2",            // Note: zmm5 reused for prod_lo

        // prod_hi = mul_hi(diff, W)
        "vpsrlq zmm10, zmm6, 32",
        "vpsrlq zmm11, zmm2, 32",
        "vpmuludq zmm12, zmm6, zmm2",          // lo_lo
        "vpmuludq zmm13, zmm10, zmm2",         // hi_lo
        "vpmuludq zmm14, zmm6, zmm11",         // lo_hi
        "vpmuludq zmm7, zmm10, zmm11",         // hi_hi -> store directly to prod_hi (zmm7)
        "vpsrlq zmm12, zmm12, 32",
        "vpaddq zmm12, zmm12, zmm13",
        "vpaddq zmm12, zmm12, zmm14",
        "vpsrlq zmm12, zmm12, 32",
        "vpaddq zmm7, zmm7, zmm12",            // zmm7 = prod_hi

        // m = prod_lo * q_inv
        "vpmullq zmm9, zmm5, zmm4",            // zmm9 = m

        // h_hi = mul_hi(m, q)
        "vpsrlq zmm10, zmm9, 32",
        "vpsrlq zmm11, zmm3, 32",
        "vpmuludq zmm12, zmm9, zmm3",          // lo_lo
        "vpmuludq zmm13, zmm10, zmm3",         // hi_lo
        "vpmuludq zmm14, zmm9, zmm11",         // lo_hi
        "vpmuludq zmm8, zmm10, zmm11",         // hi_hi -> store directly to h_hi (zmm8)
        "vpsrlq zmm12, zmm12, 32",
        "vpaddq zmm12, zmm12, zmm13",
        "vpaddq zmm12, zmm12, zmm14",
        "vpsrlq zmm12, zmm12, 32",
        "vpaddq zmm8, zmm8, zmm12",            // zmm8 = h_hi

        // V_out = prod_hi - h_hi
        "vpcmpuq k3, zmm7, zmm8, 1",           // k3 = prod_hi < h_hi
        "vpsubq zmm10, zmm7, zmm8",            // zmm10 = V_out
        "vpaddq zmm10 {{k3}}, zmm10, zmm3",    // if borrow, V_out += q
        "vmovdqu64 [{v}], zmm10",              // Store V_out

        // Advance pointers
        "add {u}, 64",
        "add {v}, 64",
        "dec {count}",
        "jnz 2b",

        u = inout(reg) u_ptr => _,
        v = inout(reg) v_ptr => _,
        w_reg = in(reg) w,
        q_reg = in(reg) q,
        q_inv_reg = in(reg) q_inv,
        qd_reg = in(reg) qd,
        count = inout(reg) chunks => _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("k1") _, out("k2") _, out("k3") _,
        options(preserves_flags, nostack)
        );
    }

    // Scalar Epilogue
    let processed = (len / 8) * 8;
    for i in processed..len {
        let u_val = u[i];
        let v_val = v[i];

        let sum = u_val + v_val;
        u[i] = if sum >= qd { sum - qd } else { sum };

        let diff = if u_val < v_val { u_val + qd - v_val } else { u_val - v_val };
        v[i] = montgomery_mul(diff, w, q, q_inv);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
macro_rules! mul_lo {
    ($x:expr, $y:expr) => {{
        let x_hi = _mm256_srli_epi64($x, 32);
        let y_hi = _mm256_srli_epi64($y, 32);
        let cross1 = _mm256_mul_epu32($x, y_hi);
        let cross2 = _mm256_mul_epu32(x_hi, $y);
        let cross = _mm256_add_epi64(cross1, cross2);
        _mm256_add_epi64(_mm256_mul_epu32($x, $y), _mm256_slli_epi64(cross, 32))
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
macro_rules! mul_hi {
    ($x:expr, $y:expr) => {{
        let x_hi = _mm256_srli_epi64($x, 32);
        let y_hi = _mm256_srli_epi64($y, 32);
        let lo_lo = _mm256_mul_epu32($x, $y);
        let hi_lo = _mm256_mul_epu32(x_hi, $y);
        let lo_hi = _mm256_mul_epu32($x, y_hi);
        let hi_hi = _mm256_mul_epu32(x_hi, y_hi);

        let cross1 = _mm256_add_epi64(_mm256_srli_epi64(lo_lo, 32), hi_lo);
        let cross2 = _mm256_add_epi64(cross1, lo_hi);
        _mm256_add_epi64(hi_hi, _mm256_srli_epi64(cross2, 32))
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
macro_rules! cmp_ge_u64 {
    ($a:expr, $b:expr, $sign_mask:expr) => {{
        let a_f = _mm256_xor_si256($a, $sign_mask);
        let b_f = _mm256_xor_si256($b, $sign_mask);
        // a >= b is equivalent to NOT(b > a)
        let lt = _mm256_cmpgt_epi64(b_f, a_f);
        _mm256_xor_si256(lt, _mm256_set1_epi32(-1))
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
macro_rules! cmp_lt_u64 {
    ($a:expr, $b:expr, $sign_mask:expr) => {{
        let a_f = _mm256_xor_si256($a, $sign_mask);
        let b_f = _mm256_xor_si256($b, $sign_mask);
        // a < b is equivalent to b > a
        _mm256_cmpgt_epi64(b_f, a_f)
    }};
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn ntt_butterfly_avx2(u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64) {
    use core::arch::x86_64::*;

    let len = u.len();
    let chunks = len / 4;

    let ymm_w = _mm256_set1_epi64x(w as i64);
    let ymm_q = _mm256_set1_epi64x(q as i64);
    let ymm_q_inv = _mm256_set1_epi64x(q_inv as i64);
    let sign_mask = _mm256_set1_epi64x(i64::MIN);

    let mut u_ptr = u.as_mut_ptr() as *mut __m256i;
    let mut v_ptr = v.as_mut_ptr() as *mut __m256i;

    for _ in 0..chunks {
        let ymm_u = _mm256_loadu_si256(u_ptr);
        let ymm_v = _mm256_loadu_si256(v_ptr);

        // Montgomery Multiply
        let prod_lo = mul_lo!(ymm_v, ymm_w);
        let prod_hi = mul_hi!(ymm_v, ymm_w);
        let m = mul_lo!(prod_lo, ymm_q_inv);
        let h_hi = mul_hi!(m, ymm_q);

        let diff_mm = _mm256_sub_epi64(prod_hi, h_hi);
        let borrow_mask = cmp_lt_u64!(prod_hi, h_hi, sign_mask);
        let v_res = _mm256_add_epi64(diff_mm, _mm256_and_si256(borrow_mask, ymm_q));

        // CT Butterfly logic
        let sum = _mm256_add_epi64(ymm_u, v_res);
        let ge_mask = cmp_ge_u64!(sum, ymm_q, sign_mask);
        _mm256_storeu_si256(u_ptr, _mm256_sub_epi64(sum, _mm256_and_si256(ge_mask, ymm_q)));

        let diff_uv = _mm256_sub_epi64(ymm_u, v_res);
        let lt_mask = cmp_lt_u64!(ymm_u, v_res, sign_mask);
        _mm256_storeu_si256(v_ptr, _mm256_add_epi64(diff_uv, _mm256_and_si256(lt_mask, ymm_q)));

        u_ptr = u_ptr.add(1);
        v_ptr = v_ptr.add(1);
    }

    // Scalar Epilogue
    let processed = chunks * 4;
    for i in processed..len {
        let v_val = montgomery_mul(v[i], w, q, q_inv);
        let u_val = u[i];

        let (diff, borrow) = u_val.overflowing_sub(v_val);
        v[i] = diff.wrapping_add(if borrow { q } else { 0 });

        let sum = u_val + v_val;
        u[i] = if sum >= q { sum - q } else { sum };
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn intt_butterfly_avx2(u: &mut [u64], v: &mut [u64], w: u64, q: u64, qd: u64, q_inv: u64) {
    use core::arch::x86_64::*;

    let len = u.len();
    let chunks = len / 4;

    let ymm_w = _mm256_set1_epi64x(w as i64);
    let ymm_q = _mm256_set1_epi64x(q as i64);
    let ymm_qd = _mm256_set1_epi64x(qd as i64);
    let ymm_q_inv = _mm256_set1_epi64x(q_inv as i64);
    let sign_mask = _mm256_set1_epi64x(i64::MIN);

    let mut u_ptr = u.as_mut_ptr() as *mut __m256i;
    let mut v_ptr = v.as_mut_ptr() as *mut __m256i;

    for _ in 0..chunks {
        let ymm_u = _mm256_loadu_si256(u_ptr);
        let ymm_v = _mm256_loadu_si256(v_ptr);

        // Butterfly Arithmetic (Sum & Diff)
        // U_out = U + V
        let sum = _mm256_add_epi64(ymm_u, ymm_v);
        let ge_mask = cmp_ge_u64!(sum, ymm_qd, sign_mask);
        let to_sub_sum = _mm256_and_si256(ge_mask, ymm_qd);
        let u_out = _mm256_sub_epi64(sum, to_sub_sum);

        // Diff = U - V
        let diff_uv = _mm256_sub_epi64(ymm_u, ymm_v);
        let borrow_uv_mask = cmp_lt_u64!(ymm_u, ymm_v, sign_mask);
        let to_add_diff = _mm256_and_si256(borrow_uv_mask, ymm_qd);
        let diff_out = _mm256_add_epi64(diff_uv, to_add_diff);

        // Montgomery Multiply: V_out = (Diff * W)
        let prod_lo = mul_lo!(diff_out, ymm_w);
        let prod_hi = mul_hi!(diff_out, ymm_w);

        let m = mul_lo!(prod_lo, ymm_q_inv);
        let h_hi = mul_hi!(m, ymm_q);

        let diff_mm = _mm256_sub_epi64(prod_hi, h_hi);
        let borrow_mask = cmp_lt_u64!(prod_hi, h_hi, sign_mask);
        let to_add_mm = _mm256_and_si256(borrow_mask, ymm_q);
        let v_out = _mm256_add_epi64(diff_mm, to_add_mm);

        _mm256_storeu_si256(u_ptr, u_out);
        _mm256_storeu_si256(v_ptr, v_out);

        u_ptr = u_ptr.add(1);
        v_ptr = v_ptr.add(1);
    }

    // Scalar Epilogue
    let processed = chunks * 4;
    for i in processed..len {
        let u_val = u[i];
        let v_val = v[i];

        let sum = u_val + v_val;
        u[i] = if sum >= qd { sum - qd } else { sum };

        let diff = if u_val < v_val { u_val + qd - v_val } else { u_val - v_val };
        v[i] = montgomery_mul(diff, w, q, q_inv);
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq")]
pub unsafe fn mul_const_and_reduce_avx512(a: &mut [u64],
                                          constant: u64, q: u64,
                                          qr: u64, twok: u64) {
    let mut a_ptr = a.as_mut_ptr();
    let mut chunks = a.len() / 8;

    let shift_val = twok - 64;
    let inv_shift_val = 64 - shift_val;

    core::arch::asm!(
    "vpbroadcastq zmm1, {c_reg}",       // Broadcast constant b
    "vpbroadcastq zmm10, {q_reg}",
    "vpbroadcastq zmm11, {qr_reg}",
    "vmovq xmm14, {inv_shift}",
    "vmovq xmm15, {f_shift}",
    "vpternlogq zmm8, zmm8, zmm8, 0xFF",
    "2:",
    "vmovdqu64 zmm0, [{a}]",

    // abot
    "vpmullq zmm2, zmm0, zmm1",

    // atop
    "vpsrlq zmm4, zmm0, 32", "vpsrlq zmm5, zmm1, 32",
    "vpmuludq zmm6, zmm0, zmm1", "vpmuludq zmm7, zmm4, zmm1",
    "vpmuludq zmm12, zmm0, zmm5", "vpmuludq zmm9, zmm4, zmm5",
    "vpsrlq zmm6, zmm6, 32", "vpaddq zmm6, zmm6, zmm7",
    "vpaddq zmm6, zmm6, zmm12", "vpsrlq zmm6, zmm6, 32",
    "vpaddq zmm3, zmm9, zmm6",

    // abot_mr_hi
    "vpsrlq zmm5, zmm2, 32", "vpsrlq zmm6, zmm11, 32",
    "vpmuludq zmm7, zmm2, zmm11", "vpmuludq zmm13, zmm5, zmm11",
    "vpmuludq zmm9, zmm2, zmm6", "vpmuludq zmm12, zmm5, zmm6",
    "vpsrlq zmm7, zmm7, 32", "vpaddq zmm7, zmm7, zmm13",
    "vpaddq zmm7, zmm7, zmm9", "vpsrlq zmm7, zmm7, 32",
    "vpaddq zmm4, zmm12, zmm7",

    // atop_mr_lo
    "vpmullq zmm5, zmm3, zmm11",

    // atop_mr_hi
    "vpsrlq zmm7, zmm3, 32", "vpsrlq zmm13, zmm11, 32",
    "vpmuludq zmm9, zmm3, zmm11", "vpmuludq zmm12, zmm7, zmm11",
    "vpmuludq zmm16, zmm3, zmm13", "vpmuludq zmm17, zmm7, zmm13",
    "vpsrlq zmm9, zmm9, 32", "vpaddq zmm9, zmm9, zmm12",
    "vpaddq zmm9, zmm9, zmm16", "vpsrlq zmm9, zmm9, 32",
    "vpaddq zmm6, zmm17, zmm9",

    // tmp + carry
    "vpaddq zmm7, zmm4, zmm5",
    "vpcmpuq k1, zmm7, zmm4, 1",
    "vpsubq zmm6 {{k1}}, zmm6, zmm8",

    // q_approx
    "vpsrlq zmm7, zmm7, xmm15",
    "vpsllq zmm6, zmm6, xmm14",
    "vporq zmm7, zmm7, zmm6",

    // res
    "vpmullq zmm7, zmm7, zmm10",
    "vpsubq zmm2, zmm2, zmm7",
    "vpcmpuq k2, zmm2, zmm10, 5",
    "vpsubq zmm2 {{k2}}, zmm2, zmm10",

    "vmovdqu64 [{a}], zmm2",

    "add {a}, 64", "dec {count}", "jnz 2b",

    a = inout(reg) a_ptr => _,
    c_reg = in(reg) constant,
    q_reg = in(reg) q,
    qr_reg = in(reg) qr,
    inv_shift = in(reg) inv_shift_val,
    f_shift = in(reg) shift_val,
    count = inout(reg) chunks => _,
    out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
    out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
    out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
    out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
    out("zmm16") _, out("zmm17") _, out("k1") _, out("k2") _,
    options(preserves_flags, nostack)
    );
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn mul_const_and_reduce_avx2(a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64) {
    use core::arch::x86_64::*;

    let len = a.len();
    let chunks = len / 4;

    let shift_val = (twok - 64) as i32;
    let inv_shift_val = 64 - shift_val;

    // The compiler automatically handles these broadcasts using legal AVX2 instructions
    let ymm_q = _mm256_set1_epi64x(q as i64);
    let ymm_qr = _mm256_set1_epi64x(qr as i64);
    let ymm_c = _mm256_set1_epi64x(constant as i64);

    let shift_vec = _mm_cvtsi32_si128(shift_val);
    let inv_shift_vec = _mm_cvtsi32_si128(inv_shift_val);

    let mut a_ptr = a.as_mut_ptr() as *mut __m256i;

    for _ in 0..chunks {
        let ymm_a = _mm256_loadu_si256(a_ptr);

        macro_rules! mul_lo {
            ($x:expr, $y:expr) => {{
                let x_hi = _mm256_srli_epi64($x, 32);
                let y_hi = _mm256_srli_epi64($y, 32);
                let cross1 = _mm256_mul_epu32($x, y_hi);
                let cross2 = _mm256_mul_epu32(x_hi, $y);
                let cross_sum = _mm256_add_epi64(cross1, cross2);
                let cross_shifted = _mm256_slli_epi64(cross_sum, 32);
                let lo = _mm256_mul_epu32($x, $y);
                _mm256_add_epi64(lo, cross_shifted)
            }};
        }

        macro_rules! mul_hi {
            ($x:expr, $y:expr) => {{
                let x_hi = _mm256_srli_epi64($x, 32);
                let y_hi = _mm256_srli_epi64($y, 32);
                let lo_lo = _mm256_mul_epu32($x, $y);
                let hi_lo = _mm256_mul_epu32(x_hi, $y);
                let lo_hi = _mm256_mul_epu32($x, y_hi);
                let hi_hi = _mm256_mul_epu32(x_hi, y_hi);

                let cross1 = _mm256_add_epi64(_mm256_srli_epi64(lo_lo, 32), hi_lo);
                let cross2 = _mm256_add_epi64(cross1, lo_hi);
                _mm256_add_epi64(hi_hi, _mm256_srli_epi64(cross2, 32))
            }};
        }

        // Full 128-bit product (a * c)
        let abot = mul_lo!(ymm_a, ymm_c);
        let atop = mul_hi!(ymm_a, ymm_c);

        // tmp_lo = (abot * mr) >> 64
        let abot_mr_hi = mul_hi!(abot, ymm_qr);

        // tmp_hi = atop * mr
        let atop_mr_lo = mul_lo!(atop, ymm_qr);
        let atop_mr_hi = mul_hi!(atop, ymm_qr);

        // Combine tmp
        let tmp_lo = _mm256_add_epi64(abot_mr_hi, atop_mr_lo);

        let sign_mask = _mm256_set1_epi64x(0x8000000000000000_u64 as i64);
        let tmp_lo_flip = _mm256_xor_si256(tmp_lo, sign_mask);
        let abot_mr_hi_flip = _mm256_xor_si256(abot_mr_hi, sign_mask);
        let carry = _mm256_cmpgt_epi64(abot_mr_hi_flip, tmp_lo_flip);

        let tmp_hi_carry = _mm256_sub_epi64(atop_mr_hi, carry);

        // 5. Shift
        let q_approx_lo = _mm256_srl_epi64(tmp_lo, shift_vec);
        let q_approx_hi = _mm256_sll_epi64(tmp_hi_carry, inv_shift_vec);
        let q_approx = _mm256_or_si256(q_approx_lo, q_approx_hi);

        // res = abot - q_approx * m
        let q_approx_m = mul_lo!(q_approx, ymm_q);
        let mut res = _mm256_sub_epi64(abot, q_approx_m);

        // Final Correction
        let res_flip = _mm256_xor_si256(res, sign_mask);
        let m_flip = _mm256_xor_si256(ymm_q, sign_mask);
        let lt_mask = _mm256_cmpgt_epi64(m_flip, res_flip);
        let ge_mask = _mm256_xor_si256(lt_mask, _mm256_set1_epi32(-1));

        let to_subtract = _mm256_and_si256(ge_mask, ymm_q);
        res = _mm256_sub_epi64(res, to_subtract);

        _mm256_storeu_si256(a_ptr, res);

        a_ptr = a_ptr.add(1);
    }

    // Scalar epilogue
    let processed = chunks * 4;
    for i in processed..len {
        a[i] = mod_mul_barrett(a[i], constant, q, qr, twok);
    }
}