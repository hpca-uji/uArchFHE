use common::math::barret::mod_mul_barrett;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn add_mod_avx512_u64(a: &mut [u64], b: &[u64], q: u64) {
    let len = a.len();
    let mut chunks_16 = len / 16;
    let mut a_ptr = a.as_mut_ptr();
    let b_ptr = b.as_ptr();

    if chunks_16 > 0 {
        core::arch::asm!(
        "vpbroadcastq zmm2, {q_reg}",
        "xor rax, rax",
        "2:",
        "vmovdqu64 zmm0, [{a_reg} + rax]",
        "vmovdqu64 zmm1, [{b_reg} + rax]",
        "vpaddq zmm0, zmm0, zmm1",
        "vpcmpuq k1, zmm0, zmm2, 5",
        "vpsubq zmm0 {{k1}}, zmm0, zmm2",
        "vmovdqu64 [{a_reg} + rax], zmm0",

        "vmovdqu64 zmm3, [{a_reg} + rax + 64]",
        "vmovdqu64 zmm4, [{b_reg} + rax + 64]",
        "vpaddq zmm3, zmm3, zmm4",
        "vpcmpuq k2, zmm3, zmm2, 5",
        "vpsubq zmm3 {{k2}}, zmm3, zmm2",
        "vmovdqu64 [{a_reg} + rax + 64], zmm3",

        "add rax, 128",
        "dec {count}",
        "jnz 2b",
        a_reg = in(reg) a_ptr,
        b_reg = in(reg) b_ptr,
        q_reg = in(reg) q,
        count = inout(reg) chunks_16 => _,
        out("rax") _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _,
        out("zmm3") _, out("zmm4") _, out("k1") _, out("k2") _,
        options(nostack)
        );
        a_ptr = a_ptr.add(len / 16 * 16);
    }

    let processed = (len / 16) * 16;
    let remaining_b = &b[processed..];
    for i in 0..len - processed {
        let sum = (*a_ptr.add(i)).wrapping_add(remaining_b[i]);
        *a_ptr.add(i) = if sum >= q { sum - q } else { sum };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn add_mod_avx2_u64(a: &mut [u64], b: &[u64], q: u64) {
    use core::arch::x86_64::*;

    let len = a.len();
    let chunks = len / 4;

    let ymm_q = _mm256_set1_epi64x(q as i64);
    let ymm_q_minus_1 = _mm256_set1_epi64x((q - 1) as i64);

    let mut a_ptr = a.as_mut_ptr() as *mut __m256i;
    let mut b_ptr = b.as_ptr() as *const __m256i;

    for _ in 0..chunks {
        let ymm_a = _mm256_loadu_si256(a_ptr);
        let ymm_b = _mm256_loadu_si256(b_ptr);

        let sum = _mm256_add_epi64(ymm_a, ymm_b);

        let mask = _mm256_cmpgt_epi64(sum, ymm_q_minus_1);

        let to_subtract = _mm256_and_si256(mask, ymm_q);
        let res = _mm256_sub_epi64(sum, to_subtract);

        _mm256_storeu_si256(a_ptr, res);

        a_ptr = a_ptr.add(1);
        b_ptr = b_ptr.add(1);
    }

    let processed = chunks * 4;
    for i in processed..len {
        let sum = a[i].wrapping_add(b[i]);
        a[i] = if sum >= q { sum - q } else { sum };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn sub_mod_avx512_u64(a: &mut [u64], b: &[u64], q: u64) {
    let len = a.len();
    let mut chunks_16 = len / 16;
    let mut a_ptr = a.as_mut_ptr();
    let b_ptr = b.as_ptr();

    if chunks_16 > 0 {
        core::arch::asm!(
        "vpbroadcastq zmm2, {q_reg}",
        "xor rax, rax",
        "2:",
        "vmovdqu64 zmm0, [{a_reg} + rax]",
        "vmovdqu64 zmm1, [{b_reg} + rax]",
        "vpcmpuq   k1, zmm0, zmm1, 1",      // k1 = (a < b)
        "vpsubq    zmm0, zmm0, zmm1",       // a = a - b
        "vpaddq    zmm0 {{k1}}, zmm0, zmm2", // if k1: a += q
        "vmovdqu64 [{a_reg} + rax], zmm0",

        "vmovdqu64 zmm3, [{a_reg} + rax + 64]",
        "vmovdqu64 zmm4, [{b_reg} + rax + 64]",
        "vpcmpuq   k2, zmm3, zmm4, 1",
        "vpsubq    zmm3, zmm3, zmm4",
        "vpaddq    zmm3 {{k2}}, zmm3, zmm2",
        "vmovdqu64 [{a_reg} + rax + 64], zmm3",

        "add rax, 128",
        "dec {count}",
        "jnz 2b",
        a_reg = in(reg) a_ptr,
        b_reg = in(reg) b_ptr,
        q_reg = in(reg) q,
        count = inout(reg) chunks_16 => _,
        out("rax") _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _,
        out("zmm3") _, out("zmm4") _, out("k1") _, out("k2") _,
        options(nostack)
        );
        a_ptr = a_ptr.add(len / 16 * 16);
    }

    let processed = (len / 16) * 16;
    let remaining_b = &b[processed..];
    for i in 0..len - processed {
        let val_a = *a_ptr.add(i);
        let val_b = remaining_b[i];
        *a_ptr.add(i) = if val_a < val_b {
            val_a.wrapping_add(q).wrapping_sub(val_b)
        } else {
            val_a.wrapping_sub(val_b)
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn sub_mod_avx2_u64(a: &mut [u64], b: &[u64], q: u64) {
    use core::arch::x86_64::*;
    let len = a.len();
    let chunks = len / 4;
    let ymm_q = _mm256_set1_epi64x(q as i64);
    let ymm_sign_mask = _mm256_set1_epi64x(i64::MIN);

    let mut a_ptr = a.as_mut_ptr() as *mut __m256i;
    let mut b_ptr = b.as_ptr() as *const __m256i;

    for _ in 0..chunks {
        let ymm_a = _mm256_loadu_si256(a_ptr);
        let ymm_b = _mm256_loadu_si256(b_ptr);

        let diff = _mm256_sub_epi64(ymm_a, ymm_b);

        // Unsigned comparison trick: (a < b)
        let a_f = _mm256_xor_si256(ymm_a, ymm_sign_mask);
        let b_f = _mm256_xor_si256(ymm_b, ymm_sign_mask);
        let mask = _mm256_cmpgt_epi64(b_f, a_f);

        let to_add = _mm256_and_si256(mask, ymm_q);
        let res = _mm256_add_epi64(diff, to_add);

        _mm256_storeu_si256(a_ptr, res);
        a_ptr = a_ptr.add(1);
        b_ptr = b_ptr.add(1);
    }

    let processed = chunks * 4;
    for i in processed..len {
        let val_a = a[i];
        let val_b = b[i];
        a[i] = if val_a < val_b {
            val_a.wrapping_add(q).wrapping_sub(val_b)
        } else {
            val_a - val_b
        };
    }

    _mm256_zeroupper();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq")]
pub unsafe fn mul_and_reduce_avx512(a: &mut [u64], b: &[u64], q: u64, qr: u64, twok: u64) {
    let len = a.len();
    let chunks = len / 8;

    let shift_val = twok - 64;
    let inv_shift_val = 64 - shift_val;

    if chunks > 0 {
        let a_ptr = a.as_mut_ptr();
        let b_ptr = b.as_ptr();

        core::arch::asm!(
        "vpbroadcastq zmm10, {q_reg}",
        "vpbroadcastq zmm11, {qr_reg}",
        "vmovq xmm14, {inv_shift}",
        "vmovq xmm15, {f_shift}",
        "xor rax, rax",
        "2:",
        "vmovdqu64 zmm0, [{a_reg} + rax]",
        "vmovdqu64 zmm1, [{b_reg} + rax]",

        "vpmullq zmm2, zmm0, zmm1",
        "vpsrlq zmm4, zmm0, 32",
        "vpsrlq zmm5, zmm1, 32",
        "vpmuludq zmm6, zmm0, zmm1",
        "vpmuludq zmm7, zmm4, zmm1",
        "vpmuludq zmm12, zmm0, zmm5",
        "vpmuludq zmm9, zmm4, zmm5",
        "vpsrlq zmm6, zmm6, 32",
        "vpaddq zmm6, zmm6, zmm7",
        "vpaddq zmm6, zmm6, zmm12",
        "vpsrlq zmm6, zmm6, 32",
        "vpaddq zmm3, zmm9, zmm6",

        "vpmuludq zmm7, zmm2, zmm11",
        "vpsrlq zmm5, zmm2, 32",
        "vpmuludq zmm13, zmm5, zmm11",
        "vpaddq zmm7, zmm13, zmm7",
        "vpsrlq zmm7, zmm7, 32",
        "vpmullq zmm5, zmm3, zmm11",
        "vpaddq zmm7, zmm7, zmm5",

        "vpsrlq zmm7, zmm7, xmm15",
        "vpmullq zmm7, zmm7, zmm10",
        "vpsubq zmm2, zmm2, zmm7",

        "vpcmpuq k2, zmm2, zmm10, 5",
        "vpsubq zmm2 {{k2}}, zmm2, zmm10",

        "vmovdqu64 [{a_reg} + rax], zmm2",

        "add rax, 64",
        "dec {count}",
        "jnz 2b",

        a_reg = in(reg) a_ptr,
        b_reg = in(reg) b_ptr,
        q_reg = in(reg) q,
        qr_reg = in(reg) qr,
        inv_shift = in(reg) inv_shift_val,
        f_shift = in(reg) shift_val,
        count = inout(reg) chunks => _,
        out("rax") _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("k2") _,
        options(nostack) // Removed att_syntax
        );
    }

    let processed = (len / 8) * 8;
    for i in processed..len {
        a[i] = mod_mul_barrett(a[i], b[i], q, qr, twok);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn mul_and_reduce_avx2(a: &mut [u64], b: &[u64], q: u64, qr: u64, twok: u64) {
    use core::arch::x86_64::*;

    let len = a.len();
    let chunks = len / 4;

    let ymm_q = _mm256_set1_epi64x(q as i64);
    let ymm_qr = _mm256_set1_epi64x(qr as i64);
    let ymm_sign_mask = _mm256_set1_epi64x(i64::MIN);

    let shift_vec = _mm_cvtsi32_si128((twok - 64) as i32);
    let inv_shift_vec = _mm_cvtsi32_si128((64 - (twok - 64)) as i32);

    let mut a_ptr = a.as_mut_ptr() as *mut __m256i;
    let mut b_ptr = b.as_ptr() as *const __m256i;

    for _ in 0..chunks {
        let ymm_a = _mm256_loadu_si256(a_ptr);
        let ymm_b = _mm256_loadu_si256(b_ptr);

        let abot = {
            let x_hi = _mm256_srli_epi64(ymm_a, 32);
            let y_hi = _mm256_srli_epi64(ymm_b, 32);
            let cross = _mm256_add_epi64(_mm256_mul_epu32(ymm_a, y_hi), _mm256_mul_epu32(x_hi, ymm_b));
            _mm256_add_epi64(_mm256_mul_epu32(ymm_a, ymm_b), _mm256_slli_epi64(cross, 32))
        };
        let atop = {
            let x_hi = _mm256_srli_epi64(ymm_a, 32);
            let y_hi = _mm256_srli_epi64(ymm_b, 32);
            let lo_lo = _mm256_mul_epu32(ymm_a, ymm_b);
            let cross = _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(lo_lo, 32), _mm256_mul_epu32(x_hi, ymm_b)), _mm256_mul_epu32(ymm_a, y_hi));
            _mm256_add_epi64(_mm256_mul_epu32(x_hi, y_hi), _mm256_srli_epi64(cross, 32))
        };

        // Barrett logic
        let abot_mr_hi = {
            let x_hi = _mm256_srli_epi64(abot, 32);
            let y_hi = _mm256_srli_epi64(ymm_qr, 32);
            let lo_lo = _mm256_mul_epu32(abot, ymm_qr);
            let cross = _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(lo_lo, 32), _mm256_mul_epu32(x_hi, ymm_qr)), _mm256_mul_epu32(abot, y_hi));
            _mm256_add_epi64(_mm256_mul_epu32(x_hi, y_hi), _mm256_srli_epi64(cross, 32))
        };

        let atop_mr_lo = {
            let x_hi = _mm256_srli_epi64(atop, 32);
            let y_hi = _mm256_srli_epi64(ymm_qr, 32);
            let cross = _mm256_add_epi64(_mm256_mul_epu32(atop, y_hi), _mm256_mul_epu32(x_hi, ymm_qr));
            _mm256_add_epi64(_mm256_mul_epu32(atop, ymm_qr), _mm256_slli_epi64(cross, 32))
        };

        let atop_mr_hi = {
            let x_hi = _mm256_srli_epi64(atop, 32);
            let y_hi = _mm256_srli_epi64(ymm_qr, 32);
            let lo_lo = _mm256_mul_epu32(atop, ymm_qr);
            let cross = _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(lo_lo, 32), _mm256_mul_epu32(x_hi, ymm_qr)), _mm256_mul_epu32(atop, y_hi));
            _mm256_add_epi64(_mm256_mul_epu32(x_hi, y_hi), _mm256_srli_epi64(cross, 32))
        };

        let tmp_lo = _mm256_add_epi64(abot_mr_hi, atop_mr_lo);

        let tmp_lo_f = _mm256_xor_si256(tmp_lo, ymm_sign_mask);
        let abot_hi_f = _mm256_xor_si256(abot_mr_hi, ymm_sign_mask);
        let carry = _mm256_cmpgt_epi64(abot_hi_f, tmp_lo_f);
        let tmp_hi = _mm256_sub_epi64(atop_mr_hi, carry);

        let q_approx = _mm256_or_si256(_mm256_srl_epi64(tmp_lo, shift_vec), _mm256_sll_epi64(tmp_hi, inv_shift_vec));

        let q_approx_q = {
            let x_hi = _mm256_srli_epi64(q_approx, 32);
            let y_hi = _mm256_srli_epi64(ymm_q, 32);
            let cross = _mm256_add_epi64(_mm256_mul_epu32(q_approx, y_hi), _mm256_mul_epu32(x_hi, ymm_q));
            _mm256_add_epi64(_mm256_mul_epu32(q_approx, ymm_q), _mm256_slli_epi64(cross, 32))
        };
        let mut res = _mm256_sub_epi64(abot, q_approx_q);

        let res_f = _mm256_xor_si256(res, ymm_sign_mask);
        let q_f = _mm256_xor_si256(ymm_q, ymm_sign_mask);
        let ge_mask = _mm256_xor_si256(_mm256_cmpgt_epi64(q_f, res_f), _mm256_set1_epi64x(-1));
        res = _mm256_sub_epi64(res, _mm256_and_si256(ge_mask, ymm_q));

        _mm256_storeu_si256(a_ptr, res);
        a_ptr = a_ptr.add(1);
        b_ptr = b_ptr.add(1);
    }

    let processed = chunks * 4;
    for i in processed..len {
        a[i] = mod_mul_barrett(a[i], b[i], q, qr, twok);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512dq")]
pub unsafe fn mul_avx512_u64(a: &mut [u64], b: &[u64]) {
    let len = a.len();
    let chunks_16 = len / 16;
    let mut a_ptr = a.as_mut_ptr();
    let b_ptr = b.as_ptr();

    if chunks_16 > 0 {
        core::arch::asm!(
        "xor rax, rax",
        "2:",
        "vmovdqu64 zmm0, [{a_reg} + rax]",
        "vpmullq   zmm0, zmm0, [{b_reg} + rax]",

        "vmovdqu64 zmm1, [{a_reg} + rax + 64]",
        "vpmullq   zmm1, zmm1, [{b_reg} + rax + 64]",

        "vmovdqu64 [{a_reg} + rax], zmm0",
        "vmovdqu64 [{a_reg} + rax + 64], zmm1",

        "add rax, 128",
        "dec {count}",
        "jnz 2b",
        a_reg = in(reg) a_ptr,
        b_reg = in(reg) b_ptr,
        count = inout(reg) chunks_16 => _,
        out("rax") _,
        out("zmm0") _, out("zmm1") _,
        options(nostack)
        );
        a_ptr = a_ptr.add(len / 16 * 16);
    }

    // Scalar epilogue
    let processed = (len / 16) * 16;
    let remaining_b = &b[processed..];
    for i in 0..(len - processed) {
        *a_ptr.add(i) = (*a_ptr.add(i)).wrapping_mul(remaining_b[i]);
    }

    core::arch::x86_64::_mm256_zeroupper();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq")]
pub unsafe fn mul_const_and_reduce_avx512(a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64) {
    let len = a.len();
    let mut chunks_16 = len / 16;
    let mut a_ptr = a.as_mut_ptr();

    let shift_val = twok - 64;
    let inv_shift_val = 64 - shift_val;

    if chunks_16 > 0 {
        core::arch::asm!(
        "vpbroadcastq zmm1, {c_reg}",
        "vpbroadcastq zmm10, {q_reg}",
        "vpbroadcastq zmm11, {qr_reg}",
        "vmovq xmm14, {inv_shift}",
        "vmovq xmm15, {f_shift}",
        "xor rax, rax",
        "2:",
        "vmovdqu64 zmm0, [{a_reg} + rax]",
        "vpmullq zmm2, zmm0, zmm1",           // Low bits
        "vpsrlq zmm4, zmm0, 32",
        "vpsrlq zmm5, zmm1, 32",
        "vpmuludq zmm6, zmm0, zmm1",
        "vpmuludq zmm7, zmm4, zmm1",
        "vpmuludq zmm12, zmm0, zmm5",
        "vpmuludq zmm9, zmm4, zmm5",
        "vpsrlq zmm6, zmm6, 32",
        "vpaddq zmm6, zmm6, zmm7",
        "vpaddq zmm6, zmm6, zmm12",
        "vpsrlq zmm6, zmm6, 32",
        "vpaddq zmm3, zmm9, zmm6",           // High bits

        "vpmuludq zmm7, zmm2, zmm11",
        "vpsrlq zmm5, zmm2, 32",
        "vpmuludq zmm13, zmm5, zmm11",
        "vpaddq zmm7, zmm13, zmm7",
        "vpsrlq zmm7, zmm7, 32",
        "vpmullq zmm5, zmm3, zmm11",
        "vpaddq zmm7, zmm7, zmm5",
        "vpsrlq zmm7, zmm7, xmm15",
        "vpmullq zmm7, zmm7, zmm10",
        "vpsubq zmm2, zmm2, zmm7",
        "vpcmpuq k2, zmm2, zmm10, 5",
        "vpsubq zmm2 {{k2}}, zmm2, zmm10",
        "vmovdqu64 [{a_reg} + rax], zmm2",

        "vmovdqu64 zmm0, [{a_reg} + rax + 64]",
        "vpmullq zmm2, zmm0, zmm1",
        "vpsrlq zmm4, zmm0, 32",
        "vpsrlq zmm5, zmm1, 32",
        "vpmuludq zmm6, zmm0, zmm1",
        "vpmuludq zmm7, zmm4, zmm1",
        "vpmuludq zmm12, zmm0, zmm5",
        "vpmuludq zmm9, zmm4, zmm5",
        "vpsrlq zmm6, zmm6, 32",
        "vpaddq zmm6, zmm6, zmm7",
        "vpaddq zmm6, zmm6, zmm12",
        "vpsrlq zmm6, zmm6, 32",
        "vpaddq zmm3, zmm9, zmm6",

        "vpmuludq zmm7, zmm2, zmm11",
        "vpsrlq zmm5, zmm2, 32",
        "vpmuludq zmm13, zmm5, zmm11",
        "vpaddq zmm7, zmm13, zmm7",
        "vpsrlq zmm7, zmm7, 32",
        "vpmullq zmm5, zmm3, zmm11",
        "vpaddq zmm7, zmm7, zmm5",
        "vpsrlq zmm7, zmm7, xmm15",
        "vpmullq zmm7, zmm7, zmm10",
        "vpsubq zmm2, zmm2, zmm7",
        "vpcmpuq k3, zmm2, zmm10, 5",
        "vpsubq zmm2 {{k3}}, zmm2, zmm10",
        "vmovdqu64 [{a_reg} + rax + 64], zmm2",

        "add rax, 128",
        "dec {count}",
        "jnz 2b",

        a_reg = in(reg) a_ptr,
        c_reg = in(reg) constant,
        q_reg = in(reg) q,
        qr_reg = in(reg) qr,
        inv_shift = in(reg) inv_shift_val,
        f_shift = in(reg) shift_val,
        count = inout(reg) chunks_16 => _,
        out("rax") _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("k2") _, out("k3") _,
        options(nostack)
        );
    }

    let processed = (len / 16) * 16;
    for i in processed..len {
        a[i] = mod_mul_barrett(a[i], constant, q, qr, twok);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512dq")]
pub unsafe fn multiply_by_const_i64_avx512(
    a: &[i64],
    constant: i64,
    result: &mut [i64],
) {
    let len = a.len();
    let mut a_ptr = a.as_ptr();
    let mut r_ptr = result.as_mut_ptr();

    let mut chunks_16 = len / 16;

    if chunks_16 > 0 {
        core::arch::asm!(
        "vpbroadcastq zmm15, {const_reg}",

        "2:",
        "vmovdqu64 zmm0, [{a}]",
        "vmovdqu64 zmm1, [{a} + 64]",

        "vpmullq zmm0, zmm0, zmm15",
        "vpmullq zmm1, zmm1, zmm15",

        "vmovdqu64 [{r}], zmm0",
        "vmovdqu64 [{r} + 64], zmm1",

        "add {a}, 128",
        "add {r}, 128",
        "dec {count}",
        "jnz 2b",

        a = inout(reg) a_ptr => _,
        r = inout(reg) r_ptr => _,
        const_reg = in(reg) constant,
        count = inout(reg) chunks_16 => _,
        out("zmm0") _, out("zmm1") _, out("zmm15") _,
        options(preserves_flags, nostack)
        );
    }

    let processed = (len / 16) * 16;
    for i in processed..len {
        *result.get_unchecked_mut(i) = a.get_unchecked(i).wrapping_mul(constant);
    }

    core::arch::asm!("vzeroupper");
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn mul_const_and_reduce_avx2(a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64) {
    use core::arch::x86_64::*;

    let len = a.len();
    let chunks = len / 4;

    let shift_val = (twok - 64) as i32;
    let inv_shift_val = 64 - shift_val;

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

        // Shift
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn ntt_butterfly_avx2(u: &mut [u64], v: &mut [u64], w: u64, w_ratio: u64, q: u64) {
    use core::arch::x86_64::*;

    let len = u.len();
    let chunks = len / 4;

    let ymm_q = _mm256_set1_epi64x(q as i64);
    let ymm_w = _mm256_set1_epi64x(w as i64);
    let ymm_w_ratio = _mm256_set1_epi64x(w_ratio as i64);

    // Masks for >= q checking
    let ymm_q_minus_1 = _mm256_set1_epi64x((q - 1) as i64);
    let sign_mask = _mm256_set1_epi64x(0x8000000000000000_u64 as i64);

    let mut u_ptr = u.as_mut_ptr() as *mut __m256i;
    let mut v_ptr = v.as_mut_ptr() as *mut __m256i;

    for _ in 0..chunks {
        let ymm_u = _mm256_loadu_si256(u_ptr);
        let ymm_v = _mm256_loadu_si256(v_ptr);

        // Shoup High Multiply: q_approx = (V * W_ratio) >> 64
        let v_hi = _mm256_srli_epi64(ymm_v, 32);
        let wr_hi = _mm256_srli_epi64(ymm_w_ratio, 32);

        let lo_lo = _mm256_mul_epu32(ymm_v, ymm_w_ratio);
        let hi_lo = _mm256_mul_epu32(v_hi, ymm_w_ratio);
        let lo_hi = _mm256_mul_epu32(ymm_v, wr_hi);
        let hi_hi = _mm256_mul_epu32(v_hi, wr_hi);

        let cross1 = _mm256_add_epi64(_mm256_srli_epi64(lo_lo, 32), hi_lo);
        let cross2 = _mm256_add_epi64(cross1, lo_hi);
        // No overflow drop here because W_ratio is strictly bounded
        let q_approx = _mm256_add_epi64(hi_hi, _mm256_srli_epi64(cross2, 32));

        // Low Multiply: v_low = (V * W) & 0xFFFFFFFFFFFFFFFF
        let w_hi = _mm256_srli_epi64(ymm_w, 32);
        let w_lo_lo = _mm256_mul_epu32(ymm_v, ymm_w);
        let w_hi_lo = _mm256_mul_epu32(v_hi, ymm_w);
        let w_lo_hi = _mm256_mul_epu32(ymm_v, w_hi);

        let w_cross = _mm256_add_epi64(w_hi_lo, w_lo_hi);
        let w_cross_shift = _mm256_slli_epi64(w_cross, 32);
        let v_low = _mm256_add_epi64(w_lo_lo, w_cross_shift);

        // V' = v_low - (q_approx * q)
        let q_hi2 = _mm256_srli_epi64(ymm_q, 32);
        let qa_hi = _mm256_srli_epi64(q_approx, 32);

        let qm_lo_lo = _mm256_mul_epu32(q_approx, ymm_q);
        let qm_hi_lo = _mm256_mul_epu32(qa_hi, ymm_q);
        let qm_lo_hi = _mm256_mul_epu32(q_approx, q_hi2);

        let qm_cross = _mm256_add_epi64(qm_hi_lo, qm_lo_hi);
        let q_approx_q = _mm256_add_epi64(qm_lo_lo, _mm256_slli_epi64(qm_cross, 32));

        let mut v_res = _mm256_sub_epi64(v_low, q_approx_q);

        // Correction: if v_res >= q { v_res -= q }
        let v_res_flip = _mm256_xor_si256(v_res, sign_mask);
        let q_flip = _mm256_xor_si256(ymm_q, sign_mask);
        let lt_mask = _mm256_cmpgt_epi64(q_flip, v_res_flip);
        let ge_mask = _mm256_xor_si256(lt_mask, _mm256_set1_epi32(-1));
        let to_subtract = _mm256_and_si256(ge_mask, ymm_q);
        v_res = _mm256_sub_epi64(v_res, to_subtract);

        // Final Butterfly Arithmetic
        // U_out = U + V_res
        let sum = _mm256_add_epi64(ymm_u, v_res);
        let u_carry = _mm256_cmpgt_epi64(sum, ymm_q_minus_1);
        let u_to_sub = _mm256_and_si256(u_carry, ymm_q);
        let new_u = _mm256_sub_epi64(sum, u_to_sub);
        _mm256_storeu_si256(u_ptr, new_u);

        // V_out = U - V_res + q
        let u_plus_q = _mm256_add_epi64(ymm_u, ymm_q);
        let diff = _mm256_sub_epi64(u_plus_q, v_res);
        let v_carry = _mm256_cmpgt_epi64(diff, ymm_q_minus_1);
        let v_to_sub = _mm256_and_si256(v_carry, ymm_q);
        let new_v = _mm256_sub_epi64(diff, v_to_sub);
        _mm256_storeu_si256(v_ptr, new_v);

        u_ptr = u_ptr.add(1);
        v_ptr = v_ptr.add(1);
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq")]
pub unsafe fn fused_mul_add_i64_avx512(
    c0: *const i64, d0: *const i64, c1: *const i64, d1: *const i64, scale: i64,
    t0: *mut u64, t1: *mut u64, t2: *mut u64, len: usize
) {
    let chunks = len / 8;
    let inv_scale = 1.0 / (scale as f64);

    if chunks > 0 {
        core::arch::asm!(
        "vbroadcastsd zmm15, {inv_scale_reg}",
        "xor rax, rax",
        "2:",
        // Calculate T0: (c0 * c1) * inv_scale
        "vmovdqu64 zmm0, [{c0_reg} + rax]",
        "vcvtqq2pd zmm1, zmm0",
        "vmovdqu64 zmm2, [{c1_reg} + rax]",
        "vcvtqq2pd zmm3, zmm2",
        "vmulpd    zmm1, zmm1, zmm3",
        "vmulpd    zmm1, zmm1, zmm15",
        "vcvttpd2qq zmm1, zmm1",
        "vmovdqu64 [{t0_reg} + rax], zmm1",

        // Calculate T2: (d0 * d1) * inv_scale
        "vmovdqu64 zmm4, [{d0_reg} + rax]",
        "vcvtqq2pd zmm5, zmm4",
        "vmovdqu64 zmm6, [{d1_reg} + rax]",
        "vcvtqq2pd zmm7, zmm6",
        "vmulpd    zmm5, zmm5, zmm7",
        "vmulpd    zmm5, zmm5, zmm15",
        "vcvttpd2qq zmm5, zmm5",
        "vmovdqu64 [{t2_reg} + rax], zmm5",

        // Calculate T1: (c0*d1 + c1*d0) * inv_scale
        "vpmullq   zmm8, zmm0, zmm6",
        "vpmullq   zmm9, zmm2, zmm4",
        "vpaddq    zmm8, zmm8, zmm9",
        "vcvtqq2pd zmm8, zmm8",
        "vmulpd    zmm8, zmm8, zmm15",
        "vcvttpd2qq zmm8, zmm8",
        "vmovdqu64 [{t1_reg} + rax], zmm8",

        "add rax, 64",
        "dec {count}",
        "jnz 2b",

        c0_reg = in(reg) c0,
        c1_reg = in(reg) c1,
        d0_reg = in(reg) d0,
        d1_reg = in(reg) d1,
        t0_reg = in(reg) t0,
        t1_reg = in(reg) t1,
        t2_reg = in(reg) t2,
        inv_scale_reg = in(xmm_reg) inv_scale,
        count = inout(reg) chunks => _,
        out("rax") _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm15") _,
        options(nostack)
        );
    }

    // Scalar remainder logic
    let processed = (len / 8) * 8;
    if processed < len {
        for i in processed..len {
            unsafe {
                let c0_v = *c0.add(i);
                let d0_v = *d0.add(i);
                let c1_v = *c1.add(i);
                let d1_v = *d1.add(i);

                *t1.add(i) = ((c0_v.wrapping_mul(d1_v) as f64 + c1_v.wrapping_mul(d0_v) as f64) * inv_scale) as u64;
                *t0.add(i) = (c0_v as f64 * c1_v as f64 * inv_scale) as u64;
                *t2.add(i) = (d0_v as f64 * d1_v as f64 * inv_scale) as u64;
            }
        }
    }
    core::arch::x86_64::_mm256_zeroupper();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn fused_mul_add_i64_avx2(
    mut c0: *const i64, mut d0: *const i64, mut c1: *const i64, mut d1: *const i64, scale: i64,
    mut t0: *mut u64, mut t1: *mut u64, mut t2: *mut u64, len: usize
) {
    let mut chunks = len / 4;
    let inv_scale = 1.0 / (scale as f64);

    let two_pow_32 = 4294967296.0f64;
    let mask_low_val: [u64; 4] = [0xFFFFFFFF; 4];

    if chunks > 0 {
        core::arch::asm!(
        "vbroadcastsd ymm15, {inv_scale_reg}",
        "vbroadcastsd ymm14, {two_pow_32_reg}",
        "vmovdqa ymm13, [{mask_ptr}]",
        "2:",
        // LOAD
        "vmovdqu ymm0, [{c0}]",
        "vmovdqu ymm1, [{d1}]",
        "vmovdqu ymm2, [{c1}]",
        "vmovdqu ymm3, [{d0}]",

        // T1 = (c0 * d1 + c1 * d0)
        "vpsrlq ymm4, ymm0, 32", "vpmuludq ymm4, ymm4, ymm1",
        "vpsrlq ymm5, ymm1, 32", "vpmuludq ymm5, ymm5, ymm0",
        "vpaddq ymm4, ymm4, ymm5", "vpsllq ymm4, ymm4, 32",
        "vpmuludq ymm5, ymm0, ymm1", "vpaddq ymm4, ymm4, ymm5",
        "vpsrlq ymm5, ymm2, 32", "vpmuludq ymm5, ymm5, ymm3",
        "vpsrlq ymm6, ymm3, 32", "vpmuludq ymm6, ymm6, ymm2",
        "vpaddq ymm5, ymm5, ymm6", "vpsllq ymm5, ymm5, 32",
        "vpmuludq ymm6, ymm2, ymm3", "vpaddq ymm5, ymm5, ymm6",
        "vpaddq ymm4, ymm4, ymm5",

        // Convert T1 & Store
        "vpand ymm5, ymm4, ymm13", "vpsrlq ymm6, ymm4, 32",
        "vcvtdq2pd xmm7, xmm5", "vextracti128 xmm8, ymm5, 1", "vcvtdq2pd xmm8, xmm8",
        "vinsertf128 ymm5, ymm5, xmm8, 1",
        "vcvtdq2pd xmm7, xmm6", "vextracti128 xmm8, ymm6, 1", "vcvtdq2pd xmm8, xmm8",
        "vinsertf128 ymm6, ymm6, xmm8, 1",
        "vfmadd213pd ymm5, ymm6, ymm14", "vmulpd ymm5, ymm5, ymm15",
        "vcvttsd2si r10, xmm5", "mov [{t1}], r10",
        "vpermilpd xmm6, xmm5, 1", "vcvttsd2si r10, xmm6", "mov [{t1} + 8], r10",
        "vextractf128 xmm5, ymm5, 1",
        "vcvttsd2si r10, xmm5", "mov [{t1} + 16], r10",
        "vpermilpd xmm5, xmm5, 1", "vcvttsd2si r10, xmm5", "mov [{t1} + 24], r10",

        // T0 = (c0 * c1)
        "vpsrlq ymm4, ymm0, 32", "vpmuludq ymm4, ymm4, ymm2",
        "vpsrlq ymm5, ymm2, 32", "vpmuludq ymm5, ymm5, ymm0",
        "vpaddq ymm4, ymm4, ymm5", "vpsllq ymm4, ymm4, 32",
        "vpmuludq ymm5, ymm0, ymm2", "vpaddq ymm4, ymm4, ymm5",

        "vpand ymm5, ymm4, ymm13", "vpsrlq ymm6, ymm4, 32",
        "vcvtdq2pd xmm7, xmm5", "vextracti128 xmm8, ymm5, 1", "vcvtdq2pd xmm8, xmm8",
        "vinsertf128 ymm5, ymm5, xmm8, 1",
        "vcvtdq2pd xmm7, xmm6", "vextracti128 xmm8, ymm6, 1", "vcvtdq2pd xmm8, xmm8",
        "vinsertf128 ymm6, ymm6, xmm8, 1",
        "vfmadd213pd ymm5, ymm6, ymm14", "vmulpd ymm5, ymm5, ymm15",
        "vcvttsd2si r10, xmm5", "mov [{t0}], r10",
        "vpermilpd xmm6, xmm5, 1", "vcvttsd2si r10, xmm6", "mov [{t0} + 8], r10",
        "vextractf128 xmm5, ymm5, 1",
        "vcvttsd2si r10, xmm5", "mov [{t0} + 16], r10",
        "vpermilpd xmm5, xmm5, 1", "vcvttsd2si r10, xmm5", "mov [{t0} + 24], r10",

        // T2 = (d0 * d1)
        "vpsrlq ymm4, ymm3, 32", "vpmuludq ymm4, ymm4, ymm1",
        "vpsrlq ymm5, ymm1, 32", "vpmuludq ymm5, ymm5, ymm3",
        "vpaddq ymm4, ymm4, ymm5", "vpsllq ymm4, ymm4, 32",
        "vpmuludq ymm5, ymm3, ymm1", "vpaddq ymm4, ymm4, ymm5",

        "vpand ymm5, ymm4, ymm13", "vpsrlq ymm6, ymm4, 32",
        "vcvtdq2pd xmm7, xmm5", "vextracti128 xmm8, ymm5, 1", "vcvtdq2pd xmm8, xmm8",
        "vinsertf128 ymm5, ymm5, xmm8, 1",
        "vcvtdq2pd xmm7, xmm6", "vextracti128 xmm8, ymm6, 1", "vcvtdq2pd xmm8, xmm8",
        "vinsertf128 ymm6, ymm6, xmm8, 1",
        "vfmadd213pd ymm5, ymm6, ymm14", "vmulpd ymm5, ymm5, ymm15",
        "vcvttsd2si r10, xmm5", "mov [{t2}], r10",
        "vpermilpd xmm6, xmm5, 1", "vcvttsd2si r10, xmm6", "mov [{t2} + 8], r10",
        "vextractf128 xmm5, ymm5, 1",
        "vcvttsd2si r10, xmm5", "mov [{t2} + 16], r10",
        "vpermilpd xmm5, xmm5, 1", "vcvttsd2si r10, xmm5", "mov [{t2} + 24], r10",

        // PTR UPDATES
        "add {c0}, 32", "add {d1}, 32", "add {c1}, 32", "add {d0}, 32",
        "add {t0}, 32", "add {t1}, 32", "add {t2}, 32",
        "dec {count}",
        "jnz 2b",

        c0 = inout(reg) c0 => _,
        d1 = inout(reg) d1 => _,
        c1 = inout(reg) c1 => _,
        d0 = inout(reg) d0 => _,
        t0 = inout(reg) t0 => _,
        t1 = inout(reg) t1 => _,
        t2 = inout(reg) t2 => _,
        inv_scale_reg = in(xmm_reg) inv_scale,
        two_pow_32_reg = in(xmm_reg) two_pow_32,
        mask_ptr = in(reg) &mask_low_val,
        count = inout(reg) chunks => _,
        out("r10") _,
        out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
        out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
        out("ymm8") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        options(nostack)
        );
    }

    // SCALAR REMAINDER
    let processed = (len / 4) * 4;
    for i in processed..len {
        unsafe {
            let offset = i - processed;
            let c0_v = *c0.add(offset);
            let d0_v = *d0.add(offset);
            let c1_v = *c1.add(offset);
            let d1_v = *d1.add(offset);
            *t1.add(offset) = (((c0_v.wrapping_mul(d1_v).wrapping_add(c1_v.wrapping_mul(d0_v))) as f64) * inv_scale) as u64;
            *t0.add(offset) = ((c0_v.wrapping_mul(c1_v) as f64) * inv_scale) as u64;
            *t2.add(offset) = ((d0_v.wrapping_mul(d1_v) as f64) * inv_scale) as u64;
        }
    }
    core::arch::x86_64::_mm256_zeroupper();
}