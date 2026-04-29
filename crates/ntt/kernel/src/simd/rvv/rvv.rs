#[cfg(target_arch = "riscv64")]
#[target_feature(enable = "v")]
pub unsafe fn ntt_butterfly_rvv(u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64) {
    let mut len = u.len();
    if len == 0 { return; }

    let mut u_ptr = u.as_mut_ptr();
    let mut v_ptr = v.as_mut_ptr();

    core::arch::asm!(
    "1:", // Loop start label
    // Set vector length, e64, LMUL=2 (groups 2 registers at a time)
    "vsetvli t0, {len}, e64, m2, ta, ma",

    "vle64.v v2, ({u_ptr})",
    "vle64.v v4, ({v_ptr})",

    // Montgomery Multiply
    "vmul.vx v6, v4, {w}",         // prod_lo = V * W
    "vmulhu.vx v8, v4, {w}",       // prod_hi = mulhi(V, W)

    "vmul.vx v10, v6, {q_inv}",    // m = prod_lo * q_inv
    "vmulhu.vx v12, v10, {q}",     // h_hi = mulhi(m, q)

    "vsub.vv v14, v8, v12",        // V_res = prod_hi - h_hi

    // Borrow correction
    "vmsltu.vv v0, v8, v12",
    "vadd.vx v14, v14, {q}, v0.t",

    // Butterfly Arithmetic
    // U_out
    "vadd.vv v16, v2, v14",
    "vmsgeu.vx v0, v16, {q}",
    "vsub.vx v16, v16, {q}, v0.t",
    "vse64.v v16, ({u_ptr})",

    // V_out
    "vsub.vv v18, v2, v14",
    "vmsltu.vv v0, v2, v14",
    "vadd.vx v18, v18, {q}, v0.t",
    "vse64.v v18, ({v_ptr})",

    // Advance pointers and loop
    "slli t1, t0, 3",              // t1 = elements processed * 8 bytes
    "add {u_ptr}, {u_ptr}, t1",
    "add {v_ptr}, {v_ptr}, t1",
    "sub {len}, {len}, t0",
    "bnez {len}, 1b",              // If len > 0, branch back to 1:

    len = inout(reg) len => _,
    u_ptr = inout(reg) u_ptr => _,
    v_ptr = inout(reg) v_ptr => _,
    w = in(reg) w,
    q = in(reg) q,
    q_inv = in(reg) q_inv,

    // Clobbers for LMUL=2 (each variable takes 2 sequential registers)
    out("t0") _, out("t1") _, out("v0") _,
    out("v2") _, out("v3") _, out("v4") _, out("v5") _,
    out("v6") _, out("v7") _, out("v8") _, out("v9") _,
    out("v10") _, out("v11") _, out("v12") _, out("v13") _,
    out("v14") _, out("v15") _, out("v16") _, out("v17") _,
    out("v18") _, out("v19") _,
    options(nostack)
    );
}

#[cfg(target_arch = "riscv64")]
#[target_feature(enable = "v")]
pub unsafe fn intt_butterfly_rvv(u: &mut [u64], v: &mut [u64], w: u64, q: u64, qd: u64, q_inv: u64) {
    let mut len = u.len();
    if len == 0 { return; }

    let mut u_ptr = u.as_mut_ptr();
    let mut v_ptr = v.as_mut_ptr();

    core::arch::asm!(
    "1:",
    "vsetvli t0, {len}, e64, m2, ta, ma",

    "vle64.v v2, ({u_ptr})",
    "vle64.v v4, ({v_ptr})",

    // Butterfly Arithmetic
    "vadd.vv v6, v2, v4",
    "vmsgeu.vx v0, v6, {qd}",
    "vsub.vx v6, v6, {qd}, v0.t",
    "vse64.v v6, ({u_ptr})",

    "vsub.vv v8, v2, v4",
    "vmsltu.vv v0, v2, v4",
    "vadd.vx v8, v8, {qd}, v0.t",

    // Montgomery Multiply
    "vmul.vx v10, v8, {w}",
    "vmulhu.vx v12, v8, {w}",

    "vmul.vx v14, v10, {q_inv}",
    "vmulhu.vx v16, v14, {q}",

    "vsub.vv v18, v12, v16",

    // Borrow correction
    "vmsltu.vv v0, v12, v16",
    "vadd.vx v18, v18, {q}, v0.t",

    "vse64.v v18, ({v_ptr})",

    "slli t1, t0, 3",
    "add {u_ptr}, {u_ptr}, t1",
    "add {v_ptr}, {v_ptr}, t1",
    "sub {len}, {len}, t0",
    "bnez {len}, 1b",

    len = inout(reg) len => _,
    u_ptr = inout(reg) u_ptr => _,
    v_ptr = inout(reg) v_ptr => _,
    w = in(reg) w,
    q = in(reg) q,
    qd = in(reg) qd,
    q_inv = in(reg) q_inv,

    out("t0") _, out("t1") _, out("v0") _,
    out("v2") _, out("v3") _, out("v4") _, out("v5") _,
    out("v6") _, out("v7") _, out("v8") _, out("v9") _,
    out("v10") _, out("v11") _, out("v12") _, out("v13") _,
    out("v14") _, out("v15") _, out("v16") _, out("v17") _,
    out("v18") _, out("v19") _,
    options(nostack)
    );
}

#[cfg(target_arch = "riscv64")]
#[target_feature(enable = "v")]
pub unsafe fn mul_const_and_reduce_rvv(a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64) {
    let mut len = a.len();
    if len == 0 { return; }
    let mut a_ptr = a.as_mut_ptr();
    let t_shift = twok - 64;
    let t_inv_shift = 64 - t_shift;

    core::arch::asm!(
    "2:",
    "vsetvli t0, {len}, e64, m4, ta, ma",
    "vle64.v v4, ({a})",
    "vmul.vx v12, v4, {c}",
    "vmulhu.vx v8, v4, {c}",
    "vmulhu.vx v4, v12, {qr}",
    "vmul.vx v16, v8, {qr}",
    "vmulhu.vx v20, v8, {qr}",
    "vmadc.vv v0, v4, v16",
    "vadd.vv v4, v4, v16",
    "vadc.vxm v20, v20, x0, v0",
    "vsrl.vx v4, v4, {t_shift}",
    "vsll.vx v20, v20, {t_inv_shift}",
    "vor.vv v4, v4, v20",
    "vmul.vx v4, v4, {q}",
    "vsub.vv v12, v12, v4",
    "vsub.vx v4, v12, {q}",
    "vmsltu.vx v0, v12, {q}",
    "vmerge.vvm v12, v4, v12, v0",
    "vse64.v v12, ({a})",
    "slli t1, t0, 3",
    "add {a}, {a}, t1",
    "sub {len}, {len}, t0",
    "bnez {len}, 2b",
    len = inout(reg) len => _,
    a = inout(reg) a_ptr => _,
    c = in(reg) constant,
    q = in(reg) q,
    qr = in(reg) qr,
    t_shift = in(reg) t_shift,
    t_inv_shift = in(reg) t_inv_shift,
    out("t0") _, out("t1") _, out("v0") _,
    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
    out("v8") _, out("v9") _, out("v10") _, out("v11") _,
    out("v12") _, out("v13") _, out("v14") _, out("v15") _,
    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
    options(nostack)
    );
}