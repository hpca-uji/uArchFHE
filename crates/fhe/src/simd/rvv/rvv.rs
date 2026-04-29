#![feature(riscv_target_feature)]

#[cfg(target_arch = "riscv64")]
#[target_feature(enable = "v")]
pub unsafe fn add_mod_rvv_u64(a: &mut [u64], b: &[u64], q: u64) {
    let mut len = a.len();
    if len == 0 { return; }
    let mut a_ptr = a.as_mut_ptr();
    let mut b_ptr = b.as_ptr();

    core::arch::asm!(
    "2:",
    "vsetvli t0, {len}, e64, m8, ta, ma",
    "vle64.v v8, ({a})",
    "vle64.v v16, ({b})",
    "vadd.vv v8, v8, v16",
    "vsub.vx v16, v8, {q}",
    "vmsltu.vx v0, v8, {q}",
    "vmerge.vvm v8, v16, v8, v0",
    "vse64.v v8, ({a})",
    "slli t1, t0, 3",
    "add {a}, {a}, t1",
    "add {b}, {b}, t1",
    "sub {len}, {len}, t0",
    "bnez {len}, 2b",
    len = inout(reg) len => _,
    a = inout(reg) a_ptr => _,
    b = inout(reg) b_ptr => _,
    q = in(reg) q,
    out("t0") _, out("t1") _, out("v0") _,
    out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
    out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
    options(nostack)
    );
}

#[cfg(target_arch = "riscv64")]
#[target_feature(enable = "v")]
pub unsafe fn sub_mod_rvv_u64(a: &mut [u64], b: &[u64], q: u64) {
    let mut len = a.len();
    if len == 0 { return; }
    let mut a_ptr = a.as_mut_ptr();
    let mut b_ptr = b.as_ptr();

    core::arch::asm!(
    "2:",
    "vsetvli t0, {len}, e64, m8, ta, ma",
    "vle64.v v8, ({a})",
    "vle64.v v16, ({b})",
    "vmsltu.vv v0, v8, v16",
    "vsub.vv v8, v8, v16",
    "vadd.vx v16, v8, {q}",
    "vmerge.vvm v8, v8, v16, v0",
    "vse64.v v8, ({a})",
    "slli t1, t0, 3",
    "add {a}, {a}, t1",
    "add {b}, {b}, t1",
    "sub {len}, {len}, t0",
    "bnez {len}, 2b",
    len = inout(reg) len => _,
    a = inout(reg) a_ptr => _,
    b = inout(reg) b_ptr => _,
    q = in(reg) q,
    out("t0") _, out("t1") _, out("v0") _,
    out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
    out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
    options(nostack)
    );
}

#[cfg(target_arch = "riscv64")]
#[target_feature(enable = "v")]
pub unsafe fn mul_and_reduce_rvv(a: &mut [u64], b: &[u64], q: u64, qr: u64, twok: u64) {
    let mut len = a.len();
    if len == 0 { return; }
    let mut a_ptr = a.as_mut_ptr();
    let mut b_ptr = b.as_ptr();
    let t_shift = twok - 64;
    let t_inv_shift = 64 - t_shift;

    core::arch::asm!(
    "2:",
    "vsetvli t0, {len}, e64, m4, ta, ma",
    "vle64.v v4, ({a})",
    "vle64.v v8, ({b})",
    "vmul.vv v12, v4, v8",
    "vmulhu.vv v8, v4, v8",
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
    "add {b}, {b}, t1",
    "sub {len}, {len}, t0",
    "bnez {len}, 2b",
    len = inout(reg) len => _,
    a = inout(reg) a_ptr => _,
    b = inout(reg) b_ptr => _,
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

#[cfg(target_arch = "riscv64")]
#[target_feature(enable = "v")]
pub unsafe fn fused_mul_add_rvv(
    mut c0: *const i64, mut d0: *const i64, mut c1: *const i64, mut d1: *const i64, scale: i64,
    mut t0: *mut u64, mut t1: *mut u64, mut t2: *mut u64, len: usize
) {
    if len == 0 { return; }

    // Compute the inverse scale once
    let inv_scale: f64 = 1.0 / (scale as f64);
    let mut len_mut = len;

    core::arch::asm!(
    "2:",
    "vsetvli t0, {len}, e64, m2, ta, ma", // t0 = AVL, LMUL=2

    // Load inputs
    "vle64.v v2, ({c0})",                 // c0
    "vle64.v v4, ({d1})",                 // d1
    "vle64.v v6, ({c1})",                 // c1
    "vle64.v v8, ({d0})",                 // d0

    // Calc T1: (c0*d1 + c1*d0) * inv_scale
    "vmul.vv v10, v2, v4",                // v10 = c0 * d1
    "vmul.vv v12, v6, v8",                // v12 = c1 * d0
    "vadd.vv v10, v10, v12",              // v10 = c0*d1 + c1*d0
    "vfcvt.f.x.v v10, v10",               // int64 -> f64 conversion
    "vfmul.vf v10, v10, {inv_scale}",     // float * scalar float
    "vfcvt.rtz.x.f.v v10, v10",           // f64 -> int64 (truncating, like vcvttpd2qq)
    "vse64.v v10, ({t1})",                // Store T1

    // Calc T0: (c0*c1) * inv_scale
    "vfcvt.f.x.v v12, v2",                // c0 -> f64
    "vfcvt.f.x.v v14, v6",                // c1 -> f64
    "vfmul.vv v12, v12, v14",             // c0_f * c1_f
    "vfmul.vf v12, v12, {inv_scale}",     // float * scalar float
    "vfcvt.rtz.x.f.v v12, v12",           // truncate back to int64
    "vse64.v v12, ({t0})",                // Store T0

    // Calc T2: (d0*d1) * inv_scale
    "vfcvt.f.x.v v14, v8",                // d0 -> f64
    "vfcvt.f.x.v v16, v4",                // d1 -> f64
    "vfmul.vv v14, v14, v16",             // d0_f * d1_f
    "vfmul.vf v14, v14, {inv_scale}",     // float * scalar float
    "vfcvt.rtz.x.f.v v14, v14",           // truncate back to int64
    "vse64.v v14, ({t2})",                // Store T2

    // Increment pointers
    "slli t1, t0, 3",                     // Calculate byte offset: elements processed * 8
    "add {c0}, {c0}, t1",
    "add {d1}, {d1}, t1",
    "add {c1}, {c1}, t1",
    "add {d0}, {d0}, t1",
    "add {t0}, {t0}, t1",
    "add {t1}, {t1}, t1",
    "add {t2}, {t2}, t1",

    // Loop Control
    "sub {len}, {len}, t0",               // Decrement remaining length
    "bnez {len}, 2b",                     // Loop if length != 0

    // Register allocations
    len = inout(reg) len_mut => _,
    c0 = inout(reg) c0 => _,
    d1 = inout(reg) d1 => _,
    c1 = inout(reg) c1 => _,
    d0 = inout(reg) d0 => _,
    t0 = inout(reg) t0 => _,
    t1 = inout(reg) t1 => _,
    t2 = inout(reg) t2 => _,
    // Let the compiler assign a floating-point register for the scalar scale
    inv_scale = in(freg) inv_scale,
    out("t0") _, out("t1") _,

    // Declare all clobbered m2 register groups
    out("v2") _, out("v3") _,
    out("v4") _, out("v5") _,
    out("v6") _, out("v7") _,
    out("v8") _, out("v9") _,
    out("v10") _, out("v11") _,
    out("v12") _, out("v13") _,
    out("v14") _, out("v15") _,
    out("v16") _, out("v17") _,
    options(nostack)
    );
}