use core::arch::asm;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
pub unsafe fn ntt_butterfly_sve2(u: &mut [u64], v: &mut [u64], w: u64, q: u64, q_inv: u64) {
    let len = u.len();
    if len == 0 { return; }

    let u_ptr = u.as_mut_ptr();
    let v_ptr = v.as_mut_ptr();
    let mut i: usize = 0;

    asm!(
    ".arch_extension sve2",
    "ptrue p0.d",
    "dup z0.d, {w}",
    "dup z1.d, {q}",
    "dup z2.d, {q_inv}",
    "eor z3.d, z3.d, z3.d",

    "1:",
    "whilelt p1.d, {i}, {len}",
    "b.eq 2f",

    "ld1d z4.d, p1/z, [{u_ptr}, {i}, lsl #3]",
    "ld1d z5.d, p1/z, [{v_ptr}, {i}, lsl #3]",

    // Montgomery Multiply
    "mov z6.d, p0/m, z5.d",
    "mul z6.d, p1/m, z6.d, z0.d",
    "mov z7.d, p0/m, z5.d",
    "umulh z7.d, p1/m, z7.d, z0.d",

    "mov z8.d, p0/m, z6.d",
    "mul z8.d, p1/m, z8.d, z2.d",
    "mov z9.d, p0/m, z8.d",
    "umulh z9.d, p1/m, z9.d, z1.d",

    "cmplo p2.d, p1/z, z7.d, z9.d",
    "mov z10.d, p0/m, z7.d",
    "sub z10.d, p1/m, z10.d, z9.d",
    "sel z11.d, p2, z1.d, z3.d",
    "add z10.d, p1/m, z10.d, z11.d",

    // 2. Butterfly Arithmetic
    "mov z12.d, p0/m, z4.d",
    "add z12.d, p1/m, z12.d, z10.d",
    "cmphs p2.d, p1/z, z12.d, z1.d",
    "sel z11.d, p2, z1.d, z3.d",
    "sub z12.d, p1/m, z12.d, z11.d",
    "st1d z12.d, p1, [{u_ptr}, {i}, lsl #3]",

    "cmplo p2.d, p1/z, z4.d, z10.d",
    "mov z13.d, p0/m, z4.d",
    "sub z13.d, p1/m, z13.d, z10.d",
    "sel z11.d, p2, z1.d, z3.d",
    "add z13.d, p1/m, z13.d, z11.d",
    "st1d z13.d, p1, [{v_ptr}, {i}, lsl #3]",

    "incd {i}",
    "b 1b",

    "2:",

    i = inout(reg) i,
    len = in(reg) len,
    u_ptr = in(reg) u_ptr,
    v_ptr = in(reg) v_ptr,
    w = in(reg) w,
    q = in(reg) q,
    q_inv = in(reg) q_inv,

    out("z0") _, out("z1") _, out("z2") _, out("z3") _,
    out("z4") _, out("z5") _, out("z6") _, out("z7") _,
    out("z8") _, out("z9") _, out("z10") _, out("z11") _,
    out("z12") _, out("z13") _,
    out("p0") _, out("p1") _, out("p2") _,
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
pub unsafe fn intt_butterfly_sve2(u: &mut [u64], v: &mut [u64], w: u64, q: u64, qd: u64, q_inv: u64) {
    let len = u.len();
    if len == 0 { return; }

    let u_ptr = u.as_mut_ptr();
    let v_ptr = v.as_mut_ptr();
    let mut i: usize = 0;

    asm!(
    ".arch_extension sve2",
    "ptrue p0.d",
    "dup z0.d, {w}",
    "dup z1.d, {q}",
    "dup z2.d, {qd}",
    "dup z3.d, {q_inv}",
    "eor z4.d, z4.d, z4.d",

    "1:",
    "whilelt p1.d, {i}, {len}",
    "b.eq 2f",

    "ld1d z5.d, p1/z, [{u_ptr}, {i}, lsl #3]",
    "ld1d z6.d, p1/z, [{v_ptr}, {i}, lsl #3]",

    "mov z7.d, p0/m, z5.d",
    "add z7.d, p1/m, z7.d, z6.d",
    "cmphs p2.d, p1/z, z7.d, z2.d",
    "sel z8.d, p2, z2.d, z4.d",
    "sub z7.d, p1/m, z7.d, z8.d",
    "st1d z7.d, p1, [{u_ptr}, {i}, lsl #3]",

    "cmplo p2.d, p1/z, z5.d, z6.d",
    "mov z9.d, p0/m, z5.d",
    "sub z9.d, p1/m, z9.d, z6.d",
    "sel z8.d, p2, z2.d, z4.d",
    "add z9.d, p1/m, z9.d, z8.d",

    "mov z10.d, p0/m, z9.d",
    "mul z10.d, p1/m, z10.d, z0.d",
    "mov z11.d, p0/m, z9.d",
    "umulh z11.d, p1/m, z11.d, z0.d",

    "mov z12.d, p0/m, z10.d",
    "mul z12.d, p1/m, z12.d, z3.d",
    "mov z13.d, p0/m, z12.d",
    "umulh z13.d, p1/m, z13.d, z1.d",

    "cmplo p2.d, p1/z, z11.d, z13.d",
    "mov z14.d, p0/m, z11.d",
    "sub z14.d, p1/m, z14.d, z13.d",
    "sel z8.d, p2, z1.d, z4.d",
    "add z14.d, p1/m, z14.d, z8.d",
    "st1d z14.d, p1, [{v_ptr}, {i}, lsl #3]",

    "incd {i}",
    "b 1b",

    "2:",

    i = inout(reg) i,
    len = in(reg) len,
    u_ptr = in(reg) u_ptr,
    v_ptr = in(reg) v_ptr,
    w = in(reg) w,
    q = in(reg) q,
    qd = in(reg) qd,
    q_inv = in(reg) q_inv,

    out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
    out("z5") _, out("z6") _, out("z7") _, out("z8") _, out("z9") _,
    out("z10") _, out("z11") _, out("z12") _, out("z13") _, out("z14") _,
    out("p0") _, out("p1") _, out("p2") _,
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sve2")]
pub unsafe fn mul_const_and_reduce_sve2(a: &mut [u64], constant: u64, q: u64, qr: u64, twok: u64) {
    let len = a.len();
    if len == 0 { return; }

    let a_ptr = a.as_mut_ptr();
    let mut i: usize = 0;
    let shift_val = twok - 64;
    let inv_shift_val = 64 - shift_val;

    asm!(
    ".arch_extension sve2",
    "ptrue p0.d",
    "dup z0.d, {constant}",
    "dup z1.d, {q}",
    "dup z2.d, {qr}",
    "eor z3.d, z3.d, z3.d",
    "mov z16.d, #1",
    "dup z17.d, {shift_val}",
    "dup z18.d, {inv_shift_val}",

    "1:",
    "whilelt p1.d, {i}, {len}",
    "b.eq 2f",

    "ld1d z4.d, p1/z, [{a_ptr}, {i}, lsl #3]",

    "mov z5.d, p0/m, z4.d",
    "mul z5.d, p1/m, z5.d, z0.d",

    "mov z6.d, p0/m, z4.d",
    "umulh z6.d, p1/m, z6.d, z0.d",

    "mov z7.d, p0/m, z5.d",
    "umulh z7.d, p1/m, z7.d, z2.d",

    "mov z8.d, p0/m, z6.d",
    "mul z8.d, p1/m, z8.d, z2.d",

    "mov z9.d, p0/m, z6.d",
    "umulh z9.d, p1/m, z9.d, z2.d",

    "mov z10.d, p0/m, z7.d",
    "add z10.d, p1/m, z10.d, z8.d",

    "cmplo p2.d, p1/z, z10.d, z7.d",
    "sel z11.d, p2, z16.d, z3.d",

    "mov z12.d, p0/m, z9.d",
    "add z12.d, p1/m, z12.d, z11.d",

    "mov z13.d, p0/m, z10.d",
    "lsr z13.d, p1/m, z13.d, z17.d",

    "mov z14.d, p0/m, z12.d",
    "lsl z14.d, p1/m, z14.d, z18.d",

    "mov z15.d, p0/m, z13.d",
    "orr z15.d, p1/m, z15.d, z14.d",

    "mov z19.d, p0/m, z15.d",
    "mul z19.d, p1/m, z19.d, z1.d",

    "mov z20.d, p0/m, z5.d",
    "sub z20.d, p1/m, z20.d, z19.d",

    "cmphs p2.d, p1/z, z20.d, z1.d",
    "sel z11.d, p2, z1.d, z3.d",

    "mov z21.d, p0/m, z20.d",
    "sub z21.d, p1/m, z21.d, z11.d",

    "st1d z21.d, p1, [{a_ptr}, {i}, lsl #3]",

    "incd {i}",
    "b 1b",

    "2:",

    i = inout(reg) i,
    len = in(reg) len,
    a_ptr = in(reg) a_ptr,
    constant = in(reg) constant,
    q = in(reg) q,
    qr = in(reg) qr,
    shift_val = in(reg) shift_val,
    inv_shift_val = in(reg) inv_shift_val,

    out("z0") _, out("z1") _, out("z2") _, out("z3") _, out("z4") _,
    out("z5") _, out("z6") _, out("z7") _, out("z8") _, out("z9") _,
    out("z10") _, out("z11") _, out("z12") _, out("z13") _, out("z14") _,
    out("z15") _, out("z16") _, out("z17") _, out("z18") _, out("z19") _,
    out("z20") _, out("z21") _,
    out("p0") _, out("p1") _, out("p2") _,
    );
}