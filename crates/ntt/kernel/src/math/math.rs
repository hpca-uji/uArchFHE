use shared::params::Params;

#[inline(always)]
pub fn mod_barrett(a: u128, m: u64, mr: u64, twok: u64) -> u64 {
    let abot = a as u64;
    let atop = (a >> 64) as u64;

    let mut q = (abot as u128 * mr as u128) >> 64;
    q += atop as u128 * mr as u128;
    q >>= twok - 64;

    // Fast 64-bit remainder
    let r = (a as u64).wrapping_sub((q as u64).wrapping_mul(m));

    if r >= m { r - m } else { r }
}

#[inline(always)]
pub fn mod_barrett_64(a: u64, m: u64, mr: u64, twok: u64) -> u64 {
    let q = ((a as u128) * (mr as u128)) >> twok;
    let r = a.wrapping_sub((q as u64).wrapping_mul(m));
    if r >= m { r - m } else { r }
}

#[inline(always)]
pub fn mod_mul_barrett(a: u64, b: u64, p: u64, pr: u64, twok: u64) -> u64 {
    // a and b must already be < p. Hardware modulo (%) is too slow here.
    let mul = a as u128 * b as u128;
    mod_barrett(mul, p, pr, twok)
}

#[inline(always)]
pub fn montgomery_mul(val: u64, w: u64, q: u64, q_inv: u64) -> u64 {
    let u = (val as u128) * (w as u128);
    let u0 = u as u64;
    let u1 = (u >> 64) as u64;

    let q_val = u0.wrapping_mul(q_inv);
    let h = (((q_val as u128) * (q as u128)) >> 64) as u64;

    // Branchless subtraction
    let (res, borrow) = u1.overflowing_sub(h);
    res.wrapping_add(if borrow { q } else { 0 })
}

#[inline]
pub fn ntt_butterfly_step(a: &mut [u64], roots: &[u64], params: &Params, thread_id: u32) {
    if thread_id >= params.m { return; }

    let t = params.t as usize;
    let m = params.m as usize;

    let j1 = (thread_id as usize) * 2 * t;
    let w = roots[m + (thread_id as usize)];
    let q = params.q;
    let q_inv = params.q_inv;

    if let Some(chunk) = a.get_mut(j1 .. j1 + 2 * t) {
        let (u_slice, v_slice) = chunk.split_at_mut(t);

        for (u, v_val) in u_slice.iter_mut().zip(v_slice.iter_mut()) {
            let v = montgomery_mul(*v_val, w, q, q_inv);
            let curr_u = *u;

            let (diff, borrow) = curr_u.overflowing_sub(v);
            *v_val = diff.wrapping_add(if borrow { q } else { 0 });

            // Fast add for u
            let sum = curr_u + v;
            *u = if sum >= q { sum - q } else { sum };
        }
    }
}

#[inline(always)]
pub fn mod_sub(a: u64, b: u64, q: u64) -> u64 {
    let (diff, borrow) = a.overflowing_sub(b);
    diff.wrapping_add(if borrow { q } else { 0 })
}