#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Params {
    pub n: u32,
    pub m: u32,
    pub t: u32,
    pub _padding: u32,
    pub q: u64,
    pub q_inv: u64,
    pub qd: u64,
    pub n_inv: u64,
}
