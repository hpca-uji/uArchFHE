#[derive(Debug, Clone)]
pub struct BootContext{
    pub log_big_q: usize,
    pub boot_p_vec: Vec<Vec<u64>>,
    pub boot_p_inv_vec: Vec<Vec<u64>>,
    pub boot_p1: Vec<u64>,
    pub boot_p2: Vec<u64>,
    pub boot_log_p: usize,
}