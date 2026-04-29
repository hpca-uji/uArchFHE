#[derive(Debug, Clone)]
pub struct Ciphertext {
    pub ax: Vec<u64>,
    pub bx: Vec<u64>,
    pub n: usize,
    pub slots: usize,
    pub l: usize,
    pub log_q: usize,
    pub log_p: usize,
    pub is_complex: bool,
}