#[derive(Debug, Clone)]
pub struct Plaintext{
    pub m: Vec<u64>,
    pub n: usize,
    pub slots: usize,
    pub level: usize,
}