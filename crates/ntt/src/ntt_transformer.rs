use std::fmt::Debug;

pub trait NttTransformer: Send + Sync + Debug {
    fn ntt(&self, res: &mut [u64], a: &[u64], l: usize, k: usize);

    fn qi_ntt(&self, res: &mut [u64], a: &[u64], index: usize);

    fn pi_ntt(&self, res: &mut [u64], a: &[u64]);

    fn qi_ntt_and_equal(&self, a: &mut [u64], index: usize);

    fn pi_ntt_and_equal(&self, a: &mut [u64], index: usize);

    fn ntt_and_equal(&self, a: &mut [u64], l: usize, k: usize);

    fn qi_intt(&self, res: &mut [u64], a: &[u64], index: usize);

    fn qi_intt_and_equal(&self, a: &mut [u64], index: usize);

    fn pi_intt_and_equal(&self, a: &mut [u64], index: usize);

    fn intt_and_equal(&self, a: &mut [u64], l: usize, k: usize);

    // RNS
    fn raise_basis(&self, a: &mut Vec<u64>, l: usize, k: usize);
    fn lower_basis_rescale(&self, a: &mut Vec<u64>, l: usize, k: usize);
    fn rescale_and_equal(&self, a: &mut Vec<u64>, l: usize);
}