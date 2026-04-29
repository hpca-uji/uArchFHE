use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Debug, Clone)]
pub struct NttParameters {
    pub n: usize,
    pub log_n: usize,
    pub q_vec: Arc<Vec<u64>>,
    pub q_inv_vec: Arc<Vec<u64>>,
    pub qd_vec: Arc<Vec<u64>>,
    pub pd_vec: Arc<Vec<u64>>,
    pub p_vec: Arc<Vec<u64>>,
    pub p_inv_vec: Arc<Vec<u64>>,
    pub p_root_scale_pows: Arc<Vec<Vec<u64>>>,
    pub p_root_scale_pows_inv: Arc<Vec<Vec<u64>>>,
    pub q_root_scale_pows: Arc<Vec<Vec<u64>>>,
    pub q_root_scale_pows_inv: Arc<Vec<Vec<u64>>>,
    pub n_scale_inv_mod_p: Arc<Vec<u64>>,
    pub n_scale_inv_mod_q: Arc<Vec<u64>>,

    pub q_mod_p: Arc<Vec<Vec<u64>>>,
    pub qr_vec: Arc<Vec<u64>>,
    pub pr_vec: Arc<Vec<u64>>,
    pub q_twok: Arc<Vec<u64>>,
    pub p_twok: Arc<Vec<u64>>,
    pub q_inv_mod_q: Arc<Vec<Vec<u64>>>,
    pub q_hat_inv_mod_q: Arc<Vec<Vec<u64>>>,
    pub p_inv_mod_q: Arc<Vec<u64>>,
    pub p_hat_mod_q: Arc<Vec<Vec<u64>>>,
    pub q_hat_mod_p: Arc<Vec<Vec<Vec<u64>>>>,
    pub p_hat_inv_mod_p: Arc<Vec<u64>>,
}

impl NttParameters {
    pub fn default_placeholder() -> Self {
        Self {
            n: 0,
            log_n: 0,
            q_vec: Arc::new(vec![]),
            q_inv_vec: Arc::new(vec![]),
            qd_vec: Arc::new(vec![]),
            pd_vec: Arc::new(vec![]),
            p_vec: Arc::new(vec![]),
            p_inv_vec: Arc::new(vec![]),
            p_root_scale_pows: Arc::new(vec![]),
            p_root_scale_pows_inv: Arc::new(vec![]),
            q_root_scale_pows: Arc::new(vec![]),
            q_root_scale_pows_inv: Arc::new(vec![]),
            n_scale_inv_mod_p: Arc::new(vec![]),
            n_scale_inv_mod_q: Arc::new(vec![]),
            q_mod_p: Arc::new(vec![]),
            qr_vec: Arc::new(vec![]),
            pr_vec: Arc::new(vec![]),
            q_twok: Arc::new(vec![]),
            p_twok: Arc::new(vec![]),
            q_inv_mod_q: Arc::new(vec![]),
            q_hat_inv_mod_q: Arc::new(vec![]),
            p_inv_mod_q: Arc::new(vec![]),
            p_hat_mod_q: Arc::new(vec![]),
            q_hat_mod_p: Arc::new(vec![]),
            p_hat_inv_mod_p: Arc::new(vec![]),
        }
    }
}