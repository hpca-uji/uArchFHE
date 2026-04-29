use std::cell::RefCell;
use std::collections::hash_map::Keys;
use std::collections::HashMap;
use std::process::exit;
use std::rc::Rc;
use std::sync::Arc;
use log::info;
use rand::{rng, Rng};
use crate::context::Context;

#[derive(Debug, Clone)]
pub struct KeyGen{
    pub ctx: Arc<Context>,
}

#[derive(Debug, Clone)]
pub struct Key{
    pub k0: Vec<u64>,
    pub k1: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct SecretKey{
    pub sk: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct Keychain{
    pub public: Key,
    pub secret: SecretKey,
    pub mult: Key,
    pub conj: Option<Key>,
    pub rot: Option<HashMap<usize, Key>>,
    pub left_rot: Option<HashMap<usize, Key>>,
}

impl KeyGen{
    pub fn new(context: Arc<Context>) -> Self{
        KeyGen{ ctx: context }
    }

    fn secret_key(&self) -> SecretKey {
        let len = self.ctx.n as usize * (self.ctx.l + self.ctx.k);
        let mut sx: Vec<u64> = vec![0; len];
        self.ctx.sample_hwt(&mut sx, self.ctx.l, self.ctx.k, 0);
        self.ctx.ntt_and_equal(&mut sx, self.ctx.l, self.ctx.k);
        SecretKey{ sk: sx }
    }

    fn public_key(&self, secret_key: SecretKey) -> Key {
        let length = self.ctx.l << self.ctx.log_n;
        let mut ex = vec![0u64; length];
        let mut ax = vec![0u64; length];
        let mut bx = vec![0u64; length];

        self.ctx.sample_uniform(&mut ax, self.ctx.l, 0);

        self.ctx.sample_gauss(&mut ex, self.ctx.l, 0);
        self.ctx.ntt_and_equal(&mut ex, self.ctx.l, 0);

        self.ctx.mul(&mut bx, &ax, &secret_key.sk, self.ctx.l, 0);
        self.ctx.sub2_and_equal(&ex, &mut bx, self.ctx.l, 0);
        
        Key{
            k0: ax,
            k1: bx,
        }
    }
    
    pub fn gen_keys(&self) -> Keychain {
        let sk = self.secret_key();
        let pk = self.public_key(sk.clone());
        let mult = self.add_mult_key(sk.clone());

        Keychain{
            public: pk,
            secret: sk,
            mult: mult,
            conj: None,
            rot: None,
            left_rot: None,
        }
    }
    
    pub fn add_mult_key(&self, secret_key: SecretKey) -> Key {
        let length = (self.ctx.l + self.ctx.k) << self.ctx.log_n;
        let mut ex = vec![0u64; length];
        let mut ax = vec![0u64; length];
        let mut bx = vec![0u64; length];
        let mut sx = vec![0u64; length];
        
        self.ctx.mul(&mut sx, &secret_key.sk, &secret_key.sk, self.ctx.l, 0);
        self.ctx.eval_and_equal(&mut sx, self.ctx.l);

        self.ctx.sample_gauss(&mut ex, self.ctx.l, self.ctx.k);
        self.ctx.ntt_and_equal(&mut ex, self.ctx.l, self.ctx.k);
        
        self.ctx.add_and_equal(&mut ex, &sx, self.ctx.l, 0);

        self.ctx.sample_uniform(&mut ax, self.ctx.l, self.ctx.k);
        self.ctx.mul(&mut bx, &ax, &secret_key.sk, self.ctx.l, self.ctx.k);
        self.ctx.sub2_and_equal(&ex, &mut bx, self.ctx.l, self.ctx.k);
        
        Key{
            k0: ax.clone(),
            k1: bx.clone(),
        }
    }
    
    pub fn add_conj_key(&self, keys: &mut Keychain) -> Keychain {
        let length = (self.ctx.l + self.ctx.k) << self.ctx.log_n;
        let mut ex = vec![0u64; length];
        let mut ax = vec![0u64; length];
        let mut bx = vec![0u64; length];
        let mut sx = vec![0u64; length];
        
        self.ctx.conjugate(&mut sx, &keys.secret.sk, self.ctx.l);
        self.ctx.eval_and_equal(&mut sx, self.ctx.l);
        
        self.ctx.sample_gauss(&mut ex, self.ctx.l, self.ctx.k);
        self.ctx.ntt_and_equal(&mut ex, self.ctx.l, self.ctx.k);

        self.ctx.add_and_equal(&mut ex, &sx, self.ctx.l, 0);
        
        self.ctx.sample_uniform(&mut ax, self.ctx.l, self.ctx.k);
        self.ctx.mul(&mut bx, &ax, &keys.secret.sk, self.ctx.l, self.ctx.k);
        self.ctx.sub2_and_equal(&ex, &mut bx, self.ctx.l, self.ctx.k);
        
        keys.conj = Some(Key{
            k0: ax,
            k1: bx,
        });
        keys.clone()
    }
    
    fn left_rot_key(&self, secret_key: SecretKey, rot: usize) -> Key {
        let length = (self.ctx.l + self.ctx.k) << self.ctx.log_n;
        let mut ex = vec![0u64; length];
        let mut ax = vec![0u64; length];
        let mut bx = vec![0u64; length];
        let mut sx = vec![0u64; length];

        self.ctx.left_rot(&mut sx, &secret_key.sk, self.ctx.l, rot);
        
        self.ctx.eval_and_equal(&mut sx, self.ctx.l);
        
        self.ctx.sample_gauss(&mut ex, self.ctx.l, self.ctx.k);
        self.ctx.ntt_and_equal(&mut ex, self.ctx.l, self.ctx.k);
        self.ctx.add_and_equal(&mut ex, &sx, self.ctx.l, 0);
        
        self.ctx.sample_uniform(&mut ax, self.ctx.l, self.ctx.k);
        self.ctx.mul(&mut bx, &ax, &sx, self.ctx.l, self.ctx.k);
        self.ctx.sub2_and_equal(&ex, &mut bx, self.ctx.l, self.ctx.k);
        
        Key{
            k0: ax,
            k1: bx,
        }
    }

    pub fn add_left_rot_keys(&self, keys: &mut Keychain) -> Keychain {
        let secret = keys.secret.clone();

        let left_rot = keys.left_rot.get_or_insert_with(HashMap::new);

        for i in 0..self.ctx.log_nh {
            let idx = 1 << i;

            if !left_rot.contains_key(&idx) {
                let new_key = self.left_rot_key(secret.clone(), idx);
                left_rot.insert(idx, new_key);
            }
        }
        keys.clone()
    }

    pub fn add_right_rot_keys(&self, keys: &mut Keychain) -> Keychain {
        let secret = keys.secret.clone();

        let left_rot = keys.left_rot.get_or_insert_with(HashMap::new);

        for i in 0..self.ctx.log_nh {
            let idx = self.ctx.n_h as usize - (1 << i);

            if !left_rot.contains_key(&idx) {
                let new_key = self.left_rot_key(secret.clone(), idx);
                left_rot.insert(idx, new_key);
            }
        }
        keys.clone()
    }
    
    pub fn add_boot_key(&mut self, keys: &mut Keychain, log_slots: usize, log_p: usize) -> Keychain {
        self.ctx.bootstrapping(log_slots, log_p);
        
        self.add_conj_key(keys);
        self.add_left_rot_keys(keys);

        let logk = log_slots / 2;
        let k = 1 << logk;
        let m = 1 << (log_slots - logk);

        let mut ks: HashMap<usize, Key> = keys.clone().left_rot.unwrap_or(HashMap::new());

        for idx in 1..k {
            if keys.left_rot.as_ref().map_or(true, |r| !r.contains_key(&idx)) {
                ks.insert(idx, self.left_rot_key(keys.secret.clone(), idx));
            }
        }

        for i in 1..m as usize {
            let idx = i * k;
            if keys.left_rot.as_ref().map_or(true, |r| !r.contains_key(&idx)) {
                ks.insert(idx, self.left_rot_key(keys.secret.clone(), idx));
            }
        }
        
        keys.left_rot = Some(ks);

        info!( "Boot keys: {:?}", keys.left_rot.as_ref().unwrap().keys());
        keys.clone()
    }
}