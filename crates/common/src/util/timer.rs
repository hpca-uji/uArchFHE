use std::time::Instant;
use log::info;

pub fn timer<F, R>(message: &str, enabled: bool, f: F) -> R
where
    F: FnOnce() -> R,
{
    let start = Instant::now();
    let result = f();
    let duration = start.elapsed();
    if enabled {
        info!("{}: {:?}", message, duration);    
    }
    result
}