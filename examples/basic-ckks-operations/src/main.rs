use log::info;
use basic_ckks_operations::example_bootstrapping::example_bootstrapping;
use basic_ckks_operations::example_conjugate::example_conjugate;
use basic_ckks_operations::example_mult::example_mult;
use basic_ckks_operations::example_rotation::example_rotation;
use basic_ckks_operations::example_sub::example_sub;
use basic_ckks_operations::example_sum::example_sum;

fn main() {

    unsafe {
        std::env::set_var("RUST_LOG", "info");
        env_logger::init();
    }
    
    // example_bootstrapping();
    info!("Starting basic ckks operations...");
    info!("\n------ Rotations -------\n");
    example_rotation();
    info!("\n------ Conjugate -------\n");
    example_conjugate();
    info!("\n------ Sum -------\n");
    example_sum();
    info!("\n------ Sub -------\n");
    example_sub();
    info!("\n------ Multiplication -------\n");
    example_mult();
    // example_conjugate()
}