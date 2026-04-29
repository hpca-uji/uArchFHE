#[derive(Debug)]
pub struct Errors {
    pub mean: f64,
    pub absolute: f64,
    pub max: f64,
    pub min: f64,
}

impl Errors {
    pub fn calculate<T, F>(original: &[T], reconstructed: &[T], calc_distance: F) -> Self
    where
        F: Fn(&T, &T) -> f64
    {
        let n = original.len();

        if n == 0 {
            return Errors { mean: 0.0, absolute: 0.0, max: 0.0, min: 0.0 };
        }

        let mut absolute_error = 0.0;
        let mut max_error = 0.0f64;
        let mut min_error = f64::MAX;

        for (o, r) in original.iter().zip(reconstructed.iter()) {
            let error = calc_distance(o, r).abs();

            absolute_error += error;
            if error > max_error {
                max_error = error;
            }
            if error < min_error {
                min_error = error;
            }
        }

        Errors {
            mean: absolute_error / n as f64,
            absolute: absolute_error,
            max: max_error,
            min: min_error,
        }
    }
}