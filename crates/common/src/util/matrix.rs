pub fn dimensions(matrix: &Vec<Vec<u64>>) -> (usize, usize) {
    let rows = matrix.len();
    let cols = if rows > 0 { matrix[0].len() } else { 0 };
    (rows, cols)
}
