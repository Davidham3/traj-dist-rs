/// Step one representable value from a finite input, on Rust 1.85.
pub fn adjacent(x: f64, upward: bool) -> f64 {
    assert!(x.is_finite());
    if x == 0.0 {
        let least = f64::from_bits(1);
        return if upward { least } else { -least };
    }
    let bits = x.to_bits();
    f64::from_bits(if x.is_sign_positive() == upward {
        bits + 1
    } else {
        bits - 1
    })
}
