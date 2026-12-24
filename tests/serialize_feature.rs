use traj_dist_rs::DpResult;

#[cfg(feature = "serialize")]
#[test]
fn dp_result_bincode_roundtrip_works() {
    let original = DpResult::with_matrix(1.5, vec![0.0, 1.5]);
    let config = bincode::config::standard();
    let bytes = bincode::encode_to_vec(&original, config).unwrap();
    let (decoded, consumed): (DpResult, usize) =
        bincode::decode_from_slice(&bytes, config).unwrap();
    assert_eq!(decoded, original);
    assert_eq!(consumed, bytes.len());
}

#[cfg(not(feature = "serialize"))]
#[test]
fn dp_result_value_works_without_serialize() {
    let result = DpResult::with_matrix(1.5, vec![0.0, 1.5]);
    assert_eq!(result.distance, 1.5);
    assert_eq!(result.matrix.as_deref(), Some(&[0.0, 1.5][..]));
}
