use std::str::FromStr;

use traj_dist_rs::{DistanceType, TrajDistError};

#[test]
fn parses_only_canonical_lowercase_names() {
    assert_eq!(
        DistanceType::from_str("euclidean").unwrap(),
        DistanceType::Euclidean
    );
    assert_eq!(
        DistanceType::from_str("spherical").unwrap(),
        DistanceType::Spherical
    );

    for bad in [
        "Euclidean",
        "SPHERICAL",
        " euclidean",
        "euclidean ",
        "",
        "manhattan",
    ] {
        let err = DistanceType::from_str(bad).unwrap_err();
        assert!(
            matches!(err, TrajDistError::InvalidParams(_)),
            "{bad:?} produced unexpected error {err:?}"
        );
        let message = err.to_string();
        assert!(
            message.contains(bad) && message.contains("euclidean") && message.contains("spherical"),
            "{bad:?} error message was not informative: {message}"
        );
    }
}

#[test]
fn display_uses_canonical_lowercase_names() {
    assert_eq!(DistanceType::Euclidean.to_string(), "euclidean");
    assert_eq!(DistanceType::Spherical.to_string(), "spherical");
}
