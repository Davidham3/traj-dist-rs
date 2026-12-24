use crate::{
    distance::{euclidean::euclidean_distance, spherical::great_circle_distance},
    err::TrajDistError,
    traits::AsCoord,
};

/// Enum representing the type of distance to use for trajectory calculations
///
/// Selects how trajectory algorithms measure distance between points.
/// This does not identify a coordinate reference system (CRS): callers
/// provide coordinates in the expected order and units and reproject them
/// before calling if needed.
///
/// ## Examples
///
/// ```rust
/// use traj_dist_rs::distance::distance_type::DistanceType;
/// use std::str::FromStr;
///
/// let euclidean = DistanceType::Euclidean;
/// let spherical = DistanceType::Spherical;
///
/// // Parse from string (exact lowercase names)
/// let parsed = DistanceType::from_str("euclidean").unwrap();
/// assert_eq!(parsed, DistanceType::Euclidean);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceType {
    /// Euclidean distance (2D Cartesian space)
    ///
    /// Uses standard Euclidean distance formula: √[(x₂-x₁)² + (y₂-y₁)²]
    /// Uses planar coordinates and returns point distances in the input units.
    Euclidean,
    /// Spherical distance (Great circle distance on Earth)
    ///
    /// Takes `[longitude, latitude]` in degrees and returns point distances
    /// in metres using Haversine and a fixed radius of 6,378,137 m. This is
    /// a spherical model, not an ellipsoidal geodesic.
    Spherical,
}

impl DistanceType {
    pub fn distance<C: AsCoord, D: AsCoord>(&self, p1: &C, p2: &D) -> f64 {
        match self {
            DistanceType::Euclidean => euclidean_distance(p1, p2),
            DistanceType::Spherical => great_circle_distance(p1, p2),
        }
    }
}

impl std::fmt::Display for DistanceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DistanceType::Euclidean => "euclidean",
            DistanceType::Spherical => "spherical",
        })
    }
}

impl std::str::FromStr for DistanceType {
    type Err = TrajDistError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "euclidean" => Ok(DistanceType::Euclidean),
            "spherical" => Ok(DistanceType::Spherical),
            _ => Err(TrajDistError::InvalidParams(format!(
                "invalid distance type '{s}': expected 'euclidean' or 'spherical'"
            ))),
        }
    }
}
