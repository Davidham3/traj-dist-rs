//! Errors returned by checked distance operations.

// Copyright 2024 All authors of TrajDL
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/// Location of an invalid trajectory in the caller's inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrajectoryLocation {
    FirstInput,
    SecondInput,
    Collection { index: usize },
    CdistFirst { index: usize },
    CdistSecond { index: usize },
}

/// Validation issue within one trajectory. Indices are zero-based.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrajectoryIssue {
    Empty,
    TooFewPoints { required: usize, actual: usize },
    NonFiniteCoordinate { index: usize, value: f64 },
    LatitudeOutOfRange { index: usize, value: f64 },
    LongitudeOutOfRange { index: usize, value: f64 },
}

/// Which input side of a row failed, or whether the failure applies to the pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RowwiseSide {
    /// The first trajectory in the row.
    First,
    /// The second trajectory in the row.
    Second,
    /// The pair, when the failure cannot be attributed to one trajectory.
    Pair,
}

/// Error returned by trajectory distance operations.
#[derive(Debug)]
#[non_exhaustive]
pub enum TrajDistError {
    InvalidParams(String),
    DataConversionError(String),
    InvalidTrajectory {
        location: TrajectoryLocation,
        issue: TrajectoryIssue,
    },
    InvalidMatrix(String),
    InvalidMatrixCell {
        index: usize,
        value: f64,
    },
    NonFiniteResult(f64),
    UncertainFrechetDecision,
    /// A failure associated with a specific row (zero-based).
    RowwiseFailure {
        row: usize,
        side: RowwiseSide,
        source: Box<TrajDistError>,
    },
}

impl std::fmt::Display for TrajDistError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidParams(message) => write!(f, "Invalid parameters: {message}"),
            Self::DataConversionError(message) => write!(f, "Data conversion error: {message}"),
            Self::InvalidTrajectory { location, issue } => {
                write!(f, "Invalid trajectory at {location:?}: {issue:?}")
            }
            Self::InvalidMatrix(message) => write!(f, "Invalid matrix: {message}"),
            Self::InvalidMatrixCell { index, value } => {
                write!(f, "Invalid matrix or gap cell at flat index {index}: {value}")
            }
            Self::NonFiniteResult(value) => write!(f, "Non-finite distance result: {value}"),
            Self::UncertainFrechetDecision => f.write_str(
                "Continuous Fréchet threshold decision could not be resolved at this numerical scale",
            ),
            Self::RowwiseFailure { row, side, source } => {
                write!(f, "Rowwise failure at row {row} ({side:?}): {source}")
            }
        }
    }
}

impl std::error::Error for TrajDistError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // Erase the concrete type after dereferencing the box, so callers
            // can downcast the dynamic source directly to TrajDistError.
            Self::RowwiseFailure { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}
