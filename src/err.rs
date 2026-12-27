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

/// Error returned by trajectory distance operations.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TrajDistError {
    #[error("Invalid parameters: {0}")]
    InvalidParams(String),
    #[error("Data conversion error: {0}")]
    DataConversionError(String),
    #[error("Invalid trajectory at {location:?}: {issue:?}")]
    InvalidTrajectory {
        location: TrajectoryLocation,
        issue: TrajectoryIssue,
    },
    #[error("Invalid matrix: {0}")]
    InvalidMatrix(String),
    #[error("Invalid matrix or gap cell at flat index {index}: {value}")]
    InvalidMatrixCell { index: usize, value: f64 },
    #[error("Non-finite distance result: {0}")]
    NonFiniteResult(f64),
    #[error("Continuous Fréchet threshold decision could not be resolved at this numerical scale")]
    UncertainFrechetDecision,
}
