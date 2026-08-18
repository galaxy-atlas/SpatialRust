use spatialrust_core::{PointCloud, SpatialResult};
use spatialrust_math::Isometry3;

/// Common trait for point cloud registration algorithms.
pub trait PointCloudRegistration {
    /// Human-readable registration algorithm name.
    fn name(&self) -> &'static str;

    /// Aligns `source` to `target` and returns the estimated transform.
    fn align(&self, source: &PointCloud, target: &PointCloud) -> SpatialResult<RegistrationResult>;
}

/// Result of a registration run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegistrationResult {
    /// Estimated transform mapping source into target frame.
    pub transform: Isometry3<f32>,
    /// Mean squared correspondence error at convergence.
    pub fitness: f64,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Whether a convergence criterion was met.
    pub converged: bool,
}

/// State emitted after one registration optimizer iteration.
///
/// The transform maps the source frame into the target frame. A progress callback may return an
/// error to stop registration, for example when a caller requests cancellation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegistrationProgress {
    /// Current transform mapping source into target frame.
    pub transform: Isometry3<f32>,
    /// Current mean squared objective value.
    pub fitness: f64,
    /// Number of completed optimizer iterations.
    pub iterations: usize,
    /// Configured maximum number of optimizer iterations.
    pub max_iterations: usize,
    /// Whether the algorithm has reached one of its convergence criteria.
    pub converged: bool,
}
