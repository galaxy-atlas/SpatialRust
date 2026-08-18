//! CPU-only browser bindings for NDT and GICP point-cloud registration.

use js_sys::Function;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use spatialrust_core::{PointCloud, PointCloudBuilder, SpatialError};
use spatialrust_math::{Isometry3, Quat, Vec3};
use spatialrust_registration::{
    GicpConfig, GicpRegistration, NdtConfig, NdtRegistration, RegistrationProgress,
    RegistrationResult,
};
use wasm_bindgen::prelude::*;

/// Runs CPU NDT registration from interleaved XYZ point arrays.
///
/// `source_xyz` and `target_xyz` must contain finite `x, y, z` triples. `config_json` is a JSON
/// object whose optional camelCase fields mirror `NdtConfig`: `maxIterations`, `resolution`,
/// `epsilon`, `minPointsPerVoxel`, `transformationEpsilon`, `fitnessEpsilon`,
/// `minCorrespondences`, and `initialTransform`. The result is JSON containing a row-major 4x4
/// `transform.matrix`, a `[x, y, z, w]` quaternion, translation, fitness, iteration count, and
/// convergence flag. When provided, `progress_callback` receives one JSON progress event after
/// every completed optimizer iteration.
#[wasm_bindgen(js_name = registerNdt)]
pub fn register_ndt(
    source_xyz: &[f32],
    target_xyz: &[f32],
    config_json: &str,
    progress_callback: Option<Function>,
) -> Result<String, JsValue> {
    let config = parse_config::<NdtOptions>(config_json)?.into_config()?;
    run_ndt(source_xyz, target_xyz, config, progress_callback.as_ref()).and_then(serialize_result)
}

/// Runs CPU GICP registration from interleaved XYZ point arrays.
///
/// `source_xyz` and `target_xyz` must contain finite `x, y, z` triples. `config_json` is a JSON
/// object whose optional camelCase fields mirror `GicpConfig`: `maxIterations`,
/// `maxCorrespondenceDistance`, `kNeighbors`, `epsilon`, `transformationEpsilon`,
/// `fitnessEpsilon`, `minCorrespondences`, and `initialTransform`. GPU covariance options are
/// intentionally unavailable from this binding. When provided, `progress_callback` receives one
/// JSON progress event after every completed optimizer iteration.
#[wasm_bindgen(js_name = registerGicp)]
pub fn register_gicp(
    source_xyz: &[f32],
    target_xyz: &[f32],
    config_json: &str,
    progress_callback: Option<Function>,
) -> Result<String, JsValue> {
    let config = parse_config::<GicpOptions>(config_json)?.into_config()?;
    run_gicp(source_xyz, target_xyz, config, progress_callback.as_ref()).and_then(serialize_result)
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
struct NdtOptions {
    max_iterations: Option<usize>,
    resolution: Option<f32>,
    epsilon: Option<f64>,
    min_points_per_voxel: Option<usize>,
    transformation_epsilon: Option<f64>,
    fitness_epsilon: Option<f64>,
    min_correspondences: Option<usize>,
    initial_transform: Option<TransformInput>,
}

impl NdtOptions {
    fn into_config(self) -> Result<NdtConfig, JsValue> {
        let mut config = NdtConfig::default();
        set_option(&mut config.max_iterations, self.max_iterations);
        set_option(&mut config.resolution, self.resolution);
        set_option(&mut config.epsilon, self.epsilon);
        set_option(&mut config.min_points_per_voxel, self.min_points_per_voxel);
        set_option(&mut config.transformation_epsilon, self.transformation_epsilon);
        set_option(&mut config.fitness_epsilon, self.fitness_epsilon);
        set_option(&mut config.min_correspondences, self.min_correspondences);
        if let Some(transform) = self.initial_transform {
            config.initial_guess = transform.into_isometry()?;
        }
        validate_ndt_config(config)?;
        Ok(config)
    }
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
struct GicpOptions {
    max_iterations: Option<usize>,
    max_correspondence_distance: Option<f32>,
    k_neighbors: Option<usize>,
    epsilon: Option<f64>,
    transformation_epsilon: Option<f64>,
    fitness_epsilon: Option<f64>,
    min_correspondences: Option<usize>,
    initial_transform: Option<TransformInput>,
}

impl GicpOptions {
    fn into_config(self) -> Result<GicpConfig, JsValue> {
        let mut config = GicpConfig::default();
        set_option(&mut config.max_iterations, self.max_iterations);
        set_option(&mut config.max_correspondence_distance, self.max_correspondence_distance);
        set_option(&mut config.k_neighbors, self.k_neighbors);
        set_option(&mut config.epsilon, self.epsilon);
        set_option(&mut config.transformation_epsilon, self.transformation_epsilon);
        set_option(&mut config.fitness_epsilon, self.fitness_epsilon);
        set_option(&mut config.min_correspondences, self.min_correspondences);
        if let Some(transform) = self.initial_transform {
            config.initial_guess = transform.into_isometry()?;
        }
        validate_gicp_config(config)?;
        Ok(config)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TransformInput {
    rotation: [f32; 4],
    translation: [f32; 3],
}

impl TransformInput {
    fn into_isometry(self) -> Result<Isometry3<f32>, JsValue> {
        if !self.rotation.iter().chain(self.translation.iter()).all(|value| value.is_finite()) {
            return Err(js_error("initialTransform must contain only finite values"));
        }
        let squared_length = self.rotation.iter().map(|value| value * value).sum::<f32>();
        if squared_length <= f32::EPSILON {
            return Err(js_error("initialTransform.rotation must not be a zero quaternion"));
        }
        Ok(Isometry3::new(
            Quat::new(self.rotation[0], self.rotation[1], self.rotation[2], self.rotation[3])
                .normalize(),
            Vec3::new(self.translation[0], self.translation[1], self.translation[2]),
        ))
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RegistrationOutput {
    transform: TransformOutput,
    fitness: f64,
    iterations: usize,
    converged: bool,
}

impl From<RegistrationResult> for RegistrationOutput {
    fn from(result: RegistrationResult) -> Self {
        Self {
            transform: transform_output(result.transform),
            fitness: result.fitness,
            iterations: result.iterations,
            converged: result.converged,
        }
    }
}

#[derive(Serialize)]
struct TransformOutput {
    matrix: [[f32; 4]; 4],
    rotation: [f32; 4],
    translation: [f32; 3],
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RegistrationProgressOutput {
    stage: &'static str,
    transform: TransformOutput,
    fitness: f64,
    iterations: usize,
    max_iterations: usize,
    converged: bool,
}

fn run_ndt(
    source_xyz: &[f32],
    target_xyz: &[f32],
    config: NdtConfig,
    progress_callback: Option<&Function>,
) -> Result<RegistrationResult, JsValue> {
    let source = point_cloud_from_xyz(source_xyz, "source")?;
    let target = point_cloud_from_xyz(target_xyz, "target")?;
    run_with_progress(progress_callback, "ndt", |progress| {
        NdtRegistration::new(config).align_with_progress(&source, &target, progress)
    })
}

fn run_gicp(
    source_xyz: &[f32],
    target_xyz: &[f32],
    config: GicpConfig,
    progress_callback: Option<&Function>,
) -> Result<RegistrationResult, JsValue> {
    let source = point_cloud_from_xyz(source_xyz, "source")?;
    let target = point_cloud_from_xyz(target_xyz, "target")?;
    run_with_progress(progress_callback, "gicp", |progress| {
        GicpRegistration::new(config).align_with_progress(&source, &target, progress)
    })
}

fn run_with_progress<F>(
    progress_callback: Option<&Function>,
    stage: &'static str,
    run: F,
) -> Result<RegistrationResult, JsValue>
where
    F: FnOnce(
        &mut dyn FnMut(RegistrationProgress) -> Result<(), SpatialError>,
    ) -> Result<RegistrationResult, SpatialError>,
{
    let mut callback_error = None;
    let mut progress = |event| match emit_progress(progress_callback, stage, event) {
        Ok(()) => Ok(()),
        Err(error) => {
            callback_error = Some(error);
            Err(SpatialError::InvalidArgument("registration progress callback failed".to_owned()))
        }
    };
    let result = run(&mut progress);
    if let Some(error) = callback_error {
        return Err(error);
    }
    result.map_err(js_error)
}

fn emit_progress(
    progress_callback: Option<&Function>,
    stage: &'static str,
    event: RegistrationProgress,
) -> Result<(), JsValue> {
    let Some(callback) = progress_callback else {
        return Ok(());
    };
    let event_json = serde_json::to_string(&RegistrationProgressOutput {
        stage,
        transform: transform_output(event.transform),
        fitness: event.fitness,
        iterations: event.iterations,
        max_iterations: event.max_iterations,
        converged: event.converged,
    })
    .map_err(js_error)?;
    callback.call1(&JsValue::NULL, &JsValue::from_str(&event_json))?;
    Ok(())
}

fn transform_output(transform: Isometry3<f32>) -> TransformOutput {
    let rotation = transform.rotation();
    let translation = transform.translation();
    TransformOutput {
        matrix: transform.to_mat4().m,
        rotation: [rotation.x, rotation.y, rotation.z, rotation.w],
        translation: [translation.x, translation.y, translation.z],
    }
}

fn point_cloud_from_xyz(xyz: &[f32], label: &str) -> Result<PointCloud, JsValue> {
    if xyz.is_empty() {
        return Err(js_error(format!("{label} point array must not be empty")));
    }
    if xyz.len() % 3 != 0 {
        return Err(js_error(format!(
            "{label} point array length must be a multiple of 3, got {}",
            xyz.len()
        )));
    }
    if !xyz.iter().all(|value| value.is_finite()) {
        return Err(js_error(format!("{label} point array must contain only finite values")));
    }

    let mut builder = PointCloudBuilder::xyz();
    for point in xyz.chunks_exact(3) {
        builder.push_point([point[0], point[1], point[2]]).map_err(js_error)?;
    }
    builder.build().map_err(js_error)
}

fn parse_config<T>(config_json: &str) -> Result<T, JsValue>
where
    T: Default + DeserializeOwned,
{
    if config_json.trim().is_empty() {
        return Ok(T::default());
    }
    serde_json::from_str(config_json)
        .map_err(|error| js_error(format!("invalid config JSON: {error}")))
}

fn set_option<T>(target: &mut T, option: Option<T>) {
    if let Some(value) = option {
        *target = value;
    }
}

fn validate_ndt_config(config: NdtConfig) -> Result<(), JsValue> {
    if !config.resolution.is_finite() || config.resolution <= 0.0 {
        return Err(js_error("resolution must be finite and greater than zero"));
    }
    validate_common_config(
        config.epsilon,
        config.transformation_epsilon,
        config.fitness_epsilon,
        config.min_correspondences,
    )
}

fn validate_gicp_config(config: GicpConfig) -> Result<(), JsValue> {
    if !config.max_correspondence_distance.is_finite() || config.max_correspondence_distance <= 0.0
    {
        return Err(js_error("maxCorrespondenceDistance must be finite and greater than zero"));
    }
    if config.k_neighbors < 3 {
        return Err(js_error("kNeighbors must be at least 3"));
    }
    validate_common_config(
        config.epsilon,
        config.transformation_epsilon,
        config.fitness_epsilon,
        config.min_correspondences,
    )
}

fn validate_common_config(
    epsilon: f64,
    transformation_epsilon: f64,
    fitness_epsilon: f64,
    min_correspondences: usize,
) -> Result<(), JsValue> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(js_error("epsilon must be finite and greater than zero"));
    }
    if !transformation_epsilon.is_finite() || transformation_epsilon <= 0.0 {
        return Err(js_error("transformationEpsilon must be finite and greater than zero"));
    }
    if !fitness_epsilon.is_finite() || fitness_epsilon <= 0.0 {
        return Err(js_error("fitnessEpsilon must be finite and greater than zero"));
    }
    if min_correspondences == 0 {
        return Err(js_error("minCorrespondences must be greater than zero"));
    }
    Ok(())
}

fn serialize_result(result: RegistrationResult) -> Result<String, JsValue> {
    serde_json::to_string(&RegistrationOutput::from(result)).map_err(js_error)
}

fn js_error(error: impl core::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

#[cfg(test)]
mod tests {
    use super::{parse_config, point_cloud_from_xyz, GicpOptions, NdtOptions};

    #[test]
    fn builds_xyz_cloud_from_interleaved_positions() {
        let cloud = point_cloud_from_xyz(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "source").unwrap();
        assert_eq!(cloud.len(), 2);
    }

    #[test]
    fn configuration_defaults_and_camel_case_fields_are_supported() {
        let ndt = parse_config::<NdtOptions>("").unwrap().into_config().unwrap();
        assert_eq!(ndt.max_iterations, 35);

        let gicp =
            parse_config::<GicpOptions>(r#"{"kNeighbors": 12}"#).unwrap().into_config().unwrap();
        assert_eq!(gicp.k_neighbors, 12);
    }
}
