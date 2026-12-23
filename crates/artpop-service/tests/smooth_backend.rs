//! CPU, GPU and auto backends for smooth light and model grids.

mod common;

use common::{Env, id, seed};
use serde_json::{Value, json};

const W: usize = 150;
const H: usize = 131;

#[cfg(feature = "gpu")]
fn image(e: &Env, artifact: &str) -> Vec<f64> {
    let p = e.path(&format!("{}.fits", &artifact[7..23]));
    e.ok("artifact.export", json!({ "artifact_id": artifact, "destination": p, "format": "fits", "overwrite": true }));
    artpop_io::fits::read_image(std::path::Path::new(&p), None, None).unwrap().image.data
}

/// An unresolved galaxy with one smooth component.
fn source(e: &Env, model: Value, dust: Option<&str>) -> String {
    let iso = e.fixture_isochrone();
    let mut req = json!({
        "population": {
            "isochrone": { "artifact_id": iso },
            "normalization": { "kind": "total_mag", "band": "LSST_i", "value": 15.0 },
            "distance": { "value": 16.5, "unit": "Mpc" },
            "resolved": false
        },
        "spatial_model": model,
        "geometry": { "width": W, "height": H, "pixel_scale_arcsec": 0.2 },
        "offset_pixels": [3.3, -7.6],
        "smooth_light": true,
    });
    if let Some(map) = dust {
        req["dust"] = json!({ "map": { "artifact_id": map }, "extinction_law": { "kind": "ccm89" } });
    }
    id(&e.ok("source.build", req), "source_artifact_id")
}

fn disk(inclination: f64) -> Value {
    json!({
        "kind": "disk",
        "scale_radius": { "value": 3.0, "unit": "arcsec" },
        "scale_height": { "value": 0.4, "unit": "arcsec" },
        "inclination_deg": inclination,
        "position_angle": { "value": 25.0, "unit": "deg" }
    })
}

#[cfg(not(feature = "gpu"))]
#[test]
fn gpu_requests_fail_cleanly_without_the_feature() {
    let e = Env::new("smooth-backend-nofeature");
    let src = source(&e, disk(60.0), None);
    let requests = [
        ("image.smooth", "backend", json!({ "source": src, "bandpass": "LSST_i" })),
        ("observe.ideal", "smooth_backend", json!({ "source": src, "bandpass": "LSST_i" })),
        (
            "simulate",
            "smooth_backend",
            json!({ "source_artifact_id": src, "observations": [{ "bandpass": "LSST_i" }], "render": { "kind": "ideal" }, "execution": seed("0000000000000b01") }),
        ),
        ("spatial.grid-build", "backend", json!({ "width": 5, "height": 5, "model": { "kind": "constant", "amplitude": 1.0 } })),
    ];
    for (op, field, mut req) in requests {
        req[field] = json!("gpu");
        assert_eq!(e.err(op, req.clone())["path"], format!("/{field}"), "{op}");
        req["schema_version"] = json!("1");
        for check in ["system.validate", "system.estimate"] {
            assert_eq!(e.err(check, json!({ "operation": op, "request": req }))["path"], format!("/request/{field}"), "{check} {op}");
        }
    }
}

/// A rejected backend stops a simulation before it stores its population and source.
#[cfg(not(feature = "gpu"))]
#[test]
fn rejected_backend_leaves_the_store_unchanged() {
    let e = Env::new("smooth-backend-side-effects");
    let iso = e.fixture_isochrone();
    let mut req = json!({
        "population": {
            "isochrone": { "artifact_id": iso },
            "normalization": { "kind": "total_mag", "band": "LSST_i", "value": 15.0 },
            "distance": { "value": 16.5, "unit": "Mpc" },
            "resolved": false
        },
        "source": { "spatial_model": disk(60.0), "geometry": { "width": W, "height": H, "pixel_scale_arcsec": 0.2 }, "smooth_light": true },
        "observations": [{ "bandpass": "LSST_i" }],
        "render": { "kind": "ideal" },
        "outputs": { "retain": ["source"] },
        "smooth_backend": "gpu",
        "execution": seed("0000000000000b03")
    });
    let stored = || e.ok("artifact.list", json!({}))["result"].clone();
    let before = stored();
    assert_eq!(e.err("simulate", req.clone())["path"], "/smooth_backend");
    assert_eq!(stored(), before);
    // The same request is valid otherwise, and does store its source.
    req["smooth_backend"] = json!("cpu");
    e.ok("simulate", req);
    assert_ne!(stored(), before);
}

/// Grids that the GPU kernel does not implement keep the CPU's metadata and identifiers, with or without an adapter.
#[cfg(feature = "gpu")]
#[test]
fn cpu_only_grids_are_not_reported_as_gpu() {
    let e = Env::new("smooth-backend-cpu-grid");
    let constant = json!({ "kind": "constant", "amplitude": 1.0 });
    let blob = json!({ "kind": "gaussian", "x_pixel": 2, "y_pixel": 2, "amplitude": 2.0, "sigma_pixels": 1.3 });
    let sum = json!({ "kind": "sum", "terms": [constant, blob] });
    let grid = |model: &Value, backend: &str| e.ok("spatial.grid-build", json!({ "width": 4, "height": 5, "model": model, "backend": backend }));
    for model in [&constant, &blob, &sum] {
        let cpu = grid(model, "cpu");
        for backend in ["gpu", "auto"] {
            let g = grid(model, backend);
            assert_eq!(id(&g, "spatial_grid_artifact_id"), id(&cpu, "spatial_grid_artifact_id"));
            assert!(g["result"].get("backend").is_none());
        }
    }
    if artpop_core::spatial::gpu::adapter().is_ok() {
        let disk = json!({ "kind": "disk", "x_pixel": 2, "y_pixel": 2, "amplitude": 1, "scale_radius_pixels": 11, "scale_height_pixels": 2, "inclination_deg": 80, "position_angle_rad": 0.4 });
        let mixed = grid(&json!({ "kind": "sum", "terms": [disk, constant] }), "gpu");
        assert_eq!(mixed["result"]["backend"], json!({ "kind": "mixed", "precision": "f32", "gpu_terms": 1, "cpu_terms": 1 }));
    }
}

/// `auto` leaves small frames on the CPU, with the same artifacts as `cpu`, in every build.
#[test]
fn auto_keeps_cheap_work_canonical() {
    let e = Env::new("smooth-backend-auto");
    let src = source(&e, json!({ "kind": "plummer", "scale_radius": { "value": 3.0, "unit": "arcsec" } }), None);
    let render = |backend: &str| e.ok("image.smooth", json!({ "source": src, "bandpass": "LSST_i", "backend": backend }));
    let (cpu, auto) = (render("cpu"), render("auto"));
    assert_eq!(id(&cpu, "image_artifact_id"), id(&auto, "image_artifact_id"));
    assert!(auto["warnings"].as_array().unwrap().is_empty());
    let model = json!({ "kind": "sersic", "x_pixel": 30, "y_pixel": 30, "amplitude": 1, "half_light_radius_pixels": 9, "sersic_index": 2, "ellipticity": 0.2, "position_angle_rad": 0.4 });
    let grid =
        |backend: &str| id(&e.ok("spatial.grid-build", json!({ "width": 61, "height": 61, "model": model, "backend": backend })), "spatial_grid_artifact_id");
    assert_eq!(grid("cpu"), grid("auto"));
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_renders_match_the_cpu() {
    if let Err(e) = artpop_core::spatial::gpu::adapter() {
        assert!(e.message.starts_with("No GPU adapter"), "{}", e.message);
        eprintln!("skipping: {}", e.message);
        return;
    }
    let e = Env::new("smooth-backend-gpu");
    let close = |a: &[f64], b: &[f64], what: &str| {
        let peak = a.iter().copied().fold(0.0, f64::max);
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        assert!(peak > 0.0 && worst < 1e-5 * peak, "{what}: {worst} of {peak}");
        assert!((b.iter().sum::<f64>() / a.iter().sum::<f64>() - 1.0).abs() < 1e-5, "{what}");
    };
    // Dust that varies across the frame, on a galaxy of three components of which the GPU renders two.
    let flat =
        id(&e.ok("spatial.evaluate", json!({ "model": { "kind": "constant", "amplitude": 1.0 }, "grid": { "width": W, "height": H } })), "image_artifact_id");
    let blob = json!({ "kind": "gaussian", "x_pixel": 70, "y_pixel": 60, "amplitude": 2.0, "sigma_pixels": 15 });
    let blob = id(&e.ok("spatial.evaluate", json!({ "model": blob, "grid": { "width": W, "height": H } })), "image_artifact_id");
    let map = id(
        &e.ok("dust.map-build", json!({ "av_levels": [0.0, 2.0], "light_images": [{ "artifact_id": flat }, { "artifact_id": blob }] })),
        "dust_map_artifact_id",
    );
    let bulge = json!({ "kind": "sersic", "effective_radius": { "value": 60, "unit": "pc" }, "sersic_index": 4, "ellipticity": 0.3, "position_angle": { "value": 20, "unit": "deg" } });
    let parts = [
        source(&e, disk(70.0), Some(&map)),
        source(&e, bulge, None),
        source(&e, json!({ "kind": "plummer", "scale_radius": { "value": 3.0, "unit": "arcsec" } }), None),
    ];
    let src = id(&e.ok("source.compose", json!({ "sources": parts.iter().map(|p| json!({ "artifact_id": p })).collect::<Vec<_>>() })), "source_artifact_id");
    let render = |backend: &str| e.ok("image.smooth", json!({ "source": src, "bandpass": "LSST_i", "backend": backend }));
    let (cpu, gpu) = (render("cpu"), render("gpu"));
    let (ic, ig) = (id(&cpu, "image_artifact_id"), id(&gpu, "image_artifact_id"));
    assert_ne!(ic, ig, "the backend is part of the artifact");
    close(&image(&e, &ic), &image(&e, &ig), "image.smooth");
    let parts = |v: &Value| v["result"]["smooth_components"].as_array().unwrap().clone();
    let on_gpu: Vec<bool> = parts(&gpu).iter().map(|c| c["backend"] == json!({ "kind": "gpu", "precision": "f32" })).collect();
    assert_eq!(on_gpu, [true, true, false]);
    for (c, g) in parts(&cpu).iter().zip(parts(&gpu)) {
        assert!(c.get("backend").is_none());
        let flux = |v: &Value| v["captured_in_frame"].as_f64().unwrap();
        assert!((flux(&g) / flux(c) - 1.0).abs() < 1e-5);
    }
    // Several bands share the device from parallel workers, and repeated renders are identical.
    let simulate = |backend: &str| {
        e.ok(
            "simulate",
            json!({
                "source_artifact_id": src,
                "observations": [{ "bandpass": "LSST_g" }, { "bandpass": "LSST_r" }, { "bandpass": "LSST_i" }],
                "render": { "kind": "ideal" },
                "outputs": { "retain": ["observations"] },
                "smooth_backend": backend,
                "execution": seed("0000000000000b02")
            }),
        )
    };
    let (c, g, again) = (simulate("cpu"), simulate("gpu"), simulate("gpu"));
    for band in 0..3 {
        let key = |v: &Value| v["result"]["stages"]["observations"][band]["observation_artifact_id"].as_str().unwrap().to_string();
        assert_eq!(key(&g), key(&again));
        close(&image(&e, &key(&c)), &image(&e, &key(&g)), "simulate");
    }
    let model = json!({ "kind": "disk", "x_pixel": 60, "y_pixel": 41, "amplitude": 1, "scale_radius_pixels": 11, "scale_height_pixels": 2, "inclination_deg": 80, "position_angle_rad": 0.4 });
    let grid = |backend: &str| e.ok("spatial.grid-build", json!({ "width": 121, "height": 83, "model": model, "backend": backend }));
    let (c, g) = (grid("cpu"), grid("gpu"));
    assert_eq!(g["result"]["backend"]["kind"], "gpu");
    assert!((g["result"]["total_weight"].as_f64().unwrap() / c["result"]["total_weight"].as_f64().unwrap() - 1.0).abs() < 1e-5);
}
