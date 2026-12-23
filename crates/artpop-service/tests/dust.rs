//! Per-pixel extinction distributions: `dust.map-build` and `source.build` with `dust`.

mod common;

use common::{Env, id, seed};
use serde_json::{Value, json};

const W: usize = 81;
const H: usize = 61;
const RATIO_I: f64 = 0.5;
const AV: f64 = 2.0;

fn plane(e: &Env, amplitude: f64) -> String {
    let r = e.ok("spatial.evaluate", json!({ "model": { "kind": "constant", "amplitude": amplitude }, "grid": { "width": W, "height": H } }));
    id(&r, "image_artifact_id")
}

fn dust_map(e: &Env, clear: f64, dusty: f64) -> String {
    let r = e.ok("dust.map-build", json!({ "av_levels": [0.0, AV], "light_images": [{ "artifact_id": plane(e, clear) }, { "artifact_id": plane(e, dusty) }] }));
    id(&r, "dust_map_artifact_id")
}

fn population(e: &Env) -> String {
    let iso = e.fixture_isochrone();
    id(
        &e.ok(
            "population.build",
            json!({ "isochrone": { "artifact_id": iso }, "normalization": { "kind": "current_mass", "value": 1e5 }, "distance": { "value": 4, "unit": "Mpc" }, "mag_limit": { "magnitude": 26.5, "band": "LSST_i" }, "execution": seed("0000000000000d01") }),
        ),
        "population_artifact_id",
    )
}

fn source(e: &Env, pop: &str, dust: Option<&str>) -> String {
    let mut req = json!({
        "population": { "artifact_id": pop },
        "spatial_model": { "kind": "sersic", "effective_radius": { "value": 40, "unit": "pc" }, "sersic_index": 1.0, "ellipticity": 0.2, "position_angle": { "value": 20, "unit": "deg" } },
        "geometry": { "width": W, "height": H, "pixel_scale_arcsec": 0.2 },
        "outside": "drop",
        "execution": seed("0000000000000d02"),
    });
    if let Some(m) = dust {
        req["dust"] = json!({ "map": { "artifact_id": m }, "extinction_law": { "kind": "ratios", "a_band_over_a_v": { "LSST_i": RATIO_I } } });
    }
    id(&e.ok("source.build", req), "source_artifact_id")
}

fn star_sum(e: &Env, sid: &str, selection: Option<Value>) -> f64 {
    let mut req = json!({ "source": { "artifact_id": sid }, "weights": { "kind": "magnitude_flux", "band": "LSST_i", "zpt": 27 } });
    if let Some(s) = selection {
        req["selection"] = s;
    }
    e.ok("image.histogram", req)["result"]["sum"].as_f64().unwrap()
}

fn smooth_captured(e: &Env, sid: &str) -> f64 {
    let r = e.ok("image.smooth", json!({ "source": { "artifact_id": sid }, "bandpass": "LSST_i" }));
    r["result"]["smooth_components"][0]["captured_in_frame"].as_f64().unwrap()
}

fn mags(e: &Env, sid: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut page = json!({ "limit": 1000 });
    loop {
        let q = e.ok("source.query", json!({ "artifact_id": sid, "columns": ["LSST_i"], "page": page }));
        out.extend(q["result"]["rows"].as_array().unwrap().iter().map(|r| r[0].as_f64().unwrap()));
        match q["result"]["next_cursor"].as_str() {
            Some(c) => page = json!({ "limit": 1000, "cursor": c }),
            None => return out,
        }
    }
}

#[test]
fn uniform_dust_dims_stars_and_smooth_light_alike() {
    let e = Env::new("dust-uniform");
    let pop = population(&e);
    let clear = source(&e, &pop, None);
    let dusty = source(&e, &pop, Some(&dust_map(&e, 0.0, 1.0)));
    let t = 10f64.powf(-0.4 * AV * RATIO_I);
    let rs = star_sum(&e, &dusty, None) / star_sum(&e, &clear, None);
    assert!((rs - t).abs() < 1e-9, "stars {rs} vs {t}");
    let rm = smooth_captured(&e, &dusty) / smooth_captured(&e, &clear);
    assert!((rm - t).abs() < 1e-9, "smooth {rm} vs {t}");
    let (a, b) = (mags(&e, &clear), mags(&e, &dusty));
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(&b).all(|(x, y)| (y - x - AV * RATIO_I).abs() < 1e-9));
}

#[test]
fn mixed_dust_draws_per_star_and_matches_mean_transmission() {
    let e = Env::new("dust-mixed");
    let pop = population(&e);
    let clear = source(&e, &pop, None);
    let map = dust_map(&e, 1.0, 1.0);
    let dusty = source(&e, &pop, Some(&map));
    // 128/255 of the light is clear, 127/255 behind A_V = 2.
    let t = (128.0 + 127.0 * 10f64.powf(-0.4 * AV * RATIO_I)) / 255.0;
    let rm = smooth_captured(&e, &dusty) / smooth_captured(&e, &clear);
    assert!((rm - t).abs() < 1e-9, "smooth {rm} vs {t}");
    let (a, b) = (mags(&e, &clear), mags(&e, &dusty));
    let n = a.len() as f64;
    let dimmed = a.iter().zip(&b).filter(|(x, y)| (*y - *x - AV * RATIO_I).abs() < 1e-9).count() as f64;
    let same = a.iter().zip(&b).filter(|(x, y)| (*y - *x).abs() < 1e-12).count() as f64;
    assert_eq!(dimmed + same, n, "every star is either clear or behind the full column");
    assert!((dimmed / n - 127.0 / 255.0).abs() < 4.0 / n.sqrt(), "dimmed fraction {}", dimmed / n);
    // Streaming render and the materialized catalog draw the same level for every star.
    let streamed = star_sum(&e, &dusty, None);
    let materialized = star_sum(&e, &dusty, Some(json!({ "kind": "components", "ids": [0] })));
    assert!((streamed / materialized - 1.0).abs() < 1e-9, "{streamed} vs {materialized}");
    // Inspect reports the same mean transmission.
    let ins = e.ok("dust.inspect", json!({ "map": { "artifact_id": map }, "a_band_over_a_v": RATIO_I }));
    assert!((ins["result"]["mean_transmission_in_dusty_rows"].as_f64().unwrap() - t).abs() < 1e-12);
}

#[test]
fn dust_is_validated() {
    let e = Env::new("dust-errors");
    let pop = population(&e);
    let small = e.ok("spatial.evaluate", json!({ "model": { "kind": "constant", "amplitude": 1.0 }, "grid": { "width": 10, "height": 10 } }));
    let small = id(&small, "image_artifact_id");
    let map = id(
        &e.ok("dust.map-build", json!({ "av_levels": [0.0, 1.0], "light_images": [{ "artifact_id": small }, { "artifact_id": small }] })),
        "dust_map_artifact_id",
    );
    let mut req = json!({
        "population": { "artifact_id": pop },
        "spatial_model": { "kind": "uniform" },
        "geometry": { "width": W, "height": H },
        "dust": { "map": { "artifact_id": map }, "extinction_law": { "kind": "ccm89" } },
        "execution": seed("0000000000000d03"),
    });
    let err = e.err("source.build", req.clone());
    assert_eq!(err["code"], "SHAPE_MISMATCH", "{err}");
    req["geometry"] = json!({ "width": 10, "height": 10 });
    e.ok("source.build", req);
    let err = e.err("dust.map-build", json!({ "av_levels": [1.0, 0.0], "light_images": [{ "artifact_id": small }, { "artifact_id": small }] }));
    assert_eq!(err["code"], "INVALID_PARAMETER");
    let inline = json!({
        "inline_stars": { "magnitude_system": "AB", "stars": [{ "x_pixel": 5, "y_pixel": 5, "apparent_magnitudes": { "LSST_i": 20.0 } }] },
        "geometry": { "width": 10, "height": 10 },
        "dust": { "map": { "artifact_id": map }, "extinction_law": { "kind": "ccm89" } },
    });
    assert_eq!(e.err("source.build", inline)["code"], "INVALID_PARAMETER");
}

#[test]
fn fused_multi_band_render_dims_each_band_by_its_own_ratio() {
    let e = Env::new("dust-multiband");
    let pop = population(&e);
    let clear = source(&e, &pop, None);
    let dusty = source(&e, &pop, Some(&dust_map(&e, 0.0, 1.0)));
    let totals = |sid: &str| -> Vec<f64> {
        let r = e.ok(
            "simulate",
            json!({ "source_artifact_id": sid, "psf": { "kind": "gaussian", "fwhm": { "value": 2.0, "unit": "pixel" } },
                    "observations": [{ "bandpass": "LSST_g" }, { "bandpass": "LSST_i" }], "render": { "kind": "ideal" } }),
        );
        r["result"]["stages"]["observations"].as_array().unwrap().iter().map(|o| o["summary"]["target_before_psf"]["in_frame"].as_f64().unwrap()).collect()
    };
    let (a, b) = (totals(&clear), totals(&dusty));
    // LSST_g has no ratio, so the map leaves it alone; LSST_i is dimmed in stars and smooth light alike.
    assert!((b[0] / a[0] - 1.0).abs() < 1e-9, "g {}", b[0] / a[0]);
    let t = 10f64.powf(-0.4 * AV * RATIO_I);
    assert!((b[1] / a[1] - t).abs() < 1e-9, "i {} vs {t}", b[1] / a[1]);
}

fn los_request() -> Value {
    json!({
        "geometry": { "width": 340, "height": 100, "pixel_scale_arcsec": 0.5 },
        "distance": { "value": 10, "unit": "Mpc" },
        "inclination_deg": 80, "position_angle_deg": 5,
        "stars": [
            { "kind": "sersic", "label": "bulge", "effective_radius_pc": 600, "sersic_index": 3, "axis_ratio": 0.7 },
            { "kind": "disk", "label": "disk", "scale_length_pc": 900, "scale_height_pc": 120, "outer_edge_pc": 3000 }
        ],
        "dust": [
            { "kind": "ring", "mass_msun": 2e6, "radius_pc": 1800, "width_inner_pc": 150, "width_outer_pc": 300, "scale_height_pc": 60, "warp_pc": 20 },
            { "kind": "exponential", "mass_msun": 2e5, "scale_length_pc": 800, "scale_height_pc": 20, "turbulent": false }
        ],
        "turbulence": { "mach": 10, "outer_scale_pc": 150, "inner_scale_pc": 40, "rotation_speed_kms": 250 },
        "av_levels": [0, 0.5, 1, 2, 4, 8]
    })
}

#[test]
fn los_build_makes_maps_that_drive_sources() {
    let e = Env::new("dust-los");
    let r = e.ok("dust.los-build", los_request());
    let res = &r["result"];
    assert_eq!(res["backend"]["kind"], "cpu");
    let comps = res["components"].as_array().unwrap();
    assert_eq!(comps.len(), 2);
    // Everything sits inside the frame: the dust mass and the disk light are recovered.
    let m = res["dust_mass_in_frame_msun"].as_f64().unwrap();
    assert!((m / 2.2e6 - 1.0).abs() < 0.03, "dust mass {m}");
    let fd = comps[1]["light_fraction_in_frame"].as_f64().unwrap();
    assert!((fd - 1.0).abs() < 0.02, "disk in frame {fd}");
    // The disk shares the dust plane, so it is dimmed more than the bulge.
    let (tb, td) = (comps[0]["mean_v_transmission"].as_f64().unwrap(), comps[1]["mean_v_transmission"].as_f64().unwrap());
    assert!(td < tb && td < 0.95, "{tb} {td}");
    // Same request, same artifacts (deterministic).
    let again = e.ok("dust.los-build", los_request());
    assert_eq!(again["result"]["components"], res["components"]);
    // The disk's light image and dust map build a source directly.
    let grid = e.ok("spatial.grid-build", json!({ "weights_image": { "artifact_id": comps[1]["light_image_artifact_id"] }, "width": 340, "height": 100 }));
    let iso = e.fixture_isochrone();
    e.ok("source.build", json!({
        "population": { "isochrone": { "artifact_id": iso }, "normalization": { "kind": "current_mass", "value": 1e6 }, "distance": { "value": 10, "unit": "Mpc" }, "mag_limit": { "magnitude": 27, "band": "LSST_i" } },
        "spatial_model": { "kind": "grid", "grid": { "artifact_id": grid["result"]["spatial_grid_artifact_id"] } },
        "geometry": { "width": 340, "height": 100, "pixel_scale_arcsec": 0.5 },
        "dust": { "map": { "artifact_id": comps[1]["dust_map_artifact_id"] }, "extinction_law": { "kind": "ccm89" } },
        "execution": seed("0000000000000d05"),
    }));
    #[cfg(not(feature = "gpu"))]
    {
        let mut req = los_request();
        req["backend"] = json!("gpu");
        assert_eq!(e.err("dust.los-build", req.clone())["path"], "/backend");
        // Validation refuses it too.
        let v = e.err("system.validate", json!({ "operation": "dust.los-build", "request": common::with_version(req) }));
        assert_eq!(v["path"], "/request/backend");
    }
}

#[test]
fn los_build_example_is_a_valid_model() {
    let mut ex = artpop_service::ops::system::example("dust.los-build");
    // The envelope fields (schema_version, execution) are stripped before the request reaches the operation.
    ex.as_object_mut().unwrap().remove("schema_version");
    assert_eq!(artpop_service::ops::system::example_kind("dust.los-build"), "offline");
    let req: artpop_service::ops::dust::LosBuildRequest = serde_json::from_value(ex).unwrap();
    let (m, derived) = artpop_service::ops::dust::los_model(&req).unwrap();
    m.validate().unwrap();
    assert_eq!((m.stars.len(), m.dust.len()), (3, 2));
    // The example's spiral has a plausible face-on optical depth.
    let av = derived["dust"][0]["peak_face_on_av"].as_f64().unwrap();
    assert!((0.2..2.0).contains(&av), "{av}");
}

#[test]
fn los_spiral_dust_conserves_mass_and_is_validated() {
    let e = Env::new("dust-spiral");
    let req = |spiral: Value| {
        json!({
            "geometry": { "width": 240, "height": 240, "pixel_scale_arcsec": 0.5 },
            "distance": { "value": 10, "unit": "Mpc" },
            "inclination_deg": 10,
            "stars": [{ "kind": "disk", "label": "disk", "scale_length_pc": 900, "scale_height_pc": 150, "outer_edge_pc": 2500 }],
            "dust": [{ "kind": "exponential", "mass_msun": 1e6, "scale_length_pc": 700, "scale_height_pc": 50, "outer_edge_pc": 2400,
                       "turbulent": false, "spiral": spiral }]
        })
    };
    let smooth = e.ok("dust.los-build", req(Value::Null));
    let arms = e.ok("dust.los-build", req(json!({ "scale_radius_pc": 900, "pitch_deg": 20, "arm_contrast": 1.0, "arm_width_fraction": 0.15 })));
    let (ms, ma) = (smooth["result"]["dust_mass_in_frame_msun"].as_f64().unwrap(), arms["result"]["dust_mass_in_frame_msun"].as_f64().unwrap());
    // Arms move dust around without changing its total (pixelization limits the agreement).
    assert!((ma / ms - 1.0).abs() < 5e-3, "{ma} vs {ms}");
    // ... but they make the face-on A_V much patchier: a higher peak for the same mass.
    let (ps, pa) = (smooth["result"]["max_av_through_galaxy"].as_f64().unwrap(), arms["result"]["max_av_through_galaxy"].as_f64().unwrap());
    assert!(pa > 1.5 * ps, "{pa} vs {ps}");
    for (bad, path) in [
        (json!({ "scale_radius_pc": 900, "arms": 0 }), "/dust/0/spiral/arms"),
        (json!({ "scale_radius_pc": 900, "pitch_deg": 90 }), "/dust/0/spiral/pitch_deg"),
        (json!({ "scale_radius_pc": 900, "arm_width_fraction": 0.01 }), "/dust/0/spiral/arm_width_fraction"),
        (json!({ "scale_radius_pc": -1 }), "/dust/0/spiral/scale_radius_pc"),
    ] {
        assert_eq!(e.err("dust.los-build", req(bad))["path"], path);
    }
}

// ------------------------------------------------------------------ review regressions (PR #19)

/// Smooth exponential stellar and dust disks (1 kpc scale length, 100 pc scale height, 1e6 Msun of dust) on a
/// 501 x 51 frame at 1"/pixel and 10 Mpc.
fn edge_on_request(inclination: f64, step_pc: Option<f64>) -> Value {
    let mut r = json!({
        "geometry": { "width": 501, "height": 51, "pixel_scale_arcsec": 1.0 },
        "distance": { "value": 10, "unit": "Mpc" },
        "inclination_deg": inclination,
        "stars": [{ "kind": "disk", "label": "disk", "scale_length_pc": 1000, "scale_height_pc": 100 }],
        "dust": [{ "kind": "exponential", "mass_msun": 1e6, "scale_length_pc": 1000, "scale_height_pc": 100, "turbulent": false }],
        "av_levels": [0, 0.5, 1, 2, 4, 8, 16, 32, 64]
    });
    if let Some(s) = step_pc {
        r["step_pc"] = json!(s);
    }
    r
}

#[test]
fn edge_on_default_step_matches_a_fine_run() {
    let e = Env::new("dust-edge-on");
    for inc in [89.9, 90.0] {
        let coarse = e.ok("dust.los-build", edge_on_request(inc, None))["result"].clone();
        let fine = e.ok("dust.los-build", edge_on_request(inc, Some(25.0)))["result"].clone();
        let get = |r: &Value| {
            (
                r["dust_mass_in_frame_msun"].as_f64().unwrap(),
                r["max_av_through_galaxy"].as_f64().unwrap(),
                r["components"][0]["light_fraction_in_frame"].as_f64().unwrap(),
                r["components"][0]["mean_v_transmission"].as_f64().unwrap(),
            )
        };
        let (c, f) = (get(&coarse), get(&fine));
        eprintln!(
            "i = {inc}: default step {} arcsec -> mass {:.6e}, central A_V {:.4}, starlight {:.5}, <T_V> {:.5}",
            coarse["derived"]["step_arcsec"], c.0, c.1, c.2, c.3
        );
        eprintln!("i = {inc}: step 25 pc         -> mass {:.6e}, central A_V {:.4}, starlight {:.5}, <T_V> {:.5}", f.0, f.1, f.2, f.3);
        assert!((c.0 / f.0 - 1.0).abs() < 2e-3, "i {inc}: dust mass {} vs {}", c.0, f.0);
        assert!((f.0 / 1e6 - 1.0).abs() < 2e-3, "i {inc}: fine dust mass {}", f.0);
        assert!((c.1 / f.1 - 1.0).abs() < 5e-3, "i {inc}: central A_V {} vs {}", c.1, f.1);
        assert!((c.2 / f.2 - 1.0).abs() < 2e-3, "i {inc}: enclosed starlight {} vs {}", c.2, f.2);
        assert!((c.3 - f.3).abs() < 5e-3, "i {inc}: mean transmission {} vs {}", c.3, f.3);
    }
}

#[test]
fn invalid_dust_requests_fail_alike_in_validate_and_execution() {
    let e = Env::new("dust-validate");
    let same = |op: &str, req: Value| -> Value {
        let run = e.err(op, req.clone());
        let check = e.err("system.validate", json!({ "operation": op, "request": req }));
        assert_eq!(run["code"], check["code"], "{op}: {run} vs {check}");
        assert_eq!(format!("/request{}", run["path"].as_str().unwrap_or("")), check["path"].as_str().unwrap_or(""), "{op}: {run} vs {check}");
        run
    };
    // No levels and no images: an error, not a panic.
    let r = same("dust.map-build", json!({ "av_levels": [], "light_images": [] }));
    assert_eq!(r["path"], "/av_levels");
    // Nonpositive distance and outer radii.
    let mut bad = edge_on_request(80.0, None);
    bad["distance"] = json!({ "value": 0, "unit": "Mpc" });
    assert_eq!(same("dust.los-build", bad)["path"], "/distance");
    let mut bad = edge_on_request(80.0, None);
    bad["distance"] = json!({ "value": -3, "unit": "Mpc" });
    assert_eq!(same("dust.los-build", bad)["path"], "/distance");
    let mut bad = edge_on_request(80.0, None);
    bad["stars"][0]["outer_edge_pc"] = json!(0);
    assert_eq!(same("dust.los-build", bad)["path"], "/stars/0/outer_edge_pc");
    let mut bad = edge_on_request(80.0, None);
    bad["dust"][0]["outer_edge_pc"] = json!(-100);
    assert_eq!(same("dust.los-build", bad)["path"], "/dust/0/outer_edge_pc");
    // A dust map that does not match the source frame.
    let pop = population(&e);
    let small = id(
        &e.ok("dust.map-build", json!({ "av_levels": [0.0, 1.0], "light_images": [
            { "artifact_id": id(&e.ok("spatial.evaluate", json!({ "model": { "kind": "constant", "amplitude": 1.0 }, "grid": { "width": 5, "height": 5 } })), "image_artifact_id") },
            { "artifact_id": id(&e.ok("spatial.evaluate", json!({ "model": { "kind": "constant", "amplitude": 1.0 }, "grid": { "width": 5, "height": 5 } })), "image_artifact_id") }] })),
        "dust_map_artifact_id",
    );
    let req = json!({
        "population": { "artifact_id": pop },
        "spatial_model": { "kind": "sersic", "effective_radius": { "value": 40, "unit": "pc" }, "sersic_index": 1.0 },
        "geometry": { "width": W, "height": H, "pixel_scale_arcsec": 0.2 },
        "dust": { "map": { "artifact_id": small }, "extinction_law": { "kind": "ratios", "a_band_over_a_v": { "LSST_i": 0.5 } } },
        "execution": seed("0000000000000d03"),
    });
    let r = same("source.build", req);
    assert_eq!(r["code"], "SHAPE_MISMATCH");
    assert_eq!(r["path"], "/dust/map");
}

#[test]
fn los_build_respects_the_memory_budget_and_batches_rows() {
    let e = Env::new("dust-memory");
    let mut tiny = edge_on_request(85.0, None);
    tiny["execution"] = json!({ "max_memory_bytes": 1024 });
    let r = e.err("dust.los-build", tiny.clone());
    assert_eq!(r["code"], "RESOURCE_LIMIT");
    let v = e.err("system.validate", json!({ "operation": "dust.los-build", "request": tiny }));
    assert_eq!(v["code"], "RESOURCE_LIMIT");
    // A budget that only fits a few raw rows at a time gives the same artifacts as one batch.
    let whole = e.ok("dust.los-build", edge_on_request(85.0, None))["result"].clone();
    assert_eq!(whole["derived"]["batches"]["count"], 1);
    let out = whole["derived"]["batches"]["output_bytes"].as_u64().unwrap();
    let row = whole["derived"]["batches"]["raw_row_bytes"].as_u64().unwrap();
    let mut tight = edge_on_request(85.0, None);
    tight["execution"] = json!({ "max_memory_bytes": 2 * out + 7 * row });
    let batched = e.ok("dust.los-build", tight)["result"].clone();
    eprintln!("batched: {}", batched["derived"]["batches"]);
    assert_eq!(batched["derived"]["batches"]["rows_per_batch"], 7);
    assert!(batched["derived"]["batches"]["count"].as_u64().unwrap() > 1);
    assert_eq!(batched["components"], whole["components"]);
    assert_eq!(batched["av_total_image_artifact_id"], whole["av_total_image_artifact_id"]);
}

#[test]
fn dust_maps_and_dusty_sources_survive_bundles() {
    let a = Env::new("dust-bundle-a");
    let pop = population(&a);
    let map = dust_map(&a, 0.3, 0.7);
    let sid = source(&a, &pop, Some(&map));
    let want = mags(&a, &sid);
    let map_dir = a.path("map-bundle");
    let src_dir = a.path("source-bundle");
    a.ok("artifact.export", json!({ "artifact_id": map, "destination": map_dir, "format": "bundle" }));
    let ex = a.ok("artifact.export", json!({ "artifact_id": sid, "destination": src_dir, "format": "bundle" }));
    assert_eq!(ex["result"]["details"]["dependencies"], json!([map]));
    // The map on its own, into an empty store.
    let b = Env::new("dust-bundle-b");
    let r = b.ok("artifact.import", json!({ "format": "bundle", "path": map_dir }));
    assert_eq!(r["result"]["kind"], "dust_map");
    assert_eq!(r["result"]["artifact_id"].as_str().unwrap(), map);
    b.ok("dust.inspect", json!({ "map": { "artifact_id": map }, "a_band_over_a_v": 0.5 }));
    // The source on its own, into another empty store: it brings its map, and queries give the same stars.
    let c = Env::new("dust-bundle-c");
    let r = c.ok("artifact.import", json!({ "format": "bundle", "path": src_dir }));
    assert_eq!(r["result"]["artifact_id"].as_str().unwrap(), sid);
    assert_eq!(r["result"]["dependencies"], json!([map]));
    assert_eq!(mags(&c, &sid), want);
}

#[test]
fn peak_face_on_av_is_the_profile_maximum() {
    let e = Env::new("dust-peak");
    let req = json!({
        "geometry": { "width": 301, "height": 301, "pixel_scale_arcsec": 1.0 },
        "distance": { "value": 10, "unit": "Mpc" },
        "inclination_deg": 0,
        "stars": [{ "kind": "disk", "label": "disk", "scale_length_pc": 1500, "scale_height_pc": 200 }],
        "dust": [{ "kind": "exponential", "mass_msun": 1e6, "scale_length_pc": 1000, "scale_height_pc": 100, "inner_hole_pc": 2000, "turbulent": false }]
    });
    let r = e.ok("dust.los-build", req)["result"].clone();
    let peak = r["derived"]["dust"][0]["peak_face_on_av"].as_f64().unwrap();
    let seen = r["max_av_through_galaxy"].as_f64().unwrap();
    eprintln!("peak_face_on_av {peak:.5}, largest face-on pixel A_V {seen:.5}");
    // Face-on, the largest pixel A_V samples the ring of maximum column (to within pixelization).
    assert!((peak / seen - 1.0).abs() < 0.01, "{peak} vs {seen}");
}

#[test]
fn los_maps_do_not_depend_on_thread_count() {
    let e = Env::new("dust-threads");
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| e.ok("dust.los-build", los_request()))["result"].clone()
    };
    let (one, four) = (run(1), run(4));
    assert_eq!(one["backend"]["threads"], 1);
    assert_eq!(four["backend"]["threads"], 4);
    assert_eq!(one["components"], four["components"]);
    assert_eq!(one["av_total_image_artifact_id"], four["av_total_image_artifact_id"]);
}

#[test]
fn fused_multi_band_path_draws_one_dust_level_per_star() {
    // One count-normalized population with no magnitude cut takes the fused multi-band deposition path.
    let e = Env::new("dust-fused");
    let iso = e.fixture_isochrone();
    let pop = id(
        &e.ok(
            "population.build",
            json!({ "isochrone": { "artifact_id": iso }, "normalization": { "kind": "count", "value": 200000 },
                                           "distance": { "value": 4, "unit": "Mpc" }, "execution": seed("0000000000000d11") }),
        ),
        "population_artifact_id",
    );
    let map = dust_map(&e, 0.4, 0.6);
    let build = |dust: bool| {
        let mut req = json!({
            "population": { "artifact_id": pop },
            "spatial_model": { "kind": "sersic", "effective_radius": { "value": 40, "unit": "pc" }, "sersic_index": 1.0 },
            "geometry": { "width": W, "height": H, "pixel_scale_arcsec": 0.2 }, "outside": "drop",
            "execution": seed("0000000000000d12"),
        });
        if dust {
            req["dust"] = json!({ "map": { "artifact_id": map }, "extinction_law": { "kind": "ratios", "a_band_over_a_v": { "LSST_g": 1.2, "LSST_i": 0.5 } } });
        }
        id(&e.ok("source.build", req), "source_artifact_id")
    };
    let (clear, dusty) = (build(false), build(true));
    let totals = |sid: &str, bands: &[&str]| -> Vec<f64> {
        let obs: Vec<Value> = bands.iter().map(|b| json!({ "bandpass": b })).collect();
        let r = e.ok(
            "simulate",
            json!({ "source_artifact_id": sid, "psf": { "kind": "gaussian", "fwhm": { "value": 2.0, "unit": "pixel" } },
                                          "observations": obs, "render": { "kind": "ideal" } }),
        );
        r["result"]["stages"]["observations"].as_array().unwrap().iter().map(|o| o["summary"]["target_before_psf"]["in_frame"].as_f64().unwrap()).collect()
    };
    let fused = totals(&dusty, &["LSST_g", "LSST_i"]);
    let single = [totals(&dusty, &["LSST_g"])[0], totals(&dusty, &["LSST_i"])[0]];
    let base = totals(&clear, &["LSST_g", "LSST_i"]);
    // The fused path and the per-band path give the same per-star draws.
    for b in 0..2 {
        assert!((fused[b] / single[b] - 1.0).abs() < 1e-9, "band {b}: fused {} vs single {}", fused[b], single[b]);
    }
    // Each band is dimmed by its own ratio (0.4 of the light clear, 0.6 behind A_V = 2), within the draw noise.
    for (b, ratio) in [(0, 1.2), (1, 0.5)] {
        let t = 0.4 + 0.6 * 10f64.powf(-0.4 * AV * ratio);
        let got = fused[b] / base[b];
        eprintln!("band {b}: transmission {got:.4} (expected {t:.4})");
        assert!((got / t - 1.0).abs() < 0.03, "band {b}: {got} vs {t}");
    }
}
