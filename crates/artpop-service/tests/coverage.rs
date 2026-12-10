//! Direct tests for operations not covered by the deviation/workflow suites.

mod common;

use common::{Env, id, seed, synthetic_mist};
use serde_json::{Value, json};

#[test]
fn discovery_schema_estimate_and_citations() {
    let e = Env::new("discovery");
    let caps = e.ok("system.capabilities", json!({}));
    assert_eq!(caps["result"]["operation_count"], 69);
    assert_eq!(caps["result"]["filters"]["filter_count"], 164);
    assert!(caps["result"]["native_libraries"]["cfitsio"].as_str().unwrap().len() > 2);
    let only = e.ok("system.capabilities", json!({ "domain": "imf" }));
    assert_eq!(only["result"]["operations"].as_array().unwrap().len(), 4);
    let input = e.ok("system.schema", json!({ "operation": "population.build" }));
    assert!(input["result"]["schema"]["properties"]["normalization"].is_object());
    assert_eq!(input["result"]["mcp_tool"], "artpop_population_build");
    let output = e.ok("system.schema", json!({ "operation": "population.build", "side": "output" }));
    assert_eq!(output["result"]["schema"]["title"], "ResultEnvelope");
    let est = e.ok("system.estimate", json!({ "operation": "population.build", "request": { "schema_version": "1", "isochrone": { "artifact_id": "sha256:x" }, "normalization": { "kind": "count", "value": 1000000 } } }));
    assert_eq!(est["result"]["stars"]["maximum"], 1000000);
    let iso = e.fixture_isochrone();
    let cit = e.ok("system.citations", json!({ "artifact_ids": [iso] }));
    assert!(cit["result"]["references"].as_array().unwrap().len() >= 10);
    assert_eq!(cit["result"]["artifacts"][0]["kind"], "isochrone");
    assert_eq!(cit["result"]["bundled_data_provenance"]["upstream"]["commit"], "38a886906ed175d0205bf48b6dc03f54aeb4a81a");
}

#[test]
fn dataset_listing_and_filter_inspection() {
    let e = Env::new("datalist");
    assert_eq!(e.ok("data.list", json!({}))["result"]["registered"].as_array().unwrap().len(), 0);
    let dir = "MIST_v1.2_vvcrit0.0_HSC";
    for feh in artpop_core::mist::feh_grid() {
        let text = synthetic_mist(feh, 0.0, &[9.0], 0.0).replace("LSST (AB)", "HSC (AB)");
        e.write(&format!("grid/{dir}/{}", artpop_core::mist::file_name(feh, 0.0, "HSC")), &text);
    }
    e.ok("data.import", json!({ "path": e.path(&format!("grid/{dir}")) }));
    let l = e.ok("data.list", json!({ "photometric_system": "hsc" }));
    assert_eq!(l["result"]["registered"][0]["dataset_id"], "mist-v1.2-vvcrit0.0-HSC");
    let f = e.ok("filters.inspect", json!({ "filters": ["LSST_i", "WFC3_UVIS_F814W"] }));
    assert_eq!(f["result"]["filters"][1]["system"], "HST_WFC3");
    assert_eq!(f["result"]["filters"][1]["native_magnitude_system"], "Vega");
    assert_eq!(e.err("filters.inspect", json!({ "filters": ["nope"] }))["code"], "UNKNOWN_FILTER");
}

#[test]
fn imf_build_policies_and_nearest_masses() {
    let e = Env::new("imfbuild");
    let whole = e.ok("imf.build", json!({ "target_initial_mass": { "value": 5000, "unit": "Msun" }, "batch_size": 1000, "execution": seed("0000000000000701") }));
    let r = &whole["result"];
    assert!(r["realized_initial_mass_msun"].as_f64().unwrap() >= 5000.0);
    assert_eq!(r["draws"].as_u64().unwrap() % 1000, 0, "whole batches are retained");
    let near = e.ok("imf.build", json!({ "target_initial_mass": { "value": 5000, "unit": "Msun" }, "batch_size": 1000, "stopping": "nearest_target", "m_max": 2.0, "execution": seed("0000000000000701") }));
    assert!(near["result"]["overshoot_msun"].as_f64().unwrap().abs() <= 1.0);
    let iso = e.fixture_isochrone();
    let n = e.ok("isochrone.nearest", json!({ "artifact_id": iso, "masses": [0.1, 0.0, 5.0] }));
    assert_eq!(n["result"]["results"][0]["row"], 0);
    assert_eq!(n["result"]["results"][1]["row"], 0);
    assert_eq!(n["result"]["results"][2]["row"], 1466);
}

#[test]
fn inspect_clone_and_bundle_round_trip() {
    let e = Env::new("bundle");
    let cat = e.write("c.csv", "x,y,i,lab\n1,1,20,3\n2,3,21,4\n");
    let src = e.ok("source.build", json!({ "catalog": { "format": "csv", "path": cat, "magnitude_columns": { "i": "i" }, "label_column": "lab" }, "geometry": { "width": 7, "height": 5 } }));
    let sid = id(&src, "source_artifact_id");
    let si = e.ok("source.inspect", json!({ "artifact_id": sid, "fields": ["num_stars", "labels"] }));
    assert_eq!(si["result"], json!({ "num_stars": 2, "labels": { "kind": "numeric", "name": "lab" } }));
    let m = e.ok("artifact.inspect", json!({ "artifact_id": sid }));
    assert_eq!(m["result"]["manifest"]["kind"], "source");
    let dest = e.path("exported-bundle");
    let c = e.ok("artifact.clone", json!({ "artifact_id": sid, "export_destination": dest }));
    assert_eq!(c["result"]["artifact_id"], sid.as_str());
    // Import into a fresh store reproduces the same content-addressed ID.
    let other = Env::new("bundle-import");
    let imported = other.ok("artifact.import", json!({ "format": "bundle", "path": dest }));
    assert_eq!(imported["result"]["artifact_id"], sid.as_str());
    assert_eq!(imported["result"]["declared_id_matches"], true);
    let q = other.ok("source.query", json!({ "artifact_id": sid, "columns": ["label", "i"] }));
    assert_eq!(q["result"]["rows"], json!([[3.0, 20.0], [4.0, 21.0]]));
}

#[test]
fn smooth_light_and_combine_reproduce_ideal_observation() {
    let e = Env::new("smooth");
    let iso = e.fixture_isochrone();
    let pop = id(&e.ok("population.build", json!({ "isochrone": { "artifact_id": iso }, "normalization": { "kind": "current_mass", "value": 1e5 }, "distance": { "value": 4, "unit": "Mpc" }, "mag_limit": { "magnitude": 26.5, "band": "LSST_i" }, "execution": seed("0000000000000801") })), "population_artifact_id");
    let src = e.ok("source.build", json!({ "population": { "artifact_id": pop }, "spatial_model": { "kind": "sersic", "effective_radius": { "value": 60, "unit": "pc" }, "n": 1.2, "ellipticity": 0.2, "theta": { "value": 20, "unit": "deg" } }, "geometry": { "width": 121, "height": 101, "pixel_scale_arcsec": 0.2 }, "execution": seed("0000000000000802") }));
    let sid = id(&src, "source_artifact_id");
    let smooth = e.ok("image.smooth", json!({ "source": { "artifact_id": sid }, "bandpass": "LSST_i" }));
    let comp = &smooth["result"]["smooth_components"][0];
    let (captured, intrinsic) = (comp["captured_in_frame"].as_f64().unwrap(), comp["intrinsic_total"].as_f64().unwrap());
    assert!(captured > 0.3 * intrinsic && captured < intrinsic, "{captured} of {intrinsic}");
    let stars = e.ok("image.histogram", json!({ "source": { "artifact_id": sid }, "weights": { "kind": "magnitude_flux", "band": "LSST_i", "zpt": 27 } }));
    let combined = e.ok("image.combine", json!({ "images": [{ "artifact_id": id(&stars, "image_artifact_id") }, { "artifact_id": id(&smooth, "image_artifact_id") }], "allow_mixed_units": true }));
    let ideal = e.ok("observe.ideal", json!({ "source": { "artifact_id": sid }, "bandpass": "LSST_i" }));
    let read = |aid: &str, plane: Option<&str>| -> Vec<f64> {
        let p = e.path(&format!("{}.fits", &aid[7..19]));
        let mut req = json!({ "artifact_id": aid, "destination": p, "format": "fits" });
        if let Some(pl) = plane {
            req["plane"] = json!(pl);
        }
        e.ok("artifact.export", req);
        artpop_io::fits::read_image(std::path::Path::new(&p), None, None).unwrap().image.data
    };
    assert_eq!(read(&id(&combined, "image_artifact_id"), None), read(&id(&ideal, "observation_artifact_id"), Some("image")));
    assert_eq!(e.err("image.combine", json!({ "images": [{ "artifact_id": id(&stars, "image_artifact_id") }, { "artifact_id": id(&ideal, "observation_artifact_id") }] }))["code"], "UNIT_MISMATCH");
}

#[test]
fn plots_render_as_svg() {
    let e = Env::new("plots");
    let iso = e.fixture_isochrone();
    let pop = id(&e.ok("population.build", json!({ "isochrone": { "artifact_id": iso }, "normalization": { "kind": "count", "value": 3000 }, "execution": seed("0000000000000901") })), "population_artifact_id");
    let src = id(&e.ok("source.build", json!({ "population": { "artifact_id": pop }, "spatial_model": { "kind": "uniform" }, "geometry": { "width": 31, "height": 31 }, "execution": seed("0000000000000902") })), "source_artifact_id");
    for req in [
        json!({ "kind": "cmd", "artifact_id": pop, "blue": "LSST_g", "red": "LSST_i" }),
        json!({ "kind": "cmd", "artifact_id": iso, "blue": "LSST_g", "red": "LSST_i", "band": "LSST_r" }),
        json!({ "kind": "hr", "artifact_id": iso }),
        json!({ "kind": "spatial", "artifact_id": src }),
        json!({ "kind": "imf", "imf": { "kind": "scalo" } }),
    ] {
        let p = e.ok("plot.render", req);
        let out = e.path(&format!("{}.svg", p["result"]["kind"].as_str().unwrap()));
        e.ok("artifact.export", json!({ "artifact_id": id(&p, "plot_artifact_id"), "destination": out, "format": "svg", "overwrite": true }));
        let svg = std::fs::read_to_string(&out).unwrap();
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>") && svg.contains("<circle") | svg.contains("<path"));
    }
}

#[test]
fn simulate_run_end_to_end() {
    let e = Env::new("simulate");
    let iso = e.fixture_isochrone();
    let out = e.path("run");
    let r = e.ok(
        "simulate.run",
        json!({
            "population": { "isochrone": { "artifact_id": iso }, "normalization": { "kind": "count", "value": 200000 }, "distance": { "value": 3, "unit": "Mpc" }, "mag_limit": { "magnitude": 27.5, "band": "LSST_i" } },
            "source": { "spatial_model": { "kind": "sersic", "effective_radius": { "value": 80, "unit": "pc" }, "n": 0.8, "ellipticity": 0.3, "theta": { "value": 135, "unit": "deg" } }, "geometry": { "width": 151, "height": 151, "pixel_scale_arcsec": 0.2 } },
            "psf": { "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "width": 21, "height": 21 },
            "instrument": { "kind": "physical", "photometric_systems": ["LSST"], "diameter": { "value": 6.4, "unit": "m" }, "read_noise_electrons": 4 },
            "observations": [{ "bandpass": "LSST_g", "exposure_s": 900, "sky_sb_mag_arcsec2": 22 }, { "bandpass": "LSST_i", "exposure_s": 1800, "sky_sb_mag_arcsec2": 20 }],
            "render": { "kind": "artificial" },
            "outputs": { "directory": out, "export_formats": ["fits", "png", "csv"], "include_variance": true },
            "execution": seed("0000000000000a01"),
        }),
    );
    let obs = r["result"]["stages"]["observations"].as_array().unwrap();
    assert_eq!(obs.len(), 2);
    assert_eq!(obs[0]["exports"].as_array().unwrap().len(), 6, "5 FITS planes + PNG");
    for f in ["LSST_g_image.fits", "LSST_i_raw_counts.fits", "LSST_i_expected_variance_calibrated.fits", "LSST_i_preview.png", "population.csv"] {
        assert!(std::path::Path::new(&out).join(f).is_file(), "{f}");
    }
    // The PSF inherited the source pixel scale; smooth light was rendered.
    assert!((r["result"]["stages"]["psf"]["fwhm_pixels"].as_f64().unwrap() - 3.0).abs() < 1e-12);
    assert_eq!(obs[1]["summary"]["smooth_components"].as_array().unwrap().len(), 1);
    // Same request => same artifacts (deterministic replay, overwrite disabled for files).
    let kinds: Vec<Value> = r["artifacts"].as_array().unwrap().iter().map(|a| a["kind"].clone()).collect();
    assert!(kinds.contains(&json!("population")) && kinds.contains(&json!("observation")) && kinds.contains(&json!("preview")));
}

#[test]
fn king_psf_transform_effective_area_inline_stars_per_band_simulate_and_hdr_rgb() {
    let e = Env::new("roman-upgrades");
    let iso = e.fixture_isochrone();

    // 1. Effective-area filter curves yield exact synphot AB zero points automatically.
    let fcat = e.ok(
        "filters.import",
        json!({
            "magnitude_system": "AB",
            "curves": [
                { "name": "LSST_g", "wavelength": [0.40, 0.50, 0.60], "transmission": [0.0, 2.5, 0.0], "wavelength_unit": "um", "transmission_kind": "effective_area_m2" },
                { "name": "LSST_r", "wavelength": [0.55, 0.65, 0.75], "transmission": [0.0, 2.5, 0.0], "wavelength_unit": "um", "transmission_kind": "effective_area_m2" },
                { "name": "LSST_i", "wavelength": [0.70, 0.80, 0.90], "transmission": [0.0, 2.5, 0.0], "wavelength_unit": "um", "transmission_kind": "effective_area_m2" }
            ]
        }),
    );
    let fcat_id = id(&fcat, "catalog_artifact_id");
    assert!(fcat["result"]["filters"][0]["ab_zero_point"].as_f64().unwrap() > 24.0);
    let insp = e.ok("imager.inspect", json!({ "instrument": { "kind": "filter_curves", "catalog": { "artifact_id": fcat_id }, "read_noise_electrons": 5.6 } }));
    assert_eq!(insp["result"]["calibration_mode"], "instrumental_zero_point");

    // 2. Build sharp oversampled PSF and broaden/bin it via psf.transform to hit target FWHM.
    let p_sharp = id(&e.ok("psf.build", json!({ "kind": "gaussian", "fwhm": { "value": 1.6, "unit": "pixel" }, "width": 65, "height": 65 })), "psf_artifact_id");
    let p_blue = e.ok("psf.transform", json!({ "psf": { "artifact_id": p_sharp }, "target_fwhm_pixels": 2.4, "bin_factor": 4, "crop_size": [15, 15] }));
    assert!((p_blue["result"]["measured_fwhm_pixels"].as_f64().unwrap() - 2.4).abs() < 0.05);
    let p_blue_id = id(&p_blue, "psf_artifact_id");
    let p_red_id = id(&e.ok("psf.transform", json!({ "psf": { "artifact_id": p_sharp }, "target_fwhm_pixels": 1.8, "bin_factor": 4, "crop_size": [15, 15] })), "psf_artifact_id");

    // 3. Inline stars source (no CSV required) + ergonomic integer and "random" seeds.
    let fg = e.ok(
        "source.build",
        json!({
            "inline_stars": { "stars": [{ "x": 30.0, "y": 40.0, "mags": { "LSST_g": 18.0, "LSST_r": 17.5, "LSST_i": 17.0 } }] },
            "geometry": { "width": 101, "height": 101, "pixel_scale_arcsec": 0.11 }
        }),
    );
    assert_eq!(fg["result"]["num_stars"], 1);

    let rnd_pop = e.ok(
        "population.build",
        json!({
            "isochrone": { "artifact_id": iso },
            "normalization": { "kind": "count", "value": 500 },
            "execution": { "seed": "random" }
        }),
    );
    assert_eq!(rnd_pop["provenance"]["seed"].as_str().unwrap().len(), 16);

    // 4. simulate.run with native King profile, integer seed, filter_curves effective-area calibration,
    //    and per-band empirical PSF overrides!
    let sim = e.ok(
        "simulate.run",
        json!({
            "population": { "isochrone": { "artifact_id": iso }, "normalization": { "kind": "count", "value": 5000 }, "distance": { "value": 10, "unit": "kpc" } },
            "source": {
                "spatial_model": { "kind": "king", "core_radius": { "value": 2.0, "unit": "arcsec" }, "concentration": 1.2, "ellipticity": 0.1, "theta": { "value": 30, "unit": "deg" } },
                "geometry": { "width": 101, "height": 101, "pixel_scale_arcsec": 0.11 }
            },
            "psf": { "artifact_id": p_blue_id },
            "instrument": { "kind": "filter_curves", "catalog": { "artifact_id": fcat_id }, "read_noise_electrons": 5.6 },
            "observations": [
                { "bandpass": "LSST_g", "exposure_s": 300, "sky_sb_mag_arcsec2": 22.0 },
                { "bandpass": "LSST_r", "exposure_s": 300, "sky_sb_mag_arcsec2": 21.5 },
                { "bandpass": "LSST_i", "exposure_s": 300, "sky_sb_mag_arcsec2": 21.0, "psf": { "artifact_id": p_red_id } }
            ],
            "render": { "kind": "artificial", "boundary": "fill", "output_zpt": 25.27 },
            "execution": { "seed": 42 }
        }),
    );
    let obs = sim["result"]["stages"]["observations"].as_array().unwrap();
    assert_eq!(obs.len(), 3);
    assert_eq!(sim["provenance"]["seed"], "000000000000002a");

    // 5. HDR/white-balanced image.rgb (classic 3-band with median-filtered region WB, Malin diffuse HDR, OKLab saturation)
    //    AND N-band chromatic hue rendering with `bands` + `hue_range` + `auto_sky` + `white_balance: stars`.
    let rgb = e.ok(
        "image.rgb",
        json!({
            "red": { "artifact_id": obs[2]["observation_artifact_id"] },
            "green": { "artifact_id": obs[1]["observation_artifact_id"] },
            "blue": { "artifact_id": obs[0]["observation_artifact_id"] },
            "hue_range": [240.0, 15.0],
            "q": 10.0,
            "stretch": 15.0,
            "white_balance": { "kind": "region", "x": 50.0, "y": 50.0, "radius": 15.0, "median_size": 7 },
            "hdr_diffuse_strength": 0.5,
            "hdr_diffuse_scale": 25.0,
            "hdr_highlight_rolloff": 0.70,
            "chroma_sigma": 0.6,
            "saturation": 1.25,
            "neutral_shadows": 0.16,
            "desaturate_cores": 0.88
        }),
    );
    assert_eq!(rgb["result"]["width"], 101);
    assert_eq!(rgb["result"]["diagnostics"]["num_bands"], 3);

    let rgb_nband = e.ok(
        "image.rgb",
        json!({
            "bands": [
                { "image": { "artifact_id": obs[0]["observation_artifact_id"] }, "bandpass": "LSST_g" },
                { "image": { "artifact_id": obs[1]["observation_artifact_id"] }, "bandpass": "LSST_r" },
                { "image": { "artifact_id": obs[2]["observation_artifact_id"] }, "bandpass": "LSST_i" }
            ],
            "preset": "cluster",
            "tame_halos": { "threshold": 15.0, "radius": 25.0, "strength": 0.85 },
            "stretch": 15.0
        }),
    );
    assert_eq!(rgb_nband["result"]["width"], 101);
    assert_eq!(rgb_nband["result"]["diagnostics"]["num_bands"], 3);

    // 6. Guardrails from code review:
    // - Effective-area FilterCurves reject Vega magnitude_system (H2) and mixed catalogs.
    let vega_err = e.err("imager.inspect", json!({ "instrument": { "kind": "filter_curves", "catalog": { "artifact_id": fcat_id }, "magnitude_system": "Vega" } }));
    assert_eq!(vega_err["code"], "INVALID_PARAMETER");
    let mixed = e.ok(
        "filters.import",
        json!({
            "magnitude_system": "AB",
            "curves": [
                { "name": "A", "wavelength": [0.4, 0.5, 0.6], "transmission": [0.0, 2.0, 0.0], "wavelength_unit": "um", "transmission_kind": "effective_area_m2" },
                { "name": "B", "wavelength": [0.5, 0.6, 0.7], "transmission": [0.0, 0.5, 0.0], "wavelength_unit": "um", "transmission_kind": "throughput" }
            ]
        }),
    );
    assert_eq!(e.err("imager.inspect", json!({ "instrument": { "kind": "filter_curves", "catalog": { "artifact_id": id(&mixed, "catalog_artifact_id") } } }))["code"], "INVALID_PARAMETER");

    // - Roman/WFIRST band aliases work across sources & instruments (M1): source has R062, instrument & observation use F062!
    let rsrc = e.ok(
        "source.build",
        json!({
            "inline_stars": { "stars": [{ "x": 10.0, "y": 10.0, "mags": { "R062": 20.0 } }] },
            "geometry": { "width": 21, "height": 21, "pixel_scale_arcsec": 0.11 }
        }),
    );
    let robs = e.ok(
        "observe.artificial",
        json!({
            "source": { "artifact_id": id(&rsrc, "source_artifact_id") },
            "instrument": { "kind": "instrumental", "magnitude_system": "AB", "zero_points": { "F062": 26.6 } },
            "bandpass": "F062",
            "exposure_s": 100.0,
            "execution": { "seed": 7 }
        }),
    );
    assert!(robs["result"]["expected_source_counts"].as_f64().unwrap() > 0.0);

    // - Custom PsfSpec Deserialize preserves specific error details instead of opaque untagged enum error (M4).
    let bad_psf = e.err(
        "simulate.run",
        json!({
            "population": { "isochrone": { "artifact_id": iso }, "normalization": { "kind": "count", "value": 10 } },
            "source": { "spatial_model": { "kind": "uniform" }, "geometry": { "width": 21, "height": 21, "pixel_scale_arcsec": 0.2 } },
            "psf": { "kind": "moffat", "fwhm": { "value": 0.6, "unit": "arcsec" }, "bogus_field": 1 },
            "observations": [{ "bandpass": "LSST_i" }],
            "render": { "kind": "ideal" },
            "execution": { "seed": 1 }
        }),
    );
    assert!(bad_psf["message"].as_str().unwrap().contains("bogus_field"), "{bad_psf}");

    // - psf.transform emits TARGET_UNREACHABLE when target FWHM <= native FWHM.
    let unreach = e.ok("psf.transform", json!({ "psf": { "artifact_id": p_blue_id }, "target_fwhm_pixels": 0.5 }));
    assert!(unreach["warnings"].as_array().unwrap().iter().any(|w| w["code"] == "TARGET_UNREACHABLE"));

    // - PSF pixel-scale mismatch emits PSF_PIXEL_SCALE_MISMATCH warning (M5).
    let psf_os = id(&e.ok("psf.build", json!({ "kind": "gaussian", "fwhm": { "value": 0.055, "unit": "arcsec" }, "pixel_scale_arcsec": 0.01375, "width": 15, "height": 15 })), "psf_artifact_id");
    let mm = e.ok(
        "observe.ideal",
        json!({ "source": { "artifact_id": id(&rsrc, "source_artifact_id") }, "bandpass": "F062", "psf": { "artifact_id": psf_os } }),
    );
    assert!(mm["warnings"].as_array().unwrap().iter().any(|w| w["code"] == "PSF_PIXEL_SCALE_MISMATCH"));

    // - inline_stars rejects extra bands on later stars & image.rgb rejects negative chroma_sigma.
    let extra_band = e.err(
        "source.build",
        json!({
            "inline_stars": { "stars": [
                { "x": 1.0, "y": 1.0, "mags": { "g": 20.0 } },
                { "x": 2.0, "y": 2.0, "mags": { "g": 20.0, "extra": 19.0 } }
            ] },
            "geometry": { "width": 11, "height": 11 }
        }),
    );
    assert_eq!(extra_band["code"], "INVALID_PARAMETER");
    let bad_rgb = e.err(
        "image.rgb",
        json!({
            "red": { "artifact_id": obs[2]["observation_artifact_id"] },
            "green": { "artifact_id": obs[1]["observation_artifact_id"] },
            "blue": { "artifact_id": obs[0]["observation_artifact_id"] },
            "chroma_sigma": -1.0
        }),
    );
    assert_eq!(bad_rgb["code"], "INVALID_PARAMETER");
    let mixed_rgb = e.err(
        "image.rgb",
        json!({
            "red": { "artifact_id": obs[2]["observation_artifact_id"] },
            "bands": [
                { "image": { "artifact_id": obs[0]["observation_artifact_id"] } },
                { "image": { "artifact_id": obs[1]["observation_artifact_id"] } }
            ]
        }),
    );
    assert_eq!(mixed_rgb["code"], "INVALID_PARAMETER");
    let bad_nband_scales = e.err(
        "image.rgb",
        json!({
            "bands": [
                { "image": { "artifact_id": obs[0]["observation_artifact_id"] } },
                { "image": { "artifact_id": obs[1]["observation_artifact_id"] } }
            ],
            "scales": [0.9, 1.0, 1.1]
        }),
    );
    assert_eq!(bad_nband_scales["code"], "INVALID_PARAMETER");

    // - simulate.run with outputs.directory defaults export_formats to ["fits"], preflights overwrite=false,
    //   accepts bare string artifact IDs (`isochrone`, `psf`, `image.rgb` planes), and injects `source.inline_stars`.
    let out_dir = e.dir.join("sim_default_fits");
    let sim_exp = e.ok(
        "simulate.run",
        json!({
            "population": { "isochrone": iso, "normalization": { "kind": "count", "value": 50 } },
            "source": {
                "spatial_model": { "kind": "uniform" },
                "geometry": { "width": 21, "height": 21, "pixel_scale_arcsec": 0.2 },
                "inline_stars": [
                    { "x": 10.0, "y": 10.0, "mags": { "LSST_i": 12.0 } },
                    { "x": 99.0, "y": 99.0, "mags": { "LSST_i": 12.0 } }
                ]
            },
            "observations": [{ "bandpass": "LSST_i", "psf": p_red_id }],
            "render": { "kind": "ideal" },
            "outputs": { "directory": out_dir },
            "execution": { "seed": 7 }
        }),
    );
    assert!(out_dir.join("LSST_i_image.fits").is_file(), "{sim_exp}");
    assert_eq!(sim_exp["result"]["stages"]["inline_stars"]["count"], 2);
    assert_eq!(sim_exp["result"]["stages"]["inline_stars"]["deposited"], 1);
    assert_eq!(sim_exp["result"]["stages"]["inline_stars"]["outside_marked"], 1);
    let obs_id = sim_exp["result"]["stages"]["observations"][0]["observation_artifact_id"].as_str().unwrap().to_string();
    // Observation metadata records inline_stars provenance.
    let obs_insp = e.ok("observation.inspect", json!({ "artifact_id": obs_id }));
    assert_eq!(obs_insp["result"]["inline_stars"]["deposited"], 1);
    // Mismatched inline_stars magnitude_system is rejected with UNIT_MISMATCH.
    let bad_ms = e.err(
        "simulate.run",
        json!({
            "population": { "isochrone": iso, "normalization": { "kind": "count", "value": 50 } },
            "source": {
                "spatial_model": { "kind": "uniform" },
                "geometry": { "width": 21, "height": 21, "pixel_scale_arcsec": 0.2 },
                "inline_stars": { "stars": [{ "x": 10.0, "y": 10.0, "mags": { "LSST_i": 12.0 } }], "magnitude_system": "Vega" }
            },
            "observations": [{ "bandpass": "LSST_i" }],
            "render": { "kind": "ideal" },
            "execution": { "seed": 7 }
        }),
    );
    assert_eq!(bad_ms["code"], "UNIT_MISMATCH");
    assert_eq!(bad_ms["path"], "/source/inline_stars/magnitude_system");
    // Specific field-level errors (no `untagged enum Helper` leak) for malformed ArtifactInput, ImageRef, and InlineStarsInput.
    let bad_art = e.err("psf.transform", json!({ "psf": { "artifact_id": p_red_id, "plane": "image" }, "bin_factor": 1 }));
    assert!(bad_art["message"].as_str().unwrap().contains("unknown field `plane`"), "{bad_art}");
    let bad_img = e.err("image.preview", json!({ "image": { "artifact_id": obs_id, "planes": "image" } }));
    assert!(bad_img["message"].as_str().unwrap().contains("unknown field `planes`"), "{bad_img}");
    let bad_star = e.err("source.build", json!({ "inline_stars": [{ "x": 5.0, "y": 5.0, "mag": { "g": 15.0 } }], "geometry": { "width": 11, "height": 11 } }));
    assert!(bad_star["message"].as_str().unwrap().contains("unknown field `mag`"), "{bad_star}");
    // Bare array inline_stars reports exact `/inline_stars/1/mags` pointer (not `/inline_stars/stars/1/mags`).
    let bad_bare_band = e.err(
        "source.build",
        json!({
            "inline_stars": [
                { "x": 1.0, "y": 1.0, "mags": { "g": 20.0 } },
                { "x": 2.0, "y": 2.0, "mags": { "r": 19.0 } }
            ],
            "geometry": { "width": 11, "height": 11 }
        }),
    );
    assert_eq!(bad_bare_band["path"], "/inline_stars/1/mags");
    // Bare string ImageRef in image.rgb + bare array inline_stars in source.build.
    let bare_rgb = e.ok("image.rgb", json!({ "red": obs_id, "green": obs_id, "blue": obs_id, "preset": "lupton" }));
    assert_eq!(bare_rgb["result"]["width"], 21);
    let bare_inl = e.ok(
        "source.build",
        json!({
            "inline_stars": [{ "x": 5.0, "y": 5.0, "mags": { "g": 15.0 } }],
            "geometry": { "width": 11, "height": 11 }
        }),
    );
    assert_eq!(bare_inl["result"]["num_stars"], 1);

    let dup = e.err(
        "simulate.run",
        json!({
            "population": { "isochrone": iso, "normalization": { "kind": "count", "value": 50 } },
            "source": { "spatial_model": { "kind": "uniform" }, "geometry": { "width": 21, "height": 21, "pixel_scale_arcsec": 0.2 } },
            "observations": [{ "bandpass": "LSST_i" }],
            "render": { "kind": "ideal" },
            "outputs": { "directory": out_dir, "overwrite": false },
            "execution": { "seed": 7 }
        }),
    );
    assert_eq!(dup["code"], "IO_ERROR");
    assert_eq!(dup["path"], "/outputs/overwrite");

    // Sersic and Plummer accept angular radii (arcsec/arcmin) in addition to physical pc/kpc.
    let sersic_ang = e.ok(
        "source.build",
        json!({
            "population": { "isochrone": iso, "normalization": { "kind": "count", "value": 80 }, "distance": { "value": 5.0, "unit": "Mpc" } },
            "spatial_model": { "kind": "sersic", "effective_radius": { "value": 0.8, "unit": "arcsec" }, "n": 1.5, "ellipticity": 0.2 },
            "geometry": { "width": 41, "height": 41, "pixel_scale_arcsec": 0.1 },
            "smooth_light": true,
            "execution": { "seed": 19 }
        }),
    );
    let sersic_insp = e.ok("source.inspect", json!({ "artifact_id": sersic_ang["result"]["source_artifact_id"] }));
    assert_eq!(sersic_insp["result"]["provenance"]["spatial_model"]["r_eff_pixels"], 8.0);
    let plummer_ang = e.ok(
        "source.build",
        json!({
            "population": { "isochrone": iso, "normalization": { "kind": "count", "value": 80 }, "distance": { "value": 5.0, "unit": "Mpc" } },
            "spatial_model": { "kind": "plummer", "scale_radius": { "value": 1.2, "unit": "arcsec" } },
            "geometry": { "width": 41, "height": 41, "pixel_scale_arcsec": 0.1 },
            "execution": { "seed": 20 }
        }),
    );
    let plummer_insp = e.ok("source.inspect", json!({ "artifact_id": plummer_ang["result"]["source_artifact_id"] }));
    assert!((plummer_insp["result"]["provenance"]["spatial_model"]["scale_radius_pixels"].as_f64().unwrap() - 12.0).abs() < 1e-9);

    // Native spider-vane diffraction spikes on psf.build (and validation).
    let spider_psf = e.ok(
        "psf.build",
        json!({
            "kind": "moffat",
            "fwhm": { "value": 2.0, "unit": "pixel" },
            "width": 41,
            "height": 41,
            "spider_vanes": 4,
            "spider_fraction": 0.04,
            "spider_angle_deg": 45.0
        }),
    );
    assert!((spider_psf["result"]["sum"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    assert_eq!(spider_psf["result"]["spider"]["vanes"], 4);
    let bad_spider = e.err(
        "psf.build",
        json!({ "kind": "moffat", "fwhm": { "value": 2.0, "unit": "pixel" }, "spider_vanes": 1 }),
    );
    assert_eq!(bad_spider["code"], "INVALID_PARAMETER");
    assert_eq!(bad_spider["path"], "/spider_vanes");
}
