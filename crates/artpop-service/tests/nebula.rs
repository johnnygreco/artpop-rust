//! `nebula.build`: photon bookkeeping, magnitudes, composition, dust and validation.

mod common;

use common::*;
use serde_json::{Value, json};

const HALPHA_PER_SFR: f64 = 1.862e41; // erg/s per Msun/yr, Kennicutt & Evans (2012)

fn request() -> Value {
    json!({
        "geometry": { "width": 300, "height": 300, "pixel_scale_arcsec": 2.0 },
        "distance": { "value": 10, "unit": "Mpc" },
        "inclination_deg": 30,
        "star_formation_rate_msun_yr": 5.0,
        "star_formation": { "kind": "disk", "scale_length_pc": 1500, "outer_edge_pc": 6000 },
        "bands": ["LSST_g", "LSST_r", "LSST_i"],
        "execution": seed("000000000000002a")
    })
}

fn with(mut r: Value, changes: &[(&str, Value)]) -> Value {
    for (p, v) in changes {
        let (parent, key) = p.rsplit_once('/').unwrap();
        r.pointer_mut(parent).unwrap()[key] = v.clone();
    }
    r
}

fn f(v: &Value, p: &str) -> f64 {
    v.pointer(p).and_then(Value::as_f64).unwrap_or_else(|| panic!("no {p} in {v}"))
}

#[test]
fn halpha_follows_the_star_formation_rate() {
    let e = Env::new("nebula-sfr");
    let r = e.ok("nebula.build", request());
    let r = &r["result"];
    let total = f(r, "/derived/halpha_luminosity_erg_s");
    // The calibration assumes 1e4 K gas; the default 8000 K gas gives a few percent more H-alpha per photon.
    assert!((f(r, "/derived/case_b_halpha_luminosity_steady_state_erg_s") / (5.0 * HALPHA_PER_SFR) - 1.0).abs() < 0.05);
    assert!((total / (5.0 * HALPHA_PER_SFR) - 1.0).abs() < 0.25, "{total:.3e}");
    // The frame holds the disk: near and far photons add up, split by the diffuse fraction.
    let near = f(r, "/components/hii_regions/halpha_luminosity_in_frame_erg_s");
    let far = f(r, "/components/diffuse_ionized_gas/halpha_luminosity_in_frame_erg_s");
    assert!((near / (0.63 * total) - 1.0).abs() < 0.01, "{}", near / total);
    assert!((far / (0.37 * total) - 1.0).abs() < 0.01, "{}", far / total);
    // The clusters returned are the ones formed: 5 Msun/yr for 10 Myr.
    let mass: f64 = r["clusters"].as_array().unwrap().iter().map(|c| f(c, "/initial_mass_in_frame_msun")).sum();
    assert!((mass / 5e7 - 1.0).abs() < 0.01, "{mass:.3e}");
}

#[test]
fn narrowband_magnitude_is_the_line_flux() {
    // A narrow band around H-alpha measures F(Halpha) = L / 4 pi d^2 to within the nebular continuum.
    let e = Env::new("nebula-narrow");
    let curve = json!({ "wavelength_angstrom": [6554.61, 6574.61], "throughput": [0.4, 0.4] });
    let r = e.ok("nebula.build", with(request(), &[("/bands", json!(["WFC3_UVIS_F656N"])), ("/throughputs", json!({ "WFC3_UVIS_F656N": curve }))]));
    let c = &r["result"]["components"]["hii_regions"];
    let line = f(c, "/halpha_luminosity_in_frame_erg_s") / (4.0 * std::f64::consts::PI * (1e7 * 3.085_677_6e18f64).powi(2));
    let fnu = 10f64.powf(-0.4 * (f(c, "/apparent_mag/WFC3_UVIS_F656N") + 48.6));
    let share = f(&r["result"], "/bands/WFC3_UVIS_F656N/line_fraction");
    let want = line * 6564.61 / 2.998e18 / (6574.61f64 / 6554.61).ln();
    assert!((fnu * share / want - 1.0).abs() < 2e-3, "{}", fnu * share / want);
    assert!(share > 0.98, "{share}");
}

#[test]
fn sources_compose_render_and_export() {
    let e = Env::new("nebula-compose");
    let r = e.ok("nebula.build", request());
    let gas = id(&r, "source_artifact_id");
    let iso = e.fixture_isochrone();
    let grid = r["result"]["clusters"][0]["spatial_grid_artifact_id"].as_str().unwrap().to_string();
    // Stars placed on the ionizing clusters.
    let stars = e.ok(
        "source.build",
        json!({
            "population": { "isochrone": { "artifact_id": iso }, "normalization": { "kind": "count", "value": 2000 },
                            "distance": { "value": 10, "unit": "Mpc" } },
            "spatial_model": { "kind": "grid", "grid": { "artifact_id": grid } },
            "geometry": request()["geometry"], "execution": seed("0000000000000007")
        }),
    );
    let scene = e.ok("source.compose", json!({ "sources": [{ "artifact_id": id(&stars, "source_artifact_id") }, { "artifact_id": gas }] }));
    let flux = |sid: &str, band: &str| f(&e.ok("image.smooth", json!({ "source": { "artifact_id": sid }, "bandpass": band }))["result"], "/sum");
    let scene = id(&scene, "source_artifact_id");
    for band in ["LSST_g", "LSST_r", "LSST_i"] {
        let want: f64 = ["hii_regions", "diffuse_ionized_gas"]
            .iter()
            .map(|c| 10f64.powf(0.4 * (27.0 - f(&r["result"], &format!("/components/{c}/apparent_mag/{band}")))))
            .sum();
        assert!((flux(&gas, band) / want - 1.0).abs() < 1e-9);
        assert!(flux(&scene, band) >= want * (1.0 - 1e-9));
    }
    // A bundle carries the light grids it needs into an empty store.
    let dir = e.path("bundle");
    e.ok("artifact.export", json!({ "artifact_id": gas, "format": "bundle", "destination": dir }));
    let other = Env::new("nebula-import");
    let dst = other.path("bundle");
    copy(std::path::Path::new(&dir), std::path::Path::new(&dst));
    let got = other.ok("artifact.import", json!({ "format": "bundle", "path": dst }));
    let got = got["result"]["artifact_id"].as_str().unwrap();
    let sum = f(&other.ok("image.smooth", json!({ "source": { "artifact_id": got }, "bandpass": "LSST_r" }))["result"], "/sum");
    assert!((sum / flux(&gas, "LSST_r") - 1.0).abs() < 1e-12);
}

fn copy(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for x in std::fs::read_dir(from).unwrap() {
        let x = x.unwrap();
        let t = to.join(x.file_name());
        if x.path().is_dir() { copy(&x.path(), &t) } else { std::fs::copy(x.path(), t).map(|_| ()).unwrap() }
    }
}

#[test]
fn dust_dims_the_gas() {
    let e = Env::new("nebula-dust");
    let flat = |v: f64| {
        let r = e.ok("spatial.evaluate", json!({ "model": { "kind": "constant", "amplitude": v }, "grid": { "width": 300, "height": 300 } }));
        id(&r, "image_artifact_id")
    };
    // Half the light behind A_V = 2.
    let map = e.ok("dust.map-build", json!({ "av_levels": [0.0, 2.0], "light_images": [{ "artifact_id": flat(1.0) }, { "artifact_id": flat(1.0) }] }));
    let dust = json!({ "map": { "artifact_id": id(&map, "dust_map_artifact_id") }, "extinction_law": { "kind": "ratios", "a_band_over_a_v": { "LSST_g": 1.2, "LSST_r": 0.85, "LSST_i": 0.6 } } });
    let sum = |r: Value| f(&e.ok("image.smooth", json!({ "source": { "artifact_id": id(&r, "source_artifact_id") }, "bandpass": "LSST_r" }))["result"], "/sum");
    let clear = sum(e.ok("nebula.build", request()));
    let dim = sum(e.ok("nebula.build", with(request(), &[("/dust", dust)])));
    let want = 0.5 + 0.5 * 10f64.powf(-0.4 * 2.0 * 0.85);
    assert!((dim / clear - want).abs() < 0.003, "{} vs {want}", dim / clear);
    // Birth clouds redden the gas.
    let r = e.ok("nebula.build", with(request(), &[("/birth_cloud_a_v", json!(1.0))]));
    let c = e.ok("nebula.build", request());
    let da = |b: &str| {
        let p = format!("/result/components/hii_regions/apparent_mag/{b}");
        f(&r, &p) - f(&c, &p)
    };
    assert!(da("LSST_g") > da("LSST_r") && (0.7..0.95).contains(&da("LSST_r")), "{}", da("LSST_r"));
}

#[test]
fn physical_inputs_change_the_gas_as_expected() {
    let e = Env::new("nebula-physics");
    let radius = |n: f64| {
        let r = e.ok("nebula.build", with(request(), &[("/gas", json!({ "density_cm3": n, "density_scatter_dex": 0 }))]));
        f(&r["result"], "/brightest_regions/0/radius_pc")
    };
    assert!(radius(1.0) > 2.0 * radius(30.0));
    let share = |o: f64, band: &str, line: &str| {
        let r = e.ok("nebula.build", with(request(), &[("/gas", json!({ "oxygen_abundance": o }))]));
        f(&r["result"]["bands"][band]["line_shares"], &format!("/{line}"))
    };
    assert!(share(8.1, "LSST_g", "[OIII]5007") > 2.0 * share(8.8, "LSST_g", "[OIII]5007"));
    assert!(share(8.8, "LSST_r", "[NII]6584") > 2.0 * share(8.1, "LSST_r", "[NII]6584"));
}

#[test]
fn star_formation_can_follow_a_map() {
    let e = Env::new("nebula-map");
    let mut rows = vec![vec![0.0; 100]; 100];
    rows[20][70] = 1.0;
    let g = e.ok("spatial.grid-build", json!({ "weights_yx": rows, "width": 100, "height": 100 }));
    let grid = json!({ "kind": "grid", "grid": { "artifact_id": id(&g, "spatial_grid_artifact_id") } });
    let r = e.ok(
        "nebula.build",
        with(
            request(),
            &[
                ("/star_formation", grid.clone()),
                ("/clusters", json!({ "complex_msun": null })),
                ("/geometry/width", json!(100)),
                ("/geometry/height", json!(100)),
            ],
        ),
    );
    for b in r["result"]["brightest_regions"].as_array().unwrap() {
        assert!((f(b, "/x_pixel") - 70.0).abs() <= 0.5 && (f(b, "/y_pixel") - 20.0).abs() <= 0.5);
    }
    assert_eq!(e.err("nebula.build", with(request(), &[("/star_formation", grid)]))["code"], "SHAPE_MISMATCH");
}

#[test]
fn gpu_backend_agrees_or_is_refused() {
    let e = Env::new("nebula-gpu");
    let close_up = |b: &str| with(request(), &[("/backend", json!(b)), ("/geometry/pixel_scale_arcsec", json!(0.1)), ("/list_regions", json!(1))]);
    let cpu = e.ok("nebula.build", close_up("cpu"));
    assert_eq!(cpu["result"]["backend"]["kind"], "cpu");
    let mag = "/result/components/hii_regions/apparent_mag/LSST_r";
    // `auto` always works.
    assert!((f(&e.ok("nebula.build", close_up("auto")), mag) - f(&cpu, mag)).abs() < 1e-4);
    #[cfg(not(feature = "gpu"))]
    {
        assert_eq!(e.err("nebula.build", close_up("gpu"))["path"], "/backend");
        assert_eq!(invalid(&e, close_up("gpu"))["path"], "/request/backend");
    }
    // Unresolved or smooth regions never open a GPU, and the source is the one the CPU makes.
    let smooth = |b: &str| with(close_up(b), &[("/gas", json!({ "mach": 0 }))]);
    let unresolved = |b: &str| with(request(), &[("/backend", json!(b)), ("/geometry/pixel_scale_arcsec", json!(20.0))]);
    let cpu = [id(&e.ok("nebula.build", smooth("cpu")), "source_artifact_id"), id(&e.ok("nebula.build", unresolved("cpu")), "source_artifact_id")];
    for b in if cfg!(feature = "gpu") { &["auto", "gpu"][..] } else { &["auto"][..] } {
        for (req, want) in [smooth(b), unresolved(b)].into_iter().zip(&cpu) {
            let r = e.ok("nebula.build", req);
            assert_eq!(r["result"]["backend"]["kind"], "cpu");
            assert_eq!(r["warnings"], json!([]));
            assert_eq!(&id(&r, "source_artifact_id"), want);
        }
    }
}

fn invalid(e: &Env, r: Value) -> Value {
    e.err("system.validate", json!({ "operation": "nebula.build", "request": with_version(r) }))
}

#[test]
fn zero_padded_throughput_gives_the_same_magnitude() {
    let e = Env::new("nebula-padding");
    let run = |w: Value, t: Value| {
        let curve = json!({ "ha": { "wavelength_angstrom": w, "throughput": t } });
        let r = e.ok("nebula.build", with(request(), &[("/bands", json!(["ha"])), ("/throughputs", curve)]));
        let flux = f(&e.ok("image.smooth", json!({ "source": { "artifact_id": id(&r, "source_artifact_id") }, "bandpass": "ha" }))["result"], "/sum");
        (f(&r["result"], "/components/hii_regions/apparent_mag/ha"), f(&r["result"], "/bands/ha/line_fraction"), flux)
    };
    let a = run(json!([6564.11, 6564.61, 6565.11]), json!([0, 1, 0]));
    let b = run(json!([3282.305, 6564.11, 6564.61, 6565.11, 13129.22]), json!([0, 0, 1, 0, 0]));
    assert_eq!(a, b);
    assert!(a.1 > 0.99 && a.2 > 0.0, "{a:?}");
}

#[test]
fn luminosities_follow_line_overrides() {
    let e = Env::new("nebula-override");
    let run = |ratio: f64| {
        e.ok(
            "nebula.build",
            with(
                request(),
                &[("/geometry/width", json!(100)), ("/geometry/height", json!(100)), ("/lines", json!([{ "name": "Halpha", "flux_over_hbeta": ratio }]))],
            ),
        )["result"]
            .clone()
    };
    let (none, one, two) = (run(0.0), run(1.0), run(2.0));
    for p in [
        "/components/hii_regions/halpha_luminosity_in_frame_erg_s",
        "/components/diffuse_ionized_gas/halpha_luminosity_in_frame_erg_s",
        "/brightest_regions/0/halpha_luminosity_erg_s",
        "/derived/halpha_luminosity_erg_s",
    ] {
        assert_eq!(f(&none, p), 0.0, "{p}");
        assert!(f(&one, p) > 0.0 && (f(&two, p) / f(&one, p) - 2.0).abs() < 1e-12, "{p}");
    }
    let calibration = "/derived/case_b_halpha_luminosity_steady_state_erg_s";
    assert_eq!(f(&none, calibration), f(&two, calibration));
}

#[test]
fn limits_are_checked_before_work_starts() {
    let e = Env::new("nebula-limits");
    let small = |more: &[(&str, Value)]| {
        let r = with(request(), &[("/geometry/width", json!(50)), ("/geometry/height", json!(50))]);
        with(r, more)
    };
    let refused = |r: Value, path: &str| {
        for (err, path) in [(e.err("nebula.build", r.clone()), path.to_string()), (invalid(&e, r), format!("/request{path}"))] {
            assert_eq!(err["code"], "RESOURCE_LIMIT", "{err}");
            assert_eq!(err["path"].as_str().unwrap_or("/request"), if path.is_empty() { "/request" } else { &path }, "{err}");
        }
    };
    refused(small(&[("/execution/max_grid_pixels", json!(16))]), "/geometry");
    refused(small(&[("/clusters", json!({ "min_msun": 1e-110, "slope": 4 }))]), "/clusters/min_msun");
    // The diffuse layer's transforms count only when it is drawn.
    let tight = ("/execution/max_memory_bytes", json!(200_000_000));
    refused(small(std::slice::from_ref(&tight)), "");
    e.ok("nebula.build", small(&[tight, ("/diffuse", json!({ "photon_fraction": 0 }))]));
    // A star formation map adds its weights and sampler: 16 bytes a cell.
    let n = 1000;
    let img = e.ok("spatial.evaluate", json!({ "model": { "kind": "constant", "amplitude": 1.0 }, "grid": { "width": n, "height": n } }));
    let g = e.ok("spatial.grid-build", json!({ "weights_image": { "artifact_id": id(&img, "image_artifact_id") }, "width": n, "height": n }));
    let map = json!({ "kind": "grid", "grid": { "artifact_id": id(&g, "spatial_grid_artifact_id") } });
    let need = |changes: &[(&str, Value)]| {
        let r = with(request(), &[("/geometry/width", json!(n)), ("/geometry/height", json!(n)), ("/execution/max_memory_bytes", json!(1_000_000))]);
        f(&invalid(&e, with(r, changes)), "/details/required_bytes")
    };
    assert!((16e6..17e6).contains(&(need(&[("/star_formation", map)]) - need(&[]))));
}

#[test]
fn results_are_reproducible_and_bad_input_is_refused() {
    let e = Env::new("nebula-errors");
    let a = id(&e.ok("nebula.build", request()), "source_artifact_id");
    assert_eq!(a, id(&e.ok("nebula.build", request()), "source_artifact_id"));
    let other = with(request(), &[("/execution", seed("000000000000002b"))]);
    assert_ne!(a, id(&e.ok("nebula.build", other), "source_artifact_id"));
    for (change, path) in [
        (("/star_formation_rate_msun_yr", json!(0)), "/star_formation_rate_msun_yr"),
        (("/gas", json!({ "oxygen_abundance": 9.5 })), "/gas/oxygen_abundance"),
        (("/gas", json!({ "electron_temperature_k": 100 })), "/gas/electron_temperature_k"),
        (("/diffuse", json!({ "photon_fraction": 1.0 })), "/diffuse/photon_fraction"),
        (("/clusters", json!({ "complex_msun": [2.0, 1.0] })), "/clusters/complex_msun"),
        (("/clusters", json!({ "min_msun": 1.0, "cutoff_msun": 0.5 })), "/clusters/cutoff_msun"),
        (("/star_formation_rate_msun_yr", json!(1e5)), "/clusters/min_msun"),
        (("/bands", json!(["nope"])), "/bands/0"),
        (("/lines", json!([{ "name": "x", "flux_over_hbeta": 1 }])), "/lines/0"),
    ] {
        let err = e.err("nebula.build", with(request(), std::slice::from_ref(&change)));
        assert_eq!(err["path"], path, "{err}");
        let v = e.err("system.validate", json!({ "operation": "nebula.build", "request": with_version(with(request(), &[change])) }));
        assert_eq!(v["path"], format!("/request{path}"), "{v}");
    }
    let v = e.ok("system.validate", json!({ "operation": "nebula.build", "request": with_version(request()) }));
    assert!(v["result"].to_string().contains("expected_clusters"), "{v}");
}
