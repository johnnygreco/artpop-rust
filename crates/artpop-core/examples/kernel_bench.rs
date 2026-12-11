//! Reproducible per-kernel microbenchmark for `artpop-core`.
//!
//! Usage:
//!   cargo run --release --example kernel_bench -- [--json] [--iters 7] [--warmup 2] [--filter SUBSTR]
//!
//! Honors `RAYON_NUM_THREADS` for repeatable thread-count scaling.

use artpop_core::convolve::{Boundary, Method, convolve};
use artpop_core::fastmath;
use artpop_core::image::{Image, InvalidPolicy, deposit};
use artpop_core::imager::{self, BandProperties, Calibration, Instrument};
use artpop_core::imf::{DEFAULT_NUM_EDGES, Imf, Sampler, SamplingAlgorithm};
use artpop_core::isochrone::{Isochrone, PreparedIsochrone};
use artpop_core::population::{self as pop, BuildSpec, Normalization};
use artpop_core::psf::{KernelOptions, Profile, kernel};
use artpop_core::rng::{BLOCK, Seed, par_blocks};
use artpop_core::spatial::{Categorical, CategoricalMethod, Coordinates, Draws, Model, OutsidePolicy, WeightGrid, sample_categorical, sample_plummer, sample_uniform};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::hint::black_box;
use std::time::Instant;

struct Opts {
    json: bool,
    iters: usize,
    warmup: usize,
    filter: Option<String>,
}

fn parse_opts() -> Opts {
    let usage = "Usage: kernel_bench [--json] [--iters N] [--warmup W] [--filter SUBSTR]";
    let mut opts = Opts { json: false, iters: 7, warmup: 2, filter: None };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--json" => opts.json = true,
            "--iters" => {
                let raw = args.next().unwrap_or_else(|| {
                    eprintln!("--iters requires a positive integer. {usage}");
                    std::process::exit(2);
                });
                let n: usize = raw.parse().unwrap_or(0);
                if n == 0 {
                    eprintln!("Invalid --iters '{raw}' (must be >= 1). {usage}");
                    std::process::exit(2);
                }
                opts.iters = n;
            }
            "--warmup" => {
                let raw = args.next().unwrap_or_else(|| {
                    eprintln!("--warmup requires a non-negative integer. {usage}");
                    std::process::exit(2);
                });
                opts.warmup = raw.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --warmup '{raw}' (must be >= 0). {usage}");
                    std::process::exit(2);
                });
            }
            "--filter" => {
                opts.filter = Some(args.next().unwrap_or_else(|| {
                    eprintln!("--filter requires a substring argument. {usage}");
                    std::process::exit(2);
                }));
            }
            other => {
                eprintln!("Unknown argument '{other}'. {usage}");
                std::process::exit(2);
            }
        }
    }
    opts
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = p * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

fn fixture() -> Isochrone {
    let text = include_str!("../../../fixtures/lsst_feh_m1.00_10gyr_iso.csv");
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); header.len()];
    for line in lines {
        for (i, v) in line.split(',').enumerate() {
            cols[i].push(v.parse().unwrap());
        }
    }
    let get = |name: &str| cols[header.iter().position(|h| *h == name).unwrap()].clone();
    let filters: Vec<String> = ["LSST_u", "LSST_g", "LSST_r", "LSST_i", "LSST_z", "LSST_y"].iter().map(|s| s.to_string()).collect();
    Isochrone {
        initial_mass: get("initial_mass"),
        current_mass: get("star_mass"),
        mags: filters.iter().map(|f| get(f)).collect(),
        filters,
        magnitude_system: "AB".into(),
        eep: Some(get("EEP")),
        log_l: Some(get("log_L")),
        log_teff: Some(get("log_Teff")),
        extra: vec![],
        metadata: serde_json::json!({}),
    }
}

fn run_bench<F: FnMut() -> f64>(opts: &Opts, records: &mut Vec<Value>, id: &str, label: &str, items: usize, mut f: F) {
    if let Some(ref flt) = opts.filter
        && !id.contains(flt.as_str())
        && !label.contains(flt.as_str())
    {
        return;
    }
    for _ in 0..opts.warmup {
        black_box(f());
    }
    let mut samples = Vec::with_capacity(opts.iters);
    let mut checksum = 0.0;
    for _ in 0..opts.iters {
        let t = Instant::now();
        checksum = black_box(f());
        samples.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);
    let median_ms = percentile_sorted(&sorted, 0.5);
    let p25 = percentile_sorted(&sorted, 0.25);
    let p75 = percentile_sorted(&sorted, 0.75);
    let min_ms = sorted[0];
    let max_ms = sorted[sorted.len() - 1];
    let ns_per_item = median_ms * 1e6 / items.max(1) as f64;
    if !opts.json {
        println!("{label:46} med={median_ms:7.2} ms  min={min_ms:7.2} ms  iqr={:5.2} ms  ({ns_per_item:6.2} ns/item)", p75 - p25);
    }
    records.push(json!({
        "id": id,
        "label": label,
        "items": items,
        "median_ms": median_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "iqr_ms": p75 - p25,
        "ns_per_item": ns_per_item,
        "samples_ms": samples,
        "checksum": if checksum.is_finite() { json!(checksum) } else { Value::Null },
    }));
}

fn main() {
    let opts = parse_opts();
    let threads = rayon::current_num_threads();
    let mut records: Vec<Value> = Vec::new();

    if !opts.json {
        println!("rayon threads: {threads}  (warmup={}, iters={})", opts.warmup, opts.iters);
    }

    let n10 = 10_000_000usize;
    let n2 = 2_000_000usize;
    let n1 = 1_000_000usize;

    // 1. Raw ChaCha8 uniform throughput (10M u64 -> f64)
    {
        let mut ubuf = vec![0.0f64; n10];
        run_bench(&opts, &mut records, "chacha8_uniform_10m", "chacha8 uniform 10M", n10, || {
            par_blocks(Seed(1), "u", &[], &mut ubuf, |st, ch| {
                for v in ch.iter_mut() {
                    *v = st.uniform();
                }
            });
            ubuf[0] + ubuf[n10 - 1]
        });
    }

    // 2. TabulatedInverse::new cold build
    let imf = Imf::kroupa();
    let iso = fixture();
    run_bench(&opts, &mut records, "imf_tabulated_build", "TabulatedInverse::new (100k edges)", DEFAULT_NUM_EDGES, || {
        let t = artpop_core::imf::TabulatedInverse::new(&imf, iso.m_min(), iso.m_max(), DEFAULT_NUM_EDGES).unwrap();
        t.quantile(0.5)
    });

    // 3. IMF sample 10M
    let sampler = Sampler::new(&imf, iso.m_min(), iso.m_max(), SamplingAlgorithm::TabulatedInverse, DEFAULT_NUM_EDGES).unwrap();
    let masses = sampler.sample(n10, Seed(2), "m", &[]);
    run_bench(&opts, &mut records, "imf_sample_10m", "IMF sample 10M (TabulatedInverse)", n10, || {
        let v = sampler.sample(n10, Seed(2), "m", &[]);
        v[0] + v[v.len() - 1]
    });

    // 4. Isochrone bracket + 2-band eval + fastmath flux sum (10M)
    {
        let cols2 = [iso.mags[1].as_slice(), iso.mags[3].as_slice()];
        let prep = PreparedIsochrone::new(&iso.initial_mass, &cols2);
        run_bench(&opts, &mut records, "isochrone_2band_flux_10m", "isochrone bracket+2band+flux 10M", n10, || {
            let (f, q) = masses
                .par_chunks(BLOCK)
                .map_init(
                    || (vec![0u32; BLOCK], vec![0.0f64; BLOCK]),
                    |(br, mags), ms| {
                        let len = ms.len();
                        prep.brackets_into(ms, &mut br[..len]);
                        prep.eval_column_into(0, ms, &br[..len], &mut mags[..len]);
                        let a = fastmath::sum_flux_moments_uniform_offset(&mags[..len], 28.5);
                        prep.eval_column_into(1, ms, &br[..len], &mut mags[..len]);
                        let b = fastmath::sum_flux_moments_uniform_offset(&mags[..len], 28.5);
                        (a.0 + b.0, a.1 + b.1)
                    },
                )
                .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));
            f + q
        });
    }

    // 5. Full streaming build 10M stars + streaming photometry
    let spec = BuildSpec {
        isochrone: &iso,
        isochrone_identity: serde_json::json!({}),
        normalization: Normalization::Count { value: n10 as u64 },
        imf: Imf::kroupa(),
        distance_pc: 5e6,
        extinction: vec![0.0; 6],
        mag_limit: None,
        resolved: true,
        add_remnants: true,
        remnant_model: Default::default(),
        mass_tolerance: 0.01,
        algorithm: SamplingAlgorithm::TabulatedInverse,
        num_edges: DEFAULT_NUM_EDGES,
        stopping: artpop_core::imf::StoppingPolicy::WholeBatch,
        mode: pop::SamplingMode::ArtPop012,
        max_stars: 50_000_000,
        label: "ssp".into(),
    };
    let (comp, recipe) = pop::build_streaming(&spec, Seed(9), "c0").unwrap();
    run_bench(&opts, &mut records, "population_build_streaming_10m", "population::build_streaming 10M (6 bands)", n10, || {
        pop::build_streaming(&spec, Seed(9), "c0").unwrap().0.total_mass
    });
    {
        let mut comp_no_cache = comp.clone();
        comp_no_cache.discrete_flux1_abs.clear();
        comp_no_cache.discrete_flux2_abs.clear();
        run_bench(&opts, &mut records, "population_photometry_stream_10m", "SspRecipe::band_sums_many 10M (2 bands)", n10, || {
            let s = recipe.band_sums_many(&iso, &comp_no_cache, &[1, 3], true).unwrap();
            s[0].total_mag() + s[1].total_mag()
        });
    }

    // 6. Spatial: Sersic 1031^2 grid + Categorical CDF + 2M sample, Plummer 1M, Uniform 10M
    let sm = Model::Sersic { x0: 515.0, y0: 515.0, amplitude: 1.0, r_eff: 51.5, n: 0.8, ellip: 0.3, theta: 2.35 };
    let wg = WeightGrid::from_model(&sm, 1031, 1031, 10_000_000).unwrap();
    let cat = Categorical::new(&wg, CategoricalMethod::Cdf);
    run_bench(&opts, &mut records, "sersic_grid_1031", "WeightGrid::from_model Sersic 1031^2", 1031 * 1031, || {
        WeightGrid::from_model(&sm, 1031, 1031, 10_000_000).unwrap().total
    });
    run_bench(&opts, &mut records, "categorical_cdf_1031", "Categorical::new Cdf 1031^2", 1031 * 1031, || {
        let c = Categorical::new(&wg, CategoricalMethod::Cdf);
        let mut st = Seed(1).stream("t", &[]);
        c.draw(&mut st) as f64
    });
    run_bench(&opts, &mut records, "sample_sersic_2m", "sample_categorical Sersic 2M", n2, || {
        let p = sample_categorical(&cat, (1031, 1031), n2, (1025, 1025), (0.0, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::RetainMarked, Draws { seed: Seed(3), stage: "s", keys: &[] }).unwrap();
        p.x[0] + p.y[p.len() - 1]
    });
    run_bench(&opts, &mut records, "sample_plummer_1m", "sample_plummer 1M", n1, || {
        let p = sample_plummer(n1, 10.3, (2047, 2047), (0.0, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::RetainMarked, Draws { seed: Seed(4), stage: "p", keys: &[] }).unwrap();
        p.x[0] + p.y[p.len() - 1]
    });
    let upos = sample_uniform(n10, (2047, 2047), Coordinates::ArtPop012, Draws { seed: Seed(5), stage: "u", keys: &[] });
    run_bench(&opts, &mut records, "sample_uniform_10m", "sample_uniform 10M", n10, || {
        let p = sample_uniform(n10, (2047, 2047), Coordinates::ArtPop012, Draws { seed: Seed(5), stage: "u", keys: &[] });
        p.x[0] + p.y[p.len() - 1]
    });
    run_bench(&opts, &mut records, "deposit_uniform_10m_2047", "deposit 10M uniform -> 2047^2", n10, || {
        deposit(Coordinates::ArtPop012, 2047, 2047, &upos.x, &upos.y, None, None, InvalidPolicy::Error).unwrap().0.sum()
    });

    // 7. Convolution (sparse + dense Moffat & Gaussian 41^2 on 2047^2) & detector noise
    let mut sparse_img = Image::zeros(2047, 2047);
    for y in 900..1150 {
        for x in 900..1150 {
            sparse_img.data[y * 2047 + x] = ((x + y) % 500) as f64 + 10.0;
        }
    }
    let dense_img = Image::new(2047, 2047, (0..2047 * 2047).map(|i| (i % 97) as f64 + 1.0).collect()).unwrap();
    let moff = kernel(&Profile::moffat_from_fwhm(3.5, 4.765), 41, 41, &KernelOptions::default()).unwrap().0;
    let gaus = kernel(&Profile::gaussian_from_fwhm(3.5), 41, 41, &KernelOptions::default()).unwrap().0;
    run_bench(&opts, &mut records, "convolve_moffat_sparse_2047", "convolve Moffat 41^2 on sparse 2047^2", 2047 * 2047, || {
        convolve(&sparse_img, &moff, Boundary::Wrap, Method::Auto, true).unwrap().0.sum()
    });
    run_bench(&opts, &mut records, "convolve_moffat_dense_2047", "convolve Moffat 41^2 on dense 2047^2", 2047 * 2047, || {
        convolve(&dense_img, &moff, Boundary::Wrap, Method::Auto, true).unwrap().0.sum()
    });
    run_bench(&opts, &mut records, "convolve_gaussian_sparse_2047", "convolve Gaussian 41^2 on sparse 2047^2", 2047 * 2047, || {
        convolve(&sparse_img, &gaus, Boundary::Wrap, Method::Auto, true).unwrap().0.sum()
    });
    run_bench(&opts, &mut records, "realize_counts_2047_rn4", "realize_counts 2047^2 (sky=40627, rn=4)", 2047 * 2047, || {
        imager::realize_counts(&sparse_img, 40627.4, 4.0, Seed(6), "LSST_i").unwrap().sum()
    });
    run_bench(&opts, &mut records, "realize_counts_2047_rn0", "realize_counts 2047^2 (sky=40627, rn=0)", 2047 * 2047, || {
        imager::realize_counts(&sparse_img, 40627.4, 0.0, Seed(6), "LSST_i").unwrap().sum()
    });

    let _ = (BandProperties { name: "i".into(), dlam_angstrom: 1.0, lam_eff_angstrom: 1.0 }, Calibration::Instrumental { zero_points: vec![] }, Instrument { calibration: Calibration::Instrumental { zero_points: vec![] }, read_noise: 0.0, magnitude_system: "AB".into() });

    if opts.json {
        let out = json!({
            "schema_version": "1",
            "threads": threads,
            "warmup": opts.warmup,
            "iters": opts.iters,
            "kernels": records,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
    }
}
