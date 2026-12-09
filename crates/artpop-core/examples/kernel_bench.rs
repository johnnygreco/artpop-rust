//! Per-kernel microbenchmark for `artpop-core` (nanoseconds/element & ms).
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
use std::time::Instant;

fn bench<T>(label: &str, iters: usize, items: usize, mut f: impl FnMut() -> T) -> T {
    let mut out = f(); // warmup
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t = Instant::now();
        out = f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    let ms = best * 1e3;
    let ns_per = best * 1e9 / items.max(1) as f64;
    println!("{label:46} {ms:7.2} ms  ({ns_per:6.2} ns/item)");
    out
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

fn main() {
    println!("rayon threads: {}", rayon::current_num_threads());
    let n10 = 10_000_000usize;
    let n2 = 2_000_000usize;
    let n1 = 1_000_000usize;

    // 1. Raw ChaCha8 uniform throughput (10M u64 -> f64)
    let mut ubuf = vec![0.0f64; n10];
    bench("chacha8 uniform 10M (10 threads)", 5, n10, || {
        par_blocks(Seed(1), "u", &[], &mut ubuf, |st, ch| {
            for v in ch.iter_mut() {
                *v = st.uniform();
            }
        });
    });

    // 2. TabulatedInverse::new cold vs cached
    let imf = Imf::kroupa();
    let iso = fixture();
    let tab = bench("TabulatedInverse::new (100k edges)", 5, DEFAULT_NUM_EDGES, || {
        artpop_core::imf::TabulatedInverse::new(&imf, iso.m_min(), iso.m_max(), DEFAULT_NUM_EDGES).unwrap()
    });
    let sampler = Sampler::new(&imf, iso.m_min(), iso.m_max(), SamplingAlgorithm::TabulatedInverse, DEFAULT_NUM_EDGES).unwrap();

    // 3. IMF sample 10M (ChaCha8 + TabulatedInverse::quantile)
    let masses = bench("IMF sample 10M (TabulatedInverse)", 5, n10, || {
        sampler.sample(n10, Seed(2), "m", &[])
    });
    let _ = tab;

    // 4. Isochrone bracket + 2-band eval + fastmath flux sum (10M)
    let cols2 = [iso.mags[1].as_slice(), iso.mags[3].as_slice()];
    let prep = PreparedIsochrone::new(&iso.initial_mass, &cols2);
    bench("isochrone bracket+2band+flux 10M (streaming)", 5, n10, || {
        masses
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
            .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1))
    });

    // 5. Full streaming build 10M stars
    let spec = BuildSpec {
        isochrone: &iso,
        isochrone_identity: serde_json::json!({}),
        normalization: Normalization::Count { value: n10 as u64 },
        imf: Imf::kroupa(),
        distance_pc: 5e6,
        extinction: vec![0.0; 6],
        mag_limit: None,
        add_remnants: true,
        remnant_model: Default::default(),
        mass_tolerance: 0.01,
        algorithm: SamplingAlgorithm::TabulatedInverse,
        num_edges: DEFAULT_NUM_EDGES,
        stopping: artpop_core::imf::StoppingPolicy::WholeBatch,
        max_stars: 50_000_000,
        label: "ssp".into(),
    };
    let (comp, recipe) = bench("population::build_streaming 10M", 5, n10, || {
        pop::build_streaming(&spec, Seed(9), "c0").unwrap()
    });
    bench("SspRecipe::band_sums_many 10M (2 bands)", 5, n10, || {
        recipe.band_sums_many(&iso, &comp, &[1, 3], true).unwrap()
    });

    // 6. Spatial: Sersic 1031^2 grid + Categorical CDF + 2M sample, Plummer 1M, Uniform 10M
    let sm = Model::Sersic { x0: 515.0, y0: 515.0, amplitude: 1.0, r_eff: 51.5, n: 0.8, ellip: 0.3, theta: 2.35 };
    let wg = bench("WeightGrid::from_model Sersic 1031^2", 5, 1031 * 1031, || {
        WeightGrid::from_model(&sm, 1031, 1031, 10_000_000).unwrap()
    });
    let cat = bench("Categorical::new Cdf 1031^2", 5, 1031 * 1031, || {
        Categorical::new(&wg, CategoricalMethod::Cdf)
    });
    bench("sample_categorical Sersic 2M", 5, n2, || {
        sample_categorical(&cat, (1031, 1031), n2, (1025, 1025), (0.0, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::RetainMarked, Draws { seed: Seed(3), stage: "s", keys: &[] }).unwrap()
    });
    bench("sample_plummer 1M", 5, n1, || {
        sample_plummer(n1, 10.3, (2047, 2047), (0.0, 0.0), Coordinates::PixelCentersV1, OutsidePolicy::RetainMarked, Draws { seed: Seed(4), stage: "p", keys: &[] }).unwrap()
    });
    let upos = bench("sample_uniform 10M", 5, n10, || {
        sample_uniform(n10, (2047, 2047), Coordinates::ArtPop012, Draws { seed: Seed(5), stage: "u", keys: &[] })
    });
    bench("deposit 10M uniform -> 2047^2", 5, n10, || {
        deposit(Coordinates::ArtPop012, 2047, 2047, &upos.x, &upos.y, None, None, InvalidPolicy::Error).unwrap()
    });

    // 7. Detector noise 2047^2 (sky = 40627, rn = 4.0) — sparse galaxy vs dense
    let mut exp_img = Image::zeros(2047, 2047);
    for y in 900..1150 {
        for x in 900..1150 {
            exp_img.data[y * 2047 + x] = ((x + y) % 500) as f64 + 10.0;
        }
    }
    let moff = kernel(&Profile::moffat_from_fwhm(3.5, 4.765), 41, 41, &KernelOptions::default()).unwrap().0;
    let gaus = kernel(&Profile::gaussian_from_fwhm(3.5), 41, 41, &KernelOptions::default()).unwrap().0;
    bench("convolve Moffat 41^2 on sparse 2047^2", 5, 2047 * 2047, || {
        convolve(&exp_img, &moff, Boundary::Wrap, Method::Auto, true).unwrap()
    });
    bench("convolve Gaussian 41^2 on sparse 2047^2", 5, 2047 * 2047, || {
        convolve(&exp_img, &gaus, Boundary::Wrap, Method::Auto, true).unwrap()
    });
    bench("realize_counts 2047^2 (sky=40627, rn=4)", 5, 2047 * 2047, || {
        imager::realize_counts(&exp_img, 40627.4, 4.0, Seed(6), "LSST_i").unwrap()
    });
    bench("realize_counts 2047^2 (sky=40627, rn=0)", 5, 2047 * 2047, || {
        imager::realize_counts(&exp_img, 40627.4, 0.0, Seed(6), "LSST_i").unwrap()
    });
    let _ = (BandProperties { name: "i".into(), dlam_angstrom: 1.0, lam_eff_angstrom: 1.0 }, Calibration::Instrumental { zero_points: vec![] }, Instrument { calibration: Calibration::Instrumental { zero_points: vec![] }, read_noise: 0.0, magnitude_system: "AB".into() });
}
