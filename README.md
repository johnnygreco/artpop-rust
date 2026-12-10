# artpop-rust

A Rust port of [ArtPop](https://github.com/ArtificialStellarPopulations/ArtPop) 0.1.2 (commit [`38a8869`](https://github.com/ArtificialStellarPopulations/ArtPop/commit/38a886906ed175d0205bf48b6dc03f54aeb4a81a)). It builds artificial stellar populations and mock images, and exposes every capability through one typed operation registry. That registry is served by a command-line interface (`artpop-rust`) and by an MCP server (`artpop-rust mcp serve`) for agents. Scientific code is Rust only; the single native dependency is CFITSIO for FITS, vendored and statically linked. There is no Python runtime.

**Status:** all 69 operations (the 68 original operations in the [CLI/MCP contract](docs/CLI_MCP_CONTRACT.md) plus `psf.transform`) are implemented and covered by tests, along with native King (1962) profiles, exact `effective_area_m2` filter calibration, per-band empirical PSFs in `simulate.run`, HDR/white-balanced `image.rgb`, curated MCP tool profiles, and bundled Agent Skills in [`skills/`](skills/). Parity with ArtPop and performance were measured against the built binary; see [Implementation status](docs/IMPLEMENTATION_STATUS.md) and [Benchmark results](docs/BENCHMARK_RESULTS.md).

## Try it with your AI agent

Paste this prompt into **Claude Code, Cursor, Codex, OpenCode, Windsurf, or Gemini CLI** and replace `<object to simulate>` with anything made of stars (e.g., `Omega Centauri`, `a dwarf spiral galaxy`, `the Sombrero Galaxy with Roman`, `an ultra-diffuse galaxy with Rubin/LSST`):

> Install `artpop-rust` (`uv tool install artpop-rust` or `curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh`), initialize a project workspace (e.g. `artpop-rust init ./artpop-rust-simulation`) with its project-level skills (unless I ask for global), read the `simulate-astro-object` skill, and simulate **`<object to simulate>`**. Visually inspect the result and save a pretty, shareable PNG (only keep FITS files if I ask).

Why this works out of the box in a single session:
- `artpop-rust init ./artpop-rust-simulation` creates the project workspace, detects the active/installed AI harness, and installs all 5 version-locked Agent Skills at the project level with portable relative links (no client restart required — drive via CLI immediately).
- `simulate.run` supports `outputs.rgb` with scale-invariant **`auto_stretch`** so one call writes a clean, presentation-grade color PNG directly from memory (no intermediate FITS clutter unless `export_formats: ["fits"]` is requested).

## Install

### Recommended: `uv` (native Rust binary wheel from PyPI, zero Python runtime)

```bash
uv tool install artpop-rust
artpop-rust init ./artpop-rust-simulation   # project workspace + bundled skills (zero restart)
# Or global skills + MCP config:
artpop-rust setup
```

Or run ephemerally with zero install via `uvx`:

```bash
uvx artpop-rust init ./artpop-rust-simulation
uvx artpop-rust rgb out.png F062=a.fits F106=b.fits F184=c.fits --preset cluster
```

### Standalone binary (`curl | sh`) or from source

```bash
# Prebuilt binary (Linux x86_64/arm64, macOS Apple Silicon/Intel) with SHA-256 verification
curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh

# Install binary AND run one-command agent setup (skills + MCP config)
curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh -s -- --setup
```

Or build from source (needs Rust >= 1.88, a C/C++ compiler, CMake >= 3.5):

```bash
cargo build --release
```

## Quick start

```bash
B=artpop-rust                               # or ./target/release/artpop-rust

$B setup                                    # auto-detect Cursor/Claude/Codex, install skills, wire MCP (--dry-run to preview)
$B skills list                              # list embedded Agent Skills (`skills install` installs without touching MCP)
$B rgb m13.png F062=a.fits F106=b.fits F184=c.fits --preset cluster   # one-line Rector/STScI multi-band RGB render

$B operations                               # all 69 operations and their MCP tool names (filter by domain: `$B operations population`)
$B population --help                        # list every operation in a domain
$B population build --help                  # schema-driven fields, defaults, and runnable JSON example
$B example simulate.run                     # print a ready-to-run JSON request for any operation

# Import the bundled test isochrone, sample a population, place it, and observe it.
ISO=$($B isochrone import --input examples/isochrone-import.json --get /result/isochrone_artifact_id)
POP=$($B population build --input examples/population.json --set isochrone.artifact_id=$ISO \
        --seed 42 --get /result/population_artifact_id)
$B population photometry --set artifact_id=$POP --format text
$B simulate run --input examples/simulate-artificial.json --set population.isochrone.artifact_id=$ISO \
        --set outputs.directory=out --format text          # FITS planes + PNG previews in ./out

examples/run.sh                              # the same chain as a script

# Streaming batch session over one warm cached process (zero startup overhead; --ephemeral skips disk)
$B --ephemeral batch --input -

# MCP over stdio (defaults: --profile core, ~/.artpop-rust/{artifacts,data}, safe cwd allowed, inline PNG previews, warm LRU cache)
$B mcp serve
$B mcp config                                # harness-agnostic config snippet (--style json | toml | command)

# MIST grids are explicit data (MIST v2.5 alpha-enhanced default; stored in ~/.artpop-rust/data; pass --set version=1.2 for ArtPop 0.1.2 parity).
$B data fetch --set photometric_system=LSST
$B data fetch --set photometric_system=Roman                                  # MIST v2.5 native AB Roman (Roman_F062..Roman_F213, [a/Fe] -0.2..+0.6)
```

### Bundled Agent Skills

Ready-to-install skills for Cursor, Claude Code, Codex, and other Agent Skills clients are both embedded directly in the `artpop-rust` binary and published under top-level [`skills/`](skills/):

```bash
# Built-in (version-locked to your installed binary; auto-detects active/installed AI harnesses)
artpop-rust init ./artpop-rust-simulation   # project workspace + project-level skills (default, zero restart)
artpop-rust skills install                  # install project-level skills into cwd (`--global` for $HOME)
artpop-rust skills show                     # print the primary `simulate-astro-object` playbook directly
artpop-rust setup                           # global skills + MCP config for Cursor / Claude Code / Codex

# Or via the open Skills CLI
npx skills add johnnygreco/artpop-rust
```

- [`skills/simulate-astro-object`](skills/simulate-astro-object/SKILL.md) — primary end-to-end playbook to simulate any star cluster, galaxy, or starfield across Rubin/LSST, Roman, JWST, HST, and HSC and render a shareable PNG (with optional FITS).
- [`skills/artpop-operator`](skills/artpop-operator/SKILL.md) — driving `artpop-rust` cleanly over CLI or MCP (`simulate.run`, `batch --ephemeral`, `MJy/sr` calibration, artifact reuse).
- [`skills/observatory-roman-wfi`](skills/observatory-roman-wfi/SKILL.md) — official NASA GSFC PSFs, `RomanSpaceTelescope/roman-technical-information` effective areas & zero points, coadd PSF broadening (`psf.transform`), and a 1-command kit fetcher ([`fetch_roman_kit.py`](skills/observatory-roman-wfi/scripts/fetch_roman_kit.py)).
- [`skills/astro-scene-modeling`](skills/astro-scene-modeling/SKILL.md) — King globular clusters, extended blue horizontal branches, multi-component spiral galaxies (with `Grid` smooth light), foreground MW starfields, and parity checks.
- [`skills/astro-rgb-rendering`](skills/astro-rgb-rendering/SKILL.md) — scale-invariant auto-stretch, region/star white-balanced HDR `image.rgb` composites, and visual QA loops.

Every command prints one JSON result envelope on stdout (`--format text` for a human summary with elapsed time and peak RSS). Diagnostics go to stderr. Exit codes are 0 for success, 2 for validation errors, 3 for missing data, 4 for resource limits, 5 for I/O or network errors, 6 for numerical failures, 7 for job conflicts, and 130 for cancellation. Producing operations return content-addressed artifact IDs (`sha256:…`) that later requests reference; files are written only by `artifact.export` and `simulate.run`. Stochastic operations require `execution.seed` (16 hex digits in JSON; the CLI `--seed` flag also accepts integers like `--seed 42`, `0x` hex, or `--random-seed`), and identical requests yield identical artifacts. Use `--set KEY=JSON` to fill fields absent from `--input`, or `--override KEY=JSON` to explicitly replace template fields. MIST grids are never downloaded implicitly. Register one with `data import` or fetch it with `data fetch`; every read of a registered file is digest-verified. See [examples/](examples/) for complete requests.

## Verification

- **Rust tests:** 119, covering unit, accuracy (`<= 2` ULP fastmath, bit-exact NEON ChaCha8, bit-exact fused detector noise, guide-table CDF/IMF, separable/sparse FFT, streaming populations), deviation-regression, workflow, bundle round-trip, coverage, CLI, and MCP-client tests (`cargo test --workspace`). Each of the 69 operations is exercised directly. Unit tests also pin the FITS encoder to CFITSIO's bytes and the parallel histogram, sums, samplers, and CSV parser to their sequential forms.
- **Python reference comparisons:** 36 tests (`validation/`, run with `--require-rust`). These are the 5 original end-to-end workflows (histogram exactly equal, ideal image to 1.1e-15 relative L1, statistical noise, population, and grid checks), 4 comparator self-tests, and 27 extended checks: IMFs, isochrone integrals against a 50-digit oracle, magnitude limits and inversion, all SciPy interpolation kinds, all four PSF modes, wrap/fill convolution, smooth amplitudes, detector conversions, 164 filters and zero points, MIST selection bit-for-bit, and sampler statistics.
- **MIST data:** a live `data.fetch` from mist.science reproduced the analysis grid byte for byte. MIST isochrones (on- and off-grid [Fe/H]) match ArtPop's `MISTIsochrone` exactly.
- **Deliberate differences** from ArtPop (corrected defects, documented options) are listed with their regression tests in [IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md#deliberate-differences-from-artpop-012-rust-v1).

## Performance

These are fresh-process workflow timings on a 4-vCPU AMD EPYC 7B13 VM. Rust times include the CLI calls, artifact storage, and the Python adapter process that drives them (about 0.04 s). Full methodology, raw samples, RSS, and the per-operation breakdown of two optimization rounds are in [BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md).

| Workflow | ArtPop 0.1.2 (Python) | artpop-rust | Speedup |
| --- | ---: | ---: | ---: |
| Catalog (100k) → count histogram → FITS | 1.27 s | 0.074 s | 17.2× |
| Catalog (100k) → Moffat PSF → ideal image → FITS | 1.30 s | 0.095 s | 13.8× |
| Catalog (100k) → detector noise → three FITS planes | 1.30 s | 0.105 s | 12.4× |
| Isochrone → 100k-star SSP → CSV + photometry | 1.54 s | 0.117 s | 13.2× |
| 7×7 weights → 100k positions → CSV | 1.36 s | 0.073 s | 18.5× |
| 1M-star SSP → photometry | 1.69 s | 0.154 s | 11.0× |
| 1M-star SSP → Sérsic source → 801² ideal image (41² PSF) → FITS | 2.11 s | 0.311 s | 6.8× |
| 1M-star SSP → Plummer source → 2047² detector image (41² PSF) → 3 FITS planes | 3.94 s | 0.661 s | 6.0× |
| 10M uniform positions → 2047² histogram → FITS | 1.84 s | 0.510 s | 3.6× |
| MIST LSST 10 Gyr, 1e7 Msun, cutoff 29 mag → photometry | 2.30 s | 0.185 s | 12.4× |
| MIST LSST 10 Gyr, 1e7 Msun fully sampled (2.3e7 stars) → photometry | 21.36 s | 3.300 s | 6.5× |

The geometric-mean speedup is 9.9×, and peak memory was lower for Rust in every workflow. At 100k stars, most of ArtPop's time is its roughly 1.2 s of imports, so those rows mostly measure startup. The scale rows show compute and I/O costs. The last row is the compute-bound reference: without a magnitude cutoff ArtPop draws 2.3e7 stars and interpolates nine columns for each, which takes it 20 s; Rust spends 2.2 s building (half of it content-hashing and writing 2.2 GB of columns) that population and 0.6 s on its photometry.

### Reproducible benchmarking & GitHub CI

[`tools/perf_suite.py`](tools/perf_suite.py) provides an offline, zero-dependency benchmark harness (stdlib Python 3.10+ + bundled `fixtures/lsst_feh_m1.00_10gyr_iso.csv`) covering both end-to-end CLI workflows and core Rust compute kernels (`crates/artpop-core/examples/kernel_bench.rs`):

```bash
# One-command interleaved ABBA paired A/B benchmark against main (builds both commits cleanly)
python3 tools/perf_suite.py ab-git --base-ref main --suite standard --repeat 6

# Single-binary baseline (end-to-end workflows + 17 core kernels)
cargo build --release --bin artpop-rust --example kernel_bench
python3 tools/perf_suite.py run \
  --bin ./target/release/artpop-rust \
  --kernel-bin ./target/release/examples/kernel_bench \
  --suite standard --repeat 6 --json perf-report.json --markdown perf-report.md
```

Why results are dependable across laptops and shared GitHub Actions runners:
- **Interleaved ABBA pairing:** `ab` / `ab-git` alternates `base` and `head` runs on the same machine (balanced even repetitions, pinned `RAYON_NUM_THREADS`, `ARTPOP_*` env vars stripped), cancelling thermal and noisy-neighbor drift.
- **Multi-metric isolation:** each sample runs in a fresh temporary directory (immediately deleted afterward) and captures wall time, in-process `elapsed_ms`, peak RSS (Linux `/proc/self/status` `VmHWM` free of Python's `vfork` RSS floor; macOS `wait4` `ru_maxrss`), artifact disk footprint, and load range.
- **Scientific parity gate:** every sample validates output integrity, checks intra-head repeatability across repetitions, and cross-checks scientific outputs (and kernel checksums) between `base` and `head`.
- **Statistically gated regression detection:** deterministic bootstrap 95% CIs on paired ratios gate wall time, in-process time, and peak RSS (`>15%`, 95% CI excluding `1.0×`, requiring `n >= 5` samples), distinguishing `faster`, `same`, `slower`, `noisy`, `inconclusive`, `insufficient`, and `REGRESSION`.

GitHub Actions workflows:
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml): runs `clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, harness unit tests, and the `examples/run.sh` smoke test on Linux and macOS.
- [`.github/workflows/perf.yml`](.github/workflows/perf.yml): on every PR to `main`, builds both the PR base and head release binaries on the same runner, executes interleaved ABBA A/B benchmarks, uploads `perf-report.json` / `perf-report.md` artifacts, writes the GitHub Job Summary, and posts/updates a sticky PR performance comment. On pushes to `main` (or manual `workflow_dispatch`), it records a baseline report (or compares against any optional `base_ref`).

## Side by side

Equivalent galaxies from ArtPop 0.1.2 and artpop-rust, each pair shown with one display stretch. The two backends draw independent random realizations (rust-v1 has its own random streams), so individual stars and noise differ while structure, totals, and profiles agree; a galaxy of 20 million stars keeps the realization scatter of the total light near 1%. Generated by [`tools/side_by_side.py`](tools/side_by_side.py).

![Three-band Sérsic dwarf, LSST g,r,i detector images, ArtPop (left) and artpop-rust (right)](docs/images/side_by_side_rgb.png)

A Sérsic dwarf (n = 1, r_eff = 300 pc, ellipticity 0.4, 20 million stars) at 3 Mpc in LSST g, r, i with 900 s exposures and detector noise, composed with identical Lupton asinh parameters. Total magnitudes agree to 0.01 mag in every band.

![The same galaxy as a noise-free image, with measured shapes and azimuthally averaged profiles](docs/images/side_by_side_sersic_ideal.png)

The same galaxy as a noise-free i-band image. Measured on the images: half-light radius 16.28″ vs 16.44″, ellipticity 0.392 vs 0.398, position angle 39.8° vs 40.6°, centers within 0.3 pixel, totals 15.162 vs 15.148 mag; the surface-brightness profiles overlay out to the radius where the galaxy runs out of stars.

![Plummer cluster detector image from the benchmark with azimuthally averaged profiles](docs/images/side_by_side_plummer.png)

The 2047² detector image of the scale benchmark (1 million-star Plummer cluster), central 60″.

artpop-rust also renders images itself: `image.preview` writes percentile-clipped PNGs (linear, sqrt, log, or asinh stretch; gray, gray_r, viridis, magma, inferno), `image.rgb` makes Lupton asinh RGB composites, and `plot.render` writes SVG color-magnitude, HR, spatial, and IMF plots; all are exported with `artifact.export`. This is the galaxy above rendered by `image.rgb` from the three Rust observation artifacts:

![The Rust galaxy rendered by artpop-rust's own image.rgb operation](docs/images/rust_native_rgb.png)

```bash
python tools/side_by_side.py --rust-bin target/release/artpop-rust --out-dir docs/images --scale-dir /path/to/scale-benchmark-work-dir
```

## Documents

1. [Implementation status](docs/IMPLEMENTATION_STATUS.md): operations, tests, deviation ledger, known limitations.
2. [Benchmark results](docs/BENCHMARK_RESULTS.md), and the earlier [Python baseline](docs/BENCHMARK_BASELINE.md).
3. [Upstream analysis](docs/UPSTREAM_ANALYSIS.md): algorithms, data, verified upstream defects.
4. [Rust port specification](docs/RUST_PORT_SPEC.md) and [CLI/MCP contract](docs/CLI_MCP_CONTRACT.md): the design this implementation follows.
5. [API coverage ledger](docs/API_COVERAGE.md): 172 upstream declarations mapped to operations.
6. [Validation plan](docs/VALIDATION_PLAN.md) and [validation tools](validation/README.md).

## Layout

```text
crates/artpop-core     scientific engine (no I/O)          crates/artpop-service  operations, schemas, artifacts, jobs
crates/artpop-io       CSV, FITS (CFITSIO), PNG, SVG        crates/artpop-mcp      MCP server (official rmcp SDK)
crates/artpop-cli      the artpop-rust binary              data/ fixtures/        converted bundled metadata, test isochrone
validation/            Python reference harness and benchmarks (development only)
analysis/ tools/       analysis probes and the bundled-data converter (development only)
```

## License

artpop-rust is licensed under the [Apache License 2.0](LICENSE). The bundled filter metadata, zero points, and test isochrone are converted from ArtPop, which is MIT-licensed; ArtPop's copyright notice ([LICENSE-ArtPop](LICENSE-ArtPop)) applies to those files. MIST model data are distributed by the MIST project under its own terms and are not bundled.
