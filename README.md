![artpop-rust — Building synthetic galaxies one star at a time. Mosaic of eight synthetic observations: Hubble Ultra Deep Field, M13 Globular Cluster, Whirlpool Galaxy, Young Open Cluster, Markarian's Chain, Giant Elliptical & GC Halo, Ultra-Diffuse Galaxy (DF2), and Double Cluster (h & χ Persei).](assets/artpop-rust-hero.jpg)

`artpop-rust` is a fast Rust port of [ArtPop](https://github.com/ArtificialStellarPopulations/ArtPop) for simulating stellar populations and realistic mock telescope images. Build star clusters, galaxies, and deep-sky fields as seen by **Roman**, **Hubble**, **JWST**, **Rubin/LSST**, or **Subaru HSC** in seconds — from the command line or through a coding agent using its built-in skills and MCP server.

All eight scenes above (from a ~1,700-galaxy Hubble Ultra Deep Field and Virgo galaxy group to million-star clusters and ultra-diffuse galaxies) are 100% synthetic observations rendered end-to-end by a coding agent using `artpop-rust`.

---

## Quick Start with a Coding Agent

Paste this into your **coding agent** (no install needed — `uvx` runs everything directly), replacing `<object to simulate>` with whatever you want to render:

> Make a realistic telescope image using `uvx artpop-rust generate '<object to simulate>'`.

*(Add `--fits` or mention FITS if you also want calibrated FITS files, or pass `--output ./scene.png` to pin the output path.)*

### Ideas to try
- `an ancient globular cluster observed with the Roman Space Telescope`
- `a nearby dwarf spheroidal galaxy with Rubin/LSST`
- `an edge-on spiral galaxy with a glowing golden bulge and blue star-forming disk`
- `an ultra-diffuse galaxy like NGC 1052-DF2 — keep the FITS files too`
- `M13 globular cluster observed with the Roman Space Telescope`
- `the Double Cluster (h & χ Persei) with Roman WFI`
- `a giant elliptical galaxy with a globular cluster halo and surface brightness fluctuations in Hubble ACS/WFC`
- `a Whirlpool-style interacting spiral galaxy pair with young star-forming clusters`
- `Markarian's Chain — a Virgo-like galaxy group with luminous ellipticals, spirals, globular cluster halos, and a deep Rubin/LSST background`
- `a Hubble Ultra Deep Field with ~1,500 diverse galaxies across redshifts and 4-spoke Hubble diffraction spikes on foreground stars`

### What happens automatically
1. **Zero-install agent brief & workspace:** `uvx artpop-rust generate` checks which MIST grids are already cached and emits a complete simulation playbook configured for `uvx artpop-rust` — no global install and no agent restart required. By default, the agent initializes `./artpop-rust-simulation` (or reuses an existing workspace or explicit `--output` path) with all 5 bundled skills and helper scripts.
2. **On-demand stellar models:** Downloads and caches SHA-256-verified MIST v2.5 α-enhanced stellar evolution grids on demand (persisted in `~/.artpop-rust/data`), using fast per-composition Zstd assets from [`artpop-rust-mist-data`](https://github.com/johnnygreco/artpop-rust-mist-data) for hero telescopes (`LSST`, `Roman`, `HST_ACS_WFC`, `JWST`, `HSC`, `UBVRIplus`) with automatic fallback to [`mist.science`](https://mist.science).
3. **Clean PNG output (FITS optional):** Renders an auto-stretched, color-balanced PNG directly from memory with no leftover intermediate files. Ask for FITS files if you also want calibrated science images with WCS headers.
4. **Visual inspection:** Every render reports brightness and clipping stats alongside the PNG, so your coding agent can inspect the image and refine framing, stretch, and color before finishing.

---

## Example: Real Roman WFI vs. Simulation

Here is a full-footprint **Nancy Grace Roman Space Telescope** observation of the globular cluster **M13** (F062 / F106 / F184, 52′ × 33′, ~126 Hubble ACS/WFC fields) compared side by side with an `artpop-rust` synthetic reproduction — including M13's core and halo, 12-spoke Roman diffraction spikes, and the background spiral galaxies **NGC 6207** and **IC 4617**:

![Real Roman WFI L3 coadd of M13 compared side by side with an artpop-rust synthetic reproduction, including zoomed insets of M13's core and halo, 12-spoke diffraction spikes on a bright star, NGC 6207, and IC 4617.](assets/m13-roman-wfi-real-vs-sim.jpg)

*Real data: NASA/STScI/MAST Roman WFI Program 1055. See also the [full-resolution annotated simulation](assets/m13-roman-wfi-sim.jpg).*

---

## Install

### With `uv` (recommended — macOS, Linux, Windows)

```bash
uv tool install artpop-rust
```

Or run it directly without installing:

```bash
uvx artpop-rust generate 'an ancient globular cluster observed with the Roman Space Telescope'
uvx artpop-rust init ./artpop-rust-simulation
uvx artpop-rust rgb out.png F062=a.fits F106=b.fits F184=c.fits --preset cluster
```

### Standalone binary (macOS, Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh
```

### From source

Requires Rust >= 1.88 (plus a C/C++ compiler and CMake >= 3.5 on macOS/Linux for vendored CFITSIO):

```bash
cargo build --release
```

---

## Using the CLI

### 1. Create a workspace

```bash
artpop-rust generate 'an ancient globular cluster observed with the Roman Space Telescope'
artpop-rust init ./artpop-rust-simulation     # create a workspace and install project-level skills
artpop-rust skill simulate-astro-object       # print the main simulation skill
artpop-rust skills list                       # list all 5 bundled skills
```

Prefer global skills or MCP server registration instead?

```bash
artpop-rust skills install --global           # install skills globally for detected coding agents
artpop-rust setup                             # global skills + MCP server setup
```

### 2. Download MIST stellar evolution grids (once per telescope)

```bash
# Default MIST v2.5 alpha-enhanced grids (fast per-composition Zstd mirror for hero telescopes)
artpop-rust data fetch --set photometric_system=Roman --set rotation=0.4 --set 'alpha_enhancements=[0.0,0.4]'
artpop-rust data fetch --set photometric_system=LSST --set rotation=0.4 --set 'alpha_enhancements=[0.0,0.4]'
artpop-rust data fetch --set photometric_system=HST_ACS_WFC --set rotation=0.4 --set 'alpha_enhancements=[0.0,0.4]'

# Or fetch only the specific [Fe/H] points needed for a single scene (< 1 s)
artpop-rust data fetch --set photometric_system=Roman --set rotation=0.4 --set 'alpha_enhancements=[0.4]' --set 'feh_values=[-1.5]'

# Optional compact MIST v1.2 fallback (~85 MB, solar-scaled, ArtPop 0.1.2 parity)
artpop-rust data fetch --set photometric_system=LSST --set version=1.2

artpop-rust data list --format text
```

### 3. Run a simulation

Generate a starter JSON config and run it to produce an auto-stretched RGB image:

```bash
artpop-rust example simulate.run > sim.json
artpop-rust simulate run --input sim.json --format text
```

- **PNG only by default:** Writes `./output/composite.png` directly from memory, with no intermediate files saved to disk.
- **Also save FITS files:** Add `"export_formats": ["fits"], "fits_planes": ["image"]` inside `outputs` to write calibrated `<band>_image.fits` files with WCS headers alongside the PNG.
- **Render RGB from existing FITS files or cached artifacts:**
  ```bash
  artpop-rust rgb out.png F062=a.fits F106=b.fits F184=c.fits --preset cluster --max-size 1400
  artpop-rust rgb out.png LSST_g=sha256:... LSST_r=sha256:... LSST_i=sha256:... --preset galaxy
  ```
- **Clear cached artifacts** (leaves `./output/` images and `~/.artpop-rust/data` MIST grids alone):
  ```bash
  artpop-rust clean --dry-run
  artpop-rust clean
  ```

### 4. Build multi-component scenes

Combine separate components (like a golden bulge, a blue spiral disk, a companion galaxy, and foreground stars) using the lower-level pipeline commands:

```bash
artpop-rust example source.build
artpop-rust example source.compose
artpop-rust example observe.artificial
artpop-rust example image.rgb
```

---

## What It Supports

- **Stellar populations & spatial models:** Sample discrete stars and smooth unresolved light with `sersic`, `king`, `plummer`, logarithmic `spiral` (adjustable arms, pitch angle, clumpiness, and inclination), `uniform`, custom `grid` maps, and explicit star lists (`inline_stars`).
- **Telescopes & filters:** Built-in setups for **Rubin/LSST**, **Roman WFI** (including NASA GSFC PSFs and effective-area curves), **Hubble ACS/WFC & WFC3**, **JWST NIRCam**, and **Subaru HSC**, plus all MIST v1.2 (12) and v2.5 (25) photometric systems and custom filter imports (`filters.import`).
- **RGB image rendering:** Turn multi-band images into clean color composites with `image.rgb` or `artpop-rust rgb`, including automatic sky subtraction, auto-stretch, white balancing, HDR compression for bright cores and faint halos, and built-in presets (`cluster`, `galaxy`, `wide_mosaic`, `lupton`).
- **CLI, batch, and MCP:** All 69 operations work the same way via the CLI (`artpop-rust <domain> <action>`), streaming JSONL batch mode (`artpop-rust --ephemeral batch --input -`), and the MCP server (`artpop-rust mcp serve`).

---

## Bundled Skills

All 5 skills are built into the `artpop-rust` binary (installed by `artpop-rust init` or `artpop-rust skills install`) and published under [`skills/`](skills/) (`npx skills add johnnygreco/artpop-rust`):

| Skill | What it covers |
| --- | --- |
| [`simulate-astro-object`](skills/simulate-astro-object/SKILL.md) | Start here: telescope defaults, framing, object recipes, PNG/FITS export, and visual checks. |
| [`artpop-operator`](skills/artpop-operator/SKILL.md) | Running `artpop-rust` via CLI, streaming batch mode, or MCP. |
| [`observatory-roman-wfi`](skills/observatory-roman-wfi/SKILL.md) | Simulating Roman Space Telescope WFI images with NASA PSFs, effective areas, and AB zero points. |
| [`astro-scene-modeling`](skills/astro-scene-modeling/SKILL.md) | Modeling realistic globular clusters, multi-component spiral galaxies, and foreground starfields. |
| [`astro-rgb-rendering`](skills/astro-rgb-rendering/SKILL.md) | Tuning stretch, color balance, and dynamic range for multi-band RGB composites. |

---

## Performance, Testing & Docs

`artpop-rust` runs **9.9× faster** (geometric mean) than Python ArtPop 0.1.2 with lower peak memory across every benchmarked workflow — from sub-second runs to ~2 seconds for million-star multi-band simulations. It is verified by **124 Rust tests** (`cargo test --workspace`), **36 Python ArtPop parity tests** (`validation/`), and automated CI benchmarks.

- [Implementation status & ArtPop parity](docs/IMPLEMENTATION_STATUS.md)
- [Benchmark results](docs/BENCHMARK_RESULTS.md) & [benchmark runner](tools/perf_suite.py)
- [CLI / MCP contract](docs/CLI_MCP_CONTRACT.md) & [Rust port specification](docs/RUST_PORT_SPEC.md)
- [API coverage ledger](docs/API_COVERAGE.md) & [Validation plan](docs/VALIDATION_PLAN.md)
- [Runnable CLI examples](examples/)

---

## License

`artpop-rust` is licensed under the [Apache License 2.0](LICENSE). Bundled filter metadata, zero points, and the test isochrone are converted from [ArtPop](https://github.com/ArtificialStellarPopulations/ArtPop) (MIT-licensed; see [LICENSE-ArtPop](LICENSE-ArtPop)). MIST model grids are distributed by the [MIST project](https://mist.science) under its own terms and are downloaded on demand rather than bundled.
