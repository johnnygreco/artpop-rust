<p align="center">
  <img src="docs/images/logo.png" alt="artpop-rust logo" width="136" />
</p>

<h1 align="center">artpop-rust</h1>

<p align="center">
  <strong>High-performance synthetic stellar populations and mock telescope images — built for AI agents and astronomers.</strong>
</p>

A Rust port of [ArtPop](https://github.com/ArtificialStellarPopulations/ArtPop) exposing 69 typed scientific operations through a single native binary (`artpop-rust`), an MCP server (`artpop-rust mcp serve`), and 5 version-locked Agent Skills. Simulate globular clusters, open clusters, spiral galaxies, giant ellipticals, ultra-diffuse galaxies, and multi-component sky scenes across **Roman WFI**, **Hubble ACS/WFC**, **JWST NIRCam**, **Rubin/LSST**, and **Subaru HSC** in seconds.

![artpop-rust synthetic astronomical gallery: Hubble Ultra Deep Field (Hubble ACS/WFC), Markarian's Chain Virgo Galaxy Group (Rubin/LSST), M13 Globular Cluster (Roman WFI), Interacting Spiral Pair (Hubble ACS/WFC), Young Open Cluster (Rubin/LSST), Giant Elliptical & GC Halo (Hubble ACS/WFC), Ultra-Diffuse Galaxy DF2 (Hubble ACS/WFC), and Double Cluster h & χ Persei (Roman WFI)](docs/images/simulation_gallery.png)

*All eight scenes above — from a ~1,700-galaxy Hubble Ultra Deep Field and Virgo galaxy group to million-star clusters and semi-resolved ultra-diffuse galaxies — are 100% synthetic observations rendered end-to-end by AI agents using `artpop-rust` and its bundled skills.*

---

## Quick Start with Your AI Agent

Paste this prompt into **Claude Code, Cursor, Codex, OpenCode, Windsurf, or Gemini CLI**, replacing `<object to simulate>` with any stellar object or scene:

> Install `artpop-rust` (`uv tool install artpop-rust` or `curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh`), initialize a project workspace (`artpop-rust init ./artpop-rust-simulation`, or `--global` if I ask for global skills), read the `simulate-astro-object` skill, and simulate **`<object to simulate>`**. Visually inspect the result and save a clean, shareable PNG (only keep calibrated FITS files if I ask).

### Ideas to try
- `A Hubble Ultra Deep Field with ~1,500 diverse galaxies across redshifts and 4-spoke Hubble diffraction spikes on foreground stars`
- `Markarian's Chain — a Virgo-like galaxy group with luminous ellipticals, spirals, GC halos, and a deep Rubin/LSST background`
- `M13 globular cluster observed with the Roman Space Telescope`
- `A giant elliptical galaxy with a globular cluster halo and SBF texture in Hubble ACS/WFC`
- `A Whirlpool-style interacting spiral galaxy pair with OB star-forming clusters`
- `An ultra-diffuse galaxy like NGC 1052-DF2 — keep the FITS files too`
- `The Double Cluster (h & χ Persei) with Roman WFI`

### What happens automatically
1. **Zero-restart project setup:** `artpop-rust init ./artpop-rust-simulation` creates a self-contained workspace (`output/` + `.agents/skills/`), auto-detects your active or installed agent harness, links portable relative skill symlinks (`.claude/skills`, `.cursor/skills`, `.codex/skills`, `.opencode/skills`, etc.), and runs immediately via CLI — no client restart required.
2. **Resilient MIST isochrone fetch:** Downloads verified stellar evolution grids on demand with live progress reporting, idempotent caching, and automatic stale-lock recovery (~15 s for MIST v1.2 optical/NIR grids).
3. **One-shot shareable PNG (optional FITS):** `simulate.run` renders a presentation-grade color composite directly from memory with scale-invariant **`auto_stretch`**, perceptual OKLab saturation, PSF-matched chroma, and Malin diffuse-light HDR — writing **only** the PNG and zero intermediate artifacts by default, or clean calibrated FITS files (with `PIXSCALE` and synthetic TAN WCS headers) when requested.
4. **Built-in visual QA:** Every RGB render emits luminance percentiles, clipping diagnostics, and full-resolution PNGs so your agent inspects and refines framing, stretch, and color balance before handing back the result.

---

## Install

### Recommended: `uv` (native binary wheel from PyPI — macOS, Linux, Windows)

```bash
uv tool install artpop-rust
```

Or run ephemerally without installing:

```bash
uvx artpop-rust init ./artpop-rust-simulation
uvx artpop-rust rgb out.png F062=a.fits F106=b.fits F184=c.fits --preset cluster
```

### Standalone binary (`curl | sh`) or from source

```bash
# Prebuilt binary (Linux x86_64/arm64, macOS Apple Silicon/Intel) with SHA-256 verification
curl -fsSL https://raw.githubusercontent.com/johnnygreco/artpop-rust/main/install.sh | sh
```

Or compile from source (Rust >= 1.88, C/C++ compiler, CMake >= 3.5 for vendored static CFITSIO):

```bash
cargo build --release
```

---

## Streamlined CLI Workflow

### 1. Initialize a simulation workspace (project-level by default)

```bash
artpop-rust init ./artpop-rust-simulation     # creates workspace + installs project-level skills
artpop-rust skills show                       # print the primary simulate-astro-object playbook
artpop-rust skills list                       # list all 5 embedded Agent Skills
```

Want global skills or persistent MCP registration instead?

```bash
artpop-rust skills install --global           # install skills into ~/.agents/skills + detected harnesses
artpop-rust setup                             # global skills + MCP server config for Cursor / Claude / Codex
```

### 2. Fetch a MIST isochrone grid (once per telescope system)

```bash
# Fast MIST v1.2 grids (~80–110 MB compressed, ~15 s, idempotent)
artpop-rust data fetch --set photometric_system=LSST --set version=1.2
artpop-rust data fetch --set photometric_system=WFIRST --set version=1.2
artpop-rust data fetch --set photometric_system=HST_ACSWF --set version=1.2

# Or full MIST v2.5 alpha-enhanced grids ([a/Fe] -0.2..+0.6, 25 systems including native AB Roman F062..F213)
artpop-rust data fetch --set photometric_system=Roman --set rotation=0.4

artpop-rust data list --format text
```

### 3. Simulate → Shareable PNG in one call (FITS optional)

`artpop-rust example simulate.run` prints a ready-to-run JSON template using inline MIST isochrones, auto-stretched RGB output, and zero disk artifacts (`retain: []`):

```bash
artpop-rust example simulate.run > sim.json
artpop-rust simulate run --input sim.json --format text
```

- **Default output (`retain: []` + `outputs.rgb`):** writes `./output/composite.png` only — no intermediate FITS files, no artifact store bloat.
- **Keep clean science FITS too:** add `"export_formats": ["fits"], "fits_planes": ["image"]` inside `outputs` to save calibrated `<band>_image.fits` planes with `PIXSCALE`, `FILTER`, `RADESYS`, and synthetic TAN WCS headers alongside the PNG.
- **Render RGB directly from FITS files or artifact IDs:**
  ```bash
  artpop-rust rgb out.png F062=a.fits F106=b.fits F184=c.fits --preset cluster --max-size 1400
  artpop-rust rgb out.png LSST_g=sha256:... LSST_r=sha256:... LSST_i=sha256:... --preset galaxy
  ```
- **Clean cached artifacts** (keeps your `./output/` images and `~/.artpop-rust/data` MIST grids untouched):
  ```bash
  artpop-rust clean --dry-run
  artpop-rust clean
  ```

### 4. Compose multi-component scenes natively

Build complex scenes (e.g., golden Sérsic bulge + clumpy 2-arm blue spiral disk + companion galaxy + foreground stars) directly with inline populations, native `spiral` / `sersic` / `king` / `plummer` models, and inline analytic PSFs:

```bash
artpop-rust example source.build
artpop-rust example source.compose
artpop-rust example observe.artificial
artpop-rust example image.rgb
```

---

## Capabilities at a Glance

- **Spatial profiles (discrete stars + smooth unresolved light):** `sersic`, `king` (1962), `plummer`, native logarithmic **`spiral`** (arms, pitch angle, arm contrast, organic clumpiness, inclination, smooth circular taper), `uniform`, custom `grid` (`spatial.grid-build`), and `inline_stars` for foreground stars or globular cluster halos.
- **Observatories & filter systems:** Plug-and-play parameters for **Rubin/LSST**, **Roman WFI** (official NASA GSFC PSFs & effective-area curves), **Hubble ACS/WFC & WFC3**, **JWST NIRCam**, and **Subaru HSC**, plus all 25 MIST v2.5 / 12 MIST v1.2 photometric systems and custom `filters.import` (`effective_area_m2` or dimensionless throughput).
- **Presentation-grade RGB rendering (`image.rgb` & `artpop-rust rgb`):** Rector/STScI multi-band log-wavelength hues, automatic sky estimation, **scale-invariant `auto_stretch`**, PSF-matched chroma, SNR-filtered star/region/percentile white balancing, Malin diffuse-light HDR compression, perceptual OKLab saturation, shadow neutralization, and halo taming (`cluster`, `galaxy`, `wide_mosaic`, `lupton` presets).
- **CLI + MCP parity:** All 69 typed operations work identically over CLI (`artpop-rust <domain> <action>`), warm streaming JSONL (`artpop-rust --ephemeral batch --input -`), and MCP stdio (`artpop-rust mcp serve`, curated 23-tool `core` profile by default with inline PNG previews).

---

## Bundled Agent Skills

All 5 skills are embedded directly inside the `artpop-rust` binary (installed automatically by `artpop-rust init` / `artpop-rust skills install`) and also published under [`skills/`](skills/) (`npx skills add johnnygreco/artpop-rust`):

| Skill | Purpose |
| --- | --- |
| [`simulate-astro-object`](skills/simulate-astro-object/SKILL.md) | **Primary entry point:** scope checks, 5-observatory table, framing math, archetype recipes, PNG-by-default vs. optional FITS, and visual QA. |
| [`artpop-operator`](skills/artpop-operator/SKILL.md) | Driving `artpop-rust` cleanly over CLI or MCP (`simulate.run`, `batch --ephemeral`, calibration, artifact reuse). |
| [`observatory-roman-wfi`](skills/observatory-roman-wfi/SKILL.md) | NASA GSFC WFI PSFs, official effective areas & AB zero points, coadd PSF broadening (`psf.transform`), and `MJy/sr` calibration. |
| [`astro-scene-modeling`](skills/astro-scene-modeling/SKILL.md) | King globular clusters, extended blue horizontal branches, multi-component spiral galaxies, foreground starfields, and coadd parity checks. |
| [`astro-rgb-rendering`](skills/astro-rgb-rendering/SKILL.md) | Scale-invariant auto-stretch, multi-band HDR/OKLab composites, white balancing, and visual QA diagnostics. |

---

## Performance, Verification & Technical Docs

`artpop-rust` achieves a **9.9× geometric-mean speedup** over Python ArtPop 0.1.2 with lower peak memory across every workflow (sub-second to ~2 s for million-star multi-band simulations) and is verified by **123 Rust tests** (`cargo test --workspace`), **36 Python ArtPop reference-parity tests** (`validation/`), and automated interleaved ABBA performance benchmarks in CI.

- [Implementation status & ArtPop parity](docs/IMPLEMENTATION_STATUS.md)
- [Benchmark results](docs/BENCHMARK_RESULTS.md) & [reproducible perf harness](tools/perf_suite.py)
- [CLI / MCP contract](docs/CLI_MCP_CONTRACT.md) & [Rust port specification](docs/RUST_PORT_SPEC.md)
- [API coverage ledger](docs/API_COVERAGE.md) & [Validation plan](docs/VALIDATION_PLAN.md)
- [Runnable CLI examples](examples/)

---

## License

`artpop-rust` is licensed under the [Apache License 2.0](LICENSE). Bundled filter metadata, zero points, and the test isochrone are converted from [ArtPop](https://github.com/ArtificialStellarPopulations/ArtPop) (MIT-licensed; see [LICENSE-ArtPop](LICENSE-ArtPop)). MIST model grids are distributed by the [MIST project](https://mist.science) under its own terms and are downloaded explicitly on demand rather than bundled.
