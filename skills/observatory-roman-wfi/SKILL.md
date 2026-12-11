---
name: observatory-roman-wfi
description: Simulate Roman Space Telescope WFI observations in artpop-rust.
---

# Roman Space Telescope (WFI) Simulation Kit

Use this skill whenever simulating Nancy Grace Roman Space Telescope Wide Field Instrument (WFI) observations in `artpop-rust`.

## 1. Quick Fetch & Import (Zero Dependencies)

Run the bundled stdlib script (`scripts/fetch_roman_kit.py`, located alongside this `SKILL.md`) to download verified NASA GSFC PSFs, NASA Technical Information v1.6 effective areas & zero points, and optionally MIST v2.5 native AB Roman isochrones. By default it writes into `~/.artpop-rust/{artifacts,data}`, matching `artpop-rust mcp serve` and CLI defaults (override with `--artifact-dir` / `--data-dir` if customized):

```bash
python3 <skill-dir>/scripts/fetch_roman_kit.py \
  --out ./roman-kit \
  --sca 2 \
  --fetch-mist
```

*(Auto-detects `artpop-rust` on `PATH` and falls back to `uvx artpop-rust` when not installed; pass `--artpop-bin "uvx artpop-rust"` or a binary path to override.)*

It writes `roman_kit_manifest.json` and prints the imported `filters` catalog artifact ID and all 8 `psf` artifact IDs (`F062..F213`, odd pixel-centered `DET_SAMP` 63×63 @ `0.11"/px` and `OVERSAMP` 504×504 @ `0.01375"/px`).

## 2. Authoritative Data Sources

- **Precomputed FITS PSFs (fast, zero Python deps):** NASA GSFC [`PSF_20221019`](https://asd.gsfc.nasa.gov/roman/wfi_obs_perf/PSF_20221019/) (`psf_imaging_basic_K0V.zip`, 101 MiB).
  - Always select **`_o.fits`** (odd pixel-centered) to avoid half-pixel shifts.
  - HDU 0 (`OVERSAMP`): `504 × 504` @ `0.01375"/px` (8× oversampled).
  - HDU 1 (`DET_SAMP`): `63 × 63` @ `0.11"/px` (native WFI pixel scale).
- **Latest Phase C pre-launch optical model (for custom SCA/`(x,y)`/SED):** `pip install stpsf` (STPSF v2.3.1+, Spring 2026 GSFC WFE models); export `stpsf.roman.WFI().calc_psf()` to FITS and import via `psf.import`.
- **Official filter effective areas, zero points, and backgrounds:** [`RomanSpaceTelescope/roman-technical-information`](https://github.com/RomanSpaceTelescope/roman-technical-information) (`EffectiveAreas/Roman_effarea_v8_SCA*_20240301.ecsv`, `ZeroPoints/Roman_zeropoints_20240301.ecsv`, `ZodiacalLight/zodiacal_light.ecsv`, `Backgrounds/internal_thermal_backgrounds.ecsv`).
- **Pre-verified parameter table:** Read [`reference/roman_wfi_parameters.json`](reference/roman_wfi_parameters.json) for all 8 bands (`F062`, `F087`, `F106`, `F129`, `F146`, `F158`, `F184`, `F213`).

## 3. Critical Roman Physics & `artpop-rust` Recipes

### A. Real Coadd PSF Broadening (Do NOT Skip!)
In raw pre-flight optical PSFs, `F062` (`0.058"`) is ~2.5× narrower than `F184` (`0.146"`). Convolving with raw optical PSFs produces unnatural red-ringed halos around tiny blue star cores.

In real drizzled Roman WFI coadds (e.g. Program 1055 M13 L3 coadds), `0.11"` pixel integration, drizzling, IPC, and wavelength-dependent charge diffusion make the **bluest band the widest**:
- Measured coadd FWHMs: **`F062 = 0.26"`**, **`F106 = 0.23"`**, **`F184 = 0.19"`**.
- Use **`psf.transform`** on the `OVERSAMP` (HDU 0) PSF artifact with `bin_factor: 8` (for `0.11"/px`) and `target_fwhm_pixels: <target_arcsec / 0.11>` (`2.36`, `2.09`, `1.73`) — `artpop-rust` solves for the exact detector+drizzle Gaussian blur sigma while preserving Roman's 6-strut 12-spoke diffraction spikes.

### B. Exact Throughput Calibration
- Import `Roman_effarea_v8_SCA02_20240301.ecsv` curves with `filters.import` (`transmission_kind: "effective_area_m2"`, `wavelength_unit: "um"`) and pass `instrument: {"kind": "filter_curves", "catalog": {"artifact_id": ...}}`, **or** pass `kind: "instrumental"` directly with AB zero points from [`reference/roman_wfi_parameters.json`](reference/roman_wfi_parameters.json):
  ```json
  "instrument": {
    "kind": "instrumental",
    "zero_points": { "F062": 26.607, "F106": 26.352, "F184": 25.913 },
    "read_noise_electrons": 5.6
  }
  ```
  Both match `synphot` to `0.0000 mag`.
- Avoid `kind: "physical"` with a single scalar `efficiency` across bands: Roman's peak effective area varies from `2.07 m²` (`F062`) to `2.70 m²` (`F146`).

### C. MIST v2.5 Native `Roman` (Default) & Filter Naming
- MIST v2.5 (default) ships native AB **Roman** isochrones (`photometric_system: "Roman"`) covering **all 8 WFI imaging filters** (`Roman_F062`, `Roman_F087`, `Roman_F106`, `Roman_F129`, `Roman_F146`, `Roman_F158`, `Roman_F184`, `Roman_F213`, plus `Roman_Grism`/`Roman_Prism`) and self-consistent α-enhanced models (`alpha_enhancement: -0.2..+0.6`, e.g. `+0.4` for metal-poor globular clusters like M13).
- Recommended fetch slice: pass `rotation=0.4` and `alpha_enhancements=[0.0,0.4]` (downloads per-composition `.zst` files in parallel from the fast GitHub Releases mirror in seconds, or pass `feh_values=[-1.5]` for a single metallicity; `--fetch-mist` in `fetch_roman_kit.py` uses `rotation=0.4` and `alpha_enhancements=[0.0,0.4]`). Re-fetching with additional slices merges cleanly, and other rotations/`[a/Fe]` fall back automatically to `mist.science`.
- `artpop-rust` resolves short names (`F062..F213`), MIST v2.5 (`Roman_F062..Roman_F213`), and legacy MIST v1.2 WFIRST (`R062..F184`) aliases transparently.
- Pass `version: "1.2"` (`photometric_system: "WFIRST"`) only if you need a compact (~86 MB) low-bandwidth fallback or ArtPop 0.1.2 parity.

### D. `MJy/sr` Coadd Units
Set `output_zpt` directly in `observe.artificial` / `simulate.run` so exported FITS planes are in `MJy/sr`:
- `0.055"/px` native drizzled coadd: `output_zpt = 26.77`
- `0.11"/px` (`2×` binned hero): `output_zpt = 25.27`
- `0.44"/px` (`8×` binned full-footprint mosaic): `output_zpt = 22.26`
