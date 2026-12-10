---
name: simulate-astro-object
description: Simulate any astronomical object (star cluster, galaxy, starfield) with artpop-rust and render a shareable PNG (with optional FITS).
---

# Simulating Any Astronomical Object with `artpop-rust`

Use this skill as the **primary end-to-end playbook** whenever a user asks to simulate an astronomical object (e.g. M13, Omega Centauri, M51, a dwarf galaxy, an ultra-diffuse galaxy, an open cluster, a deep survey field) with `artpop-rust`.

## 1. Scope Check First

`artpop-rust` simulates **resolved and unresolved stellar populations** and realistic mock telescope images:
- **In scope:** globular clusters, open/young star clusters, dwarf spheroidals, ultra-faint dwarfs, ultra-diffuse galaxies, giant ellipticals (with GC halos), spiral/disk+bulge galaxies, interacting galaxies, Milky Way starfields, and deep multi-galaxy survey fields.
- **Out of scope:** Solar System planets, emission nebulae/HII gas physics, radiative-transfer dust lanes, or black-hole accretion disks. If asked for one of these, explain concisely what `artpop-rust` models and offer the closest physically faithful stellar scene (e.g. the young Trapezium star cluster for the Orion Nebula, or a nuclear star cluster for a galactic center).

## 2. Workspace & Zero-Restart Execution

- **Default to a project-level workspace** (e.g. `./artpop-rust-simulation`) unless the user requests a global skill install or you are already inside an `artpop-rust` simulation project:
  ```bash
  artpop-rust init ./artpop-rust-simulation
  ```
  (Pass `--global` only if the user explicitly asks for global skills.)
- **Run immediately via the CLI in the current session — do NOT ask the user to restart their agent** to load MCP or newly installed skills. Every operation works identically via `artpop-rust <domain> <action> --input req.json`.

## 3. Observatory & Fast MIST Isochrone Selection

1. **Check already-installed data first:**
   ```bash
   artpop-rust data list --format text
   ```
   Reuse any registered grid that fits the requested telescope/bands.
2. **Choose MIST version for speed vs. features:**
   - **Fast path (recommended default for interactive simulations):** MIST **v1.2** (`version: "1.2"`, ~75–85 MB compressed, downloads & extracts in ~10–20 s with live progress on `stderr`).
   - **Full α-enhanced path:** MIST **v2.5** (`version: "2.5"`, 0.8–2.6 GB compressed / 4–24 GB extracted). Use only when the user explicitly requests MIST v2.5, `[a/Fe] != 0`, or v2.5-only bands (e.g. `Roman_F213`, `PanSTARRS`, `VISTA`). Pass `--set rotation=0.4` and `--set alpha_enhancements=[0.0,0.4]` to cut extracted disk size.
   - `data.fetch` is idempotent (skips re-downloading if already registered) and recovers automatically from stale locks.
   ```bash
   # Fast default optical grid (~85 MB, ~15 s)
   artpop-rust data fetch --set photometric_system=LSST --set version=\"1.2\"
   ```

### Observatory Quick-Reference (Plug-and-Play Parameters)

| Observatory | MIST System (v1.2 / v2.5) | 3-Band RGB (`B, G, R`) | Aperture | Pixel Scale | Typical PSF FWHM | Sky SB (`B / G / R`, mag/arcsec²) | Good Exp (s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| **Rubin / LSST** *(best optical default)* | `LSST` / `LSST` | `LSST_g`, `LSST_r`, `LSST_i` | `6.4 m` | `0.20″` | `0.65″` Moffat | `22.2 / 21.2 / 20.4` | `900–1800` |
| **Roman WFI** *(wide space NIR/opt)* | `WFIRST` / `Roman` | `F062`, `F106`, `F184` | `2.36 m` | `0.11″` | `0.26″ / 0.23″ / 0.19″` coadd* | `22.8 / 22.5 / 22.2` | `600–1200` |
| **JWST NIRCam** *(deep space IR)* | `JWST` / `JWST` | `F090W`, `F150W`, `F200W` | `6.5 m` | `0.031″` | `0.05″ / 0.06″ / 0.07″` | `23.5 / 23.8 / 24.0` | `600–1800` |
| **Hubble ACS/WFC** *(sharp optical)* | `HST_ACSWF` / `HST_ACS_WFC` | `ACS_WFC_F475W`, `ACS_WFC_F606W`, `ACS_WFC_F814W` | `2.4 m` | `0.05″` | `0.10″` | `22.5 / 22.2 / 22.0` | `900–2400` |
| **Subaru HSC** *(deep ground opt)* | `HSC` / `HSC` | `hsc_g`, `hsc_r`, `hsc_i` | `8.2 m` | `0.168″` | `0.60″` Moffat | `22.1 / 21.1 / 20.3` | `900–1800` |

*\*For Roman WFI, either use `InstrumentSpec::Instrumental` with the exact AB zero points in [`observatory-roman-wfi/reference/roman_wfi_parameters.json`](../observatory-roman-wfi/reference/roman_wfi_parameters.json) (`F062: 26.607, F106: 26.352, F184: 25.913`) or consult `observatory-roman-wfi` for official NASA GSFC PSFs & effective-area curves.*

## 4. Object-to-Parameters Recipes & Framing Math

1. **Frame the object deliberately (never a tiny dot, never clipped):**
   - Angular scale: \(r_{\text{eff}}'' = 206265 \times (r_{\text{eff}} / d)\).
   - Pick canvas size (`800`–`1400 px` square or 4:3) and distance/pixel scale so the primary object spans **40–65% of the frame** (`width ≈ 6–10 × r_eff_px` for Sérsic galaxies; `width ≈ 5–8 × r_h_px` for King/Plummer clusters).
2. **Massive-object rule (`M* > 2×10⁶ M☉`):**
   - Always set `population.mag_limit` (targeting ~`2×10⁵`–`3×10⁶` discrete resolved stars, e.g., `26–29 mag` depending on distance) with `source.smooth_light: true`.
   - Unresolved faint stars are rendered cleanly as smooth light across `sersic`, `plummer`, `king`, `uniform`, **and** `grid` (spiral arms!), preventing `RESOURCE_LIMIT` (`max_stars`) on Milky Way / M31 / M51 / M87-scale galaxies.
3. **Archetype starting recipes:**
   - **Globular cluster (M13, Omega Cen, 47 Tuc):** `log_age_yr: 10.1`, `feh: -1.5` (or `-0.7` for 47 Tuc), `current_mass: 3e5–2e6 Msun`, `d: 5–10 kpc`, `spatial_model: {"kind": "king", "core_radius": ..., "concentration": 1.5}`, `preset: "cluster"`. Add 15–40 field/foreground stars via `source.inline_stars`.
   - **Open / young star cluster (Pleiades, R136, Double Cluster):** `log_age_yr: 7.3–8.1`, `feh: 0.0`, `count: 2000–25000`, `d: 0.5–5 kpc`, `spatial_model: {"kind": "plummer", ...}`, `preset: "cluster"`.
   - **Dwarf spheroidal / ultra-faint dwarf (Sculptor, Draco, Fornax):** `log_age_yr: 10.05`, `feh: -1.8`, `current_mass: 1e5–1e7 Msun`, `d: 0.1–3 Mpc`, `sersic` (`n: 0.7–1.0`, `r_eff: 150–500 pc`, `ellipticity: 0.25–0.4`), `preset: "galaxy"`.
   - **Ultra-diffuse galaxy (NGC 1052-DF2, Dragonfly 44):** `log_age_yr: 9.95`, `feh: -1.1`, `current_mass: 2e8 Msun`, `d: 15–20 Mpc`, `sersic` (`n: 0.6–0.9`, `r_eff: 2.0–3.5 kpc`), `mag_limit` + `smooth_light: true`, `preset: "galaxy"`. Optionally add a globular cluster system via `inline_stars`!
   - **Giant elliptical (M87, M49):** `log_age_yr: 10.05`, `feh: +0.1`, `current_mass: 1e10–5e10 Msun`, `d: 16 Mpc`, `sersic` (`n: 4.0`, `r_eff: 3–5 kpc`), `mag_limit` + `smooth_light: true`, plus a halo of luminous GCs (`inline_stars`), `preset: "galaxy"`.
   - **Grand-design spiral galaxy (M51, M101, M31, NGC 628):** Build two components and combine via `source.compose` (same geometry) before `observe.artificial` + `image.rgb`:
     1. **Old warm bulge:** `log_age_yr: 10.0`, `feh: 0.0`, `sersic` (`n: 2.5–3.5`, small `r_eff`), `mag_limit` + `smooth_light: true`.
     2. **Young blue spiral disk:** `log_age_yr: 8.3–8.7`, `feh: -0.2`, 2-arm logarithmic spiral probability grid imported via `spatial.grid-build` + `SpatialModelSpec::Grid` (with `mag_limit` + `smooth_light: true`, which now renders unresolved spiral-arm light seamlessly!).
     3. Sprinkle foreground stars (`inline_stars`) for photographic depth.
   - **Deep survey field:** Compose 10–30 varied Sérsic galaxies (different ages, metallicities, ellipticities, PAs, and `offset_pixels`) + foreground stars on one frame.
4. **Always set `render.boundary: "fill"`** when bright stars or wide PSFs could otherwise wrap across frame edges.

## 5. One-Shot Pretty PNG (Default) vs. Optional FITS

### Single-population scene (`simulate.run` — zero FITS clutter by default)
Pass `outputs.rgb` with `retain: []` and omit `export_formats` to write **only** a clean, shareable, auto-stretched RGB PNG directly from memory (no intermediate FITS files, no artifact bloat):

```json
{
  "outputs": {
    "directory": "./output",
    "retain": [],
    "overwrite": true,
    "rgb": {
      "filename": "dwarf_galaxy.png",
      "preset": "galaxy",
      "max_size": 1400
    }
  }
}
```

- **If the user asks to keep FITS files**, add:
  ```json
  "export_formats": ["fits"],
  "fits_planes": ["image"]
  ```
  (This writes clean calibrated `<band>_image.fits` files alongside the PNG; omit `fits_planes` only if they also want `source_counts` and `raw_counts`.)

### Multi-component scenes (`source.compose` → `observe.artificial` → `image.rgb`)
Pass `destination` directly to `image.rgb` (no separate `artifact.export` call needed!):

```json
{
  "bands": [
    { "image": "<blue_obs_id>", "bandpass": "LSST_g" },
    { "image": "<green_obs_id>", "bandpass": "LSST_r" },
    { "image": "<red_obs_id>", "bandpass": "LSST_i" }
  ],
  "preset": "galaxy",
  "max_size": 1400,
  "destination": "./output/spiral_galaxy.png",
  "overwrite": true
}
```

## 6. Mandatory Visual QA Before Sharing

1. **Check `diagnostics` returned by `simulate.run` (`stages.rgb.diagnostics`) or `image.rgb`:**
   - `auto_stretch_applied: true` and `resolved_stretch` calibrated automatically.
   - `luma_percentiles` (`[p50, p90, p99, p99.9]`): sky median (`p50`) should be dark (`0.0–0.05`), `p99` should have crisp structure (`0.35–0.92`), and `saturated_fraction` should be low (`< 0.03`).
2. **Visually inspect the PNG** with your image viewer tool (if available). Verify:
   - Good framing (object fills ~40–65% of the frame, not a tiny speck or hard-clipped).
   - Rich star/stellar-population color contrast (blue young stars / warm golden-amber giants, neutral dark sky, no rainbow noise or color rings).
   - If the core looks blown out or faint outer light is too dim, adjust `stretch` (relative to `resolved_stretch`), `hdr_diffuse_strength`, or `saturation` and re-render once.
3. Deliver the final PNG path clearly with a short astrophysical summary (object parameters, telescope/bands, star count, and FITS paths if requested).
