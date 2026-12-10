---
name: simulate-astro-object
description: Simulate stellar populations and astronomical scenes (star clusters, galaxies, starfields) with artpop-rust and render a shareable PNG (with optional FITS).
---

# Simulating Stellar Populations & Astronomical Scenes with `artpop-rust`

Use this skill as the **primary end-to-end playbook** whenever a user asks to simulate an astronomical object (e.g. M13, 47 Tuc, Omega Centauri, Double Cluster, M51, M83, a dwarf galaxy, an ultra-diffuse galaxy, a deep survey field) with `artpop-rust`.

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
   - `data.fetch` is idempotent (skips re-downloading if already registered) and recovers automatically from stale locks. If a fetch fails with a DNS/network error inside a sandboxed shell, retry with network access enabled.
   ```bash
   # Fast default optical grid (~85 MB, ~15 s)
   artpop-rust data fetch --set photometric_system=LSST --set version=1.2

   # Fast Roman WFI grid (~86 MB, ~18 s; MIST v1.2 WFIRST 7-band set)
   artpop-rust data fetch --set photometric_system=WFIRST --set version=1.2
   ```
3. **Pass MIST isochrones inline** inside `population.isochrone` (no separate `isochrone.mist` step needed):
   ```json
   "isochrone": {
     "kind": "mist",
     "version": "1.2",
     "rotation": 0.4,
     "log_age_yr": 10.0,
     "feh": -1.2,
     "photometric_systems": ["LSST"],
     "magnitude_system": "AB"
   }
   ```
   *(For Roman WFI v1.2 `WFIRST`, `F062`/`F106`/`F184` work transparently as aliases for the MIST v1.2 column names `R062`/`Y106`/`F184`; when composing custom `inline_stars` with a `WFIRST` population, use consistent names across all components — e.g. `R062`, `Y106`, `F184`.)*

### Observatory Quick-Reference (Plug-and-Play Parameters)

| Observatory | MIST System (v1.2 / v2.5) | 3-Band RGB (`B, G, R`) | Aperture | Pixel Scale | Read Noise | Typical PSF FWHM | Sky SB (`B / G / R`, mag/arcsec²) | Good Exp (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **Rubin / LSST** *(best optical default)* | `LSST` / `LSST` | `LSST_g`, `LSST_r`, `LSST_i` | `6.4 m` | `0.20″` | `5.0 e-` | `0.65″` Moffat | `22.2 / 21.2 / 20.4` | `900–1800` |
| **Roman WFI** *(wide space NIR/opt)* | `WFIRST` / `Roman` | `F062`, `F106`, `F184` *(v1.2: `R062`, `Y106`, `F184`)* | `2.36 m` | `0.11″` | `5.6 e-` | `0.26″ / 0.23″ / 0.19″` coadd* | `22.8 / 22.5 / 22.2` | `600–2400` |
| **JWST NIRCam** *(deep space IR)* | `JWST` / `JWST` | `F090W`, `F150W`, `F200W` | `6.5 m` | `0.031″` | `6.0 e-` | `0.05″ / 0.06″ / 0.07″` | `23.5 / 23.8 / 24.0` | `600–1800` |
| **Hubble ACS/WFC** *(sharp optical)* | `HST_ACSWF` / `HST_ACS_WFC` | `ACS_WFC_F475W`, `ACS_WFC_F606W`, `ACS_WFC_F814W` | `2.4 m` | `0.05″` | `4.0 e-` | `0.10″` | `22.5 / 22.2 / 22.0` | `900–2400` |
| **Subaru HSC** *(deep ground opt)* | `HSC` / `HSC` | `hsc_g`, `hsc_r`, `hsc_i` | `8.2 m` | `0.168″` | `4.5 e-` | `0.60″` Moffat | `22.1 / 21.1 / 20.3` | `900–1800` |

*\*For Roman WFI, use `InstrumentSpec::Instrumental` with the exact AB zero points in [`observatory-roman-wfi/reference/roman_wfi_parameters.json`](../observatory-roman-wfi/reference/roman_wfi_parameters.json) (`F062: 26.607, F106: 26.352, F184: 25.913`), or consult `observatory-roman-wfi` for official NASA GSFC PSFs & effective-area curves.*

## 4. Object-to-Parameters Recipes & Framing Math

1. **Frame the object deliberately (never a tiny dot, never clipped):**
   - Angular scale: \(r_{\text{eff}}'' = 206265 \times (r_{\text{eff}} / d)\).
   - Pick canvas size (`800`–`1400 px`, matching or an integer multiple of `max_size` since `image.rgb` uses integer block-binning) so the primary object spans **40–65% of the frame** (`width ≈ 6–10 × r_eff_px` for Sérsic galaxies).
   - **Nearby giant clusters (`r_h > 1′`, e.g., 47 Tuc, Omega Cen):** Either frame the dense core + inner halo at native pixel scale (`1000–1400 px`) or use a coarser wide-field pixel scale (`0.4–1.0″/px`).
2. **Massive-object rule (`M* > 2×10⁶ M☉`):**
   - Always set `population.mag_limit` with `source.smooth_light: true` across `sersic`, `plummer`, `king`, `spiral`, `uniform`, and `grid` models so unresolved faint stars render smoothly without hitting `max_stars`.
   - **Distance scaling:** For nearby resolved objects (`d < 5 Mpc`), choose `mag_limit` so ~`2×10⁵`–`2×10⁶` stars are sampled discretely. Above `~10 Mpc` (e.g., Virgo/UDGs/distant spirals), the image is naturally smooth-light dominated: set `mag_limit` ~`1–2 mag` fainter than the RGB tip (`DM - 3.5` to `DM - 2.0`) to capture resolved bright giants & SBF texture cleanly.
3. **Archetype starting recipes:**
   - **Globular cluster (M13, 47 Tuc, Omega Cen):** `log_age_yr: 10.1`, `feh: -1.5` (`-0.72` for 47 Tuc), `current_mass: 3e5–1.5e6 Msun`, `d: 4.5–10 kpc`, `spatial_model: {"kind": "king", "core_radius": ..., "concentration": 1.5}`, `preset: "cluster"`. Add 20–45 foreground stars via `source.inline_stars`.
   - **Open / young star cluster (Pleiades, Double Cluster, R136):** `log_age_yr: 7.2–8.1`, `feh: 0.0`, `count: 3000–15000`, `d: 0.5–3 kpc`, `spatial_model: {"kind": "plummer", ...}`, `preset: "cluster"`. Compose a uniform Milky Way Galactic-plane field-star population (`5,000–12,000` mixed old/intermediate F/G/K/M stars via `spatial_model: {"kind": "uniform"}`) behind the cluster so it sits in a realistic Galactic disk rather than empty void. For binary clusters (h & χ Persei), build two offset Plummer sources + uniform field and combine via `source.compose`.
   - **Dwarf spheroidal / ultra-faint dwarf (Sculptor, Draco, Fornax):** `log_age_yr: 10.05`, `feh: -1.8`, `current_mass: 1e5–1e7 Msun`, `d: 0.1–3 Mpc`, `sersic` (`n: 0.7–1.0`, `r_eff: 150–500 pc`, `ellipticity: 0.25–0.4`), `preset: "galaxy"`.
   - **Ultra-diffuse galaxy (NGC 1052-DF2, Dragonfly 44):** `log_age_yr: 9.95`, `feh: -1.1`, `current_mass: 2e8 Msun`, `d: 15–20 Mpc`, `sersic` (`n: 0.6–0.85`, `r_eff: 2.0–3.5 kpc`), `smooth_light: true` with `mag_limit` ~`0.5–1.5 mag` below the RGB tip (`~30.5–31.0` at 19 Mpc) so genuine semi-resolved SBF stellar granularity appears instead of a flat smooth cloud; model its globular clusters as compact `plummer` clusters (`scale_radius: 6–7 pc`, `5e5–1.4e6 Msun`) rather than harsh bright foreground-star points, and avoid floodlight `m < 20` foreground stars that compress the diffuse-to-GC stretch. `preset: "galaxy"`.
   - **Giant elliptical (M87, M49):** `log_age_yr: 10.05`, `feh: +0.1`, `current_mass: 1e10–5e10 Msun`, `d: 16 Mpc`, `sersic` (`n: 2.5–3.2` avoids 1-pixel smooth-core spikes, `r_eff: 3–5 kpc`), `mag_limit` ~`1 mag` below the RGB tip + `smooth_light: true` for resolved SBF texture, plus hundreds of bimodal warm/cream-gold compact GCs (`inline_stars` or compact `plummer`s) and realistically colored distant background galaxies, `preset: "galaxy"`.
   - **Grand-design spiral galaxy (M51, M83, M101, NGC 628):** Build two components directly with `source.build` (which accepts **inline populations!**) and combine via `source.compose`:
     1. **Old golden bulge:** `log_age_yr: 10.05`, `feh: 0.0`, `spatial_model: {"kind": "sersic", "n": 2.4, "effective_radius": {"value": 0.5, "unit": "kpc"}, ...}`, `mag_limit` + `smooth_light: true`.
     2. **Young blue spiral disk (built-in `spiral` model):** `log_age_yr: 8.3–9.2`, `feh: -0.2`, `spatial_model: {"kind": "spiral", "scale_radius": {"value": 2.0, "unit": "kpc"}, "arms": 2, "pitch_deg": 18, "arm_contrast": 0.80, "clumpiness": 0.72, "ellipticity": 0.25, "theta": {"value": 30, "unit": "deg"}}`, `mag_limit` + `smooth_light: true`.
     3. Sprinkle compact young OB star-forming clusters (`plummer`, `log_age_yr: 6.8–7.3`) along the spiral arms, foreground stars (`inline_stars`), and optionally a companion dwarf galaxy (`offset_pixels`).
   - **Deep survey fields & galaxy groups (Hubble Ultra Deep Field, Markarian's Chain):** Compose a realistic power-law galaxy population — e.g. ~6–10 crisp hero spirals/ellipticals/edge-ons (`r_eff ≈ 10–45 px`), ~150–300 small resolved multi-redshift galaxies (`r_eff ≈ 1.5–10 px`), and ~1,000–1,400 faint unresolved high-\(z\) sources / field stars (`inline_stars`) — keeping **65–85% open sky** (`sky_levels ≈ 0`). All four parametric spatial models (`sersic`, `plummer`, `king`, `spiral`) accept both physical (`pc`, `kpc`) and angular (`arcsec`, `arcmin`) radii. For Hubble/space fields, pass native diffraction spikes directly on `psf` (`"kind": "moffat", "width": 81, "height": 81, "spider_vanes": 4, "spider_fraction": 0.03, "spider_angle_deg": 45.0`) so only the ~4–6 brightest foreground stars (`m ≈ 19.6–20.2`) sprout iconic 4-spoke diffraction spikes while `m ≥ 25.3` compact galaxies stay clean. **Use realistic background-galaxy colors (never neon cyan):** composite ages (`log_age_yr: 9.05–10.10`) + per-band dust/K-correction `extinction_mag` (`A_V ≈ 0.28–2.15`, see `astro-scene-modeling`). **Match real observatory noise & luminous cores:** use realistic exposure depths (`120–240 s` Rubin, `2400–3600 s` HST), probe `sky_sigmas` with `preset: "galaxy"` **at the final `max_size`** (`block_factor == 1`), compute \(\sigma_L = (\sum \sigma_k^{-2})^{-1/2}\), and re-render with `auto_stretch: false`, `stretch` tuned for `display_sky_rms_dn ≈ 2.6–3.2 DN` (`50–85 * σ_L`), `minimum: -1.65..-2.0 * σ_L`, `black_sigma: 0.0`, `hdr_highlight_rolloff: 0.80`, and `q: 1.5–5.5` (lower `q` lifts bright galaxy cores to `p99.9 ≈ 0.92–0.98` without changing sky noise; see `astro-rgb-rendering`).
4. **Always set `render.boundary: "fill"`** when bright stars or wide PSFs could otherwise wrap across frame edges.

## 5. One-Shot Pretty PNG (Default) vs. Optional FITS

### Single-population scene (`simulate.run` — zero FITS & zero artifact bloat by default)
Pass `outputs.rgb` with `retain: []` and omit `export_formats` to write **only** a clean, shareable, auto-stretched RGB PNG directly from memory (zero intermediate FITS files, zero on-disk artifacts):

```json
{
  "outputs": {
    "directory": "./output",
    "retain": [],
    "overwrite": true,
    "rgb": {
      "filename": "object.png",
      "preset": "galaxy",
      "max_size": 1200
    }
  }
}
```
*(All `image.rgb` QA controls — `stretch`, `q`, `saturation`, `scales`, `white_balance`, `disable_white_balance`, `hue_range`, `hdr_diffuse_strength`, `neutral_shadows`, `desaturate_cores`, `psf_match_chroma`, `auto_sky`, `tame_halos` — are supported directly inside `outputs.rgb`.)*

- **If the user asks to keep FITS files**, add:
  ```json
  "export_formats": ["fits"],
  "fits_planes": ["image"]
  ```
  (Writes clean calibrated `<band>_image.fits` files with `PIXSCALE` and synthetic TAN WCS alongside the PNG.)

### Multi-component scenes (`source.build` [inline pop] → `source.compose` → `observe.artificial` [inline PSF] → `image.rgb`)
1. Build each component with `source.build` (supports inline `population`, inline `inline_stars`, and native `spatial_model: {"kind": "spiral" | "sersic" | "king" | "plummer"}`), then merge with `source.compose`.
2. Observe each band with `observe.artificial` (accepts inline analytic `psf: {"kind": "moffat", "fwhm": {"value": 0.65, "unit": "arcsec"}, "width": 35, "height": 35}` directly!).
3. Render the composite PNG directly with `image.rgb` (`destination: "./output/scene.png", overwrite: true`).
4. **If the user asks to keep FITS files**, export only the calibrated science plane for each observation:
   ```bash
   artpop-rust artifact export --set artifact_id=$OBS_G --set format=fits --set plane=image --set destination=./output/LSST_g_image.fits --set overwrite=true
   ```
5. Optionally run `artpop-rust clean` afterward to reclaim intermediate artifact storage (leaves `./output/` deliverables and `~/.artpop-rust/data` MIST grids untouched).

## 6. Mandatory Visual QA Before Sharing

1. **Check `diagnostics` returned by `simulate.run` (`stages.rgb.diagnostics`) or `image.rgb`:**
   - `auto_stretch_applied` and `resolved_stretch` calibrated properly (`sky_levels ≈ 0` on open-sky fields).
   - `luma_percentiles` (`[p50, p90, p99, p99.9]`): sky median (`p50`) should be dark charcoal (`0.02–0.07`, or higher if a dense globular cluster fills the whole frame), `p99` should show crisp structure (`0.40–0.85`), and `saturated_fraction` should be low (`< 0.03`).
   - On deep galaxy fields/groups, check `zero_fraction < 0.03` (strictly `[0,0,0]` pixels; note `black_fraction` counts near-black `<= 2/255`), `display_sky_rms_dn ≈ 2.5–3.2`, and `p99.9 ≈ 0.92–0.98` (`~235–250 DN`) so authentic `ArtImager` sky noise and glowing galaxy cores both read naturally.
2. **Visually inspect the PNG** with your image viewer tool (and check a 1:1 crop when tuning fine sky noise or SBF texture). Verify framing, stellar/galaxy color realism (no neon-cyan background galaxies or overly electric saturation), sky neutrality, and natural telescope noise grain. Iterate once if needed before sharing.
3. Deliver the final PNG path clearly with a concise astrophysical summary (object parameters, telescope/bands, star/galaxy count, and FITS paths if requested).
