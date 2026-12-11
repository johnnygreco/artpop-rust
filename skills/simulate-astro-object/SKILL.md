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

- **Default to a project-level workspace** (e.g. `./artpop-rust-simulation`) unless you are already inside an initialized `artpop-rust` simulation project, the user explicitly specified another output path / asked not to create a workspace directory (and no bundled helper scripts are needed), or the user requested global skills:
  ```bash
  artpop-rust init ./artpop-rust-simulation
  ```
  (Pass `--global` only if the user explicitly asks for global skills.)
- **Run immediately via the CLI in the current session — do NOT ask the user to restart their agent** to load MCP or newly installed skills. Every operation works identically via `artpop-rust <domain> <action> --input req.json`.
- **No global install required:** Every command in this skill works identically whether invoked as `artpop-rust` (installed) or `uvx artpop-rust` (zero-install).

## 3. Observatory & MIST v2.5 Isochrone Selection

1. **Check already-installed data first:**
   ```bash
   artpop-rust data list --format text
   ```
   Reuse any registered grid that fits the requested telescope/bands.
2. **Use MIST v2.5 by default (`version: "2.5"`):**
   - MIST **v2.5** is the engine default (25 photometric systems, native AB **Roman** `F062..F213`, and self-consistent α-enhanced models `alpha_enhancement: -0.2..+0.6` — e.g. `+0.4` for ancient globular clusters & dwarfs, `0.0` for solar-scaled populations).
   - **Recommended fetch slice:** always pass `--set rotation=0.4 --set 'alpha_enhancements=[0.0,0.4]'` (hero telescopes `LSST`, `Roman`, `HST_ACS_WFC`, `JWST`, `HSC`, and `UBVRIplus` download per-composition `.zst` files in parallel from the fast GitHub Releases mirror in seconds instead of extracting a 1–2.6 GB `.txz`; pass `--set 'feh_values=[-1.5]'` to pull only the 1–2 `[Fe/H]` points you need, and additional slices merge cleanly).
   - Other MIST v2.5 photometric systems or `rotation=0.0` / `[a/Fe] = -0.2, +0.2, +0.6` automatically fall back to streaming from `mist.science` (~0.8–2.6 GB `.txz`; give fallback fetches a generous ~3–5 min shell timeout). `data.fetch` is idempotent and recovers automatically from stale locks; if a fetch fails with a DNS/network error inside a sandboxed shell, retry with network access enabled.
   - *(Low-bandwidth / ArtPop 0.1.2 parity fallback only: pass `--set version=1.2` with legacy system names like `WFIRST` or `HST_ACSWF` for ~85 MB solar-scaled grids.)*
   ```bash
   # MIST v2.5 Rubin/LSST optical grid (cached once)
   artpop-rust data fetch --set photometric_system=LSST --set rotation=0.4 --set 'alpha_enhancements=[0.0,0.4]'

   # MIST v2.5 native Roman WFI grid (all 8 bands F062..F213, cached once)
   artpop-rust data fetch --set photometric_system=Roman --set rotation=0.4 --set 'alpha_enhancements=[0.0,0.4]'
   ```
3. **Pass MIST isochrones inline** inside `population.isochrone` (no separate `isochrone.mist` step needed):
   ```json
   "isochrone": {
     "kind": "mist",
     "version": "2.5",
     "rotation": 0.4,
     "alpha_enhancement": 0.4,
     "log_age_yr": 10.1,
     "feh": -1.5,
     "photometric_systems": ["Roman"],
     "magnitude_system": "AB"
   }
   ```
   *(Short Roman filter names `F062`/`F106`/`F184` resolve transparently to MIST v2.5 `Roman_F062`/`Roman_F106`/`Roman_F184`. Note that `EEP_MISALIGNED` or `EXTRAPOLATED_TAIL` warnings are expected and harmless when interpolating off-grid `[Fe/H]` or `[a/Fe]` values.)*

### Observatory Quick-Reference (Plug-and-Play Parameters)

| Observatory | MIST v2.5 System | 3-Band RGB (`B, G, R`) | Aperture | Pixel Scale | Read Noise | Typical PSF FWHM | Sky SB (`B / G / R`, mag/arcsec²) | Good Exp (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **Rubin / LSST** *(best optical default)* | `LSST` | `LSST_g`, `LSST_r`, `LSST_i` | `6.4 m` | `0.20″` | `5.0 e-` | `0.65″` Moffat | `22.2 / 21.2 / 20.4` | `900–1800` *(LSB/UDG)*; `120–300` *(bright groups)* |
| **Roman WFI** *(wide space NIR/opt)* | `Roman` | `F062`, `F106`, `F184` | `2.36 m` | `0.11″` | `5.6 e-` | `0.26″ / 0.23″ / 0.19″` coadd* | `22.8 / 22.5 / 22.2` | `600–2400` |
| **JWST NIRCam** *(deep space IR)* | `JWST` | `F090W`, `F150W`, `F200W` | `6.5 m` | `0.031″` | `6.0 e-` | `0.05″ / 0.06″ / 0.07″` | `23.5 / 23.8 / 24.0` | `600–1800` |
| **Hubble ACS/WFC** *(sharp optical)* | `HST_ACS_WFC` | `ACS_WFC_F475W`, `ACS_WFC_F606W`, `ACS_WFC_F814W` | `2.4 m` | `0.05″` | `4.0 e-` | `0.10″` | `22.5 / 22.2 / 22.0` | `900–2400` |
| **Subaru HSC** *(deep ground opt)* | `HSC` | `hsc_g`, `hsc_r`, `hsc_i` | `8.2 m` | `0.168″` | `4.5 e-` | `0.60″` Moffat | `22.1 / 21.1 / 20.3` | `900–1800` |

*\*For Roman WFI, use `"kind": "instrumental"` with exact AB zero points (avoid `"kind": "physical"` with a single scalar efficiency):*
```json
"instrument": {
  "kind": "instrumental",
  "zero_points": { "F062": 26.607, "F106": 26.352, "F184": 25.913 },
  "read_noise_electrons": 5.6
}
```
*Run `artpop-rust skill observatory-roman-wfi` for official NASA GSFC PSFs (12-spoke diffraction spikes), effective-area curves, and the full 8-band reference table (`observatory-roman-wfi/reference/roman_wfi_parameters.json` when installed).*

## 4. Object-to-Parameters Recipes & Framing Math

1. **Frame the object deliberately (never a tiny dot, never clipped):**
   - Angular scale: \(r'' = 206265 \times (r / d)\).
   - Pick canvas size (`800`–`1200 px`) with **`width` and `height` `<= max_size`** (e.g. `1000` or `1200` with `max_size: 1200` — avoid `1201` with `max_size: 1200`, which triggers `block_factor: 2` integer binning and silently halves the PNG to `601×601`) so the primary object spans **40–65% of the frame**:
     - **Sérsic galaxies:** `width ≈ 6–10 × r_eff_px`.
     - **King globular clusters:** tidal radius is \(r_t = 10^c \times r_c\) (for `c ≈ 1.5`, `r_t ≈ 32 × r_c`); target `width ≈ 10–18 × r_c_px` (so `2–3 × r_c` spans ~20–35% of the frame) for a resolved core-and-inner-halo hero view, or pick a larger distance / wider pixel scale (`0.4–1.0″/px`) to show the full tidal halo.
2. **Massive-object & background-galaxy rules (`M* > 2×10⁶ M☉`):**
   - Always set `population.mag_limit` with `source.smooth_light: true` across `sersic`, `plummer`, `king`, `disk`, `spiral`, `uniform`, and `grid` models so unresolved faint stars render smoothly without hitting `max_stars`.
   - **Pre-flight massive populations before building:** Pass your full `population.build` spec (including `normalization` and `mag_limit`) to `population.sample-fraction` or `system.estimate` to check `expected_draws`, `expected_kept_stars`, and `exceeds_max_stars`. For giant galaxies (`M* >= 10^{10} M☉` with `mag_limit` 1–2 mag below the RGB tip), standard ArtPop sampling (`mode: "artpop_012"`) wastes ~89–95% of draws on faint evolved tracks (HB/RC, lower AGB, and post-AGB/WD) and can hit the `5×10^7` `max_stars` cap; set **`"sampling": {"mode": "bright_intervals"}`** to draw strictly from the bright initial-mass intervals (10–20× fewer draws, exact complementary unresolved light!) — or split mass into sub-components if even kept stars exceed `max_stars`.
   - **Smooth-only distant/background galaxies:** Pass `"resolved": false` (omitting `mag_limit`, zero `ALL_UNRESOLVED` warnings) and `"normalization": {"kind": "total_mag", "band": "LSST_r", "value": 22.3}` to normalize directly by apparent magnitude without manual mass calibration!
   - **Distance scaling:** For nearby resolved objects (`d < 5 Mpc`), choose `mag_limit` so ~`2×10⁵`–`2×10⁶` stars are sampled discretely. Above `~10 Mpc` (e.g., Virgo/UDGs/distant spirals), the image is naturally smooth-light dominated: set `mag_limit` ~`1–2 mag` fainter than the RGB tip (`DM - 3.5` to `DM - 2.0`) with `sampling.mode: "bright_intervals"` to capture resolved bright giants & SBF texture cleanly.
3. **Archetype starting recipes:**
   - **Globular cluster (M13, 47 Tuc, Omega Cen):** `log_age_yr: 10.1`, `feh: -1.5` (`-0.72` for 47 Tuc), `current_mass: 3e5–1.5e6 Msun`, `d: 4.5–10 kpc`, `spatial_model: {"kind": "king", "core_radius": ..., "concentration": 1.5}`, `preset: "cluster"`. Add 20–45 foreground stars via `source.inline_stars`.
   - **Open / young star cluster (Pleiades, Double Cluster, R136):** `log_age_yr: 7.2–8.1`, `feh: 0.0`, `count: 3000–15000`, `d: 0.5–3 kpc`, `spatial_model: {"kind": "plummer", ...}`, `preset: "cluster"`. Compose a uniform Milky Way Galactic-plane field-star population (`5,000–12,000` mixed old/intermediate F/G/K/M stars via `spatial_model: {"kind": "uniform"}`) behind the cluster so it sits in a realistic Galactic disk rather than empty void. For binary clusters (h & χ Persei), build two offset Plummer sources + uniform field and combine via `source.compose`.
   - **Dwarf spheroidal / ultra-faint dwarf (Sculptor, Draco, Fornax):** `log_age_yr: 10.05`, `feh: -1.8`, `current_mass: 1e5–1e7 Msun`, `d: 0.1–3 Mpc`, `sersic` (`n: 0.7–1.0`, `r_eff: 150–500 pc`, `ellipticity: 0.25–0.4`), `preset: "galaxy"`.
   - **Ultra-diffuse galaxy (NGC 1052-DF2, Dragonfly 44):** `log_age_yr: 9.95`, `feh: -1.1`, `current_mass: 2e8 Msun`, `d: 15–20 Mpc`, `sersic` (`n: 0.6–0.85`, `r_eff: 2.0–3.5 kpc`), `smooth_light: true` with `mag_limit` ~`0.5–1.5 mag` below the RGB tip (`~30.5–31.0` at 19 Mpc) so genuine semi-resolved SBF stellar granularity appears instead of a flat smooth cloud; model its globular clusters as compact `plummer` clusters (`scale_radius: 6–7 pc`, `5e5–1.4e6 Msun`) rather than harsh bright foreground-star points, and avoid floodlight `m < 20` foreground stars that compress the diffuse-to-GC stretch. `preset: "galaxy"`.
   - **Giant elliptical (M87, M49):** `log_age_yr: 10.05`, `feh: +0.1`, `current_mass: 1e10–5e10 Msun`, `d: 16 Mpc`, `sersic` (`n: 2.5–3.2` avoids 1-pixel smooth-core spikes, `r_eff: 3–5 kpc`), `mag_limit` ~`1 mag` below the RGB tip + `sampling.mode: "bright_intervals"` + `smooth_light: true` for resolved SBF texture, plus hundreds of bimodal warm/cream-gold compact GCs (`inline_stars` or compact `plummer`s) and realistically colored distant background galaxies (`resolved: false`, `normalization.kind: "total_mag"`), `preset: "galaxy"`.
   - **Edge-on / inclined thick-disk galaxy (NGC 891, Sombrero, lenticulars):** Use the native 3D projected **`spatial_model: {"kind": "disk", "scale_radius": ..., "scale_height": ..., "inclination_deg": 88.0, "vertical_profile": "sech2", "theta": ...}`** (exact `(R/h) K_1(R/h) * sech^2(z/z_0)` edge-on profile and continuous 3D sampling — never fake an edge-on disk with an elliptical Sérsic `n = 1`!). Add a compact Sérsic bulge (`n ≈ 2–3`) if needed, and for custom dust lanes use compact sub-frame `Grid` stamps placed via `offset_pixels` (see `astro-scene-modeling`).
   - **Grand-design spiral galaxy (M51, M83, M101, NGC 628):** Build two components directly with `source.build` (which accepts **inline populations!**) and combine via `source.compose`:
     1. **Old golden bulge:** `log_age_yr: 10.05`, `feh: 0.0`, `spatial_model: {"kind": "sersic", "n": 2.4, "effective_radius": {"value": 0.5, "unit": "kpc"}, ...}`, `mag_limit` + `smooth_light: true`.
     2. **Young blue spiral disk (built-in `spiral` model):** `log_age_yr: 8.3–9.2`, `feh: -0.2`, `spatial_model: {"kind": "spiral", "scale_radius": {"value": 2.0, "unit": "kpc"}, "arms": 2, "pitch_deg": 18, "arm_contrast": 0.80, "arm_start_radius": 0.45, "flocculence": 0.35, "clumpiness": 0.72, "ellipticity": 0.25, "theta": {"value": 30, "unit": "deg"}}`, `mag_limit` + `smooth_light: true`. (`arm_start_radius` eliminates central pinwheel swirl inside the bulge; `flocculence` adds organic arm spurs/branching.)
     3. Sprinkle compact young OB star-forming clusters (`plummer`, `log_age_yr: 6.8–7.3`) along the spiral arms, foreground stars (`inline_stars`), and optionally a companion dwarf galaxy (`offset_pixels`).
   - **Deep survey fields & galaxy groups (Hubble Ultra Deep Field, Markarian's Chain):** Compose a realistic power-law galaxy population — e.g. ~6–10 crisp hero spirals/ellipticals/edge-on `disk`s (`r_eff ≈ 10–45 px`), ~150–300 small resolved multi-redshift galaxies (`r_eff ≈ 1.5–10 px`, built cleanly with `resolved: false` and `normalization: {"kind": "total_mag", ...}`), and ~1,000–1,400 faint unresolved high-\(z\) sources / field stars (`inline_stars`). **Virgo / nearby galaxy-group framing trade-off:** at true Virgo distance (`16.5 Mpc`) and Rubin's `0.2″/px`, the real Markarian's Chain spans `~1.5°` and M84/M86 have `r_e ≈ 350–500 px`; either keep true distance (preserving physical GC and SBF magnitudes) while compressing group separations / galaxy radii onto your canvas, or increase distance to fit wide angular separations (sacrificing resolved GCs). On giant-galaxy groups where overlapping halos cover `> 35%` of the frame, avoid `preset: "galaxy"`'s percentile white balance neutralizing giant elliptical halos (use `white_balance: {"kind": "none"}` or `{"kind": "color", "mags": {"LSST_g": 0.95, "LSST_r": 0.35, "LSST_i": 0.0}}` anchored to a chosen physical color) and verify true sky noise (`sky_sigmas` now uses exact observation variance / high-pass Laplacian MAD, immune to halos). **Exposure depths:** use `120–300 s` Rubin for bright nearby galaxy groups (keeps galaxy-to-sky contrast natural so sky grain stays visible), `900–1800 s` Rubin for deep LSB dwarfs/UDGs, and `2400–3600 s` HST for ultra-deep fields. Probe `sky_sigmas` **at the final `max_size`** (`block_factor == 1`), compute \(\sigma_L = (\sum \sigma_k^{-2})^{-1/2}\), and re-render with `auto_stretch: false`, `stretch` tuned for `display_sky_rms_dn ≈ 2.6–3.2 DN` (`50–85 * σ_L`), `minimum: -1.65..-2.0 * σ_L`, `black_sigma: 0.0`, `hdr_highlight_rolloff: 0.80`, and `q: 1.5–5.5` (lower `q` lifts bright galaxy cores to `p99.9 ≈ 0.92–0.98` without changing sky noise; see `astro-rgb-rendering`).
   - **Iterate on a small frame first:** Before building a large multi-megapixel / multi-hundred-component scene, validate component morphology, minor-axis profiles, and linear pixel noise on a small test frame (`256–512 px`) — and use `artpop-rust batch --jobs 8 --input jobs.jsonl` (persisting component artifacts so `source.compose` can read them afterward; reserve `--ephemeral` for single-process serial `--jobs 1` pipelines that export before exit) to avoid subprocess overhead.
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

- **If the user asks to keep FITS files**, nest `export_formats` and `fits_planes` **inside `outputs`** (not at top level):
  ```json
  {
    "outputs": {
      "directory": "./output",
      "retain": [],
      "overwrite": true,
      "export_formats": ["fits"],
      "fits_planes": ["image"],
      "rgb": { "filename": "object.png", "preset": "galaxy", "max_size": 1200 }
    }
  }
  ```
  (Writes clean calibrated `<band>_image.fits` files with `PIXSCALE` and synthetic TAN WCS alongside the PNG.)

### Multi-component scenes (`source.build` [inline pop] → `source.compose` → `observe.artificial` [inline PSF] → `image.rgb`)
1. Build each component with `source.build` (supports inline `population`, inline `inline_stars`, and native `spatial_model: {"kind": "disk" | "spiral" | "sersic" | "king" | "plummer" | "grid"}`). For large 50–400 component scenes, run builds in one warm parallel process via `artpop-rust batch --jobs 8 --input builds.jsonl`, then merge with `source.compose`.
2. Observe each band with `observe.artificial` (accepts inline analytic `psf: {"kind": "moffat", "fwhm": {"value": 0.65, "unit": "arcsec"}, "width": 35, "height": 35}` directly!).
3. Render the composite PNG directly with `image.rgb` (`destination: "./output/scene.png", overwrite: true`; use `crop: {x0, y0, width, height}` for fast 1:1 QA crops and `bit_depth: 16` for 16-bit downstream output).
4. **If the user asks to keep FITS files**, export only the calibrated science plane for each observation:
   ```bash
   artpop-rust artifact export --set artifact_id=$OBS_G --set format=fits --set plane=image --set destination=./output/LSST_g_image.fits --set overwrite=true
   ```
5. Prune old intermediate artifacts anytime with `artpop-rust clean --older-than 7d --keep-last 20` (or `artpop-rust clean` to clear all cached artifacts; leaves `./output/` deliverables and `~/.artpop-rust/data` MIST grids untouched).

## 6. Mandatory Visual QA Before Sharing

1. **Check `diagnostics` returned by `simulate.run` (`stages.rgb.diagnostics`) or `image.rgb`:**
   - `auto_stretch_applied` and `resolved_stretch` calibrated properly (`sky_levels ≈ 0` on open-sky fields).
   - `luma_percentiles` (`[p50, p90, p99, p99.9]`): sky median (`p50`) should be dark charcoal (`0.02–0.07`, or higher if a dense globular cluster fills the whole frame), `p99` should show crisp structure (`0.40–0.85`), and `saturated_fraction` should be low (`< 0.03`).
   - **Sky clipping (`zero_fraction`) depends on scene type:** on deep galaxy fields/groups (`black_sigma: 0.0`), target `zero_fraction < 0.03`, `display_sky_rms_dn ≈ 2.5–3.2`, and `p99.9 ≈ 0.92–0.98` (`~235–250 DN`) so authentic sky noise and glowing galaxy cores both read naturally. On crowded star clusters with `preset: "cluster"` (`black_sigma: 0.5`), dark inter-star sky legitimately yields `zero_fraction ≈ 0.10–0.30` (lower `black_sigma` to `0.0` only if you specifically want faint sky grain visible).
2. **Visually inspect the PNG** with your image viewer tool (and check a 1:1 crop when tuning fine sky noise or SBF texture). Verify framing, stellar/galaxy color realism (no neon-cyan background galaxies or overly electric saturation), sky neutrality, and natural telescope noise grain. Iterate once if needed before sharing.
3. Deliver the final PNG path clearly with a concise astrophysical summary (object parameters, telescope/bands, star/galaxy count, and FITS paths if requested).
