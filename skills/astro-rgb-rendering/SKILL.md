---
name: astro-rgb-rendering
description: Render multi-band astronomical RGB composites in artpop-rust.
---

# Astronomical RGB Rendering & Visual QA (`image.rgb`)

Presentation-grade astronomical composites follow **Rector et al. (2007, 2017)**, **Lupton et al. (2004)**, and **STScI Webb/Roman imaging practice**. Raw Lupton defaults (`q = 8, stretch = 5, scales = [1, 1, 1]`) work for moderate-dynamic-range dwarf galaxies, but produce flat blown cores, blue-biased faint stars, or chromatic halos on crowded globular clusters and wide multi-band mosaics unless configured properly.

## 1. Core Principles Built Into `image.rgb`

1. **One hue per filter in log-wavelength (`bands` + `hue_range`):**
   - When rendering 3–7 bands (e.g., Roman WFI `F062 / F087 / F106 / F129 / F158 / F184`), pass `bands: [{ "image": ..., "bandpass": "F062" }, ...]` instead of collapsing filters into 3 averaged channels.
   - `image.rgb` spaces hues by \(\log\lambda\) across `hue_range` (`[218.0, 16.0]` STScI sapphire-to-amber in `cluster`, `galaxy`, and `wide_mosaic` presets — avoiding violet shift on hot blue stars and harsh `0°` brick-red on giants; raw `bands` mode without a preset defaults to `[240.0, 15.0]`) and normalizes RGB weights so equal flux across all bands renders exact neutral white.
   - You can also set `hue_range: [218.0, 16.0]` on classic 3-band `{red, green, blue}` calls to warm up red giants while keeping blue stars clean sapphire.
2. **Exact stretch semantics, halo-immune sky noise & noise-regularized LRGB chroma (`auto_sky`, `minimum`, `black_sigma`, `stretch`, `q`, `hdr_highlight_rolloff`):**
   - **Exact luminance mapping:** After optional `auto_sky` subtraction and white-balance scaling (`eff_scale_k`), each band forms `B_k = I_k * eff_scale_k - minimum`, combined into inverse-variance weighted luminance `L = sum_k w_k * B_k`. After clamping `L = max(L, 0)` (and optional Malin diffuse HDR), `x = max(0, L - black_sigma * sigma_L)` is stretched via `lum = asinh(x * Q / stretch) / Q`, optionally softened above `knee = hdr_highlight_rolloff` by `knee + (1 - knee) * tanh((lum - knee) / (1 - knee))`, and clamped to `[0, 1]` before gamma and OKLab saturation.
   - **Halo-immune `sky_sigmas` & unbiased `display_sky_rms_dn`:** For artificial observation artifacts, `sky_sigmas` is computed directly from exact empty-sky noise (`calibration * sqrt(sky_counts + read_noise^2) / block_factor`); for external FITS/images, a tile-selected 2D 5-point Laplacian MAD (`1.4826 * median(|L|)`) cancels extended halo gradients. `display_sky_rms_dn` uses the same tile-selected 5-point Laplacian MAD over the darkest 40% of tiles on the rendered display pixels (`0..255` DN), matching direct PNG empty-sky measurements.
   - On raw FITS/mosaics or crowded cluster crops, set `auto_sky: true` to estimate sky from the **2nd percentile of 16×16 block means on the full uncropped image** (avoids over-subtracting unresolved cluster light, which turns faint stars blue).
   - **Choose the right black point for the scene:**
     - **Crowded star clusters (`preset: "cluster"`):** `black_sigma: 0.5` anchors the black point slightly above sky noise for high star-to-sky contrast.
     - **Deep galaxy fields & galaxy groups (matched to real HUDF & Legacy DR10 benchmarks):** Because `image.rgb` clamps luminance at `0.0` *before* subtracting `black_offset = black_sigma * σ_L`, any positive `black_sigma` clips 30–65% of empty sky to flat `(0, 0, 0)`, while high `q` (`>= 8.5`) caps bright galaxy cores around dull `190 DN` instead of glowing `240–250 DN`. To match real Hubble HUDF (`display_sky_rms_dn ≈ 2.7 DN, p50 ≈ 7–10 DN, p99.9 ≈ 240 DN, zero_fraction < 2%`) and Legacy DR10 (`display_sky_rms_dn ≈ 2.8 DN, p99 ≈ 200–215 DN, p99.9 ≈ 245 DN, zero_fraction < 0.5%`):
       1. Probe with `preset: "galaxy"` **passing the exact target `max_size`** (matching the observation size so `block_factor == 1` — the default `max_size: 1024` block-bins larger frames 2×2 and halves `sky_sigmas`!), confirm `sky_levels ≈ 0`, and compute inverse-variance \(\sigma_L = (\sum \sigma_k^{-2})^{-1/2}\).
       2. Re-render with **`auto_stretch: false`**, **`minimum: -1.65..-2.0 * σ_L`**, **`black_sigma: 0.0`**, **`stretch: 50–85 * σ_L`**, **`q: 1.5–5.5`**, **`hdr_highlight_rolloff: 0.80`**, **`chroma_sigma: 0.35–0.40`**, **`neutral_shadows: 0.08–0.10`**, and **`desaturate_cores: 0.90`**.
       3. **Two independent knobs for fast convergence:** `stretch / σ_L` directly controls sky grain (`display_sky_rms_dn ≈ 255 / (stretch / σ_L)`, e.g. `~80 σ_L` → `~3 DN`), while lowering `q` (`5.5 → 1.5`) lifts bright galaxy cores up to `p99.9 ≈ 240 DN` **without changing the sky noise**. Note that `diagnostics.black_fraction` counts near-black (`luma <= 2/255`), while `diagnostics.zero_fraction` counts strictly clipped `RGB == [0, 0, 0]` pixels and `diagnostics.display_sky_rms_dn` reports background sky noise directly in `0–255` DN.
   - `chroma_sigma: 0.35`–`0.8` smooths only the color ratios with a `3σ_L` noise pedestal (`0.35–0.45` keeps deep-field detector grain crisp; `0.6–0.8` smooths crowded cluster sky) while luminance stays 100% sharp and inverse-variance weighted across all bands.
3. **PSF-match chroma ONLY (`psf_match_chroma: true`):**
   - Measures isolated unsaturated star widths per band and Gaussian-blurs narrower bands to match the broadest band *for chroma only*, while keeping full unblurred bands for luminance. Eliminates red/blue chromatic rings around stars without softening the image.
   - Always runs *before* white balance so PSF core/wing bias does not leak into the color calibration.
4. **Unbiased white balance (`white_balance`, `disable_white_balance`):**
   - `{"kind": "none"}` (or `disable_white_balance: true`) — disables white balancing cleanly (overrides preset defaults so giant elliptical halos aren't forced neutral gray, keeping intrinsic calibrated AB colors).
   - `{"kind": "color", "mags": {"LSST_g": 0.95, "LSST_r": 0.35, "LSST_i": 0.0}}` — anchors neutral white at an explicit physical SED (prefer a bandpass/channel map such as `{"LSST_g": ..., "LSST_r": ..., "LSST_i": ...}` or `{"blue": ..., "green": ..., "red": ...}` so order is never ambiguous between `bands` mode and 3-band `{red, green, blue}` mode; scales each band proportionally to `10^(+0.4 * mag)` so e.g. a `g - i = 0.95` galaxy renders neutral white regardless of scene composition).
   - `{"kind": "stars", "percentile_low": 25.0, "percentile_high": 90.0}` — anchors neutral white on the median color of typical isolated star peaks (not the brightest red giants). Best default for star fields and clusters.
   - `{"kind": "region", "x": cx, "y": cy, "radius": r, "median_size": 15}` — median-filters the cluster core before integrating so unresolved typical stars set the white point without being skewed by bright giants.
   - `{"kind": "percentile", "q": 99.0}` — good for sparse galaxy fields.
   - Combine with mild `scales` (e.g. `[0.96, 1.0, 1.04]` on 3-band calls, or per-band `scale` inside `bands` for N-band calls) for subtle warm/cool artistic tint (applied *after* white balancing).
5. **Fast 1:1 QA crops & 16-bit output (`crop`, `bit_depth`):**
   - Pass `crop: {"x0": 1800, "y0": 1100, "width": 512, "height": 512}` (or `--crop 1800,1100,512,512` on `artpop-rust rgb`) to inspect full-resolution 1:1 cutouts directly without external PIL cropping (`auto_sky` still measures the full uncropped frame).
   - Pass `bit_depth: 16` (or `--bit-depth 16`) for 48-bit RGB PNGs when downstream editing/processing needs >8-bit precision.
6. **Malin diffuse-light HDR compression (`hdr_diffuse_strength`, `hdr_diffuse_scale`):**
   - For crowded globular cluster cores or bright galaxy bulges, set `hdr_diffuse_strength: 0.5`–`0.8` and `hdr_diffuse_scale: 25`–`40` (output pixels).
   - Builds a smooth median+Gaussian model of ONLY the unresolved diffuse glow and divides luminance by `(1 + model / ref)^strength`, resolving dense cores into crisp pinpoint stars without flattening star contrast.
   - Optionally combine with `hdr_highlight_rolloff: 0.72` and `desaturate_cores: 0.88` for gentle peak shoulders and clean white star cores.
7. **Perceptual OKLab saturation, neutral shadows, and halo taming:**
   - `saturation: 1.2`–`1.35` boosts chroma in **OKLab** (preserves perceptual lightness, unlike HSV or linear RGB) with Lupton hue-preserving highlight scaling.
   - `neutral_shadows: 0.12`–`0.16` quadratically fades chroma to neutral gray near black (Rector et al.: dark space must be neutral).
   - `tame_halos: {"threshold": 15.0, "radius": 60.0, "strength": 0.85}` neutralizes garish single-color outer PSF halos around saturated foreground stars while leaving cluster giants untouched.
8. **Linear binning before stretch & "photogenic resolution":**
   - `image.rgb` block-averages linear `f64` flux to `max_size` *before* stretching and outputs pixel-exact PNGs.
   - Match output pixel scale to viewing size: for Roman WFI M13, `0.11″/px` (2× binned from `0.055″/px` coadds) is sharpest for screen hero views; `0.44″/px` suits full-field wide overviews (`30′–45′`) but reads as "sand" when zoomed in.
   - Pair globular clusters with secondary composition elements (background spiral/edge-on galaxies or bright foreground stars on rule-of-thirds diagonals) for depth and scale contrast.

## 2. Preset Starting Points

`image.rgb` ships four built-in presets (`"preset": "cluster" | "galaxy" | "wide_mosaic" | "lupton"`) — any explicit field overrides the preset. The `cluster`, `galaxy`, and `wide_mosaic` presets enable **scale-invariant `auto_stretch: true`** by default (calibrating `stretch` automatically from sky noise and signal percentiles across any zero point or flux unit), and the CLI provides a direct one-liner from aligned FITS files **or** `sha256:...` observation artifacts:

```bash
artpop-rust rgb m13.png F062=a.fits F106=b.fits F184=c.fits --preset cluster --max-size 1400
artpop-rust rgb galaxy.png LSST_g=sha256:... LSST_r=sha256:... LSST_i=sha256:... --preset galaxy
```

You can also pass `"destination": "./out/image.png", "overwrite": true` directly to `image.rgb` (skipping a separate `artifact.export` step), or use `outputs.rgb` inside `simulate.run`.

- **Minimal MCP / JSON call with preset (`cluster`, `galaxy`, or `wide_mosaic`):**
  ```json
  {
    "bands": [
      { "image": "<f062>", "bandpass": "F062" },
      { "image": "<f106>", "bandpass": "F106" },
      { "image": "<f184>", "bandpass": "F184" }
    ],
    "preset": "cluster",
    "destination": "./output/cluster.png",
    "overwrite": true
  }
  ```

- **Explicit Multi-Band Roman Globular Cluster Core (3–6 bands, e.g. `F062 / F087 / F106 / F129 / F158 / F184`):**
  ```json
  {
    "bands": [
      { "image": { "artifact_id": "<f062>" }, "bandpass": "F062" },
      { "image": { "artifact_id": "<f106>" }, "bandpass": "F106" },
      { "image": { "artifact_id": "<f158>" }, "bandpass": "F158" },
      { "image": { "artifact_id": "<f184>" }, "bandpass": "F184" }
    ],
    "hue_range": [218.0, 16.0],
    "auto_sky": true,
    "black_sigma": 0.5,
    "psf_match_chroma": true,
    "white_balance": { "kind": "stars", "percentile_low": 25.0, "percentile_high": 90.0 },
    "hdr_diffuse_strength": 0.55,
    "hdr_diffuse_scale": 30.0,
    "chroma_sigma": 0.7,
    "saturation": 1.25,
    "neutral_shadows": 0.12,
    "desaturate_cores": 0.88,
    "q": 10.0,
    "stretch": 15.0
  }
  ```
- **Classic 3-Band Crowded Cluster (`F184 / F106 / F062`, already sky-subtracted):**
  ```json
  {
    "red": { "artifact_id": "<f184>" },
    "green": { "artifact_id": "<f106>" },
    "blue": { "artifact_id": "<f062>" },
    "hue_range": [218.0, 16.0],
    "white_balance": { "kind": "region", "x": 1200, "y": 1200, "radius": 350, "median_size": 15 },
    "scales": [0.96, 1.0, 1.04],
    "psf_match_chroma": true,
    "hdr_diffuse_strength": 0.5,
    "hdr_diffuse_scale": 30.0,
    "hdr_highlight_rolloff": 0.72,
    "chroma_sigma": 0.6,
    "saturation": 1.25,
    "neutral_shadows": 0.14,
    "desaturate_cores": 0.88,
    "q": 10.0,
    "stretch": 15.0
  }
  ```
- **Realistic-Noise Deep Galaxy Field / Galaxy Group (matched to real HUDF & Legacy DR10):**
  ```json
  {
    "red": "<obs_i_or_f814w>",
    "green": "<obs_r_or_f606w>",
    "blue": "<obs_g_or_f475w>",
    "preset": "galaxy",
    "auto_stretch": false,
    "q": 5.2,
    "stretch": "<55.0 * sigma_L>",
    "minimum": "<-1.65 * sigma_L>",
    "black_sigma": 0.0,
    "hdr_highlight_rolloff": 0.80,
    "chroma_sigma": 0.35,
    "neutral_shadows": 0.09,
    "saturation": 1.25,
    "desaturate_cores": 0.90,
    "destination": "./output/deep_field.png",
    "overwrite": true
  }
  ```
- **Low-Surface-Brightness Dwarf Galaxy (LSST `i / r / g`, `zpt = 27`):**
  `q: 8.0`, `stretch: 5.0`, `neutral_shadows: 0.10`, `chroma_sigma: 0.5`, `saturation: 1.15`.

## 3. Mandatory Visual QA Loop

1. Call `image.rgb` (MCP returns an inline PNG automatically; CLI: pass `destination` or `outputs.rgb` in `simulate.run` and inspect the PNG, plus a 1:1 crop when checking fine noise texture). Check `diagnostics` (`block_factor`, `resolved_stretch`, `auto_stretch_applied`, `luma_percentiles`, `black_fraction` [near-black `<= 2/255`], `zero_fraction` [exact `[0,0,0]`], `display_sky_rms_dn`, `saturated_fraction`, `effective_scales`, `psf_sigmas_px`, `sky_levels`, `sky_sigmas`, `tamed_halo_count`) and any warnings (`WHITE_BALANCE_SKIPPED`, `PSF_MATCH_SKIPPED`).
2. Diagnose and fix seven common failure modes immediately:
   - **Red/blue halos around stars:** Enable `psf_match_chroma: true` (or broaden narrower PSFs with `psf.transform`) and keep `chroma_sigma: 0.6–0.8`.
   - **Garish single-color halos around bright foreground stars:** Enable `tame_halos: {"threshold": 15.0, "radius": 60.0, "strength": 0.85}`.
   - **Burned-out flat cluster core:** Raise `hdr_diffuse_strength` (`0.5 → 0.75`), tune `hdr_diffuse_scale` (`25–45`), or lower `hdr_highlight_rolloff`.
   - **Blue-tinted faint stars or rainbow sky:** Enable `auto_sky: true`, raise `black_sigma` (`0.5` for clusters) or `neutral_shadows` (`0.12 → 0.18`), and switch `white_balance` to `stars` or median-filtered `region`.
   - **Airbrushed / dead-black deep field (`zero_fraction > 0.03`) or dull matte galaxy cores (`p99.9 < 0.85`):** Verify halos aren't flooding the frame (`sky_levels ≈ 0`), probe with the **final `max_size`** (`block_factor == 1`), and render with `auto_stretch: false`, `stretch` tuned to put `display_sky_rms_dn` at `2.6–3.2 DN` (`50–85 σ_L`), `minimum ≈ -1.65..-2.0 σ_L`, `black_sigma: 0.0`, `hdr_highlight_rolloff: 0.80`, and lower `q` (`5.5 → 1.5`) until `p99.9` reaches `0.92–0.98`.
   - **Washed-out muddy gray sky (`p50 > 0.08` or `display_sky_rms_dn > 4.5 DN`):** Raise `stretch` (`50 → 80 σ_L`), keep `minimum` around `-1.65..-2.0 σ_L`, and tune `q` (`1.5–5.5`) so galaxy cores pop cleanly above crisp dark space.
   - **Dim/sandy stars on wide mosaics:** Render `image.rgb` directly from full-resolution science planes at final `max_size` so linear flux binning runs prior to stretching, and pick a photogenic pixel scale (`~0.11″/px` for core heroes).
