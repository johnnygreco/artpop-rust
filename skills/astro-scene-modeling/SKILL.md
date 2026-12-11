---
name: astro-scene-modeling
description: Model realistic star clusters, galaxies, and starfields in artpop-rust.
---

# Realistic Astronomical Scene Modeling with `artpop-rust`

Use this skill when building physically faithful sky scenes (star clusters, nearby galaxies, survey fields) rather than toy single-component mock cutouts.

## 1. Globular Clusters (e.g. M13 / NGC 6205)

- **Radial profile:** Use native **`spatial_model: {"kind": "king"}`** rather than Plummer when matching real cluster surface brightness from core to tidal radius:
  ```json
  {
    "kind": "king",
    "core_radius": { "value": 0.56, "unit": "arcmin" },
    "concentration": 1.53,
    "ellipticity": 0.07,
    "theta": { "value": 115, "unit": "deg" }
  }
  ```
  Empirical King (1962) `r_c = 0.56′, c = 1.53` gives `r_h ≈ 1.71′` and `r_t ≈ 19′` (matching Harris/Baumgardt M13).
- **Horizontal-branch caveat in MIST v1.2:** Standard solar-scaled MIST v1.2 `[Fe/H] = -1.5, 12.6 Gyr` produces a cool red `CHeB` (`Teff ≈ 4000–6000 K`). For blue-HB globular clusters like M13, replace the `CHeB` (`605 < EEP < 707`) magnitudes in the imported isochrone CSV with hot EHB stars (`Teff ≈ 8,500–22,000 K`, integrated through the observatory filter curves) so the core glows blue-white while RGB giants pop warm amber-orange.
- **Mass & integrated magnitude check:** Always run `population.photometry` and verify integrated `M_V` / `M_F062` against literature (e.g. `5 × 10⁵ M☉` Kroupa with remnants gives `M_F062 ≈ -8.60`, matching M13's `M_V = -8.55`).

## 2. Galaxies, Spirals, SBF & Multi-Object Deep Fields

- **Multi-component galaxies:** Compose an older redder Sérsic bulge (`n ≈ 2–3`, small `r_eff`) with a younger bluer inclined spiral or exponential disk using `source.build` (accepts inline `population`!) + `source.compose`.
- **Massive galaxies (`M* > 2×10⁶ M☉`) & semi-resolved SBF texture:** Always set `population.mag_limit` with `source.smooth_light: true` across `sersic`, `plummer`, `king`, `disk`, `spiral`, `uniform`, and `grid` models. Pre-flight massive populations with `population.sample-fraction` (pass full `normalization` + `mag_limit` to inspect `expected_draws` and `exceeds_max_stars`) and set `"sampling": {"mode": "bright_intervals"}` when `mag_limit` lies below the RGB tip on giant galaxies (`>= 10^{10} M☉`) to eliminate ~89–95% wasted faint evolved draws (HB/RC, lower AGB, and post-AGB/WD)! For distant smooth-only background galaxies, use `"resolved": false` with `"normalization": {"kind": "total_mag", "band": "LSST_r", "value": 22.3}` (zero `ALL_UNRESOLVED` warnings, no manual mass calibration). On smooth giant ellipticals, prefer `n ≈ 2.4–3.2` to avoid artificial 1-pixel central spikes, and model globular clusters as compact `plummer` clusters (`6–7 pc`) or bimodal warm/cream-gold halos rather than harsh `m < 20` point stars.
- **Edge-on / inclined thick-disk galaxies & compact sub-frame grids:** Use the native 3D projected **`spatial_model: {"kind": "disk", "scale_radius": ..., "scale_height": ..., "inclination_deg": 88.0, "vertical_profile": "sech2", "theta": ...}`** instead of an elliptical Sérsic `n = 1` (which fails to produce constant-height boxy/disky vertical profiles away from the center). When building custom weight maps (e.g. an edge-on dust lane split into visible + behind-the-lane `A_V` tiers, or sheared M51-style spiral dust tiers), **grids can be compact sub-frame cutouts** (e.g. `256×128`, well under `max_inline_values = 100,000` so no full-frame 52 MB FITS round trip is needed!) placed anywhere on the canvas via `offset_pixels` (relative to `((W-1)/2, (H-1)/2)` with `+x` right, `+y` up). Always validate custom morphology/profiles on a small test frame (`256–512 px`) and inspect linear minor-axis slices before rebuilding a full multi-megapixel scene.
- **Spiral arms, dust lanes & OB star-forming knots:** Use native `spatial_model: {"kind": "spiral"}` (`scale_radius`, `arms`, `pitch_deg`, `arm_contrast: 0.78–0.86`, `arm_start_radius: 0.4–0.6` to avoid a central pinwheel swirl, `flocculence: 0.25–0.5` for feathery spurs/branches, `clumpiness: 0.65–0.85`, `ellipticity`, `theta`, `inner_taper: 0.14–0.18`) for quick spirals. For hero Hubble-grade spirals (e.g. M51/Whirlpool, M83, M101) with realistic dark dust lanes, feathery cross-arm spurs, and tidal bridges, build compact custom sheared-spiral weight maps + a physical dust optical-depth map `A_V(x, y)` (shock lanes hugging the **concave/inner** arm edges + feathery spurs + optional dust veil across a companion), partition each stellar component (`bulge`, `old_disk`, composite `arms` at `log_age ≈ 8.85`, `companion`) across 5–6 discrete Cardelli `A_V` tiers via per-band `extinction_mag` (`0.1–5.6 mag`, using the ratios below; keep ~`10–14%` of stars unextincted in front of the midplane dust so thick dust lanes render dark chocolate-umber rather than glowing orange), and import each tier via `spatial.grid-build` + `SpatialModelSpec::Grid` (`smooth_light: true`, positioned via `offset_pixels`). Sprinkle tiny multi-subknot OB associations (`log_age ≈ 7.0–7.2`, unobscured blue + subtly reddened `A_V ≈ 1.1` rose-peach HII knots, `mag_limit` deep enough to resolve supergiants) along the arm crests — avoid giant isolated Gaussian polka-dots.
- **Realistic background galaxy colors (never neon cyan):** Distant galaxies are composite stellar populations reddened by internal dust and redshift K-corrections — giving them `log_age_yr < 8.8` with zero extinction creates unnatural electric-blue ovals. Apply per-band `extinction_mag` (`A_g/A_V ≈ 1.18, A_r/A_V ≈ 0.86, A_i/A_V ≈ 0.64` for LSST; `A_F475W/A_V ≈ 1.19, A_F606W/A_V ≈ 0.90, A_F814W/A_V ≈ 0.59` for HST ACS/WFC) across four realistic color classes:
  1. **Star-forming disks (~25–30%):** `log_age_yr: 9.15–9.52`, `feh: -0.35..-0.05`, `A_V ≈ 0.35–0.75` → soft pearl-white / dusty slate-blue.
  2. **Intermediate / S0–Sab (~30%):** `log_age_yr: 9.55–9.85`, `feh: -0.25..+0.05`, `A_V ≈ 0.45–0.90` → warm ivory / champagne.
  3. **Red-sequence ellipticals (~25–30%):** `log_age_yr: 9.88–10.08`, `feh: -0.10..+0.15`, `A_V ≈ 0.45–1.10` → golden-ochre.
  4. **High-\(z\) passive / dusty (~12–18%):** `log_age_yr: 9.92–10.10`, `feh: 0.00..+0.20`, `A_V ≈ 1.05–1.75` → russet-amber.
  Include a power-law size & luminosity distribution down to the noise floor: in Hubble Ultra Deep Field-style scenes, combine ~6–10 crisp hero galaxies (`r_eff ≈ 10–22 px`), ~250–300 small resolved multi-redshift galaxies (`r_eff ≈ 1.5–9 px`), and ~1,000–1,400 PSF-compact ultra-faint high-\(z\) sources (`m ≥ 25.3`, via `inline_stars`) so ~85% of the frame stays crisp dark space dusted with jewel-like galaxies. All four parametric models (`sersic`, `plummer`, `king`, `spiral`) accept **both physical (`pc`, `kpc`) and angular (`arcsec`, `arcmin`) radii**. On Hubble or space-telescope scenes, pass native diffraction spikes directly on `psf.build` or inline `psf` (`"kind": "moffat", "width": 81, "height": 81, "spider_vanes": 4, "spider_fraction": 0.03, "spider_angle_deg": 45.0` — `4` for Hubble, `6` for Roman/JWST) so ONLY the ~4–6 brightest foreground Milky Way stars (`m ≈ 19.6–20.2`) sprout crisp diffraction spikes while faint `m ≥ 25.3` galaxies remain spike-free.
- **Open-sky angular scaling (anti-flooding rule):** Compute `r_eff_px = (r_eff_kpc / D_Mpc) * 206.265 / pixscale` before composing multi-galaxy scenes and keep **65–85% open sky** between objects (`r_eff ≈ 10–50 px` for hero galaxies, `1.5–12 px` for field/high-\(z\) galaxies). If giant halos flood the entire canvas, `auto_sky` / `sky_sigmas` measure macro halo gradients instead of pixel-to-pixel noise and crush authentic sky grain to `< 1 DN`. Use `n ≈ 3.0–3.5` on giant ellipticals in wide groups so their cores glow luminously (`p99.9 ≈ 240–250 DN`) against extended halos just like real Legacy DR10 / Hubble imaging.

## 3. Open Clusters, Foreground Milky Way Stars & Bright-Star Spikes

- **Galactic-plane background for open clusters:** Real open clusters (Pleiades, Jewel Box, Double Cluster) sit inside the Milky Way disk, not empty intergalactic space. Compose a uniform field-star population (`5,000–12,000` mixed old/intermediate F/G/K/M stars via `spatial_model: {"kind": "uniform"}`) behind the young blue cluster so it emerges naturally from the Galactic plane.
- **Bright foreground stars:** Inject individual prominent foreground stars via `source.build` with `inline_stars` (no CSV file needed). Avoid blinding `m < 19` foreground stars inside low-surface-brightness galaxy frames (they compress the diffuse stretch). If a bright star (`m < 9`) needs diffraction spikes extending arcminutes beyond the standard PSF stamp, observe it separately with `observe.ideal` using an extended spider-spike PSF and add it into the calibrated frame with `image.combine`.
- **Field stars:** At mid-to-high Galactic latitudes (`|b| ≈ 40°`), space-based `0.3–0.4 deg²` fields contain ~`10,000–20,000` stars down to `m_AB ≈ 26.5` (dominated by warm K/M dwarfs + solar F/G turnoff stars + ~5–10% blue halo stars).

## 4. Quantitative Parity & Noise Realism Checklist

Before tuning colors, verify the linear science FITS planes and `observe.artificial` depth:
1. **Realistic exposure & true empty-sky noise (`σ`):** Avoid absurdly long exposures on bright nearby groups (e.g. `10,000 s` on Rubin `6.4 m` pushes galaxy-to-sky contrast so high that sky grain vanishes); use realistic visit/coadd depths (`60–300 s` Rubin for bright galaxy groups, `900–2400 s` HST ACS/WFC for deep fields). Confirm `sky_levels ≈ 0` and verify pixel-to-pixel empty-sky `σ` far from sources (`observation.inspect` with `statistics: true` or cutout) matches the target survey depth within ~5–10% (not inflated by halo gradients).
2. **PSF FWHM per band:** Confirm transformed PSFs match the real coadd FWHMs (`psf.transform` reports `measured_fwhm_pixels`).
3. **Boundary mode:** Always use `boundary: "fill"` for scenes with bright stars or galaxies near edges so PSF wings and diffraction spikes never wrap around.
