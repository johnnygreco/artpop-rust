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

## 2. Background Galaxies & Spiral Structure

- **Multi-component galaxies:** Compose an older redder Sérsic bulge (`n ≈ 2–3`, small `r_eff`) with a younger bluer inclined spiral or exponential disk using `source.build` (accepts inline `population`!) + `source.compose`.
- **Massive galaxies (`M* > 2×10⁶ M☉`):** Always set `population.mag_limit` with `source.smooth_light: true` so bright giants are sampled stochastically while unresolved faint stars are rendered as smooth light across `sersic`, `plummer`, `king`, `spiral`, `uniform`, and `grid` models without hitting `max_stars`.
- **Spiral arms natively via `spatial_model: {"kind": "spiral"}`:** Use the built-in pure-Rust logarithmic-spiral model (`scale_radius` in physical or angular units, `arms`, `pitch_deg`, `arm_contrast`, `clumpiness`, `ellipticity`, `theta`, `inner_taper`) — supports both discrete star sampling and smooth unresolved light with zero Python or manual FITS grid authoring! For completely custom morphologies (bars, tidal tails, mergers), import a custom weights grid via `spatial.grid-build` + `SpatialModelSpec::Grid` (also supports `smooth_light: true`).

## 3. Foreground Milky Way Stars & Bright-Star Spikes

- **Bright foreground stars:** Inject individual prominent foreground stars via `source.build` with `inline_stars` (no CSV file needed). If a bright star (`m < 9`) needs diffraction spikes extending arcminutes beyond the standard PSF stamp, observe it separately with `observe.ideal` using an extended spider-spike PSF and add it into the calibrated frame with `image.combine`.
- **Field stars:** At mid-to-high Galactic latitudes (`|b| ≈ 40°`), space-based `0.3–0.4 deg²` fields contain ~`10,000–20,000` stars down to `m_AB ≈ 26.5` (dominated by warm K/M dwarfs + solar F/G turnoff stars + ~5–10% blue halo stars).

## 4. Quantitative Parity Checklist Against Real Coadds

Before tuning colors, verify the linear `MJy/sr` FITS planes:
1. **Empty-sky noise (`σ`):** Measure median & MAD `σ` far from sources (`observation.inspect` with `statistics: true` or cutout) and verify it matches the real coadd `σ` within ~5–10%.
2. **PSF FWHM per band:** Confirm transformed PSFs match the real coadd FWHMs (`psf.transform` reports `measured_fwhm_pixels`).
3. **Boundary mode:** Always use `boundary: "fill"` for scenes with bright stars near edges so diffraction spikes never wrap around.
