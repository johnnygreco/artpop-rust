---
name: astro-rgb-rendering
description: Best practices for rendering publication-grade multi-band astronomical RGB composites with artpop-rust's image.rgb (region white balancing, linear downsampling before stretch, HDR highlight roll-off, chroma smoothing, neutral shadows) and running a tight visual QA loop.
---

# Astronomical RGB Rendering & Visual QA (`image.rgb`)

Raw Lupton asinh defaults (`q = 8, stretch = 5, scales = [1, 1, 1]`) work for moderate-dynamic-range dwarf galaxies, but look unnatural on crowded globular clusters or wide deep-space mosaics unless calibrated to the scene's dynamic range and white point.

## 1. Key Principles (Built Directly Into `image.rgb`)

1. **Always downsample linear flux before nonlinear stretching:** `artpop-rust`'s `image.rgb` block-averages the linear `f64` planes to `max_size` *before* applying asinh tone mapping. Never post-stretch and then heavily shrink an image — averaging post-stretch pixels dims pinpoint stars by the area factor.
2. **White-balance on a physical reference (`white_balance`):**
   - For globular clusters, pass `white_balance: {"kind": "region", "x": <cx>, "y": <cy>, "radius": <r_core_px>}` so the unresolved cluster core renders neutral/cool white while RGB giants naturally shift warm golden-orange and hot HB stars shift ice-blue.
   - For sparse galaxy fields, pass `white_balance: {"kind": "percentile", "q": 99.0}`.
   - Combine with mild `scales` (e.g. `[0.95, 1.0, 1.05]`) for subtle cool/warm artistic balance.
3. **Compress dense cores without blowing them flat (`hdr_highlight_rolloff`):**
   - Set `hdr_highlight_rolloff: 0.68`–`0.75` to apply a smooth `tanh` shoulder above the knee so dense cluster cores retain radial gradient while individual bright star peaks still reach `1.0`.
   - Pair with `desaturate_cores: 0.88` so saturated star peaks turn crisp pure white instead of clipped magenta/red blotches.
4. **Keep dark sky clean and pinpoint luminance sharp (`chroma_sigma`, `neutral_shadows`):**
   - `chroma_sigma: 0.6` smooths only the R/G/B color ratios while preserving 100% full-resolution luminance — eliminates chromatic pixel noise and residual PSF color fringing.
   - `neutral_shadows: 0.14`–`0.18` smoothly desaturates faint sky noise near zero so empty space renders deep neutral charcoal-black.

## 2. Preset Starting Points

- **Crowded Globular Cluster (Roman `F184 / F106 / F062`, `MJy/sr`):**
  ```json
  {
    "white_balance": { "kind": "region", "x": 1200, "y": 1200, "radius": 350 },
    "scales": [0.96, 1.0, 1.04],
    "q": 10.0,
    "stretch": 15.0,
    "hdr_highlight_rolloff": 0.70,
    "chroma_sigma": 0.6,
    "saturation": 1.25,
    "neutral_shadows": 0.16,
    "desaturate_cores": 0.88
  }
  ```
- **Low-Surface-Brightness Dwarf Galaxy (LSST `i / r / g`, `zpt = 27`):**
  `q: 8.0`, `stretch: 5.0`, `neutral_shadows: 0.10`, `chroma_sigma: 0.5`.

## 3. Mandatory Visual QA Loop

1. Call `image.rgb` (MCP returns an inline PNG automatically; CLI: export via `artifact.export` and inspect).
2. Check four failure modes immediately:
   - **Red/blue halos around bright stars:** PSF widths are mismatched across bands — broaden the narrower optical PSF(s) with `psf.transform` or raise `chroma_sigma`.
   - **Flat whiteout core:** Raise `stretch` or lower `hdr_highlight_rolloff`.
   - **Rainbow speckled sky:** Raise `neutral_shadows` (e.g. `0.14 → 0.20`) or verify sky subtraction (`minimum`).
   - **Dim/washed-out stars on wide mosaics:** Render `image.rgb` directly from the full-resolution FITS/observation artifacts at the final display `max_size` so linear flux binning runs prior to stretching.
