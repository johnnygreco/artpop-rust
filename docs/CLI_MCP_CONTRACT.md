# CLI and MCP guide

`artpop-rust agent --help` describes the guidance the calling agent can request. The agent performs the work. Use `artpop-rust simulate --help` for examples, preflight and field lookup. Run `artpop-rust operations` to find other commands, then inspect their help. Some examples need files, artifact IDs or model data. MCP clients can discover tools and schemas from the connected server.

## Execute and replay

Validate and estimate before a small render. A partial MIST grid can cover a request. Check required downloads, local resources and warnings. A recorded hash alone cannot establish upstream provenance.

- **Replay a simulation.** Setting `outputs.directory` saves `simulation.json` with defaults and seed. Otherwise keep `resolved_request`, or the original input and `provenance.seed` in compact mode. Record the engine revision, reference hashes and warnings. The simulation stages show effective settings after preset expansion.
- **Reuse the inputs.** Run from the original working directory with the same model data, files and artifact store. Choose a fresh output directory and unique filenames. Bundle exports preserve nonempty directories even with overwrite.
- **Rebuilding spirals from 0.0.9 or earlier.** A spiral whose center falls exactly on a pixel can get new artifact IDs and different star positions, even with the same seed and the CPU backend. The arms meet at the center, where rounding used to pick the azimuth and so the light; it is now defined as azimuth 0. Only that pixel's weight changes, but it shifts the cumulative probabilities that every star is drawn from. The stars follow the same distribution apart from that pixel. To reproduce an earlier catalog exactly, use the engine revision that made it.
- **Reuse a source.** With `source_artifact_id`, supply any `field` layer again. A retained population source includes its `inline_stars` overlay for rendering and whole-source observations. The overlay has no catalog rows, so queries, composition, plots that need rows, CSV export, star selections and per-star magnitude errors are unavailable for that source.

The artifact root stores reusable intermediates and jobs. MCP file roots restrict reads and writes. Durable jobs require persistent storage and inherit the submitting service's execution policy. Check job status before retrying a timeout.

## Interpreting images

- Default coordinates are zero-based pixel centers. FITS WCS uses one-based reference pixels. Check orientation when comparing a display to an array. A clipped frame loses light. PSF boundary handling also affects edge flux.
- Use explicit distance, angle, magnitude system and bandpass conventions. For AB photometry, request MJy/sr directly or divide the calibrated flux in Jy per pixel by 10⁶ times the pixel solid angle in steradians. Check FITS units and the effective zero point. Display stretches do not calibrate data.
- Nearest-pixel deposition quantizes positions before convolution. Linear deposition conserves interior flux and centroid but adds up to 0.25 pixel² variance per axis. It approximates subpixel positions. Precision astrometry and undersampled diffraction patterns require a separately validated detector response.
- Check convergence at finer sampling for compact or highly flattened components. Compare adjacent grids when interpolation pairs different evolutionary points or extends a shorter track. Treat illustrative fields, PSF extensions and preset observing conditions as model assumptions.

[Development and historical evidence](README.md)
