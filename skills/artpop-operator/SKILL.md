---
name: artpop-operator
description: Operate artpop-rust to simulate astronomical images and stellar populations.
---

# Operating `artpop-rust` (CLI & MCP)

`artpop-rust` exposes 69 typed scientific operations over one registry served identically by CLI (`artpop-rust <domain> <action>`) and MCP (`artpop_<domain>_<action>`).

## 1. Setup & Discovery

- **MCP server (zero-config default):**
  ```bash
  artpop-rust mcp config                  # JSON (default), or --style toml | command
  ```
  Defaults: `stdio` transport, `--profile core` (23 high-level tools; all 69 remain callable by name, pass `--profile full` to list all 69), `~/.artpop-rust/artifacts`, `~/.artpop-rust/data`, and auto-allowed safe cwd (when not `/` or `$HOME`).
- **Same-session CLI execution:** When skills are installed mid-session (e.g. via `artpop-rust init ./artpop-rust-simulation`), drive `artpop-rust` immediately via CLI without restarting your client.
- **Inspect schemas & examples before guessing field names:**
  - MCP: `artpop_system_schema` (`{"operation": "simulate.run"}`) or read resource `artpop://schemas/{operation}/1`.
  - CLI: `artpop-rust <domain> <action> --help` or `artpop-rust example <operation>`.
- **Warm multi-step & parallel CLI sessions:** Prefer `artpop-rust --ephemeral batch --input -` for serial pipelines or `artpop-rust batch --jobs 8 --input jobs.jsonl` for parallel multi-component builds sharing one in-memory artifact cache (emits ordered JSONL envelopes). Check limits in `artpop-rust <domain> <action> --help`, pre-flight massive populations with `population.sample-fraction` / `system.estimate`, and prune cached artifacts selectively with `artpop-rust clean --older-than 7d --keep-last 20`.

## 2. Core Contract Rules

- **Seeds:** Every stochastic operation requires `execution.seed`. Accepted forms everywhere (CLI and MCP):
  - integer: `{"execution": {"seed": 42}}`
  - hex: `"0x2a"` or 16 lowercase hex digits `"000000000000002a"`
  - fresh logged seed: `"random"` (resolved 16-hex seed is recorded in `resolved_request` and `provenance`)
- **Content-addressed artifacts:** Producing operations return `sha256:...` IDs cached in memory; files are only written by `artifact.export` or `simulate.run` (`outputs.directory`).
- **Inline visual feedback:** In MCP, `artpop_image_preview` and `artpop_image_rgb` automatically attach an inline `image/png` block (automatically re-rendered at a compact size if the full artifact PNG exceeds 512 KiB, while keeping the full PNG in the store).

## 3. Fast Workflow Selection

1. **Single stellar population + multi-band mock image (analytic or per-band empirical PSFs):**
   Use **`simulate.run`** (`artpop_simulate_run`) in a single call. It performs fused multi-band deposition in O(1) RAM without persisting intermediate star catalogs:
   - Pass a shared `psf` (analytic `kind: "moffat"|"gaussian"` OR `{"artifact_id": "sha256:..."}`) and/or per-band `observations[i].psf` overrides for wavelength-dependent space-telescope PSFs.
   - Set `render.boundary: "fill"` whenever bright stars have extended diffraction spikes (default `"wrap"` wraps spikes across opposite image edges).
   - Set `render.output_zpt` to match physical surface-brightness units when needed (e.g. `25.27` for `MJy/sr` at `0.11"/px`, `22.26` for `MJy/sr` at `0.44"/px`).
   - Pass `outputs.rgb` (`{"filename": "out.png", "preset": "galaxy"|"cluster", "max_size": 1400}`) with `outputs.retain: []` to emit a clean auto-stretched shareable PNG directly without writing FITS files; add `outputs.export_formats: ["fits"]` and `outputs.fits_planes: ["image"]` only when FITS files are requested.
2. **Multi-source sky scenes (cluster + background galaxies + bright foreground stars):**
   - Build each component via `source.build` (`population` + `spatial_model`, `catalog` CSV, or `inline_stars` for a few bright foreground stars without temp CSVs). For large 50–200 component scenes (deep fields, galaxy groups), run independent `source.build` calls in parallel (e.g. 8 workers sharing `ARTPOP_ARTIFACT_DIR` and `ARTPOP_DATA_DIR`) before calling `source.compose` — a 195-galaxy field builds in ~10 s.
   - Combine same-geometry sources with `source.compose`, or observe specialized components separately (e.g. a bright foreground star with a large extended spider-spike PSF via `observe.ideal`) and add calibrated planes with `image.combine`.
3. **Effective-area filter calibration:**
   Import observatory effective-area tables (in m²) via `filters.import` with `transmission_kind: "effective_area_m2"`, then reference that catalog in `instrument: {"kind": "filter_curves", "catalog": {"artifact_id": ...}}` — `artpop-rust` automatically computes and uses exact `synphot`-equivalent AB zero points.

## 4. Common Pitfalls

- **Exact inline `population` JSON shapes:** Always use tagged objects for `imf` (`{"kind": "kroupa"}`, not `"kroupa"`), `normalization` (`{"kind": "current_mass", "value": 1e10}` or `{"kind": "count", "value": 50000}`), `mag_limit` (`{"magnitude": 30.5, "band": "LSST_r"}`), and an untagged per-band map or scalar for `extinction_mag` (`{"LSST_g": 0.42, "LSST_r": 0.30, "LSST_i": 0.23}` or `0.15`). When embedding an inline `population` inside `source.build`, **omit `execution` inside `population`** — put `execution.seed` on the outer `source.build` request (unlike standalone `population.build`). Verify any unfamiliar request shape with `artpop-rust example <operation>`.
- **`FilePolicy::Roots` in MCP:** If an import/export path is rejected, check the error's `details.allowed_roots` and restart `mcp serve` with `--allow-path <DIR>`.
- **MIST datasets are never downloaded implicitly:** Check `data.list` first, then register a local copy (`data.import`) or download explicitly (`data.fetch`).
- **Don't skip visual QA:** Always call `image.preview` or `image.rgb` after observing and inspect the returned image before exporting final deliverables.
