---
name: astro-scene-modeling
description: Choose astrophysical assumptions, morphology, spatial distributions and foreground or background populations for complex synthetic scenes.
---

Use `artpop-rust simulate --help` to choose a supported model. Anchor the scene in measured positions, photometry and distance where available. Distinguish physical size, angular radius and pixel radius. Check projected axis ratio, angle convention, field coverage and sampling after projection.

Use luminosity or mass normalization consistently. Budget light across components before adding knots, companions or dust. For dust inside a galaxy, such as lanes, rings or inclined disks, read `astro-dust-extinction` (`artpop-rust agent skills astro-dust-extinction`). It dims each star and the smooth light by the dust in front of them. For H II regions and H-alpha in star-forming galaxies, read `astro-star-forming-regions`. Report changes to evolutionary phases and justify them against data. Draw foreground densities from a comparable sightline, area and limiting magnitude. Label invented values and artistic choices.

The following optional helpers require a local copy of the skill directory. Skip them when using only the CLI.

- `uv run scripts/field_galaxies.py --help` for a redshift-dependent SkyPy field.
- `python3 scripts/galaxy_structure.py --help` for seeded morphological detail. Bound the whole scene and verify per-band totals, radii and preserved point sources.
- `uv run scripts/match_psf.py --help` for measuring stellar widths in real images.

Unresolved light from inclined disks is integrated along every sight line, so large frames can take tens of seconds per band. A build with the optional `gpu` feature renders Sérsic, spiral and disk light on the GPU: set `smooth_backend` to `gpu` or `auto` (`artpop-rust simulate --help smooth_backend`). For grids evaluated from a model use `backend` (`artpop-rust spatial grid-build --help backend`). `auto` uses the GPU only for work large enough to repay its start-up, and falls back to the CPU with a warning. The CPU is canonical. GPU light is f32, agrees to about 1e-5 of the peak and is marked in each component's `backend` (`mixed` when the CPU evaluated part of it), so its artifacts have different identifiers.

Keep the input catalog, seed and helper settings. Check a small crop against the parent model before expanding the field.
