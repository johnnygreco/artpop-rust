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

Keep the input catalog, seed and helper settings. Check a small crop against the parent model before expanding the field.
