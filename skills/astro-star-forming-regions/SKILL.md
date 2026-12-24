---
name: astro-star-forming-regions
description: Add ionized gas to star-forming galaxies (H II regions, diffuse H-alpha, nebular lines and continuum) from a star formation rate, gas density and oxygen abundance, with matching young clusters.
---

Use this for spirals, irregulars and starbursts, and whenever a band contains H-alpha, [O III], [O II] or H-beta. Quiescent galaxies need none. Start from `artpop-rust nebula build --help` and its offline `--example`. It returns a source to compose with the stars, and one `spatial_grid` of cluster mass per age bin.

Build the young stars on those grids so that clusters sit inside their own H II regions. For each entry of `clusters`, run `artpop-rust source build` with a `grid` spatial model, an isochrone at `log_age_yr` and `initial_mass_in_frame_msun` as the mass. Raise `clusters.max_age_myr` to about 100 and add age bins to get the blue arms from the same star formation. Do not add another young population for the same ages. Compose all sources with one geometry and distance, then simulate.

Take the star formation rate from extinction-corrected H-alpha, or ultraviolet plus infrared, for a Kroupa IMF. Check `derived.halpha_luminosity_erg_s` against an observed luminosity. Place star formation with a `disk` and `spiral`, or pass an ultraviolet, infrared or CO map as a `grid`. The spiral has the same phase convention as `dust.los-build`: give both the same scale radius, arm count, pitch and position angle, and offset the dust by about 10-20 degrees to the inner edge. Set the oxygen abundance from a published gradient or the mass-metallicity relation.

Lower `gas.density_cm3` gives larger, fainter regions. The default of 10 gives radii about half those observed in M51 at a given luminosity, and about 4 matches them. `diffuse.photon_fraction` is typically 0.3-0.6.

For narrow bands, and for lines near a band edge, give the real curve in `throughputs`. The default top hat puts a line fully in or out. `bands.*.line_shares` shows which lines matter in each band. Add He I 10830 or [S III] through `lines` when a near-infrared band covers them.

Pass a midplane `dust` map to dim the gas, from a thin stellar component of `dust.los-build`. Use `birth_cloud_a_v` for dust around the regions themselves. H-alpha looks red only if a band isolates it or the red channel contains it. Broad bands dilute it, so do not raise the star formation rate to match a narrow-band composite.

The CPU backend is canonical. `gpu` and `auto` need a build with the `gpu` feature and help only for large frames with well resolved regions.

The equations, the comparison with M51 and the limitations are in `docs/NEBULAR_MODEL.md` (https://github.com/johnnygreco/artpop-rust/blob/main/docs/NEBULAR_MODEL.md). Cite the model with `artpop-rust invoke system.citations`.
