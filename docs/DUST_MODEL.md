# The dust model

This note explains how artpop-rust dims a galaxy by its own dust. `dust.los-build` turns a 3-D model of a galaxy's stars and dust into a per-pixel distribution of extinction. `source.build` then applies that distribution to resolved stars and to the smooth light. The note also covers where the approximations matter and which papers support each assumption.

For practical steps (which operations to call, how to choose parameters), see the [`astro-dust-extinction`](../skills/astro-dust-extinction/SKILL.md) skill. For the request fields, see `artpop-rust dust los-build --help`. To cite the model, use `artpop-rust invoke system.citations` (or the `system.citations` tool). It lists ArtPop and the papers below.

![Five dust-lane galaxies rendered with artpop-rust as Roman WFI would see them (left), next to Pan-STARRS DR1 images of the same fields (right)](images/dust_lane_gallery.jpg)

*Five edge-on galaxies rendered end to end by `dust.los-build` → `spatial.grid-build` → `source.build` → `simulate` as Roman WFI F062/F106/F184 composites, with real Gaia DR3 foreground stars (Gaia Collaboration, Vallenari et al. 2023). The right column shows Pan-STARRS1 DR1 g/r/z images (Chambers et al. 2016). The models use approximate published structure and are illustrations, not fits.*

## 1. Why a distribution, not a screen

Along one line of sight through a dusty disk, some starlight is emitted in front of the dust, some inside it and some behind it. A single A_V per pixel is wrong for both kinds of light. Each resolved star sits at its own depth. The smooth light is a mixture, and a screen with the pixel's mean A_V over-dims it, because the light in front of the dust escapes almost freely. Mixed star–dust geometries give flatter (greyer) attenuation than a foreground screen with the same dust (Witt, Thronson & Capuano 1992).

artpop-rust therefore stores, for every pixel and every stellar component, how that component's light is divided among a fixed ladder of extinction levels $A_{V,k}$. The default ladder is 0, 0.25, 0.6, 1, 1.6, 2.4, 3.5, 5, 7, 10 and 14 mag. This is a `dust_map` artifact. Its fractions $f_k$ are stored as 8-bit quanta that sum to 255 per pixel, and only the rows that contain dust are kept.

## 2. The 3-D model

Lengths are given in pc and converted to arcsec at the requested distance. The galaxy frame is $(X, Y, Z)$, with $Z$ along the rotation axis. The sky is rotated by `position_angle_deg`. A sky position $(x, y)$ and a depth $d$ along the line of sight (positive towards the observer) map onto the galaxy at inclination $i$ as

$$X = x,\qquad Y = y\cos i - d\sin i,\qquad Z = y\sin i + d\cos i .$$

**Stars** (up to 4 components, each with its own light image and dust map):

- `sersic`: a 3-D oblate spheroid with intrinsic axis ratio $q$, using the Prugniel–Simien deprojection of the Sérsic law (Prugniel & Simien 1997):
  $$\rho(s) \propto s^{-p}\, e^{-b_n s^{1/n}},\qquad s = \sqrt{X^2+Y^2+(Z/q)^2}/R_e,\qquad p = 1 - 0.6097/n + 0.05463/n^2 .$$
  The fit for $p$ is from Lima Neto, Gerbal & Márquez (1999). $b_n$ is solved exactly from $P(2n, b_n) = 1/2$ rather than approximated. The deprojection is used only to place the bulge's light in depth. The bulge's light image is ArtPop's pixel-integrated 2-D Sérsic profile, with projected axis ratio $q' = \sqrt{q^2\sin^2 i + \cos^2 i}$. That keeps compact bulges exact on any pixel grid.
- `disk`: $e^{-R/l}\,(1 - e^{-(R/R_h)^3})\,\mathrm{sech}^2(Z/h)$, with an optional central hole $R_h$ and a soft logistic outer edge. Edge-on galaxies are usually fit with a thin disk and a thick disk. Yoachim & Dalcanton (2006) find thick disks about twice as high and 1.25 times as long as the thin disks they contain.

**Dust** (up to 8 components, `sech2` or `gaussian` vertical profiles, each normalized to unit integral):

- `exponential`: $e^{-R/l_d}(1 - e^{-(R/R_h)^3})$ out to an optional sharp edge.
- `ring`: a Gaussian in $R$ about $R_0$, with different widths inside and outside, as suits early types such as M104 (De Looze et al. 2012).

Each dust component is normalized to its dust mass $M_d$. Its density is $A_V$ per unit path, $\mathrm{d}A_V/\mathrm{d}s = A_0\,\Sigma(R)\,v(Z)$. Here $\Sigma$ is the radial shape with peak 1 and $v$ is the unit-area vertical profile, so $A_0$ is the face-on $A_V$ at the peak. The mass fixes $A_0$:

$$M_d = \Sigma_{d/A_V}\, A_0 \int_0^\infty 2\pi R\, \Sigma(R)\, \mathrm{d}R,$$

where the integral is done by adaptive Gauss–Kronrod quadrature. For an exponential disk it is $2\pi l_d^2$. Each component's $A_0$ is reported as `derived.dust[k].peak_face_on_av`, the maximum of the face-on profile.

### Where `dust_per_av_msun_pc2 = 0.151` comes from

$\Sigma_{d/A_V}$ is the dust surface density per magnitude of $A_V$ for Milky Way dust with $R_V = 3.1$:

- **Gas per magnitude:** Bohlin, Savage & Drake (1978) measured $N_\mathrm{H}/E(B-V) = 5.8\times10^{21}\ \mathrm{cm^{-2}\,mag^{-1}}$. With $R_V = 3.1$, this gives $N_\mathrm{H}/A_V = 1.87\times10^{21}\ \mathrm{cm^{-2}\,mag^{-1}}$, the value Draine (2003) quotes as $A_V/N_\mathrm{H} = 5.3\times10^{-22}\ \mathrm{mag\,cm^2}$.
- **In solar units:** this hydrogen column is $N_\mathrm{H}\, m_\mathrm{H} = 15.1\ M_\odot\,\mathrm{pc^{-2}}$ per magnitude, using $1\ M_\odot\,\mathrm{pc^{-2}} = 2.09\times10^{-4}\ \mathrm{g\,cm^{-2}}$.
- **Dust per hydrogen:** the Milky Way $R_V = 3.1$ grain models have a dust-to-hydrogen mass ratio of $M_d/M_\mathrm{H} \approx 0.01$ (Weingartner & Draine 2001; Draine & Li 2007).

Hence $\Sigma_{d/A_V} = 0.01 \times 15.1 = 0.151\ M_\odot\,\mathrm{pc^{-2}\,mag^{-1}}$. Galaxies with other dust-to-gas ratios or grain properties can override `dust_per_av_msun_pc2`. The dust mass should be the one that goes with the same grain model.

### Recommended geometry

Radiative-transfer fits of edge-on spirals agree on four points (Xilouris et al. 1999; Bianchi 2007):

- **Scale height:** the dust is about half as thick as the stars (Bianchi finds about one third).
- **Scale length:** the dust is about 1.4–1.5 times as extended as the stars.
- **Face-on depth:** the central face-on optical depth is $\tau_V \approx 0.5$–1.5. $A_V = 1.086\,\tau_V$, so check `peak_face_on_av` against this range.
- **Dust mass:** take it from far-infrared or radiative-transfer fits, which find more dust than IRAS-based estimates.

These are the defaults the skill recommends.

### Turbulent clumping

Components with `turbulent: true` are multiplied by a log-normal field $e^{sG - c}$. Its log-density dispersion follows the density variance–Mach number relation of supersonic isothermal turbulence (Padoan, Nordlund & Jones 1997; Federrath, Klessen & Schmidt 2008):

$$\sigma_{\ln\rho}^2 = \ln(1 + b^2\mathcal{M}^2).$$

- **The forcing parameter $b$:** it is about 1/3 for purely solenoidal driving and about 1 for purely compressive driving. The default `forcing` $b = 0.4$ corresponds to a natural mixture of the two (Federrath et al. 2010). It is also close to the $b \approx 0.48$ (range 0.3–0.8) that Brunt (2010) measured in Taurus. `mach` sets $\mathcal{M}$.
- **The field $G$:** it is a sum of periodic gradient-noise octaves (Perlin 2002) that halve in scale from `outer_scale_pc` to `inner_scale_pc`. Their amplitudes follow a 3-D power spectrum $P(k) \propto k^{-\beta}$, with octave amplitude $\propto \lambda^{(\beta-3)/2}$. The default $\beta = 3$ (`spectral_index`) gives each octave equal variance. It lies between the observed slopes of interstellar density and dust structure: −2.7 for Herschel dust emission in the Polaris flare (Miville-Deschênes et al. 2010) and −3.3 for the 3-D HI density of the SMC (Stanimirović & Lazarian 2001).
- **Elongation and shear:** cells are stretched by `elongation` along the azimuth. Differential rotation then winds the field over `shear_age_myr`, using $\phi_0 = \phi - [\Omega(R) - \Omega(R_\mathrm{ref})]\,t$, where $\Omega$ is a flat rotation curve with a softened core. Elongation, shear and the warp model below are choices made for this implementation. They reproduce the azimuthally stretched, trailing filaments seen in high-resolution images of dust lanes, and are not fitted to any data set.
- **Mass conservation:** summed gradient noise is not exactly Gaussian, so the analytic shift $\sigma^2/2$ would not conserve mass. Instead, $s$ and $c$ are measured from 200,000 samples near the reference radius, so that $\langle e^{sG-c}\rangle = 1$. Turbulence therefore conserves mass on average. One realization's in-frame mass scatters by about 10% for an 800 pc outer scale and about 1% for 200 pc.

### Spiral arms and warps

A `spiral` block modulates a dust component with a von Mises profile across logarithmic arms. The arm phase is the same as in ArtPop's `spiral` spatial model, so dust and stellar arms line up. The profile is divided by $e^{-\kappa} I_0(\kappa)$, so its azimuthal mean is exactly 1 at every radius. Arms therefore move dust without changing the component's mass or radial profile.

Placing dust lanes on the inner (concave) edge of the arms, with `phase_offset_deg` of about 10–20°, follows the shock picture of density-wave theory. Measured offsets between gas and the arms vary from galaxy to galaxy (Baba, Morokuma-Matsui & Egusa 2015).

`warp_pc` displaces a layer vertically with a smooth low-order noise field.

## 3. From the model to a dust map

For each pixel, `dust.los-build` does six things:

1. **Find the depth interval** where any disk or dust component is non-negligible. Each component's support is intersected with a cylinder analytically.
2. **March through it from front to back** in steps $\Delta d$. The default step is the smallest of four limits:
   - $h/(4\cos i)$ for every scale height;
   - $L/(4\sin i)$ for every radial scale the sight line crosses (scale lengths, ring widths, holes, edges);
   - a quarter of the bulge's effective radius;
   - 0.7 of the smallest turbulence scale.

   The step never falls below 0.02 pixel, and `max_steps` caps the number of steps per sight line.

   Both the vertical and the radial scales matter. A tilted sight line moves $\Delta d\cos i$ vertically and up to $\Delta d\sin i$ radially per step.
3. **Accumulate the dust column** $A_V(d) = \int_d^{\infty} (\mathrm{d}A_V/\mathrm{d}s)\,\mathrm{d}s'$. Each component's light in a step, $j_c(d)\,\Delta d$, goes onto the ladder at the column in front of the step's midpoint. It is split linearly between the two levels that bracket that $A_V$, which keeps the light-weighted mean $A_V$ of each step exact.
4. **Add bulge light outside the dusty slab** with geometrically growing steps: at $A_V = 0$ in front of the slab and at the full column behind it. This keeps $r^{1/4}$ wings without marching through them.
5. **Quantize** each pixel's per-level light into fractions $f_{c,k}$ by largest-remainder rounding to 255 quanta.
6. **Write the outputs:** one `dust_map` and one light image per component, the total-$A_V$ image, `light_fraction_in_frame` and `mean_v_transmission` per component, and the dust mass in the frame.

The CPU path in f64 is the reference result. The optional GPU backend evaluates the same integral in f32 and agrees within a recorded tolerance (largest A_V difference about $10^{-4}$ mag; quantized fractions within 1/255).

## 4. Applying the distribution

`source.build` takes `dust: {map, extinction_law}`. The law gives $r_b = A_b/A_V$ for each band, either as explicit ratios or from CCM89 at each filter's effective wavelength (Cardelli, Clayton & Mathis 1989, with a chosen $R_V$; valid from 0.125 to 3.3 µm).

- **Resolved stars:** each star finds the pixel it lands in, using the renderer's own binning rule. It draws one level $k$ with probability $f_k$, from a uniform deviate hashed from the execution seed and the star's generated index. The star is dimmed by $A_{V,k}\, r_b$ in every band. One star therefore gets one depth for all bands, and the draw is the same in streamed, fused multi-band and catalog renders.
- **Smooth light:** each pixel of a component's smooth image is multiplied by its mean transmission:
  $$T_b = \sum_k f_k\, 10^{-0.4\,A_{V,k}\, r_b}.$$
  This is the expected transmission of the stars the pixel would contain, so resolved and unresolved light are dimmed consistently.
- **Stars outside the frame** and bands without a ratio are not dimmed (the second case raises one warning).

## 5. Worked example: one pixel

The figure follows one pixel of a simple model through the calculation:

- **Stars:** an exponential stellar disk ($l = 3$ kpc, $h = 300$ pc).
- **Dust:** an exponential dust disk ($M_d = 2\times10^7\ M_\odot$, $l_d = 4.5$ kpc, $h_d = 150$ pc, no turbulence).
- **Observation:** inclination 80° at 10 Mpc, on a 301 × 201 frame at 1″ per pixel (48.5 pc).
- **The pixel:** (190, 96), 1.94 kpc along the major axis and 194 pc to the near side of the minor axis.

[`tools/dust_model_figures.py`](../tools/dust_model_figures.py) runs `dust.los-build` and repeats the same sum independently in NumPy. The two agree to within 0.005 in every level, about one 1/255 storage quantum.

![One pixel through the calculation: the A_V image, the emission and dust along the sight line, the pixel's A_V distribution, and its transmission by band](images/dust_pixel_walkthrough.png)

1. **Normalization:** $A_0 = M_d / (0.151 \times 2\pi l_d^2) = 2\times10^7 / (0.151 \times 2\pi \times 4500^2) = 1.04$ mag face-on at the center. `derived.dust[0].peak_face_on_av` reports the same 1.041.
2. **Along the sight line (panel b):** the line crosses the dust layer slightly in front of the stellar midplane, accumulating $A_V = 3.58$ mag in total. The stellar disk is thicker than the dust, so light is emitted at every depth of the dust layer.
3. **The distribution (panel c):** 11% of the pixel's light is emitted in front of the dust ($A_V = 0$). The rest spreads up to 3.5 mag, and almost none lies behind the full column. The light-weighted mean is 1.94 mag. The stored quanta are 28, 26, 21, 20, 28, 48, 83, 1, 0, 0, 0.
4. **Transmission (panel d):** in V, the distribution transmits $\sum_k f_k 10^{-0.4A_{V,k}} = 0.33$ of the light. A screen with the mean $A_V$ would transmit 0.17, and a screen with the total $A_V$ would transmit 0.04:

   | Band ($A_b/A_V$, CCM89) | This pixel | Screen at the mean $A_V$ | Screen at the total $A_V$ |
   |---|---|---|---|
   | g (1.20) | 0.29 | 0.12 | 0.02 |
   | V (1.00) | 0.33 | 0.17 | 0.04 |
   | Roman F184 (0.151) | 0.78 | 0.76 | 0.61 |

   The light emitted in front of the dust sets a floor on the transmission, so the pixel reddens much less than a screen would: the mixed-geometry effect of section 1.
5. **Stars:** a star landing in this pixel has an 11% chance of no extinction, a 19% chance of 2.4 mag and a 33% chance of 3.5 mag. Its g, V and F184 extinctions are $1.20$, $1.00$ and $0.151$ times that $A_V$.

## 6. The shipped example

`artpop-rust dust los-build --example` is an edge-on Sb at 12 Mpc. It has a bulge, thin and thick disks, an exponential dust disk with a central hole, a turbulent warped ring, and a 45 mag ladder. Rows (a) and (b) show the column and the mean $A_V$ that the thin disk's light actually sits behind. Rows (c) to (e) show the smooth light of all three components before dust, and after applying each component's distribution in V and in Roman F184. Resolved stars drawn from the same maps follow the same pattern.

![The shipped example: total A_V, the thin disk's mean A_V, and the smooth light before dust and after dimming in V and F184](images/dust_example_maps.png)

The model extends to face-on spirals with spiral-arm dust:

![M74 rendered with axisymmetric turbulent dust (left) and spiral-arm dust (middle), next to Pan-STARRS DR1 (right)](images/dust_spiral_m74.jpg)

## 7. Limitations and where the approximations matter

![(a) Recovered dust mass and central A_V against the step for an edge-on disk, (b) F184 transmission across the lane for three ladders, (c) transmission error of a single layer placed between two levels](images/dust_limitations.png)

- **Absorption only.** The dust removes light and never scatters it back into the line of sight, and no dust emission is modelled. Scattering mostly fills in blue light near the lane and at low inclination, so absorption-only lanes are somewhat too dark in the blue. For edge-on galaxies, Bianchi (2007) found that fits neglecting scattering recover the dust parameters within the accuracy of full fits. Scattering matters more for face-on and clumpy systems (Witt & Gordon 2000), and for those the model gives an upper limit on the attenuation. The extinction law and $R_V$ are the same everywhere in the galaxy.
- **Depth sampling.** A step that is too long misses thin or compact structure. Panel (a) shows a smooth edge-on disk ($h = 100$ pc, $l = 1$ kpc, 1e6 M☉) at 90°:
  - with the default step (250 pc), it recovers 99.99% of the dust mass and 99.7% of the 25 pc central $A_V$;
  - 1 kpc steps lose 0.7% of the mass and 4% of the central $A_V$;
  - 4 kpc steps lose 26% and 45%.

  Unresolved turbulence below `inner_scale_pc` is smoothed away. Give a smaller `step_pc` for structure finer than the model's own scales.
- **Finite extinction levels.** Three effects:
  - **The top level caps the column.** Light behind more than the top level is treated as sitting behind the top level. Panel (b) shows the thin disk of the example in F184. With the default 14 mag ladder, the midplane transmits 0.30 instead of 0.20. The whole thin disk's F184 transmission changes only from 0.639 to 0.643, but the lane looks too translucent. Extend `av_levels` to 30–60 mag for near-infrared work or very dusty lanes. The example's 45 mag ladder matches a 150 mag reference to 1e-6.
  - **Splitting between levels.** Light between two levels is split linearly in $A_V$, which keeps the mean $A_V$ but slightly overestimates the transmission, because transmission is convex in $A_V$. Panel (c) shows the error for a single layer on the default ladder: at most 0.018 in u, 0.013 in g, 0.012 in V and 0.007 in F184 (absolute). Real pixels spread their light over many levels, so the error per pixel is smaller. Denser ladders reduce it.
  - **Quantization.** Fractions are stored in 1/255 steps, so a level holding less than 0.2% of a pixel's light may round to zero.
- **One realization.** Turbulence, warps and their seeds are one random realization. The mass is conserved on average, not in every frame (section 2).
- **Out-of-frame light.** Stars outside the frame see no dust. `light_fraction_in_frame` scales each component's mass so the light in the frame is right.

## References

Topics marked * are also listed by `system.citations`.

| Topic | Reference | What it supports |
|---|---|---|
| Mixed star–dust geometry* | Witt, Thronson & Capuano 1992, ApJ, 393, 611 ([doi:10.1086/171530](https://doi.org/10.1086/171530)) | Per-pixel distributions instead of a screen (section 1) |
| Gas column per E(B−V)* | Bohlin, Savage & Drake 1978, ApJ, 224, 132 ([doi:10.1086/156357](https://doi.org/10.1086/156357)) | $N_\mathrm{H}/E(B-V)$ behind `dust_per_av_msun_pc2` |
| Interstellar dust review* | Draine 2003, ARA&A, 41, 241 ([arXiv:astro-ph/0304489](https://arxiv.org/abs/astro-ph/0304489)) | $A_V/N_\mathrm{H} = 5.3\times10^{-22}$ mag cm² |
| Grain model, dust-to-H mass* | Weingartner & Draine 2001, ApJ, 548, 296 ([arXiv:astro-ph/0008146](https://arxiv.org/abs/astro-ph/0008146)); Draine & Li 2007, ApJ, 657, 810 ([arXiv:astro-ph/0608003](https://arxiv.org/abs/astro-ph/0608003)) | $M_d/M_\mathrm{H} \approx 0.01$ for $R_V = 3.1$ |
| Extinction law (CCM89)* | Cardelli, Clayton & Mathis 1989, ApJ, 345, 245 ([doi:10.1086/167900](https://doi.org/10.1086/167900)) | `extinction_law: {kind: "ccm89"}` |
| Sérsic deprojection* | Prugniel & Simien 1997, A&A, 321, 111 ([OpenAlex W2123738191](https://openalex.org/W2123738191)) | 3-D density of `sersic` components |
| Deprojection exponent* | Lima Neto, Gerbal & Márquez 1999, MNRAS, 309, 481 ([arXiv:astro-ph/9905048](https://arxiv.org/abs/astro-ph/9905048)) | $p(n) = 1 - 0.6097/n + 0.05463/n^2$ |
| Thin and thick disks* | Yoachim & Dalcanton 2006, AJ, 131, 226 ([arXiv:astro-ph/0508460](https://arxiv.org/abs/astro-ph/0508460)) | Thick-disk heights and lengths |
| Dust geometry of spirals* | Xilouris et al. 1999, A&A, 344, 868 ([arXiv:astro-ph/9901158](https://arxiv.org/abs/astro-ph/9901158)); Bianchi 2007, A&A, 471, 765 ([arXiv:0705.1471](https://arxiv.org/abs/0705.1471)) | Dust heights, lengths and face-on depths; absorption-only fits |
| Dust ring of M104* | De Looze et al. 2012, MNRAS, 419, 895 ([arXiv:1109.0212](https://arxiv.org/abs/1109.0212)) | `ring` geometry for early types |
| Log-normal density PDF* | Padoan, Nordlund & Jones 1997, MNRAS, 288, 145 ([arXiv:astro-ph/9703110](https://arxiv.org/abs/astro-ph/9703110)) | $\sigma_{\ln\rho}^2 = \ln(1 + b^2\mathcal{M}^2)$ |
| Forcing parameter* | Federrath, Klessen & Schmidt 2008, ApJ, 688, L79 ([arXiv:0808.0605](https://arxiv.org/abs/0808.0605)); Federrath et al. 2010, A&A, 512, A81 ([arXiv:0905.1060](https://arxiv.org/abs/0905.1060)); Brunt 2010, A&A, 513, A67 ([arXiv:1002.1239](https://arxiv.org/abs/1002.1239)) | $b = 1/3$ to 1; default $b = 0.4$ |
| Density power spectrum* | Miville-Deschênes et al. 2010, A&A, 518, L104 ([arXiv:1005.2746](https://arxiv.org/abs/1005.2746)); Stanimirović & Lazarian 2001, ApJ, 551, L53 ([arXiv:astro-ph/0102191](https://arxiv.org/abs/astro-ph/0102191)) | Default `spectral_index` 3 |
| Scattering in clumpy media | Witt & Gordon 2000, ApJ, 528, 799 ([arXiv:astro-ph/9907342](https://arxiv.org/abs/astro-ph/9907342)) | Limits of absorption only |
| Arm–gas offsets | Baba, Morokuma-Matsui & Egusa 2015, PASJ, 67, L4 ([arXiv:1505.02881](https://arxiv.org/abs/1505.02881)) | `phase_offset_deg` on the inner edge |
| Gradient noise | Perlin 2002, ACM Trans. Graph., 21, 681 | Turbulence octaves |
| Figure data | Chambers et al. 2016 ([arXiv:1612.05560](https://arxiv.org/abs/1612.05560)); Gaia Collaboration, Vallenari et al. 2023, A&A, 674, A1 ([arXiv:2208.00211](https://arxiv.org/abs/2208.00211)) | Pan-STARRS1 images and Gaia DR3 stars in the figures |

The figures in this note come from [`tools/dust_model_figures.py`](../tools/dust_model_figures.py), apart from the two galaxy renders, which were made with the full simulation chain.
