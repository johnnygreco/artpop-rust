# The ionized gas model

This note explains how artpop-rust makes the light of star-forming regions. `nebula.build` follows ionizing photons from young clusters to the gas that absorbs them, and turns them into emission lines and continuum in each band. Every input is a physical quantity: a star formation rate, a cluster mass function, a gas density, an oxygen abundance.

For practical steps, see the [`astro-star-forming-regions`](../skills/astro-star-forming-regions/SKILL.md) skill. For the request fields, see `artpop-rust nebula build --help`. To cite the model, use `artpop-rust invoke system.citations`.

![M51: Hubble ACS, artpop-rust with nebula.build, and artpop-rust with stars and dust only](images/nebula_m51.jpg)

*M51 in F435W, F555W and F814W with Hα (F658N) in red. Left: Hubble Heritage mosaics (NASA, ESA, S. Beckwith (STScI) and the Hubble Heritage Team; program 10452). Middle: artpop-rust. Right: the same model without ionized gas. All three use one display function, and the models include Gaia DR3 foreground stars. The arms follow the observed ones: a fitted spiral inside 125″ and a traced path outside it. Individual regions are random draws, not fits. Section 5 lists the inputs.*

## 1. From star formation rate to ionizing photons

**Clusters.** Stars form at a constant rate over `max_age_myr`. Clusters are drawn from $\mathrm{d}N/\mathrm{d}M \propto M^{-2} e^{-M/M_c}$ with $M_c = 2\times10^5\ M_\odot$ (Larsen 2009; Gieles 2009 finds the same for M51), above `min_msun`, until their mass equals the mass formed.

**Complexes.** Clusters form in groups. Bastian et al. (2005) found complexes in M51 of 3–30 × 10⁴ M☉ and 85–240 pc, all younger than 10 Myr, with $M \propto R^{2.33}$. By default clusters are placed in complexes with these masses and sizes, and with ages within 10 Myr of each other. The `M^-2` distribution of complex masses is an assumption, borrowed from molecular clouds.

**Photons.** A cluster of mass $M$ and age $t$ emits ionizing photons at the rate

$$Q(M, t) = q_0 M \times \begin{cases} 1 & t \le 3.5\ \mathrm{Myr} \\ (t/3.5\ \mathrm{Myr})^{-5} & t > 3.5\ \mathrm{Myr} \end{cases}$$

(Tenorio-Tagle et al. 2005). The constant $q_0$ is fixed by requiring that steady star formation gives $\log \mathrm{SFR} = \log L(\mathrm{H}\alpha) - 41.27$ (Kennicutt & Evans 2012, for a Kroupa IMF). `derived.case_b_halpha_luminosity_steady_state_erg_s` reports that expectation, and `derived.halpha_luminosity_erg_s` the realization. The first always uses case B recombination; the second and all other Hα luminosities follow `lines` if it replaces Hα. At low star formation rates the two differ by the chance presence of massive young clusters.

## 2. Where the photons are absorbed

**H II regions.** The fraction $1 - f$ of the photons is absorbed near the cluster. The region starts as a Strömgren sphere in gas of density `density_cm3` (with log-normal scatter),

$$R_S = \left(\frac{3 Q_0 (1-f)}{4\pi n^2 \alpha_B}\right)^{1/3},$$

and expands as $R = R_S\,[1 + 7 c_i t/(4 R_S)]^{4/7}$ (Spitzer 1978). It stalls when its pressure falls to the turbulent pressure of the ambient gas, at $R = R_S (c_i/\sigma)^{4/3}$ with $\sigma$ = `ambient_dispersion_kms`. As the cluster fades, the ionized radius shrinks as $(Q/Q_0)^{1/3}$.

**Structure inside regions.** Emission follows density squared. The density is log-normal with $\sigma^2_{\ln\rho} = \ln(1 + b^2\mathcal{M}^2)$, the relation the [dust model](DUST_MODEL.md) uses, for ionized gas at $\mathcal{M} \approx 1.9$ (Hill et al. 2008 find 1.4–2.4). The field is three octaves of gradient noise with Kolmogorov amplitudes. The same spectrum makes the boundary uneven, through $R \propto n^{-2/3}$. A central cavity grows to `cavity_fraction` of the radius. That fraction is a morphological choice. With `mach: 0` a region is a uniform shell, drawn from its closed form.

**Diffuse gas.** The fraction $f$ = `photon_fraction` escapes the regions and travels a mean free path $\lambda$ through a layer of half-thickness `half_thickness_pc`. The absorbed photons per unit area around each cluster follow $e^{-s/\lambda}/(4\pi\lambda s^2)$, projected through the inclined layer. The defaults are $f = 0.37$ and $\lambda = 1.9$ kpc (Belfiore et al. 2022, for 19 spirals) and 1 kpc (Hill et al. 2008).

## 3. From photons to magnitudes

Each absorbed photon gives one case B recombination:

- **Hydrogen lines:** Hα and Hβ from the recombination coefficients of Draine (2011), other lines from ratios in Osterbrock & Ferland (2006).
- **Nebular continuum:** free–bound, free–free and two-photon emission (Nussbaumer & Schmutz 1984), with two-photon emission quenched by collisions at high density.
- **Metal lines:** [O II], [O III], [N II] and [S II] from the oxygen abundance, through the empirical calibrations of Curti et al. (2020), valid for 12 + log(O/H) of 7.6 to 8.9.

Lines and continuum are averaged over each band as photon-counting AB magnitudes. `distance` is the luminosity distance, and `velocity_kms` shifts both through the band: $f_\nu = (1+z)\,L_{\nu(1+z)}/4\pi d_L^2$. Give measured curves in `throughputs` where a line falls near a band edge. Otherwise the band is a top hat with the catalog's effective wavelength and width. `lines` adds or replaces any line. `birth_cloud_a_v` reddens the gas line by line, and `dust` applies a `dust_map`.

The result is an ordinary source with smooth components, so `source.compose`, `simulate` and the image operations treat it like starlight. The clusters come back as one `spatial_grid` of initial mass per age bin, with the mean age of the mass inside the frame. Building stars on those grids puts the ionizing stars inside their own H II regions.

## 4. CPU and GPU

The f64 CPU path is the reference. A build with the `gpu` feature can evaluate the density structure of resolved regions in f32 (`backend`: `gpu` or `auto`). Normalization and summation stay in f64 and are shared by both paths. Regions that are unresolved or have no turbulence are always drawn on the CPU, and the GPU is not opened if there are no others. The response and the stored source name the backend that ran. In the tolerance test the largest pixel difference is 3 × 10⁻⁵ of the peak and total fluxes agree to 2 × 10⁻⁷.

Time to draw the H II regions of an M51-like galaxy on an RTX 3080 and a 16-thread CPU (median of 3):

| Frame | CPU | GPU |
|---|---|---|
| 6000 × 6000 at 0.05″ (2 pc) | 6.2 s | 1.8 s |
| 2150 × 3050 at 0.2″ (8 pc) | 0.6 s | 1.3 s |

Opening the GPU takes most of a second, so it pays off only when many regions are well resolved.

## 5. Checks against observations

Unit tests cover textbook recombination values, the photon budget at every pixel scale, the Kennicutt & Evans calibration, narrow-band flux against $L/4\pi d^2$ and the Strömgren and stall radii.

**Luminosity function.** Above the luminosity of the smallest new cluster the slope equals that of the cluster masses, 2.0. Below it only fading clusters contribute and the slope is 1.2. Lee, Hwang & Lee (2011) measure −2.25 and −1.42 in M51, with a break at $10^{37.1}$ erg/s that they attribute to clusters of about 10³ M☉. In this model `min_msun: 500` puts the break there.

**Sizes.** At $L(\mathrm{H}\alpha) = 10^{38.5}$ erg/s the default 10 cm⁻³ gas gives a median radius of 53 pc. Gutiérrez, Beckman & Buenrostro (2011) find about 100 pc in M51. Since $R \propto n^{-2/3}$, an ambient density near 4 cm⁻³ matches their value.

**M51.** The figures use these inputs:

| Input | Value | Source |
|---|---|---|
| Distance | 8.58 Mpc | McQuinn et al. 2016 |
| Inclination, position angle | 22°, 173° | Colombo et al. 2014 |
| Star formation rate | 3 M☉/yr | De Looze et al. 2014 |
| Diffuse photon fraction | 0.5 | Rand 1992; Thilker et al. 2000 (0.45–0.55) |
| Arms inside 125″ | Two-armed logarithmic spiral, pitch 21° | Fitted here to the Hubble Hα image |
| Arms outside 125″ | Star formation map (`kind: grid`) | Traced here by eye on the Hubble image |
| `min_msun` | 500 M☉ | Luminosity function break, above |
| Oxygen abundance | 8.7 | Near solar |
| Stellar mass older than 100 Myr, dust mass | 6.5 × 10¹⁰, 3.7 × 10⁷ M☉ | Chosen to match the measured magnitudes and the look of the lanes |

Within 240″ of the center (AB):

| | F435W | F555W | F814W | F658N |
|---|---|---|---|---|
| Hubble | 8.74 | 8.24 | 7.63 | 7.39 |
| Model with gas | 8.75 | 8.23 | 7.63 | 7.49 |
| Model without gas | 8.76 | 8.25 | 7.64 | 7.94 |

The broad bands were matched by choice of stellar mass. F658N was not: it follows from the star formation rate, and the gas closes most of the gap. Subtracting the interpolated continuum gives $L(\mathrm{H}\alpha + [\mathrm{N\,II}])$ of 3.5 × 10⁴¹ erg/s for Hubble and 4.7 × 10⁴¹ for the model. The same procedure returns 1.3 × 10⁴¹ for the model without gas, so this comparison is good to a factor of about 1.5.

![Two arcminutes north-west of the center: Hubble, the model with gas and the model without](images/nebula_m51_detail.jpg)

**M51 with Roman.** The same galaxy inputs through the Roman WFI simulator, 600 s per band. The stars are drawn again for the finer 0.11″ pixels, so individual clusters differ. The foreground stars are from Gaia DR3, with Roman magnitudes estimated from their Gaia colors. F062 (blue) contains Hα and [N II], so the regions look blue rather than red. F184 (red) contains Paα. F106 (green) would also contain He I 10830 and [S III] 9531, which this model leaves out (section 6).

![M51 simulated with the Roman WFI, with gas and without](images/nebula_m51_roman.jpg)

## 6. Limitations

- **No ionization structure.** Lines have the same ratios throughout a region and in the diffuse gas. Real diffuse gas has stronger [N II] and [S II], and [O III] is concentrated near the cluster.
- **No radiative transfer.** Regions are drawn independently, so overlapping regions add up instead of merging. Dust does not absorb ionizing photons and does not scatter light.
- **Average clusters.** Every cluster has the ionizing output of a fully sampled IMF. Below about 10³ M☉ real clusters scatter widely around it.
- **Smooth diffuse layer.** It has no filaments or shells. Old stars, shocks, supernova remnants, planetary nebulae and active nuclei are left out.
- **Missing lines.** He I 10830 and [S III] 9069, 9531 are not in the model. Add them with `lines` when a band covers them.
- **Dust and gas are placed separately.** Both follow the arms, but individual H II regions do not sit on individual dust clouds.

## References

| Topic | Reference |
|---|---|
| Hα and star formation rate | Kennicutt & Evans 2012, ARA&A, 50, 531 |
| Ionizing output with age | Tenorio-Tagle et al. 2005, ApJ, 628, L13 ([doi:10.1086/432665](https://doi.org/10.1086/432665)) |
| Cluster masses | Larsen 2009, A&A, 494, 539 ([doi:10.1051/0004-6361:200811212](https://doi.org/10.1051/0004-6361:200811212)); Gieles 2009, MNRAS, 394, 2113 |
| Cluster complexes | Bastian et al. 2005, A&A, 443, 79 ([doi:10.1051/0004-6361:20053165](https://doi.org/10.1051/0004-6361:20053165)) |
| Recombination | Draine 2011, *Physics of the Interstellar and Intergalactic Medium*; Osterbrock & Ferland 2006, *Astrophysics of Gaseous Nebulae and Active Galactic Nuclei* |
| Two-photon continuum | Nussbaumer & Schmutz 1984, A&A, 138, 495 |
| Metal lines | Curti et al. 2020, MNRAS, 491, 944 ([doi:10.1093/mnras/stz2910](https://doi.org/10.1093/mnras/stz2910)) |
| Region expansion | Strömgren 1939, ApJ, 89, 526; Spitzer 1978, *Physical Processes in the Interstellar Medium* |
| Diffuse ionized gas | Belfiore et al. 2022, A&A, 659, A26 ([doi:10.1051/0004-6361/202141859](https://doi.org/10.1051/0004-6361/202141859)); Hill et al. 2008, ApJ, 686, 363 |
| H II regions of M51 | Lee, Hwang & Lee 2011, ApJ, 735, 75; Gutiérrez, Beckman & Buenrostro 2011, AJ, 141, 113; Rand 1992; Thilker et al. 2000 |
| M51 structure | McQuinn et al. 2016; Colombo et al. 2014; De Looze et al. 2014 ([arXiv:1409.3857](https://arxiv.org/abs/1409.3857)) |
