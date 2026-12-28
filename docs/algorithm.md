# From an array to a plate

A plate is a function from image coordinates to sky directions. AsterLatch estimates only three continuous parameters per image, the orientation of the instrument. It uses point source shapes to select a calibrated distortion field and star separations to recover the unknown orientation. No sky area or initial angle is supplied.

```text
                        9 × 9 patches ──→ detector classifier ──→ fixed lens
                       ↗                                             │
float32 science array → peak scan ─────→ bright anchors ─────────────┤
                       │                                             ↓
                       │                  stars.acat ──────→ pair voting
                       │                                             ↓
                       │                  3-D rotation ←── one-to-one associations
                       │                      ↑                      ↑
                       │                 robust fit ←─── bright locator
                       ↓                      ↓
                   disjoint faint peaks → solved plate → sky positions and TAN-SIP
```

The source boundary is [`Solver::solve(&[f32])`](../src/solve.rs). The [reader](../src/fits.rs) handles structure, scaling, offsets and checksums. It discards celestial metadata before this boundary. During development we used historical WCS solutions to learn optical priors and detector labels from the archive to supervise classification. The [evaluation code](../survey/scoring.py) receives reference information separately.

## 1. Two collections of measurements

A [single scan](../src/detect.rs) finds local maxima on a 5 × 5 neighborhood, with deterministic plateau ties. A 9 × 9 patch provides a lower-median rim background, a 7 × 7 positive aperture sum, a 5 × 5 squared-intensity moment, and a rim to peak ratio. Flux, compactness and minimum signal cuts suppress isolated defects and broad artifacts. The output has two overlapping lists.

* For pointing, keep up to 1,536 high-flux candidates, ordered by flux and pixel coordinates. Only a subset will be assigned a catalog counterpart.
* For detector identity, divide the plane into an 8 × 8 grid. Keep up to eight isolated probes per cell, requiring peak ≤50,000 electrons/s and rim ratio ≤0.18. The spatial budget prevents one dense corner from dominating the decision. The classifier needs at least 16 probes.

The optional faint-source pass uses a different peak mask **after** a plate is fixed. It skips every pixel within eight rows and columns of a selected bright candidate or probe. This makes the 9 × 9 measurement patches disjoint from registration patches. It does not require other faint sources to be disjoint from each other.

## 2. Three small networks

| Purpose | Affine widths | Parameters | Seed | Training source |
| --- | --- | ---: | ---: | --- |
| [Sensor](../survey/fingerprint.py) | 81 → 64 → 48 → 160 | 16,208 | 91 | Real patches from 160 labeled images |
| [Bright positions](../survey/centroid.py) | 102 → 96 → 64 → 32 → 3 | 18,275 | 313 | Randomized 2018 TESS response |
| [Faint positions](../survey/faint.py) | 131 → 128 → 96 → 48 → 3 | 34,083 | 521 | Measured response injected into training skies |

The deployed models total **68,566 parameters**, or 274,264 bytes of little-endian float32. Only the first two participate in the default plate fit. The released code also includes 10 experimental weight files under [models/controls](../models/controls) for replication. The serialized layout is row-major weights followed by bias, layer by layer. Hidden layers use leaky ReLU with negative slope 1/16. Rust implements [the affine operations](../src/net.rs) directly. The same inference code runs on the CPU and in WebAssembly.

### Why condition on position?

The optical response varies across a chip. For star $i$ and sensor $s$, the MLP maps the square root of the normalized stamp into ten coefficients $a_{isk}$. The [sensor score](../src/identity.rs) contracts these with a fixed basis $B$ at normalized chip coordinates $p_i$.

$$
L_s = \frac{1}{N}\sum_{i=1}^N \sum_{k=1}^{10} a_{isk} B_k(p_i)
$$

The basis contains all products of the two one-dimensional scaled Legendre families through total degree three. This gives the model a smooth spatial field of shape responses and makes its vote independent of patch order. We train per-patch cross-entropy plus 0.35 times the loss after averaging logits over 16 same-frame patches. We compare shape only, shuffled locations and position-dependent mean templates. The gap between the two largest scores measures separation on this model's scale. It has no probability calibration.

### Two location regimes

For a bright source the network predicts a correction to the local moment and a positive scale. A [synthetic renderer](../survey/synthetic.py) interpolates a bank of 400 physical response nodes, each with 81 subpixel phases. It varies the width, neighbors, background gradient, noise and charge spread, then re-centers on the measured peak. The subpixel target follows the injected star even if the peak moves. For residual vector $e$ and predicted scale $\sigma$, the training loss is a two-dimensional Student t negative log likelihood with three degrees of freedom, up to an additive constant.

$$
\mathcal L = 2\log\sigma + \frac52\log\left(1+\frac{\lVert e\rVert^2}{3\sigma^2}\right)
$$

The [gate](../src/center.rs) blends the network back toward the moment as the scale rises from 0.06 to 0.12 pixels. Hybrid takes the midpoint of that estimate and the vertex of a separate log-intensity parabola along each axis. We also use the scale in the fit weight. On real skies these scales are optimistic. Do not treat them as angular error bars.

The [faint head](../src/faint.rs) instead corrects the log vertex and sees both the core and the signed wings, plus the two classical estimates and their difference. The inputs carry detector identity and brightness. Its 6,000 training updates inject sources into 163,840 real background patches. A matched control uses blank backgrounds. [Selection and calibration details](../survey/TRANSFER.md) explain the differences between synthetic selection and the real-source mask. No HYG or Gaia position supervises a locator.

## 3. Attitude from unordered sky pairs

[Optical priors](../survey/optics.py) are fit in centered chip coordinates, using the pointwise median of ten training pointings per sensor. For an image location $p$, write $u=(p-(1023.5,1023.5))/1024$. A degree-five polynomial $P_s(u)$ maps into the tangent plane in nominal pixel units. There is no free constant. Removing the $x$ term from the vertical output fixes the roll convention. At nominal focal length $f=(180/\pi)\,3600/21$, the local ray is the normalized vector $(P_x,P_y,f)$.

1. Estimate a magnitude proxy from aperture flux, $20.57-2.5\log_{10} F$. In the 5.6–6.5 interval prefer isolated peaks near the center of the brightness range. Select up to 48 anchors. Camera orientation preserves their pairwise chord lengths.
2. [Build a sparse index](../src/pairs.rs) from a fixed fitting catalog. Shortlist star pairs with neighboring cells in unit-vector space. Store each qualifying pair in a quarter-pixel chord bin as one packed 32-bit word. The release catalog yields 2,865,206 pairs. Anchor pairs look up nearby bins and check brightness and distance compatibility. Distinct neighbors vote for individual assignments.
3. [Test rotation hypotheses](../src/orient.rs) from widely separated candidate assignments. Use one-to-one support in a 1.8 nominal pixel neighborhood. Incompatible or poorly constrained observations can fail before any local fit. The geometric control starts from each of two pooled lens families and scores individual templates under viable families.
4. [Associate additional bright sources](../src/associate.rs) close to the initial projection. Penalize photometric disagreement and resolve duplicate uses. Only now spend cycles on learned subpixel inference for those pairs.

### Robust refinement

For local unit rays $r_i$, catalog directions $q_i$ and attitude $R$, let $t_i=R^\mathsf{T}q_i$. Using a small right perturbation, [the fit](../src/rotation.rs) solves a 3 × 3 normal equation.

$$
\left[\sum_i w_i(I-r_ir_i^\mathsf{T})\right]\omega =
\sum_i w_i(r_i\times t_i)
$$

Weights combine the location scale, photometric mismatch and isolation with a Cauchy factor on chord residuals. The robust width follows 1.5, 0.5, 0.15, 0.08, 0.08 and 0.08 nominal pixels. A guarded Cholesky solve and Rodrigues update keep the attitude orthonormal. The lens stays fixed. An accepted plate requires at least 24 inliers within 0.55 nominal pixels, at least half the associations and coverage of at least eight of the 16 coarse image cells.

## 4. Export and independent checks

[SIP conversion](../src/sip.rs) changes the polynomial basis algebraically. The east and north projections of its linear terms give the CD matrix. Applying the inverse of the linear tangent map to each higher-degree coefficient gives forward SIP distortion terms, accounting for each monomial's normalization. No second regression is needed. [Inverse queries](../src/optics.rs) use Newton iterations and the analytic Jacobian. Catalog matching, projection and the rotation fit use double precision.

The native ABI, command line, browser WebAssembly bridge and Astropy are [checked against one another](reproduce.md). Those are implementation checks. The [field study](../survey/RESULTS.md) addresses a different question, how well the recovered directions agree with external measurements. A good fit residual alone cannot establish that.
