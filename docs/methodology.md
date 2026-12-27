# TransitEye Scientific Methodology

## 1. Quality Filtering & Time-Series Preprocessing
TESS SPOC and TESS-SPOC light curves contain data quality anomalies caused by Earth/Moon scattered light, thermal transients following momentum dumps, and coarse-pointing events. TransitEye applies a bitmask filter over the FITS `QUALITY` column:
$$\mathcal{M}_{\text{quality}} = (\text{QUALITY} \ \& \ \text{DEFAULT\_BITMASK}) == 0$$
Cadences with non-finite flux or null timestamps are masked. Normalized relative flux is computed using median robust scaling:
$$f_{\text{norm}}(t) = \frac{f(t)}{\text{median}(f)}$$

## 2. Robust Duration-Aware Biweight Detrending
To disentangle stellar rotational variability and instrumental trends from planetary transits, TransitEye implements an iterative, duration-aware biweight filter:
- **Pass 1 (Stellar Trend Estimation)**: A Tukey biweight moving window ($W = 0.75$ days by default) estimates the continuum while down-weighting outliers:
  $$w(u) = (1 - u^2)^2 \quad \text{for } |u| \le 1, \quad u = \frac{f - f_0}{c \cdot \text{MAD}}$$
  where $f_0$ is the current estimate of the local level.
- **Pass 2 (In-Transit Protection)**: Once candidates $(P_i, T_{0,i}, D_i)$ are identified, their transits, widened by a factor of 1.5, are masked from the trend, and the trend is recomputed with a window of $\max(3 D_{\max}, 0.5\text{ days})$. Known ephemerides can be masked here too; they never reach the search.
- **One estimator on both devices**: CPU and CUDA run the same definition (`transiteye_biweight_v1`). The earlier `wotan`-based version (`wotan_legacy`) stays available for frozen protocols.

## 3. Period Determination: Box Least-Squares (BLS)
The period range (0.3 days to half the time baseline) is split into six logarithmic bands. Each band tests durations up to 1.3 times the central transit duration around a 0.1 g/cm³ star at the band's longest period, which grows as $P^{1/3}$, with a ceiling of 12 hours. The flux of each band is detrended with a window at least three times its longest duration, so that long transits are not removed before they are searched. For the best box of depth $\delta$ with $n_{\text{in}}$ in-transit cadences:
$$\text{SNR}_{\text{BLS}} = \frac{\delta \sqrt{n_{\text{in}}}}{\sigma_{\text{oot}}}$$
where $\sigma_{\text{oot}}$ is the robust out-of-transit scatter. This is a white-noise statistic and is not a significance. Up to three candidates are found in turn. The transits of each are removed from the data and from the noise estimate before the next search; an earlier version filled them with 1.0, which inflated later SNRs.

Period aliases ($P/2$, $2P$) are recorded, and a Lomb-Scargle periodogram measures sinusoidal stellar variability. Transit Least Squares is available as an optional back end for the completeness map.

## 4. Transit Profile Modeling & Parameter Uncertainty
- **Least-squares fits**: Each candidate is fitted with a symmetric trapezoid and a limb-darkened `batman` model, integrated over the product's exposure (`INT_TIME * NUM_FRM`).
- **Pont Red-Noise Detection SNR**: White noise underestimates uncertainty in correlated time-series. TransitEye computes the Pont et al. (2006) red-noise SNR:
  $$\text{SNR}_{\text{red}} = \frac{\delta}{\sqrt{\frac{\sigma_w^2}{n_{\text{in}}} + \frac{\sigma_r^2}{N_{\text{tr}}}}}$$
- **Moving-Block Bootstrap**: 68% and 95% intervals for depth, duration, period and epoch come from resampled residual blocks of length $\max(0.2\text{ days}, 2D)$. Their coverage has not been established.
- **Posterior sampling (`detect`)**: `emcee` samples $T_0$, $P$, $k = R_p/R_*$, $b$, $\ln T_{14}$, the Kipping (2013) limb-darkening parameters $q_1, q_2$, an error scale $\beta$ and the flux level $f_0$. For a circular orbit $a/R_*$ follows from $T_{14}$, and Kepler's third law then gives the stellar density $\rho_* = 3\pi (a/R_*)^3 / (G P^2)$.
- **Noise model**: The noise is a Gaussian process, white noise plus a damped random walk:
  $$C_{ij} = \beta^2 \left[ s^2 \sigma_i^2 \delta_{ij} + \sigma_r^2 e^{-|t_i - t_j|/\tau} \right]$$
  Here $s$, $\sigma_r$ and $\tau$ are fitted to the out-of-transit flux and then held fixed. One factor for all parameters does not work, because the depth averages the noise over the whole transit and the mid-time only over ingress and egress.
- **Convergence**: The chain runs until it is longer than 50 times the largest autocorrelation time and that estimate is stable to 5%, or it is flagged as unconverged after 60,000 steps. Reports withhold the values of unconverged, misfitting and grazing fits.
- **Measured coverage**: On 600 simulated planets the 68% highest-posterior-density intervals held the truth 64–76% of the time and the 95% intervals 93–99% (559 converged fits). All 20 checks passed over drifting and white noise, with Wilson intervals of joint error rate 5% ($z = 3.02$). A first test had failed 3 of 20 checks at $z = 1.96$. A pass means coverage within about 0.08 of 0.68 and 0.04 of 0.95, so the intervals are approximate; those of $R_p/R_*$ look slightly too wide.

## 5. Independent Spatial## 5. Independent Spatial Source Vetting
TransitEye decouples morphological shape classification from astrophysical source localization:
- **Tier 1 (Light Curve Centroids)**: Computes the astrometric shift significance between in-transit and out-of-transit flux centroids:
  $$\Delta c = \sqrt{(\bar{x}_{\text{in}} - \bar{x}_{\text{oot}})^2 + (\bar{y}_{\text{in}} - \bar{y}_{\text{oot}})^2}, \quad \sigma_{\Delta c} = \frac{\Delta c}{\text{SE}(\Delta c)}$$
- **Tier 2 (Companion Target Pixel Files)**: When `_tp.fits` pixel stamps are available, TransitEye performs in-minus-out difference imaging and concentric aperture depth growth tests. Crowded targets ($CROWDSAP < 0.85$) without pixel evidence are categorized as `UNRESOLVED` to avoid false target attribution.

## 6. Candidate Vetting
`detect` applies fixed limits, each at roughly the three-sigma level for a planet crossing the catalogued star:

| Test | Limit | What a failure suggests |
|---|---|---|
| Odd/even depth | $\lvert z\rvert < 3$ | A binary seen at half its period |
| Secondary eclipse, any phase | SNR $< 7.1$ | A companion that emits light |
| Centroid shift | $\lvert z\rvert < 3$ | The signal comes from another star |
| Stellar density | $-2 < z < 3$ | The transit shape does not fit the catalogued star; below $-2$ the dip lasts too long |
| Companion radius | $< 22.4\,R_\oplus$ | The companion is a star or brown dwarf; without a stellar radius the candidate is not fully vetted |
| $\text{SNR}_{\text{red}}$ | $\ge 5$ | Too weak against correlated noise; reported as not fully vetted, not as rejected |
| Depth over the spread of box depths at all other phases | $\ge 4.5$ | One swing among many of a variable star; reported as not fully vetted |

The odd/even test fits every event with its own straight baseline and scales the errors by the scatter of the same fit placed outside transit. If one parity has no event at all, the search folded at half the orbital period, and the candidate is moved to twice its period.

The rules were chosen on 1,751 stars and confirmed once on 1,649 others. There they kept 202 of the 259 known planets that the search found; 2 of 391 catalogued eclipsing binaries passed, and 69 of 392 TESS objects of interest that follow-up had rejected. On 500 inverted light curves of random stars, which represent variability and systematics, a false alarm with SNR 10 or above passed on 6 stars (13 under the earlier rules).

## 7. Completeness
The completeness map is $P(\text{recovered} \mid P, R_p)$. Limb-darkened planets are injected into real, randomly drawn light curves before detrending, and the same blind search is run on each. A planet counts as recovered if the period agrees within 1%, directly or at an alias of 1/3, 1/2, 2 or 3, and the epoch falls within half a transit duration of an injected transit. Fractions carry Wilson intervals.

In the current map (v3) all 1,517 injections with an SNR above 20 against the star's correlated noise were recovered, and recovery reaches 50% at an expected SNR of about 8. Completeness is a property of the search and the star together, not of the planet alone. A map cell averages over the stars in the map. For 1,455 known planets that average predicted 651 recoveries against 464 observed, whereas the recovery curve in SNR predicted 539 against 529 for the 1,307 planets where it could be applied. A cell value must therefore not be quoted as the chance for one particular star.

## 8. Machine Learning Candidate Classification & Confidence Calibration

> This optional stage is not used by `detect` and runs only when a model is selected. The scores of the early synthetic experiments are invalid; see the [model card](model-card.md).

### 8.1 Audited Feature Vector Construction
For each candidate dip, TransitEye extracts an audited 25-dimensional feature vector $\vec{x} \in \mathbb{R}^{25}$ spanning six physical families:
$$\vec{x} = [\vec{x}_{\text{morph}}, \vec{x}_{\text{consist}}, \vec{x}_{\text{eclipse}}, \vec{x}_{\text{variability}}, \vec{x}_{\text{noise}}, \vec{x}_{\text{source}}]^T$$
- **Morphology ($\vec{x}_{\text{morph}} \in \mathbb{R}^5$)**: Ingress/egress ratio ($v_{\text{shape}}$), duty cycle ($T_{\text{dur}}/P$), flat-bottom boxiness ($1 - v_{\text{shape}}$), asymmetry score, and physical transit $\Delta\text{BIC} = \text{BIC}_{\text{trapezoid}} - \text{BIC}_{\text{batman}}$.
- **Consistency ($\vec{x}_{\text{consist}} \in \mathbb{R}^5$)**: Odd-even transit depth significance $\sigma_{\text{oe}} = |\delta_{\text{odd}} - \delta_{\text{even}}| / \sqrt{\sigma_{\text{odd}}^2 + \sigma_{\text{even}}^2}$, per-transit depth MAD ratio, orbital phase bin coverage $C_{\phi}$, in-transit duty cycle, and observed transit event count $N_{\text{tr}}$.
- **Secondary Eclipse ($\vec{x}_{\text{eclipse}} \in \mathbb{R}^4$)**: Maximum secondary dip SNR, secondary-to-primary depth ratio $\delta_{\text{sec}} / \delta_{\text{pri}}$, secondary phase offset $|\phi_{\text{sec}} - 0.5|$, and tidal ellipsoidal amplitude ratio $A_{\text{ellip}} / \delta$.
- **Variability ($\vec{x}_{\text{variability}} \in \mathbb{R}^4$)**: Peak Lomb-Scargle power $P_{\text{LS}}$, harmonic distance to BLS period $\min_k |P_{\text{LS}} - k P| / (k P)$, out-of-transit RMS to depth ratio $\sigma_{\text{oot}} / \delta$, and lag-autocorrelation $R(\tau = P)$.
- **Noise & Quality ($\vec{x}_{\text{noise}} \in \mathbb{R}^4$)**: Pont red-noise factor $\beta$, detection $\text{SNR}_{\text{red}}$, in-transit quality-flagged fraction, and cadence gap proximity fraction.
- **Source Vetting ($\vec{x}_{\text{source}} \in \mathbb{R}^3$)**: Centroid shift $\sigma_{\Delta c}$, uncorrected-to-corrected depth ratio $\delta_{\text{SAP}} / \delta_{\text{PDCSAP}}$, and aperture crowding metric $\text{CROWDSAP}$.

To guarantee scientific validity and zero leakage, all metadata (TIC IDs, coordinates, sectors, magnitudes, ephemerides, split tags) are strictly blocked from feature construction.

### 8.2 Model Architecture & Grouped Optimization
Training compares logistic regression, a random forest and a histogram-based gradient-boosted tree (`HistGradientBoostingClassifier`) by grouped cross-validation and keeps the best. The gradient-boosted tree minimises the multinomial deviance (cross-entropy loss):
$$\mathcal{L}(\Theta) = - \sum_{i=1}^N \sum_{c=1}^K y_{i,c} \log p_c(\vec{x}_i; \Theta)$$
where $K = 4$ target classes:
$$\mathcal{C} = \{\text{transit\_like}, \text{eclipse\_like}, \text{stellar\_variability}, \text{other\_artifact}\}$$

To prevent data leakage across observation sectors and synthetic augmentations, model training enforces **Grouped Stratified K-Fold** partitioning on astronomical source identifier (`source_group_id`):
$$\mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{val}} = \emptyset, \quad \mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{test}} = \emptyset$$

### 8.3 Post-Hoc Probability Calibration (Platt Scaling)
Raw decision tree margins are mapped to class probabilities using regularized Platt scaling fitted on a dedicated held-out calibration split:
$$P(y = c \mid \vec{x}) = \frac{\exp(A_c f_c(\vec{x}) + B_c)}{\sum_{j=1}^K \exp(A_j f_j(\vec{x}) + B_j)}$$
Calibration fidelity is audited via Expected Calibration Error (ECE) and multiclass Brier score:
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|, \quad \text{BS} = \frac{1}{N} \sum_{i=1}^N \sum_{c=1}^K (p_{i,c} - y_{i,c})^2$$

### 8.4 Autonomous Scientific Abstention Policy
To guard against erroneous automated classifications on ambiguous or out-of-distribution signals, the model evaluates three formal abstention gates:
1. **Low Confidence**: $\max_{c \in \mathcal{C}} P(y = c \mid \vec{x}) < \tau_{\text{conf}}$ (default $\tau_{\text{conf}} = 0.40$).
2. **Narrow Classification Margin**: $P_{(1)} - P_{(2)} < \tau_{\text{margin}}$ (default $\tau_{\text{margin}} = 0.10$).
3. **Out-of-Distribution (OOD) Features**: $\exists j \in [1, 25]: x_j < \min_j - 5\Delta_j \lor x_j > \max_j + 5\Delta_j$.

When any gate triggers, TransitEye abstains from class assignment:
$$\text{abstained} = \text{True}, \quad \text{predicted\_class} = \text{None}$$
Ambiguous signals go to human review.
