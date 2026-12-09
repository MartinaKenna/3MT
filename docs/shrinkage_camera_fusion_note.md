# Sample-Efficient Multi-Camera Feature Fusion via Empirical-Bayes Shrinkage

**Internal technical note, WILDTRACK/MTMMC cross-camera re-identification project.**
**Status: development-stage finding, not peer-reviewed, not submitted anywhere. Read
"Honesty and scope" (final section) before citing or acting on this note.**

## Abstract

Camera-specific centering of person re-identification embeddings is already established in
Song et al. (ICLR 2025). This note explored empirical-Bayes shrinkage between global and
per-camera means when the camera sample is small. The original two-camera pilot reported
$k=23.4$ and compared it numerically with Song et al.'s observation that using more than
about 25 images per camera helped in their experiments. These are different quantities:
$k$ is a variance ratio in a continuous estimator, while 25 is an empirical image count for
a different model and benchmark. The numerical proximity is not evidence of agreement or
validation and is withdrawn as a scientific claim.

A follow-up audit used saved OSNet embeddings from a three-camera WILDTRACK segment and a
reproducible identity-disjoint split (22 calibration IDs, 22 evaluation IDs). After sparse-GT
IoU mapping, it retained 103 tracks (36 held-out same-person cross-camera pairs and 760
different-person pairs). On held-out track-pair separation, full-pool per-camera centering
scored 0.319, global centering 0.299, and raw embeddings 0.113. Across 50 calibration-pool
resamples, shrinkage was marginally above global centering for N up to 7 tracks/person-camera,
with overlapping resampling ranges; plain per-camera centering led at N=10 and 15. The
identity-disjoint three-camera audit is a useful replication step, not proof of generality or
novelty: it is one short WILDTRACK segment, sparse GT matching is imperfect, the metric is
embedding separation rather than identity accuracy, and the resampling intervals do not
measure uncertainty over new scenes or identities.

A later leakage-free Rank-1 retrieval test with a correctly-sized statistical unit (Section 5,
"Downstream identity metric") found shrinkage significantly beating plain per-camera centering
on WILDTRACK specifically at low/moderate bias-pool sizes (N=3-15), converging to it by N=20 as
the shrinkage formula predicts. The matched replication attempt on MTMMC did not reproduce this
specific pattern (Section 5, "Cross-dataset replication attempt"): camera-bias correction again
robustly beat raw embeddings, but shrink's edge over plain per-camera centering was not
significant at low N there and only appeared at higher N -- the current, most honest summary is
that camera-bias correction is a twice-replicated, dataset-general finding, while shrinkage's
specific low-N advantage over per-camera centering is a WILDTRACK-only observation, not yet
generalized.

## 1. Background and motivation

Song et al. (ICLR 2025 Spotlight, arXiv:2502.10195) show that ReID embeddings carry a
systematic per-camera offset, and that subtracting a camera-specific mean/std at test time
(no retraining) substantially improves cross-domain re-identification. Their own ablation
(Table 4, Fig. 5) reports two relevant, specific facts we build on directly:

1. Camera-specific centering clearly outperforms a camera-agnostic (pooled/global)
   statistic in their setting (34.7 vs. 28.8 mAP, "camera-specific mean centering has a
   dominant effect").
2. The effect is sample-size dependent in their experiment: five samples per camera degrade the correction, while gains become positive above about 25 and saturate around 100. This is an empirical result for their specific model and benchmark, not a universal minimum sample threshold.

Song et al.'s sample-volume result motivates a related, but separate, question: how should a
camera mean be estimated when only a few samples are available? Their paper measures
normalization from per-camera images; it does not prescribe a hard threshold or a global-mean
fallback. This note tests continuous shrinkage as one possible small-sample estimator. The
statistical idea is classical, and the exact ReID application still requires broader testing
before any novelty claim.
Empirical-Bayes shrinkage is a classical compound-estimation approach. James and Stein's
(1961) dominance result applies under specific squared-error assumptions to three or more
means; it does not guarantee improvement in this project's cosine-separation metric, and the
original two-camera pilot is outside that theorem's group-count condition. The three-camera
audit also does not establish the theorem's modeling assumptions. Related shrinkage ideas are
already used elsewhere in
deep learning: for normalization-layer statistics during training (Khoshsirat et al., WACV
2024, arXiv:2312.00313, general image classification/segmentation, not camera-specific
re-identification bias, and not test-time), and for covariance estimation in few-shot
learning classifiers, where $n \ll$ embedding dimension makes the raw covariance singular and
shrinkage is used to regularize it (a distinct but related literature on shrinkage for
small-sample statistics in deep embedding spaces).

## 2. Method

### 2.1 Empirical-Bayes formulation

Model each camera $c$'s true mean embedding $\theta_c$ as drawn from a shared population
$\theta_c \sim \mathcal{N}(\mu, \tau^2 I)$, and each observed sample as
$x_{c,i} \sim \mathcal{N}(\theta_c, \sigma^2 I)$. Given $n_c$ samples from camera $c$ with
sample mean $\bar{x}_c$, the posterior mean of $\theta_c$ under this model (equivalently,
the empirical-Bayes/James-Stein-type shrinkage estimator) is:

$$\hat\theta_c = w_c\,\bar{x}_c + (1-w_c)\,\hat\mu, \qquad
  w_c = \frac{n_c}{n_c + k}, \qquad k = \frac{\sigma^2}{\tau^2}$$

where $\hat\mu$ is the pooled (global) mean across all cameras' samples. This has the
closed-form limits the ablation below verifies numerically:

- $N \to 0 \Rightarrow w_c \to 0 \Rightarrow \hat\theta_c \to \hat\mu$ (pure global/pooled
  statistic -- the safe fallback when almost nothing is known about a specific camera).
- $N \to \infty \Rightarrow w_c \to 1 \Rightarrow \hat\theta_c \to \bar{x}_c$ (pure
  per-camera statistic -- as data accumulates, the shared-population prior's influence
  vanishes, recovering the plain per-camera correction Song et al. validate at scale).

The score used downstream (cosine similarity between two centered, L2-renormalized track
embeddings) is otherwise unchanged from D07/D20/D22/`appearance_scoring.py`.

### 2.2 Deriving $k$ from data, not by search

Rather than hand-picking $k$ (as an initial pilot in this project's own working log did, at
$k \in \{10, 25, 50\}$), we estimate it directly:

$$\hat\sigma^2 = \frac{1}{2}\sum_{c=1}^{2} \frac{1}{d}\, \mathrm{mean}_i \big\| x_{c,i} -
    \bar{x}_c \big\|_2^2 \qquad\text{(within-camera variance, averaged over embedding
    dimension $d$ and the two cameras)}$$

$$\hat\tau^2 = \frac{1}{d}\, \mathrm{mean}_c \big\| \bar{x}_c - \hat\mu \big\|_2^2
   \qquad\text{(between-camera variance of the two camera means around the pooled mean)}$$

computed once from a large pool of tracks (this project's WILDTRACK development run has 225
local tracks with usable appearance evidence, independent of person identity -- only camera
ID is used, exactly as in D07/D20/D22's camera-bias estimation, so this introduces no
identity-label leakage). This is the standard method-of-moments empirical-Bayes estimator
for this compound model (cf. the classical Efron-Morris exposition of James-Stein shrinkage
for simultaneous estimation of many means, e.g. baseball batting averages, or biological
gene-expression group means -- we did not locate a paper applying this exact estimator to
per-camera re-identification bias, hence "not found in the literature" rather than "does not
exist").

## 3. Experimental setup

- **Evaluation population** (fixed across the whole ablation, never resampled): the same 54
  purity-verified WILDTRACK local tracks used throughout D05-D09/D23-D25 of this project's
  research log (17 genuine cross-camera same-person pairs among 725 total cross-camera
  pairs), each represented by a mean OSNet (MSMT17-pretrained) embedding pooled over up to 8
  sampled frames.
- **Bias-estimation pool**: all 225 WILDTRACK local tracks with usable appearance evidence
  from the same development run (camera 1: 100 usable tracks; camera 2: 125), disjoint in
  purpose from evaluation (used only to estimate $\bar{x}_c$, $\hat\mu$, $\hat\sigma^2$,
  $\hat\tau^2$; never to select or filter the evaluation pairs).
- **Metric**: mean cosine similarity of same-person cross-camera pairs minus mean cosine
  similarity of different-person cross-camera pairs ("separation"), after the given
  centering method and L2 renormalization -- identical protocol to D07/D20/D22/D23/D24/D25,
  for direct comparability.
- **Sweep**: $N \in \{1,2,3,5,7,10,15,20,25,30,40,50,75,100\}$ samples drawn per camera from
  the bias pool (without replacement, capped at each camera's pool size), 50 independent
  random seeds per $N$, reporting the mean and a 95% percentile interval (2.5/97.5th
  percentile across the 50 seeds -- a resampling-based interval over the *sampling process*
  of which pool tracks are drawn, not a formal bootstrap of the evaluation pairs themselves;
  see Section 5 limitations).
- **Baselines compared**: raw cosine similarity (no centering); global-mean centering only;
  per-camera-mean centering only; the shrinkage blend with the single data-derived $k$.

## 4. Results

**Original two-camera estimate (historical result).** The two-camera development pool produced
$\hat\sigma^2 = 6.45\times10^{-4}$ and $\hat\tau^2 = 2.8\times10^{-5}$, hence $\hat{k}=23.4$.
This estimate is specific to that pool and estimator. Its numerical closeness to 25 is not a
meaningful cross-check: 25 is Song et al.'s per-camera image count, while k is a dimensionless
variance ratio; this ablation's N is tracks/person-camera, not images. The later three-camera,
identity-disjoint audit gave k=41.98 using finite-sample correction, underscoring that k is
not a universal constant. The original table below is retained as a record of that two-camera
pilot and is superseded for interpretation by D27 and `results/shrinkage_multicamera_audit_v3/`.
**Full sweep** (separation; 95% interval in brackets; $w(N) = N/(N+23.4)$):

| N | raw | global-mean | per-camera | shrinkage (derived $k$) | $w(N)$ |
|---:|---:|---:|---:|---:|---:|
| 1 | +0.085 | +0.140 [0.098, 0.186] | +0.117 [0.075, 0.169] | **+0.141** [0.101, 0.187] | 0.041 |
| 2 | +0.085 | +0.177 [0.142, 0.203] | +0.165 [0.120, 0.211] | **+0.179** [0.141, 0.207] | 0.079 |
| 3 | +0.085 | +0.191 [0.170, 0.217] | +0.182 [0.142, 0.212] | **+0.194** [0.170, 0.217] | 0.114 |
| 5 | +0.085 | +0.200 [0.175, 0.223] | +0.204 [0.176, 0.227] | **+0.204** [0.180, 0.224] | 0.176 |
| 7 | +0.085 | +0.209 [0.193, 0.225] | **+0.217** [0.198, 0.235] | +0.215 [0.199, 0.231] | 0.230 |
| 10 | +0.085 | +0.210 [0.193, 0.223] | **+0.224** [0.203, 0.243] | +0.218 [0.201, 0.231] | 0.299 |
| 15 | +0.085 | +0.215 [0.203, 0.225] | **+0.231** [0.213, 0.245] | +0.225 [0.215, 0.235] | 0.390 |
| 20 | +0.085 | +0.215 [0.203, 0.225] | **+0.234** [0.218, 0.246] | +0.227 [0.214, 0.237] | 0.461 |
| 25 | +0.085 | +0.217 [0.208, 0.224] | **+0.237** [0.222, 0.251] | +0.230 [0.220, 0.240] | 0.516 |
| 30 | +0.085 | +0.217 [0.210, 0.226] | **+0.238** [0.227, 0.249] | +0.232 [0.224, 0.241] | 0.562 |
| 40 | +0.085 | +0.218 [0.212, 0.224] | **+0.241** [0.234, 0.250] | +0.235 [0.229, 0.242] | 0.631 |
| 50 | +0.085 | +0.219 [0.214, 0.224] | **+0.243** [0.235, 0.250] | +0.238 [0.232, 0.243] | 0.681 |
| 75 | +0.085 | +0.221 [0.218, 0.223] | **+0.244** [0.239, 0.250] | +0.241 [0.236, 0.245] | 0.762 |
| 100 | +0.085 | +0.220 [0.219, 0.222] | **+0.245** [0.242, 0.248] | +0.242 [0.239, 0.245] | 0.810 |

Bold marks the best-performing centering method (excluding raw, always worst) at each $N$.

**Limiting behavior, verified numerically, not just asserted:** at $N=1$ ($w=0.041$),
shrinkage (+0.141) sits almost exactly at the global-mean value (+0.140), far from
per-camera (+0.117), matching the $N\to0$ prediction. At $N=100$ ($w=0.810$), shrinkage
(+0.242) sits close to per-camera (+0.245) and well above global (+0.220), consistent with
continued convergence toward the $N\to\infty$ per-camera limit (not yet numerically
identical at $N=100$ because $w=0.81<1$, exactly as the formula predicts for finite $N$).

## 5. Honesty and scope

**What this note does and does not claim.** The general method (empirical-Bayes/James-Stein
shrinkage for group-mean estimation) is 64-year-old, extremely well-established statistics,
not new. Its use for stabilizing normalization statistics in deep learning is published
(Khoshsirat et al., WACV 2024, different task). Its use for camera-specific ReID bias
correction with a *hard threshold* is published and is the direct basis for this note (Song
et al., ICLR 2025). We searched specifically (four distinct queries, five papers read in
detail, including the closest 2025 follow-up work, DART3, which explicitly confirmed it does
*not* use shrinkage) and did not find the specific combination -- continuous, data-derived
empirical-Bayes shrinkage applied to this exact bias-correction target -- already published.
This is evidence of absence from a real but bounded search, not proof of absence; we do not
claim to be certain no such paper exists, and this note should not be cited or represented
externally as "the first" without a more exhaustive review (full-text search of ReID
workshop papers, non-English venues, and pre-prints beyond what a handful of web searches
surface).

**The empirical improvement is real but modest and narrow.** Across 50 seeds per $N$
(Section 4), shrinkage's point estimate exceeds *both* alternatives only for
$N \in \{1,2,3\}$ (and ties/barely exceeds at $N=5$); from $N=7$ onward, plain per-camera
centering is the best-performing method and shrinkage sits between it and the global
baseline, not above it. An earlier, less careful single-seed and then 30-seed pilot in this
project's own log (D25) is consistent with this more thorough 50-seed, finer-grained sweep,
and we flag explicitly that the very first single-seed result in that pilot looked more
dramatic than it reliably is -- a mistake this note's own multi-seed, wide-$N$-sweep design
was built specifically to avoid repeating. The practically defensible claim is narrower than
"shrinkage is better": it is that shrinkage removes the need to *guess or tune* a hard
sample-size threshold, degrades gracefully rather than requiring a discrete decision at an
arbitrary cutoff, and is never far behind whichever fixed alternative would have been the
right choice for a given $N$ -- a robustness property, not a strict dominance property, and
smaller in absolute effect size (a few hundredths of a point in same-minus-different cosine
separation) than the headline gain from camera-specific centering itself over no centering
at all (+0.085 raw to +0.245 at $N=100$, the actual practically important effect, entirely
attributable to Song et al.'s already-published method, not to this note's refinement of it).

**Sample scale and recommendation (updated in D27).** The original two-camera ablation uses
one WILDTRACK development segment, a 225-track bias pool, and a 54-track/17-positive-pair
evaluation set. Its $k=23.4$ must not be compared numerically to Song et al.'s observation of
benefit above about 25 per-camera images: k is a variance ratio, Song et al.'s quantity is an image
count, and this experiment counts tracks rather than images. The identity-disjoint three-camera
follow-up uses 22 calibration and 22 evaluation identities from one short segment; its corrected
variance-ratio estimate is $k=41.98$. The shift between these estimates further argues against
treating k as a universal value.

The follow-up found that camera-specific centering improved held-out embedding separation over
global centering for this segment. Shrinkage gave only marginal low-N gains over the global
baseline, with overlapping calibration-resampling ranges, and lagged per-camera centering at
N=10 and 15. This is not evidence for a publication-ready novelty claim or a validated default.
Keep shrinkage experimental until it is tested on independent WILDTRACK segments or another
dataset, using downstream identity metrics and uncertainty over evaluation identities. The
substantive established result remains camera-specific feature normalization from Song et al.;
this project does not claim the shrinkage refinement as novel.

**Downstream identity metric, leakage-free split (added in D28).** All results above use
same-minus-different cosine separation, not retrieval accuracy. A leakage-free 3-fold
cross-validation across the three independent WILDTRACK clips, evaluated with Rank-1 accuracy
and MRR (58 pooled test queries; see `docs/research_log.md` D28), found per-camera centering
raising Rank-1 from 62.1% to 65.5% and MRR from 0.734 to 0.756, with zero queries made worse
and 2 made better (exact sign test p=0.5, not significant on its own). In that same test,
data-derived shrinkage was numerically identical to plain per-camera centering in every fold
(bias pools of 90-125 samples/camera, well above the regime where shrinkage is meant to
matter) -- it added no measured value there. A single, non-cross-validated held-out split
(clip 1 alone, 15 queries) showed no improvement from any centering method at all
(raw = per-camera = shrink = 7/15; global-mean was worse, 6/15), underscoring how sensitive
small-query retrieval tests are to the specific split and why the pooled 3-fold result, not
any single split, should be treated as the more informative of the two.

**Low-N Rank-1 result (added in D29).** The dedicated low-N version of this protocol is now
complete. Restricting the bias pool to N=3,5,7,10,15,20 calibration tracks/camera (20 seeds,
58 pooled cross-camera queries per seed, one Rank-1 accuracy number per seed to avoid
pseudo-replication) and comparing shrinkage against per-camera centering with a paired
Wilcoxon signed-rank test: shrinkage beat per-camera centering at N=3 (+0.031, p=0.0013),
N=5 (+0.019, p=0.0118), N=7 (+0.014, p=0.0079), N=10 (+0.009, p=0.0392), N=15 (+0.010,
p=0.0150), and was statistically indistinguishable from it at N=20 (+0.003, p=0.59) --
exactly the convergence the shrinkage weight `w=n/(n+k)` predicts as n grows. Shrinkage beat
raw and global-mean centering at essentially every N (p <= 0.02 in all but one case). Under
a strict Bonferroni correction for the 18 comparisons run, only the N=3 shrink-vs-percam
result survives; the comparison set was specified from the formula's own prediction rather
than chosen post hoc, and the monotonic decay of the effect from N=3 to N=20 is itself
corroborating evidence, but this remains a single-dataset (WILDTRACK), single-camera-pair,
few-percentage-point result. Full writeup: `docs/research_log.md` D29. This is the first
result in this note's history to combine a genuine retrieval metric, a leakage-free split,
cross-validation pooling, and a correctly-sized statistical test, and it supports shrinkage's
core claim (a real, if modest, advantage over plain per-camera centering specifically in the
low/moderate-N regime) more strongly than any earlier separation-metric result in this note.
It is not yet replicated on a second dataset or camera pair.

**Cross-dataset replication attempt (D30): the low-N advantage over per-camera centering does
NOT replicate on MTMMC.** The same matched protocol (fixed identity-disjoint evaluation set,
N-sweep bias pool, 20-seed paired Wilcoxon test) was run on MTMMC (c05-c07, c06-c07; 51/33
shared identities from dense `gt.txt` annotations, not the earlier 15-18-crop scripts). Camera-
bias correction again strongly and significantly beat raw at every N (p<=0.001), replicating
the *core* effect a second time. But the specific claim above -- shrink beating per-camera
significantly at low N, converging by N~20 -- did not hold: on MTMMC, shrink vs. per-camera was
statistically indistinguishable at N=3, 5, 7 (p=0.44-0.94) and only became significant at N=10
and N=15 (p=0.0075, p=0.0023) -- the opposite shape from WILDTRACK. This note's headline
low-N-advantage claim must therefore be read as WILDTRACK-specific and explicitly
not-yet-generalized, not as a dataset-general property of the method. Full writeup:
`docs/research_log.md` D30.

## References

- James, W. and Stein, C. (1961). "Estimation with Quadratic Loss." *Proceedings of the
  Fourth Berkeley Symposium on Mathematical Statistics and Probability*, Vol. 1, pp.
  361-379. University of California Press.
- Song, M., Park, J.-W., and Lee, J.-S. (2025). "Exploring the Camera Bias of Person
  Re-identification." *ICLR 2025* (Spotlight). arXiv:2502.10195. (Author name corrected
  2026-09-25 after a direct search confirmed the actual authors; earlier entries in this
  project's documents cited this paper as "Woo et al.," an uncaught misattribution.)
- (DART3, 2025). "DART3: Leveraging Distance for Test Time Adaptation in Person
  Re-Identification." arXiv:2505.18337. Cited here specifically as evidence that the most
  direct, recent follow-up to Song et al. does not use shrinkage estimation.
- Khoshsirat, S. et al. (2024). "Improving Normalization with the James-Stein Estimator."
  *WACV 2024*. arXiv:2312.00313.
- This project's own research log, `docs/research_log.md`, entries D05-D09 (WILDTRACK
  gait/appearance baselines), D07/D20/D22 (camera-bias centering, three independent
  replications), D23 (a retracted, incorrect "global beats per-camera" claim -- kept in the
  log, not deleted, per this project's convention of dated corrections), D24 (the
  literature-driven correction of D23 and the sample-size floor), D25 (the initial,
  less-rigorous shrinkage pilot this note supersedes with a wider, more careful sweep).







