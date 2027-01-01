# Bayesian Convolutional Sparse Coding

Fast variational Bayesian convolutional sparse coding (VB-CSC) in NumPy/SciPy + numba, evaluated on
the [BEANS-Next](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next) bioacoustics benchmark.

Everything is inferred, including the noise level, sparsity rate and code scale: there is no λ to tune.
On 4 CPU cores the trained model encodes audio at **~119× real time** (18.7 h of BEANS-Next audio in 9.4 min).

## Results at a glance

An unsupervised 64-atom dictionary, trained on 8–40 h of unlabelled audio and encoding at 80–120× real time on
4 CPU cores, gives features that match or beat current **zero-shot** audio-language models (ALMs) on 4 of the 5
BEANS-Next Tier 4 tasks. Against an ALM **fine-tuned** for those tasks, it is level on unseen-species matching and close on
DCASE detection. Published numbers are from the BEANS-Next paper ([arXiv 2610.10663](https://arxiv.org/abs/2610.10663),
Tables 4 and 6); details and caveats are in "Comparison with published results".

| Task (metric) | Best zero-shot ALM | NatureLM-audio, fine-tuned | Ours (label use) |
|---|---:|---:|---:|
| Unseen-species 4-way (accuracy) | 0.480 (Qwen3-Omni) | 0.650 | **0.668 ± 0.012** (none) |
| Giant-otter 4-way (accuracy) | 0.535 (Qwen3-Omni) | **0.645** | 0.545 (none) |
| Crow 4-way (accuracy) | 0.620 (Qwen3-Omni) | **0.715** | 0.598 ± 0.010 (none) |
| DCASE few-shot detection (macro-F1) | 0.327 (Qwen3-Omni) | **0.452** | 0.437 ± 0.016 (CV threshold) |
| Gibbon few-shot detection (macro-F1) | 0.176 (NatureLM-audio v1.1) | 0.243 | **0.326** log-mel, 0.320 BCSC (none) |
| Mammal presence (accuracy, %) | 67.1 (AF-Next) | **87.9** | 77.2 ± 1.0 (CV probe) |
| Insect presence (accuracy, %) | 75.5 (AF-Next) | **93.4** | 81.8 ± 1.3 (CV probe) |

The unseen-species and crow rows are one configuration, chosen on a separate dev set. Each other row of "ours" is the best
of our configurations, so read those as an upper envelope. 4-way matching is label-free, like the ALMs. Detection and presence fit a threshold or a linear probe on the task's own labels by 5-fold CV, so
those rows are not like-for-like with zero-shot models. The gibbon score comes from a detector that contrasts the
query with the prompt's background clips and works as well on plain log-mel. Its "answer all references" rule is
tailored to how that task is built. With n = 200 per task, the standard error of an accuracy near 0.5 is ±0.035, so the
lead on unseen species is within noise. The spread is over 3 dictionary seeds.

**Two of these tasks can be answered in part from recording conditions**, by any system that picks them up. On DCASE,
answering with every reference from the query's recording project scores 0.453, so a score near 0.45 does not show
that a system recognises the calls. In unseen species, the right reference often comes from the query's own recording
session, and choosing the reference with the nearest archive number scores 0.549 without any audio. We score 0.781
when the right reference comes from the same session and 0.570 when it does not. Details are in "Matching in a learned
space" and "Presence and detection in the learned space".

**What helped, measured against the K = 64, L = 32, 8.3 h dictionary, mean over 3 seeds unless noted:**

| Change | Effect |
|---|---|
| **Matching in a learned space**: label-free same-source model, band correlations, loudest crops (vs cosine on code + log-mel) | +0.105 [+0.058, +0.153] on unseen species and crow; +0.153 [+0.131, +0.177] on a new 785-recording dev set |
| Greedy windowed CAVI E-step (vs sequential CAVI) | >10× faster to the same ELBO, sparser and better optimum |
| Unrectified (median-subtracted) front end | Modest, consistent gain over the rectified one |
| Re-seeding dead atoms with typical usage statistics | No dead atoms at K = 64 or 128 (was 28 / 128) |
| Combining code statistics with log-mel statistics | The most consistent gain: +0.03 on matching |
| Mixed atom lengths {8, 16, 32, 64} with log-mel | +0.020 on matching, every seed; under one standard error |
| 39.6 h corpus (vs 8.3 h), equal compute | +0.024 on matching with log-mel (2 seeds, about one SE); insect AUC slightly lower; does not stack with mixed lengths |
| 128 atoms instead of 64 in the learned space (3 matched pairs of dictionaries) | +0.008 [+0.003, +0.013] on the dev set; the best of them changes nothing on the benchmark (−0.002 [−0.024, +0.021]); half the speed |
| K = 128 on 39.6 h, code alone (vs K = 64 on 39.6 h) | +0.035 on matching (about 1.5 SE); nothing once log-mel is added; half the speed |
| Label-free contrast detector on gibbon | 0.326 vs 0.227 for "all references" (bootstrap 95% CI of the gain: 0.071–0.132) |
| Nested-CV choice of the presence probe's L2 strength | Removes K = 128's apparent presence deficit (probe overfitting) |

**What did not help (all within noise or worse):** temporal pooling (multi-scale, modulation and co-occurrence
statistics), a learned second-layer CSC pooling, a slower-forgetting dictionary update, PCEN, a Student-t likelihood
(lower insect AUC on every seed), longer training on the larger corpus, 39.6 h instead of 8.3 h of training audio in
the learned space (−0.000 [−0.003, +0.003]), uniform 64-frame atoms (same matching gain as mixed lengths but lower
insect AUC), training the atoms to tell recordings apart (no better than random moves of the atoms), the learned
matching space for presence (no change on mammals, insect AUC −0.029 [−0.049, −0.011]) and for detection (no change on
gibbon; on DCASE it only recognises the recording project), and, for gibbon, reference-conditioned dictionaries, DTW
over code sequences and call-type separation.

**Lessons.** Seed-to-seed spread (about ±0.02–0.03) is as large as most effects, so every comparison above averages 3
dictionary seeds. The 4-way tasks are too small to choose between methods. The species dev set
(`results/devset_species.csv`) resolves differences of about 0.01 and shares no recording with an evaluated task. How
features are compared mattered more than any change to the dictionary. Training is deterministic for a given code
version. The first detection results used a per-example set-F1, which made detection look unsolved. Under the
benchmark's label-wise macro-F1, DCASE detection is well above the trivial answers, but recognising the recording
project alone does as well (0.453). The default model remains `models/bcsc_k64_l32_median_v2.npz` (K = 64, L = 32, 8.3
h), with the matcher `models/same_source_k64_l32_median_v2.npz`. In the learned space 128 atoms gain a little on the
dev set, but not visibly on the benchmark, and they take twice as long.

## Model

A multichannel signal `x_b ∈ R^{C×N}` (here: C = 64 mel bands × N frames of 10 ms) is modelled as

```
x_b = Σ_k d_k ⊛ z_bk + e_b,                 e_b ~ N(0, β_b⁻¹ I),         β_b ~ Gamma(c0, d0)
z_bkt = s_bkt · w_bkt,   s ~ Bernoulli(π_k),  w ~ N(0, α_k⁻¹),   π_k ~ Beta(e0, f0),  α_k ~ Gamma(a0, b0)
```

The atoms `d_k ∈ R^{C×L}` (unit norm) are point-estimated (VB-EM). Each recording gets its own noise
precision β_b. Each atom learns its own firing rate π_k and amplitude scale α_k. The posterior is
mean-field, `q(z_i) = γ_i N(m_i, v) + (1 − γ_i) δ₀`, with Gamma/Beta factors for the precisions and rates.
An ARD prior (`prior="ard"`, `z ~ N(0, α_bkt⁻¹)`, Student-t marginal) is also implemented.

## What makes it efficient

| Design choice | Effect |
|---|---|
| Codes only at *valid* positions (each atom fully inside the window) | Zero-padded circular FFT convolution becomes *exactly* the linear model: no masks, no wrap-around |
| All operators in the Fourier domain: `Dᵀx` via one batched `(F,K,C)@(F,C,B)` product, `DᵀD` via precomputed per-frequency `K×K` Gram | One E-step resync costs `O(BKP log P + BFKC)` |
| Spike-and-slab E-step: **windowed greedy CAVI** (numba). Keep `c = Dᵀr` for every atom and shift. Score every coefficient's exact closed-form ELBO gain. In each length-L window apply the best update, then patch `c` locally with the `K×K×(2L−1)` atom cross-Gram | Exact coordinate ascent, so the ELBO never decreases. Work goes only where the posterior changes |
| Windows are 3-coloured (w and w+3 never touch the same correlations), so every window of a colour in every signal runs in parallel. Dirty flags skip unchanged windows. A closed-form `u²` threshold skips switched-off coefficients without any `exp`/`log` | One long recording parallelises like a batch. Sweeps after the first are almost free |
| ARD E-step: under factorised `q(z)` the ELBO is jointly quadratic in all means, so they are solved together with warm-started, Jacobi-preconditioned CG | Fully parallel and monotone |
| Dictionary step: the expected normal equations reduce to `K×K` cross-correlations of `E[z]` at lags `\|τ\| < L`, plus posterior variances on the diagonal. These are computed by FFT, accumulated online with forgetting, and solved with one `(KL×KL)` Cholesky for all C channels | Exact M-step at `O((KL)³)` per minibatch, independent of data size |
| Spectrogram-domain atoms (64 bands × 0.32 s) instead of waveform atoms | One atom replaces hundreds of phase/pitch-shifted waveform atoms. Codes are 1-D in time |
| Deterministic annealing of the likelihood during learning (β → τβ, τ: 0.1 → 1) | Escapes the poor local optima of (VB-)EM dictionary learning |

### Measured: greedy CAVI vs textbook mean-field CAVI

Both optimise the same spike-and-slab ELBO on the same 32 × 4 s crops with the same trained
dictionary; only the update schedule differs (`benchmarks/efficiency.py`, 4 CPU cores):

| Schedule | Wall time | ELBO | Active coefficients |
|---|---:|---:|---:|
| Greedy windowed CAVI, 1 round | 0.25 s | −562 k | 5.9 k |
| Greedy windowed CAVI, 6 rounds (default) | 1.3 s | −453 k | 14.0 k |
| Greedy windowed CAVI, 12 rounds | 2.5 s | −442 k | 15.0 k |
| Sequential CAVI over all coefficients, 8 sweeps | 2.6 s | −578 k | 31.4 k |

The greedy schedule reaches in 0.25 s an ELBO that sequential CAVI has not reached after 2.6 s, so it is
more than 10× faster to the same bound. It also ends at a much better optimum with half as many active
coefficients. Sequential sweeps from a zero start switch on too many coefficients early.

### Why spike-and-slab rather than ARD

Both are implemented and tested. The CG/ARD E-step is the fastest, but per-coefficient ARD shrinks weakly.
Its coordinate fixed point is `α = S²/(Q² − S)`, the same as Tipping–Faul fast-SBL, so any coefficient
with `Q² > S` survives, including ~30% of pure-noise coefficients. Dictionary learning under ARD then
stalls: slightly wrong atoms plus many small coefficients already fit the data, and β climbs to the true
noise level with wrong atoms. The spike-and-slab Occam factor `√(α/(βn+α))` gives genuine zeros. With a
known dictionary it recovers the true number of activations and the true noise precision within a few
percent (`tests/test_model.py`).

## BEANS-Next evaluation

BEANS-Next is built for audio-language models: 45 tasks posed as text prompts, many with free-text
answers. An unsupervised representation can answer three kinds of task directly, and those are what we evaluate:

* **Tier 4 n-way matching** (crow / giant-otter / zebra / unseen-species 4-way): *label-free*. Pick the
  reference whose pooled posterior features are most cosine-similar to the query. Scored as accuracy, like the benchmark.
* **Tier 4 few-shot detection** (gibbon / dcase): a reference is "present" if its similarity to the
  best-matching window of the query exceeds a threshold. The threshold is chosen by 5-fold CV over
  examples (this uses labels). The tables in the sections below use a per-example set-F1 (`None` vs `None` = 1).
  **That is not the benchmark's metric.** BEANS-Next scores detection with label-wise macro-F1. All dictionaries
  are rescored that way in "Comparison with published results" below.
* **Tier 2 presence** (mammal / insect): logistic-regression probe on clip features, with 5-fold stratified CV (uses labels).

Clip features from the posterior, per atom: log mean `E[z²]`, expected activations per second (Σγ), and
log peak `E[z²]`. That makes 192 features for K = 64.

**Baseline:** per-band mean/std/max of the *same* log-mel input (also 192 features), under the identical
protocol. This isolates what the sparse code adds. Features are standardised per task over all of its
clips (label-free).

**Dictionary training data:** 800 clips (8.3 h) from `t2-captioning` (Xeno-canto + iNaturalist) and
`t3-structural-captioning` (soundscapes). These are tasks we do not evaluate. Any example sharing a source
recording with an evaluated task is removed. No labels are used.

### Results (L = 32 frames = 0.32 s, spike-and-slab, unrectified front end)

| Task | n | Metric | Chance / trivial | Log-mel stats | BCSC K=64 | BCSC K=128 | K=64 + log-mel | K=128 + log-mel |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| crow-4way | 200 | acc | 0.25 | 0.435 | 0.485 | **0.530** | 0.490 | 0.520 |
| giant-otter-4way | 200 | acc | 0.25 | 0.460 | 0.485 | 0.510 | 0.530 | **0.570** |
| zebra-4way | 40 | acc | 0.25 | **0.625** | 0.475 | 0.450 | 0.500 | 0.525 |
| unseen-species-4way | 200 | acc | 0.25 | 0.530 | 0.560 | 0.550 | **0.585** | 0.580 |
| *mean of 4-way* | | | 0.25 | 0.513 | 0.501 | 0.510 | 0.526 | **0.549** |
| gibbon-fewshot-detection | 200 | set-F1 (CV thr.) | **0.545** (always `None`) | 0.530 | 0.540 | 0.530 | **0.545** | 0.540 |
| dcase-fewshot-detection | 200 | set-F1 (CV thr.) | 0.450 (always `None`) | 0.425 | 0.480 | 0.475 | 0.460 | **0.518** |
| mammal-presence | 448 | acc / AUC (5-fold probe) | 0.50 | 0.743 / 0.801 | **0.772** / 0.822 | 0.754 / 0.806 | 0.741 / **0.825** | 0.759 / 0.814 |
| insect-presence | 636 | acc / AUC (5-fold probe) | 0.50 | 0.799 / 0.881 | 0.802 / 0.882 | 0.764 / 0.853 | **0.807 / 0.897** | 0.803 / 0.883 |
| *encoding speed* | | × real time, 4 CPUs | | | 112 | 57 | | |

Raw numbers: `results/beans_next_k64_l32_median_v2.json` (K=64), `results/beans_next_k128_l32_median.json`
(K=128) and `results/beans_next_k64_l32_median.json` (log-mel baseline), with matching `results/eval_*.log`.

### Dictionary size

K = 128 doubles the encoding cost (57× vs 112× real time) and the training time (18.5 vs 8 min), and its
gains are small and inconsistent. On 4-way matching it is up about 0.02 alone and 0.02 combined with
log-mel, within noise. On presence it is *worse* alone (insect AUC 0.853 vs 0.882); 384 features for
448–636 examples may be overfitting the probe, or the extra atoms split events into less stable statistics.
Its one notable result is dcase detection combined with log-mel: 0.518 vs 0.45 for always answering `None`,
about two standard errors and the only detection result clearly above the trivial answer. K = 64 remains the
better default on cost and consistency. A 3-seed follow-up on both corpora is in "K = 128 with more data" below.
There the presence deficit turns out to be probe overfitting: with the probe's L2 strength chosen by nested CV, K = 128 ties K = 64.

### Fixing atom re-seeding

The first K = 128 run ended with 28 of its 128 atoms dead. Atoms with no usage were re-seeded from data
patches but kept their learned inclusion rate π_k ≈ 0, so the E-step never switched them on and they died
again. Re-seeded atoms now inherit the usage statistics of a typical (median) atom, and are seeded from
the highest-energy of 8 candidate patches. After the fix, neither size ends training with dead atoms.
For K = 64 the fix alone moved the posterior features' 4-way mean from 0.463 to 0.501, mostly via zebra
(n = 40), and insect AUC from 0.877 to 0.882. The pre-fix K = 64 run is `results/beans_next_k64_l32_median.json`.

### Temporal pooling

Global pooling discards *when* atoms fire. `bcsc/features.py` adds three blocks of temporal statistics of
the posterior code, which can be combined with the global block (`--methods bcsc:global+cooc`, etc.):

* **multiscale** (128 features): std and max over 0.5 s windows (hop 0.25 s) of each atom's log windowed energy.
  This captures burstiness versus steady use.
* **modulation** (384): normalised autocorrelation of each atom's activation probability at lags of 20–640 ms.
  This captures call repetition rates.
* **cooc** (4096): log co-activation of atom pairs within ±160 ms, plus the after-minus-before asymmetry.
  This captures atom sequences.

Each block is weighted by `sqrt(D / (n_blocks · d_block))` after standardisation, so every block contributes
equally to cosine similarity and to the probe's L2 penalty regardless of its size. Same K = 64 dictionary and protocol
as the main table. The presence numbers here come from a rerun with block weighting, so they differ in the third
decimal from the main table.

| Features | 4-way mean | 4-way mean (excl. zebra) | gibbon F1 | dcase F1 | mammal acc / AUC | insect acc / AUC |
|---|---:|---:|---:|---:|---:|---:|
| log-mel stats | 0.512 | 0.475 | 0.530 | 0.425 | 0.748 / 0.801 | 0.799 / 0.881 |
| BCSC global | 0.501 | 0.510 | 0.540 | 0.480 | 0.770 / 0.822 | 0.802 / 0.885 |
| + multiscale | 0.471 | 0.487 | 0.535 | 0.473 | 0.761 / 0.818 | 0.789 / 0.877 |
| + modulation | 0.501 | 0.518 | 0.535 | **0.492** | 0.748 / 0.800 | 0.766 / 0.861 |
| + cooc | 0.459 | 0.487 | **0.545** | 0.420 | **0.783 / 0.833** | 0.807 / 0.883 |
| + all three | 0.463 | 0.492 | 0.530 | 0.465 | 0.761 / 0.818 | 0.778 / 0.874 |
| BCSC global + log-mel | **0.526** | **0.535** | **0.545** | 0.460 | 0.741 / 0.825 | **0.810 / 0.900** |
| all blocks + log-mel | 0.502 | 0.528 | 0.540 | 0.448 | 0.752 / 0.827 | **0.810 / 0.900** |

**Temporal pooling does not help.** None of the blocks beats global pooling by more than the noise floor (±0.035 on
the 4-way tasks, about ±0.02 on presence). Multiscale and co-occurrence statistics *hurt* label-free matching,
mostly on zebra (0.375 with cooc). There the query and references are only ~0.25 s calls, so 160 ms co-occurrence
counts are dominated by noise. Modulation is neutral on matching and gives the best dcase score (0.492), but costs
0.02 insect AUC. Co-occurrence gives the best mammal probe (+0.011 AUC), within noise. The combination with log-mel
remains the best overall, and adding the temporal blocks to it does not improve it.

The likely reason is that the 0.32 s atoms already encode most of the within-call temporal structure that
distinguishes these species. Longer-range statistics are estimated from few events per clip,
so they mostly add variance. Global pooling remains the default. Raw numbers: `results/beans_next_k64_temporal.json`
and `results/eval_k64_temporal.log`.

### Multi-scale atoms

The dictionary can mix atom lengths (`BayesianCSC(64, atom_len=[8]*16 + [16]*16 + [32]*16 + [64]*16)`).
Each atom is stored zero-padded to the longest length L = max L_k, with support [0, L_k):

* **Codes.** Codes of atom k live at its own valid positions t ∈ [0, N − L_k], so short atoms reach the end
  of the clip. Such a code touches only observed frames, so the zero-padded circular FFT model stays *exact*,
  with no masks. `Posterior.valid` is now per atom, with shape (B, K, P).
* **E-step.** The greedy kernel keeps windows of length L, the longest atom. That bounds every pairwise
  interaction, so the 3-colouring stays valid. Each atom is scanned only at its valid positions. After an
  update of atom k, the correlations of atom k′ are patched only over the lags where the two supports can
  overlap, j ∈ [L − L_k′, L − 1 + L_k). The cross-Gram Ω is set exactly to zero outside that range, which
  removes FFT round-off, so the restricted patch is the same as the full one.
* **M-step.** The normal equations are assembled and solved only for the Σ_k L_k supported coefficients:
  1920 unknowns for {8, 16, 32, 64} × 16, against 2048 for 64 × 32. The support constraint is therefore
  exact, not a projection.
* **Initialisation and re-seeding.** Atoms are seeded with length-L_k patches. Each atom's prior inclusion
  rate starts at 1/(K L_k).

With a single length, the new code gives bit-identical posteriors to the previous version (checked on 24
pretraining clips). Tests cover the operators and adjoint with mixed lengths, the masked Ω against `DᵀD`,
ELBO monotonicity, noise and sparsity recovery, agreement of the greedy and sequential engines, and atom
recovery with two 6-frame and two 16-frame true atoms.

The mixed-length recovery is non-convex, like the single-length case. Over 4 seeds, a {9, 20}-frame
dictionary recovered 11 of 16 true atoms at cosine ≥ 0.97, with the worst atom per seed at 0.61–0.84.
A 20-frame-only dictionary on the same data recovered 12 of 16, with the worst at 0.58–1.0.

**Cost.** Head to head on the same machine (2.1 h of pretraining audio, 4 cores), K = 64 with
{8, 16, 32, 64} × 16 encodes at 95–96× real time, the same as K = 64 with L = 32 (96–99×). Over the whole
evaluation it ran at 99× real time; the 112× in the main table was measured in an earlier session. Training took
528 s, against 476 s for L = 32.

**Results.** K = 64, 16 atoms of each length {8, 16, 32, 64} (0.08–0.64 s). Same corpus, schedule, front
end and protocol as the main table.

| Features | crow | otter | zebra (n=40) | unseen | 4-way mean | mean excl. zebra | gibbon F1 | dcase F1 | mammal acc / AUC | insect acc / AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| log-mel stats | 0.435 | 0.460 | **0.625** | 0.530 | 0.513 | 0.475 | 0.530 | 0.425 | 0.743 / 0.801 | 0.799 / 0.881 |
| BCSC L=32 | 0.485 | 0.485 | 0.475 | 0.560 | 0.501 | 0.510 | 0.540 | 0.480 | **0.772 / 0.822** | 0.802 / 0.882 |
| BCSC multi-scale | 0.500 | 0.485 | 0.325 | 0.585 | 0.474 | 0.523 | **0.545** | 0.473 | 0.746 / 0.813 | 0.786 / 0.877 |
| BCSC L=32 + log-mel | 0.490 | 0.530 | 0.500 | 0.585 | 0.526 | 0.535 | **0.545** | 0.460 | 0.741 / **0.825** | 0.807 / 0.897 |
| BCSC multi-scale + log-mel | 0.485 | **0.545** | 0.575 | **0.610** | **0.554** | **0.547** | 0.540 | **0.505** | 0.748 / 0.823 | **0.813 / 0.901** |

Features from one length class only, using the same multi-scale dictionary and code (`bcsc@8`, etc.; each
row has 48 features, or 96 for two classes):

| Atoms used | crow | otter | zebra | unseen | gibbon F1 | dcase F1 | mammal AUC | insect AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 only | 0.365 | 0.400 | 0.525 | 0.515 | 0.535 | 0.513 | 0.797 | 0.849 |
| 16 only | 0.385 | 0.395 | 0.200 | 0.560 | 0.550 | 0.458 | 0.808 | 0.836 |
| 32 only | 0.425 | 0.450 | 0.325 | 0.560 | 0.535 | 0.470 | 0.763 | 0.750 |
| 64 only | 0.425 | 0.350 | 0.400 | 0.515 | 0.540 | 0.412 | 0.791 | 0.763 |
| 8 + 16 | 0.440 | 0.435 | 0.350 | 0.540 | 0.545 | **0.522** | 0.808 | 0.874 |
| 32 + 64 | 0.490 | 0.425 | 0.325 | 0.585 | 0.520 | 0.437 | 0.802 | 0.801 |
| 8 + 16, + log-mel | 0.445 | 0.530 | 0.500 | 0.575 | 0.545 | 0.461 | 0.816 | **0.905** |
| 32 + 64, + log-mel | 0.510 | 0.475 | 0.575 | 0.600 | 0.530 | 0.482 | 0.808 | 0.885 |

How to read this:

* **Zebra is not fixed.** Alone, the multi-scale features score 0.325 on zebra-4way, against 0.475 for L = 32
  and 0.625 for log-mel. With n = 40 (±0.075) this drop is about two standard errors. The length-class rows
  for zebra range from 0.20 to 0.525, with no trend in length, which shows how noisy this task is. The
  motivation was also partly wrong. The zebra clips are single calls of 5–114 frames (median 25, i.e.
  0.25 s), so there are no call sequences for long atoms to capture. Each clip is zero-padded to the
  longest atom, which leaves a 64-frame atom one or two positions to fire at.
* **Alone, multi-scale is a wash.** Excluding zebra, the 4-way mean is up 0.013, which is within noise.
  Presence is slightly down: mammal AUC −0.009 and insect AUC −0.005, against a noise floor of about ±0.02.
  Detection is unchanged.
* **Combined with log-mel, it is the best configuration so far,** but by margins near the noise floor. It
  has the best 4-way mean (0.554, against 0.526 for L = 32 and 0.549 for K = 128), dcase F1 0.505 (the
  trivial `None` answer scores 0.45), and insect AUC 0.901. The 4-way mean has a standard error of about
  ±0.025, so +0.028 over L = 32 is about one standard error. The two models are evaluated on the same
  examples, so this paired comparison is somewhat tighter. This table is seed 0; the seed study below
  shrinks the gap to +0.020 but shows it holds for every seed.
* **The length classes carry different information.** Short atoms (8 + 16) hold most of the presence and
  detection signal: insect AUC 0.874 and dcase F1 0.522 with 96 features. Long atoms (32 + 64) do better on
  crow and unseen-species matching but are poor on insect presence (0.801). Neither half alone matches the
  full multi-scale dictionary on matching, so the lengths are complementary rather than redundant.

Raw numbers: `results/beans_next_k64_ms8-64_median.json` and `results/beans_next_k64_ms8-64_bylen.json`, with
logs `results/eval_k64_ms8-64_*.log` and `models/train_k64_ms8-64_median.log`.

**Seeds and a uniform L = 64 control.** Both dictionaries were retrained with seeds 1 and 2 (seed 0 is the
table above; for L = 32 it is the `v2` model). A uniform L = 64 dictionary (seeds 0–2) separates "longer
atoms" from "mixed lengths". Mean ± standard deviation over the 3 seeds:

| Features | 4-way mean | mean excl. zebra | zebra (n=40) | dcase F1 | mammal AUC | insect AUC |
|---|---:|---:|---:|---:|---:|---:|
| BCSC L=32 | 0.496 ± 0.007 | 0.509 ± 0.015 | 0.458 ± 0.029 | 0.483 ± 0.008 | **0.831 ± 0.010** | **0.872 ± 0.019** |
| BCSC multi-scale | 0.489 ± 0.024 | 0.519 ± 0.005 | 0.400 ± 0.109 | 0.491 ± 0.023 | 0.816 ± 0.005 | 0.870 ± 0.007 |
| BCSC L=64 | 0.496 ± 0.050 | 0.523 ± 0.002 | 0.417 ± 0.201 | 0.486 ± 0.030 | 0.815 ± 0.024 | 0.851 ± 0.014 |
| BCSC L=32 + log-mel | 0.530 ± 0.005 | 0.526 ± 0.012 | 0.542 ± 0.038 | 0.484 ± 0.022 | **0.831 ± 0.006** | **0.897 ± 0.011** |
| BCSC multi-scale + log-mel | **0.550 ± 0.006** | **0.544 ± 0.003** | **0.567 ± 0.014** | 0.489 ± 0.033 | 0.824 ± 0.003 | 0.896 ± 0.005 |
| BCSC L=64 + log-mel | 0.543 ± 0.007 | 0.541 ± 0.004 | 0.550 ± 0.025 | 0.467 ± 0.034 | 0.825 ± 0.022 | 0.887 ± 0.008 |

Gibbon F1 is 0.52–0.55 in every run and is left out. Training took 513–576 s for multi-scale, 592–598 s
for L = 32 (seeds 1, 2) and 634–711 s for L = 64.

* **The combined gain is consistent across seeds.** Every multi-scale + log-mel seed (0.542–0.554) beats
  every L = 32 + log-mel seed (0.526–0.535) on the 4-way mean. The mean gap is +0.020. Seed-to-seed spread
  (±0.006) is much smaller than the test-sample error (±0.025 for the mean), so that error still dominates.
  The gain is real for this test set but modest.
* **The seed-0 zebra drop was mostly seed noise.** Multi-scale zebra (features alone) ranges 0.325–0.525
  over seeds, against 0.425–0.475 for L = 32. L = 64 alone ranges 0.225–0.625, so zebra with BCSC features
  alone says little about atom length. With log-mel, multi-scale is 0.550–0.575 on every seed.
* **The matching gain comes from long atoms, not from mixing.** Over 3 seeds, uniform L = 64 matches
  multi-scale on matching: 0.543 vs 0.550 combined, and 0.523 vs 0.519 alone excluding zebra. Both beat
  L = 32. The difference is insect presence. Alone, L = 64 scores 0.851 ± 0.014, against 0.870 ± 0.007 for
  multi-scale and 0.872 for L = 32; all three L = 64 seeds are below all three multi-scale seeds. With
  log-mel the gap shrinks to 0.887 vs 0.896, which is within noise. Mammal AUC does not separate them.
  So mixing lengths keeps the long-atom matching gain and, mainly for BCSC features alone, avoids an insect
  presence cost. That fits the per-length ablation, where short atoms carry presence. L = 64 is also the
  slowest to train.
* **Features alone, multi-scale is still a wash** against L = 32: slightly better matching excluding zebra
  (+0.010), slightly worse mammal AUC (−0.015), all within noise.
* **Same seed, different code, different dictionary.** The L = 32 seed-1 run here and the 8.3 h seed-1 run under
  "Training data size" use the same corpus, settings and seed, but were trained before and after the multi-scale
  change. Their training logs agree up to batch 50 and then drift apart, and features alone give 4-way means of
  0.489 and 0.465. The cause was a dtype slip: the multi-scale initialisation left the slab scale `qb` in float32,
  so E[log α] was off by about 6·10⁻⁸ until the first hyperparameter update. Online VB-EM amplifies that
  round-off (dictionary differences of 2·10⁻⁷ after batch 1 and 10⁻² after batch 4). It is now fixed, and the
  current code reproduces the old single-length training bit for bit over 80 batches. Training was always
  deterministic for a given code version: the E-step's parallel windows write disjoint ranges, and repeated runs
  give identical dictionaries. The two runs are therefore a clean measure of how far a perturbation at round-off
  level moves the results, which is about as far as a change of seed. The multi-scale, L = 32 (seeds 1, 2) and
  L = 64 models above were trained with the float32 `qb`. They are valid draws, but the fixed code will not
  reproduce them exactly.

Raw numbers: `results/beans_next_k64_{l32_median,ms8-64_median,l64_median}_s{1,2}.json` and
`results/beans_next_k64_l64_median.json`, with matching `results/eval_*.log`, `models/train_*.log` and models.

### Training data size

Does a larger, more diverse unlabeled corpus give better posterior features? The 8.3 h corpus (800 clips) was
grown to **39.6 h (4,763 clips)**, a strict superset of it. The additions come from tasks we do not evaluate:
1,400 more `t2-captioning` examples, the rest of `t3-structural-captioning` (soundscapes), plus `t2-behavior`
(Xeno-canto), `amphibian-presence` (frogs, iNaturalist), `f0-mean-seen-taxa` (hummingbirds, canids, orangutans,
owls, …), `t3-vocalization-presence-binary` (BirdVox night flight calls) and `t3-species-count-oe`
(nocturnal migration / Powdermill soundscapes). As before, examples that share a source recording with an evaluated task
are dropped. The filter compared recording ids only, and missed a few iNaturalist recordings that have no id here: 26 of
the 4,763 clips (4 of the 800 in the 8.3 h corpus) come from recordings that mammal- or insect-presence also use. This
changes no result noticeably; see "Limitations and next steps". By source,
the corpus is 69% Xeno-canto and 15% iNaturalist focal recordings (the latter including 3.5 h of amphibians), 12% soundscapes
(BirdEep, Powdermill, nocturnal migration), 3% BirdVox night flight calls and 0.3% F0-bioacoustic calls (0.1 h).
The clip lists are `results/pretrain_clips_8h.txt` and `results/pretrain_clips_40h.txt`.

Only the data changed. Front end, hyperparameters, annealing schedule and seed are the same. Each corpus was trained
with the original 300 batches (same compute: 300 × 32 crops of 4 s is 10.7 h of crops, 1.3 passes over 8.3 h but a quarter of 39.6 h) and with
batches scaled by 4.8× (1430 for K = 64, 1910 for K = 128). Because the first result looked like noise, each K = 64,
300-batch dictionary was also retrained with a second seed. No run ended with dead atoms. The K = 128, 39.6 h
dictionary does have a long tail of rarely used atoms: 23 of 128 have inclusion rate π_k < 10⁻³, that is, fewer than
0.1 expected onsets per second, against 2 of 128 for the 8.3 h K = 128 dictionary. The K = 64 dictionaries have at most 2.

*Posterior features alone* (last column: explained variance of a 4 s crop of evaluated-task audio, mean over the 8 tasks,
128 crops each, `benchmarks/beans_next/heldout_fit.py`):

| Corpus | K | Batches | Seed | 4-way mean | 4-way excl. zebra | zebra (n=40) | gibbon F1 | dcase F1 | mammal acc / AUC | insect acc / AUC | Held-out EV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8.3 h | 64 | 300 | 0 | 0.501 | 0.510 | 0.475 | 0.540 | 0.480 | 0.772 / 0.822 | 0.802 / 0.882 | 0.766 |
| 8.3 h | 64 | 300 | 1 | 0.465 | 0.487 | 0.400 | 0.540 | 0.480 | 0.728 / 0.800 | 0.775 / 0.851 | 0.761 |
| 39.6 h | 64 | 300 | 0 | 0.519 | 0.517 | 0.525 | 0.535 | 0.490 | 0.770 / 0.836 | 0.759 / 0.849 | 0.766 |
| 39.6 h | 64 | 300 | 1 | 0.490 | 0.520 | 0.400 | 0.540 | 0.470 | 0.743 / 0.806 | 0.767 / 0.848 | 0.772 |
| 39.6 h | 64 | 1430 | 0 | 0.479 | 0.505 | 0.400 | 0.538 | 0.512 | 0.750 / 0.812 | 0.802 / 0.866 | 0.773 |
| 8.3 h | 128 | 400 | 0 | 0.510 | 0.530 | 0.450 | 0.530 | 0.475 | 0.754 / 0.806 | 0.764 / 0.853 | 0.811 |
| 39.6 h | 128 | 1910 | 0 | 0.524 | 0.540 | 0.475 | 0.535 | 0.471 | 0.737 / 0.804 | 0.808 / 0.882 | 0.808 |

*Posterior features + log-mel statistics:*

| Corpus | K | Batches | Seed | 4-way mean | 4-way excl. zebra | zebra (n=40) | gibbon F1 | dcase F1 | mammal acc / AUC | insect acc / AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8.3 h | 64 | 300 | 0 | 0.526 | 0.535 | 0.500 | 0.545 | 0.460 | 0.741 / 0.825 | 0.807 / 0.897 |
| 8.3 h | 64 | 300 | 1 | 0.522 | 0.538 | 0.475 | 0.540 | 0.493 | 0.743 / 0.824 | 0.803 / 0.881 |
| 39.6 h | 64 | 300 | 0 | 0.538 | 0.542 | 0.525 | 0.540 | 0.480 | 0.770 / 0.832 | 0.802 / 0.888 |
| 39.6 h | 64 | 300 | 1 | 0.559 | 0.562 | 0.550 | 0.540 | 0.508 | 0.739 / 0.819 | 0.802 / 0.886 |
| 39.6 h | 64 | 1430 | 0 | 0.531 | 0.517 | 0.575 | 0.535 | 0.488 | 0.721 / 0.807 | 0.805 / 0.887 |
| 8.3 h | 128 | 400 | 0 | 0.549 | 0.557 | 0.525 | 0.540 | 0.518 | 0.759 / 0.814 | 0.803 / 0.883 |
| 39.6 h | 128 | 1910 | 0 | 0.557 | 0.535 | 0.625 | 0.545 | 0.510 | 0.721 / 0.816 | 0.816 / 0.902 |

The log-mel baseline is unchanged (0.512 / 0.475 excl. zebra / 0.625 / 0.530 / 0.425 / 0.748 / 0.801 / 0.799 / 0.881).

**More data does not measurably help.** The main finding is that the seed matters as much as the data:

* **Retraining on the *same* 8.3 h corpus with a different seed** moves the posterior-feature 4-way mean by 0.036,
  mammal AUC by 0.022 and insect AUC by 0.031. That is as large as any data effect below. The K = 64 dictionary in the
  main table (seed 0) is a favourable draw: seed 1 is worse on every row except gibbon and dcase, where the two seeds tie.
* **Averaged over two seeds at equal compute (300 batches), 8.3 h → 39.6 h:** posterior features alone give 4-way mean
  0.483 → 0.504 (excl. zebra 0.498 → 0.518), dcase 0.480 → 0.480, mammal AUC 0.811 → 0.821, insect AUC 0.866 → 0.849.
  Combined with log-mel, 4-way mean is 0.524 → 0.548, dcase 0.477 → 0.494 and insect AUC 0.889 → 0.887. Both 39.6 h seeds beat both 8.3 h
  seeds on combined 4-way matching. That is the only consistent direction, but the gap (≈ 0.025) is about one standard
  error of a 4-task mean over 640 examples. Insect presence moves the other way by a similar amount.
* **Scaling the batches with the data** (1430 batches, 4× the compute) is no better than 300 batches for K = 64. It is
  worse on matching (0.479) and better only on dcase (0.512, within noise). For K = 128 the 39.6 h dictionary gains on
  insect (AUC 0.853 → 0.882) and slightly on matching (0.510 → 0.524) but nothing combined with log-mel. That is a single
  seed in each case, so it is within the spread above.
* **The held-out fit explains why.** A dictionary learned on 4.8× more and more varied audio models the evaluated
  recordings no better. Explained variance is 0.761–0.766 (8.3 h) vs 0.766–0.773 (39.6 h) for K = 64, and 0.811 vs 0.808
  for K = 128. With forgetting factor 0.9 the online M-step averages over only the last ~10 minibatches (~320 crops), and
  64–128 spectro-temporal atoms of 0.32 s are generic (onsets, harmonic stacks, chirps, broadband clicks). 8.3 h of
  birdsong-heavy audio already covers them. Doubling K adds far more held-out fit (+0.045) than 4.8× the data (≤ +0.007).

Conclusion: at this model size the dictionary is not data-limited. Gains, if any, are within the seed-to-seed spread
(about ±0.03 on 4-way matching and presence AUC). Future comparisons of dictionaries should average over several seeds.
The 39.6 h corpus is worth using only together with a change that can use it, such as more or longer atoms, a
hierarchical (second-layer) code, or a slower-forgetting M-step. The main table keeps the 8.3 h K = 64 dictionary.
Raw numbers: `results/beans_next_k64_l32_median_{40h,40h_b300,40h_b300_seed1,8h_seed1}.json`,
`results/beans_next_k128_l32_median_40h.json` and `results/heldout_fit.json`, with matching `results/eval_*.log` and
`models/train_*.log`.

### Multi-scale atoms with more data

The one untried combination: the multi-scale dictionary (K = 64, 16 atoms each of 8, 16, 32, 64 frames) trained
on the 39.6 h corpus. It uses 300 batches and seeds 0, 1, 2, the same compute as every other cell. A third seed
(seed 2) of L = 32 on 39.6 h was also added, so all four cells of the 2×2 now have 3 seeds. The 39.6 h corpus was rebuilt
from `results/pretrain_clips_40h.txt` (`data.py --from-list`). It gave the same 4,763 clips and 39.56 h. Mean ± standard deviation over 3 seeds
(`benchmarks/beans_next/seed_table.py`). Held-out EV is the explained variance from `heldout_fit.py`, as above.

*Posterior features alone:*

| Atoms | Corpus | 4-way mean | excl. zebra | zebra (n=40) | dcase F1 | mammal AUC | insect AUC | Held-out EV |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L=32 | 8.3 h | 0.496 ± 0.007 | 0.509 ± 0.015 | 0.458 ± 0.029 | 0.483 ± 0.008 | **0.831 ± 0.010** | 0.872 ± 0.019 | 0.763 ± 0.003 |
| L=32 | 39.6 h | **0.505 ± 0.014** | **0.524 ± 0.010** | 0.450 ± 0.066 | 0.488 ± 0.018 | 0.826 ± 0.018 | 0.852 ± 0.005 | **0.770 ± 0.004** |
| multi-scale | 8.3 h | 0.489 ± 0.024 | 0.519 ± 0.005 | 0.400 ± 0.109 | **0.491 ± 0.023** | 0.816 ± 0.005 | 0.870 ± 0.007 | 0.745 ± 0.004 |
| multi-scale | 39.6 h | 0.503 ± 0.019 | 0.521 ± 0.008 | 0.450 ± 0.100 | 0.473 ± 0.033 | 0.808 ± 0.006 | **0.874 ± 0.009** | 0.759 ± 0.003 |

*Posterior features + log-mel statistics:*

| Atoms | Corpus | 4-way mean | excl. zebra | zebra (n=40) | dcase F1 | mammal AUC | insect AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| L=32 | 8.3 h | 0.530 ± 0.005 | 0.526 ± 0.012 | 0.542 ± 0.038 | 0.484 ± 0.022 | **0.831 ± 0.006** | 0.897 ± 0.011 |
| L=32 | 39.6 h | 0.560 ± 0.023 | **0.555 ± 0.012** | 0.575 ± 0.066 | **0.499 ± 0.017** | 0.826 ± 0.007 | 0.887 ± 0.001 |
| multi-scale | 8.3 h | 0.550 ± 0.006 | 0.544 ± 0.003 | 0.567 ± 0.014 | 0.489 ± 0.033 | 0.824 ± 0.003 | 0.896 ± 0.005 |
| multi-scale | 39.6 h | **0.565 ± 0.017** | 0.545 ± 0.009 | **0.625 ± 0.066** | 0.479 ± 0.023 | 0.813 ± 0.011 | **0.899 ± 0.002** |

Gibbon F1 is 0.53–0.54 in every cell. Per-seed 4-way means with log-mel: L = 32 8.3 h 0.526 / 0.527 / 0.535,
L = 32 39.6 h 0.537 / 0.559 / 0.584, multi-scale 8.3 h 0.554 / 0.542 / 0.552, multi-scale 39.6 h 0.564 / 0.583 / 0.549.
The multi-scale 39.6 h dictionaries trained in 542–563 s with no dead atoms. The new L = 32 seed took 555 s.

**Noise.** One 4-way task (n = 200) has a standard error of about ±0.035. The 4-way mean has about ±0.025, or ±0.020 excluding
zebra. Zebra alone (n = 40) has ±0.075. All cells are scored on the same test examples, so differences are paired and
somewhat tighter, but every gap below is at most about one standard error.

* **The gains of the two changes do not add.** The highest 4-way mean (multi-scale on 39.6 h with log-mel, 0.565)
  comes from zebra: 0.625, which is exactly the log-mel baseline's zebra score, on 40 clips. Excluding zebra, multi-scale is
  0.544 on 8.3 h and 0.545 on 39.6 h, so more data adds nothing to it. L = 32 gains +0.029 excluding zebra
  (0.526 → 0.555), and each 39.6 h seed (0.542–0.562) beats each 8.3 h seed (0.512–0.535). On 39.6 h the multi-scale
  advantage is gone: 0.545 vs 0.555 for L = 32, with overlapping seeds. Either change alone lifts L = 32 to about
  0.545–0.555 excluding zebra. Together they stay at the same level.
* **The third L = 32 seed raised the 39.6 h estimate.** With two seeds the combined 4-way mean was 0.548 (see the previous
  section). With seed 2 (0.584, of which zebra is 0.650) it is 0.560 ± 0.023. The more-data effect for L = 32 is the most
  consistent in this table, but it is still about one standard error.
* **Features alone, all four cells tie.** The 4-way means are 0.489–0.505 and 0.509–0.524
  excluding zebra. The 39.6 h dictionaries are slightly worse on presence: mammal AUC −0.005 to −0.008, and L = 32 insect AUC −0.020.
  Multi-scale holds insect AUC (0.874).
* **Held-out fit.** Multi-scale fits evaluated audio worse than L = 32 on both corpora (EV 0.745 vs 0.763 on 8.3 h,
  0.759 vs 0.770 on 39.6 h). It uses 1,920 dictionary coefficients against 2,048, and short atoms explain less per
  onset. It gains more from data (+0.014 vs +0.007), but the extra fit does not show up in the downstream scores.
* **Not reproducible bit for bit.** Training uses threaded numba kernels, so the same seed on the same corpus can give
  different dictionaries: `bcsc_k64_l32_median_s1` and `_8h_seed1` are both seed 1 on 8.3 h, and they score 0.489 and 0.465
  on the 4-way mean (features alone). This is one more reason to average over seeds.

Conclusion: multi-scale atoms on 39.6 h are no better than either change alone. With log-mel, the best configurations
are L = 32 on 39.6 h (0.555 excluding zebra) and multi-scale on either corpus (0.544–0.545). They differ by less than
one standard error, so this benchmark cannot separate them. Multi-scale keeps a small presence advantage (insect AUC 0.899 vs 0.887 on 39.6 h).
Raw numbers: `results/beans_next_k64_ms8-64_median_40h_b300{,_seed1,_seed2}.json`,
`results/beans_next_k64_l32_median_40h_b300_seed2.json` and `results/heldout_fit_ms40h.json`, with matching
`results/eval_*.log`, `models/train_*.log` and `results/heldout_fit_ms40h.log`.

### K = 128 with more data

Does a bigger dictionary pay off once it has the 39.6 h corpus? The single-seed K = 128, 39.6 h dictionary above used
1910 batches (5,590 s). Here K = 128, L = 32 is trained on 39.6 h with **400 batches**, the same compute as the 8.3 h
K = 128 dictionary, so the data is the only change. Seeds 1 and 2 were added to the 8.3 h K = 128 dictionary, and a
K = 128 multi-scale dictionary (32 atoms each of 8, 16, 32, 64 frames) was trained on 39.6 h. Every cell has 3 seeds.
The 39.6 h corpus was rebuilt from `results/pretrain_clips_40h.txt`; it gave the same 4,763 clips and 39.56 h.
The K = 64 cells are the 300-batch ones from the previous section. Mean ± sd over seeds (`seed_table.py`).

*4-way matching (accuracy) and detection (label-wise macro-F1, CV threshold): The detection columns were rescored after merging, with the background-clip fix from "Gibbon detection".*

| Features | K | Atoms | Corpus | 4-way mean | excl. zebra | zebra (n=40) | gibbon macro-F1 | dcase macro-F1 |
|---|---:|---|---|---:|---:|---:|---:|---:|
| posterior | 64 | L=32 | 8.3 h | 0.496 ± 0.007 | 0.509 ± 0.015 | 0.458 ± 0.029 | 0.235 ± 0.008 | 0.411 ± 0.026 |
| posterior | 64 | L=32 | 39.6 h | 0.505 ± 0.014 | 0.524 ± 0.010 | 0.450 ± 0.066 | 0.239 ± 0.010 | 0.412 ± 0.014 |
| posterior | 64 | multi-scale | 39.6 h | 0.503 ± 0.019 | 0.521 ± 0.008 | 0.450 ± 0.100 | 0.237 ± 0.003 | **0.429 ± 0.019** |
| posterior | 128 | L=32 | 8.3 h | 0.520 ± 0.021 | 0.532 ± 0.002 | 0.483 ± 0.080 | 0.238 ± 0.002 | 0.392 ± 0.006 |
| posterior | 128 | L=32 | 39.6 h | **0.540 ± 0.012** | **0.542 ± 0.018** | **0.533 ± 0.076** | **0.241 ± 0.008** | 0.409 ± 0.006 |
| posterior | 128 | multi-scale | 39.6 h | 0.529 ± 0.010 | 0.530 ± 0.006 | 0.525 ± 0.025 | 0.234 ± 0.012 | 0.404 ± 0.030 |
| + log-mel | 64 | L=32 | 8.3 h | 0.530 ± 0.005 | 0.526 ± 0.012 | 0.542 ± 0.038 | 0.247 ± 0.007 | 0.412 ± 0.010 |
| + log-mel | 64 | L=32 | 39.6 h | 0.560 ± 0.023 | **0.555 ± 0.012** | 0.575 ± 0.066 | 0.247 ± 0.008 | 0.418 ± 0.013 |
| + log-mel | 64 | multi-scale | 39.6 h | **0.565 ± 0.017** | 0.545 ± 0.009 | **0.625 ± 0.066** | 0.238 ± 0.003 | **0.437 ± 0.016** |
| + log-mel | 128 | L=32 | 8.3 h | 0.547 ± 0.010 | 0.540 ± 0.017 | 0.567 ± 0.038 | **0.250 ± 0.002** | 0.411 ± 0.013 |
| + log-mel | 128 | L=32 | 39.6 h | 0.562 ± 0.012 | 0.549 ± 0.010 | 0.600 ± 0.050 | 0.246 ± 0.016 | 0.382 ± 0.018 |
| + log-mel | 128 | multi-scale | 39.6 h | 0.556 ± 0.007 | 0.539 ± 0.006 | 0.608 ± 0.029 | 0.243 ± 0.023 | 0.397 ± 0.027 |

Per-seed 4-way means, posterior features alone: K = 128 L = 32 39.6 h 0.532 / 0.534 / 0.554, against K = 64 L = 32 39.6 h
0.519 / 0.490 / 0.508; K = 128 8.3 h 0.510 / 0.506 / 0.544. Always answering every reference scores 0.227 (gibbon) and 0.269 (dcase).

*Presence (CV AUC of the logistic probe).* The first column per task uses the earlier fixed L2 strength α = 10, as in all
tables above. The second chooses α by nested CV (`evaluate.py`'s default since this section): within each outer training
fold, an inner 5-fold CV picks α from {1, 3, 10, 30, 100, 300, 1000} by AUC, so the test fold never influences it.
Last column: the range of α chosen over outer folds, seeds and both tasks. Summary: `benchmarks/beans_next/presence_table.py`.

| Features | K | Atoms | Corpus | dim | mammal α=10 | mammal nested | insect α=10 | insect nested | α chosen |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| log-mel stats | | | | 192 | 0.801 | 0.803 | 0.881 | 0.880 | 10–300 |
| posterior | 64 | L=32 | 8.3 h | 192 | 0.831 ± 0.010 | **0.839 ± 0.005** | 0.873 ± 0.020 | 0.873 ± 0.015 | 10–300 |
| posterior | 64 | L=32 | 39.6 h | 192 | 0.826 ± 0.018 | 0.838 ± 0.007 | 0.852 ± 0.005 | 0.854 ± 0.006 | 30–300 |
| posterior | 64 | multi-scale | 8.3 h | 192 | 0.816 ± 0.005 | 0.838 ± 0.003 | 0.870 ± 0.007 | 0.870 ± 0.010 | 10–300 |
| posterior | 64 | multi-scale | 39.6 h | 192 | 0.808 ± 0.006 | 0.831 ± 0.003 | 0.874 ± 0.009 | 0.874 ± 0.008 | 10–300 |
| posterior | 128 | L=32 | 8.3 h | 384 | 0.804 ± 0.010 | 0.833 ± 0.009 | 0.850 ± 0.011 | 0.861 ± 0.004 | 30–300 |
| posterior | 128 | L=32 | 39.6 h | 384 | 0.790 ± 0.014 | 0.828 ± 0.004 | 0.875 ± 0.010 | **0.879 ± 0.006** | 30–300 |
| posterior | 128 | multi-scale | 39.6 h | 384 | 0.811 ± 0.022 | 0.836 ± 0.017 | 0.860 ± 0.009 | 0.872 ± 0.009 | 30–300 |
| + log-mel | 64 | L=32 | 8.3 h | 384 | 0.832 ± 0.006 | 0.848 ± 0.004 | 0.898 ± 0.011 | 0.897 ± 0.011 | 10–300 |
| + log-mel | 64 | L=32 | 39.6 h | 384 | 0.826 ± 0.007 | **0.849 ± 0.004** | 0.887 ± 0.001 | 0.889 ± 0.005 | 30–300 |
| + log-mel | 64 | multi-scale | 8.3 h | 384 | 0.824 ± 0.003 | 0.846 ± 0.005 | 0.896 ± 0.005 | 0.897 ± 0.005 | 30–300 |
| + log-mel | 64 | multi-scale | 39.6 h | 384 | 0.813 ± 0.011 | 0.845 ± 0.002 | 0.899 ± 0.002 | 0.897 ± 0.004 | 10–300 |
| + log-mel | 128 | L=32 | 8.3 h | 576 | 0.808 ± 0.013 | 0.842 ± 0.005 | 0.893 ± 0.003 | 0.898 ± 0.003 | 30–1000 |
| + log-mel | 128 | L=32 | 39.6 h | 576 | 0.800 ± 0.012 | 0.847 ± 0.002 | 0.901 ± 0.010 | **0.904 ± 0.007** | 30–1000 |
| + log-mel | 128 | multi-scale | 39.6 h | 576 | 0.828 ± 0.015 | **0.849 ± 0.009** | 0.891 ± 0.006 | 0.899 ± 0.003 | 30–300 |

Accuracies with nested α, and fixed α = 1, 10, 100 and 1000 with training-fold AUC and a 64-component PCA variant
(`benchmarks/beans_next/probe_check.py`), are in `results/presence_nested/` and `results/probe_check.json`.

*Cost and dictionary health* (training on 4 cores; encoding speed measured in one session on the same 1.29 h of insect-presence audio;
held-out EV as in `heldout_fit.py`; rarely used = inclusion rate π_k < 10⁻³):

| K | Atoms | Corpus | Batches | Training time | Encoding speed | Rarely used atoms | Held-out EV |
|---:|---|---|---:|---:|---:|---:|---:|
| 64 | L=32 | 39.6 h | 300 | 488–555 s | 82× real time | 0 | 0.770 ± 0.004 |
| 64 | multi-scale | 39.6 h | 300 | 542–563 s | 81× | 0 | 0.759 ± 0.003 |
| 128 | L=32 | 8.3 h | 400 | 1,110–1,447 s | 40× | 0, 1, 2 | 0.810 ± 0.001 |
| 128 | L=32 | 39.6 h | 400 | 1,294–1,491 s | 40× | 1, 1, 3 | **0.813 ± 0.002** |
| 128 | multi-scale | 39.6 h | 400 | 1,367–1,639 s | 39× | 0, 0, 4 | 0.792 ± 0.002 |
| 128 | L=32 | 39.6 h | 1910 | 5,590 s | | 23 | 0.808 |

No run ended with dead atoms. (Encoding speeds in earlier sections, e.g. 112× and 57×, were measured in a faster session; the ratio is the same, about 2×.)

**Noise.** As before: about ±0.035 for one 4-way task (n = 200), ±0.025 for the 4-way mean, ±0.020 excluding zebra, ±0.075 for zebra (n = 40).
Detection macro-F1 differences under about ±0.03 are noise.

* **Posterior features alone, K = 128 is better at matching.** It gains +0.024 (8.3 h) and +0.035 (39.6 h) on the 4-way mean, and
  every 39.6 h K = 128 seed beats every 39.6 h K = 64 seed. Excluding zebra the gain is +0.018 to +0.023, within about one
  standard error; most of it is crow (0.555 ± 0.033 vs 0.508 ± 0.006 on 39.6 h). More data adds +0.020 at K = 128 (0.520 → 0.540)
  and +0.009 at K = 64. It is the highest seed-averaged 4-way mean from posterior features alone here, but only about 1.5 standard errors above K = 64.
* **Combined with log-mel, K = 128 adds nothing.** The 4-way mean is 0.562 vs 0.560 for K = 64 on 39.6 h, and 0.549 vs 0.555 excluding zebra.
  On 8.3 h K = 128 is +0.017 (0.547 vs 0.530), but that gap closes once K = 64 gets the 39.6 h corpus. Whatever the extra atoms capture,
  log-mel statistics already supply it.
* **Detection does not improve.** Gibbon is at the "all references" level (0.23–0.25) in every cell. dcase is 0.38–0.41 for K = 128
  against 0.41–0.44 for K = 64. The K = 64 multi-scale dictionary remains the best on dcase.
* **The presence probe overfit at K = 128; nested CV fixes it.** With the fixed α = 10 the 384-feature probe reaches a
  training-fold AUC of 0.995 (0.96 for K = 64), and its mammal CV AUC drops to 0.790–0.811. Choosing α by nested CV
  picks 30–300 for K = 128 (up to 1000 with log-mel) and lifts every cell, K = 128 most (mammal +0.038 on 39.6 h).
  The K = 128 presence deficit then mostly disappears. Mammal AUC is 0.828–0.836 vs 0.831–0.839 for K = 64 with posterior
  features alone, and 0.842–0.849 vs 0.845–0.849 with log-mel, a tie. On insect, K = 128 on 39.6 h is slightly ahead: 0.879 vs 0.854
  for K = 64 L = 32 on 39.6 h (but 0.873–0.874 for the other K = 64 cells), and 0.904 vs 0.889–0.897 with log-mel. The log-mel
  baseline barely moves (mammal 0.801 → 0.803). The earlier "K = 128 is worse on presence" finding was a probe artefact.
* **Held-out fit.** K = 128 explains 0.81 of held-out variance against 0.76–0.77 for K = 64, and 39.6 h adds only +0.003 at K = 128.
  The extra fit shows up as a small matching gain for features alone and nowhere else.
* **The rarely used atoms were a schedule effect, not a data effect.** At 400 batches the 39.6 h K = 128 dictionaries have 1–3 atoms
  with π_k < 10⁻³, like the 8.3 h ones (0–2). The 1910-batch run has 23. Its 4-way mean (0.524 alone, 0.557 with log-mel) is
  within the spread of the 400-batch seeds, and its held-out EV is lower (0.808 vs 0.812–0.815). Longer training does not help.
* **Cost.** K = 128 trains 2.5–3× longer than K = 64 and encodes at half the speed (40× vs 82× real time).

Conclusion: with the 39.6 h corpus, K = 128 improves posterior-only matching (0.540 vs 0.505, consistent over seeds but about
1.5 standard errors) and, with the probe's L2 strength chosen by nested CV, slightly improves insect presence. It does not improve
the best combined system (posterior + log-mel), and it does not improve detection. It costs twice the encoding time. K = 64 stays the default. K = 128 on 39.6 h is the
best choice if the posterior features must stand alone. "Larger dictionaries in the learned space" repeats the comparison on a
larger dev set, with the same conclusion.
Raw numbers: `results/beans_next_k128_l32_median_{s1,s2,40h_b400,40h_b400_seed1,40h_b400_seed2}.json`,
`results/beans_next_k128_ms8-64_median_40h_b400{,_seed1,_seed2}.json`, `results/detection_macro_f1/`, `results/probe_check.json`,
`results/presence_nested/` and `results/heldout_fit_k128.json`, with matching `results/eval_*.log`, `models/train_*.log`, `results/probe_check.log`
and `results/heldout_fit_k128.log`.

### Slower-forgetting M-step

The training-data section suggested one reason more data did not help: the online M-step forgets. It averages the
dictionary's sufficient statistics with factor 0.9, i.e. over only the last ~10 minibatches (~320 crops, 0.4 h), so a
dictionary trained on 39.6 h is in effect fitted to its most recent 0.4 h. `fit(..., forget_memory=M)`
(`train_dictionary --forget-memory M`) slows the forgetting once annealing ends. The memory then grows by one batch
per batch, from 10 up to M. This is a cumulative average over the post-annealing batches, as in online dictionary
learning (Mairal et al., 2010), capped at M. During annealing it keeps 0.9, so statistics gathered under the tempered
likelihood are still forgotten quickly. The slab and sparsity hyperparameters keep 0.9, so only the dictionary update changes.
On synthetic data it recovers the true atoms as well as the default (test `test_slow_forgetting_m_step_recovers_atoms`).

Two arms on the 39.6 h corpus, K = 64, L = 32, with M = 1000:

* **Equal compute (300 batches, seeds 0–2).** With 150 post-annealing batches the memory never reaches the cap, so
  the dictionary is fitted to all ~4,800 crops (5.3 h) seen after annealing, instead of the last 320.
* **4.8× the batches (1430, seed 0).** The memory reaches its cap of 1000 batches (32,000 crops, ~35 h, about one pass over the corpus).
  It is compared with the existing 1430-batch run at forgetting factor 0.9 (`bcsc_k64_l32_median_40h`).

*Posterior features alone:*

| M-step | Batches | Seeds | 4-way mean | excl. zebra | zebra (n=40) | dcase F1 | mammal AUC | insect AUC | Held-out EV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| forget 0.9 (~10 batches) | 300 | 3 | **0.505 ± 0.014** | 0.524 ± 0.010 | **0.450 ± 0.066** | 0.488 ± 0.018 | **0.826 ± 0.018** | 0.852 ± 0.005 | 0.770 ± 0.004 |
| memory → 1000 | 300 | 3 | 0.484 ± 0.012 | 0.520 ± 0.008 | 0.375 ± 0.050 | 0.502 ± 0.009 | 0.814 ± 0.012 | 0.858 ± 0.015 | 0.758 ± 0.005 |
| forget 0.9 (~10 batches) | 1430 | 1 | 0.479 | 0.505 | 0.400 | **0.512** | 0.812 | 0.866 | **0.773** |
| memory → 1000 | 1430 | 1 | 0.484 | **0.528** | 0.350 | 0.497 | 0.814 | **0.882** | 0.768 |

*Posterior features + log-mel statistics:*

| M-step | Batches | Seeds | 4-way mean | excl. zebra | zebra (n=40) | dcase F1 | mammal AUC | insect AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| forget 0.9 (~10 batches) | 300 | 3 | **0.560 ± 0.023** | **0.555 ± 0.012** | 0.575 ± 0.066 | **0.499 ± 0.017** | **0.826 ± 0.007** | 0.887 ± 0.001 |
| memory → 1000 | 300 | 3 | 0.548 ± 0.010 | 0.537 ± 0.006 | **0.583 ± 0.038** | 0.497 ± 0.012 | 0.813 ± 0.004 | 0.885 ± 0.014 |
| forget 0.9 (~10 batches) | 1430 | 1 | 0.531 | 0.517 | 0.575 | 0.488 | 0.807 | 0.887 |
| memory → 1000 | 1430 | 1 | 0.539 | 0.535 | 0.550 | 0.495 | 0.802 | **0.900** |

Training took 526–568 s (300 batches) and 2,708 s (1430 batches, against 2,339 s at forgetting factor 0.9; the extra
time is probably due to machine load rather than the M-step, which costs the same either way). No run had dead atoms.

* **Slower forgetting does not help.** At equal compute it is slightly *worse* on matching with log-mel: 0.537 vs 0.555
  excluding zebra. The best slow seed (0.542) only ties the worst fast seed. Mammal AUC is also slightly lower (0.813 vs
  0.826). Features alone it ties (0.520 vs 0.524 excluding zebra). All gaps are under one standard error (±0.020 for
  the mean excluding zebra), but none points in favour.
* **It fits the evaluated audio worse.** Held-out explained variance drops from 0.770 ± 0.004 to 0.758 ± 0.005 at
  300 batches, and from 0.773 to 0.768 at 1430. The likely reason is stale statistics: the averaged statistics were
  computed from codes inferred under earlier, less trained dictionaries. A memory of ~10 batches only ever uses
  statistics from nearly the current dictionary. With 1430 batches most of the memory comes from a near-converged
  dictionary, and the deficit shrinks from 0.012 to 0.005.
* **With 4.8× the batches it is slightly better than fast forgetting at the same length** (0.535 vs 0.517 excluding
  zebra with log-mel; insect AUC 0.900 vs 0.887). But this is one seed each, within noise. It is still below 300
  batches at forgetting factor 0.9 (0.555), at 4.8× the cost.

Conclusion: the short M-step memory is not what keeps the 39.6 h corpus from helping. Averaging the dictionary update
over more of the data gives a dictionary that fits held-out audio slightly worse and gives no better features. The main
table keeps the default forgetting factor. Raw numbers: `results/beans_next_k64_l32_median_40h_b300_mem1000{,_seed1,_seed2}.json`,
`results/beans_next_k64_l32_median_40h_b1430_mem1000.json` and `results/heldout_fit_mem.json`, with matching
`results/eval_*.log`, `models/train_*.log` and `results/heldout_fit_mem.log`.

### Learned pooling: a second CSC layer

Hand-built temporal statistics did not beat global pooling (see "Temporal pooling"). The learned alternative stacks a
second Bayesian CSC on the first layer's posterior (`bcsc/hierarchy.py`). Its input is a 64-channel map: for
each layer-1 atom, the posterior energy E[z²] averaged over 40 ms bins, log-compressed and with the per-channel median
removed (the same background removal as the audio front end). The map is ~0 where an atom is silent; 7% of it is
positive. Layer 2 (K₂ = 64 atoms of 16 bins = 0.64 s) learns recurring arrangements of layer-1 atoms (sequences,
co-occurrences) from unlabeled audio: the 8.3 h pretraining clips, encoded by layer 1, with 300 batches of 4 s crops.
The same model and the same E-step and M-step are used, without labels. Its posterior is pooled like layer 1's (log energy
rate, activation rate, log peak per atom). The result is evaluated alone (`bcsc:layer2`) and as an extra block next to
layer-1 global pooling (`bcsc:global+layer2`, `both:global+layer2`; blocks are weighted equally, as in "Temporal pooling").

Layer 1 is the 39.6 h multi-scale dictionary (seeds 0, 1, 2). Each seed gets its own layer 2 with the same seed. Training
took 207–278 s per layer 2 on an unloaded machine, with no dead atoms. Layer 2 reconstructs the activity map at 4.6–6.0 dB SNR.
Mean ± sd over the 3 seeds (`seed_table.py --methods=...`):

| Features | 4-way mean | excl. zebra | zebra (n=40) | gibbon F1 | dcase F1 | mammal AUC | insect AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| layer-1 global | **0.503 ± 0.019** | **0.521 ± 0.008** | **0.450 ± 0.100** | 0.540 ± 0.000 | 0.473 ± 0.033 | **0.808 ± 0.006** | **0.874 ± 0.009** |
| layer 2 alone | 0.437 ± 0.020 | 0.449 ± 0.006 | 0.400 ± 0.090 | **0.542 ± 0.008** | 0.427 ± 0.036 | 0.791 ± 0.012 | 0.802 ± 0.029 |
| layer-1 global + layer 2 | 0.499 ± 0.019 | **0.521 ± 0.011** | 0.433 ± 0.104 | 0.538 ± 0.006 | **0.486 ± 0.005** | 0.792 ± 0.005 | 0.869 ± 0.007 |
| layer-1 global + log-mel | **0.565 ± 0.017** | **0.545 ± 0.009** | **0.625 ± 0.066** | 0.533 ± 0.008 | 0.479 ± 0.023 | **0.813 ± 0.011** | **0.899 ± 0.002** |
| layer-1 global + layer 2 + log-mel | 0.544 ± 0.012 | 0.544 ± 0.008 | 0.542 ± 0.063 | **0.540 ± 0.009** | **0.498 ± 0.015** | 0.809 ± 0.003 | 0.892 ± 0.005 |

A sensitivity check on seed 0 used 80 ms bins (layer-2 atoms of 1.28 s). Layer 2 alone was worse still: 0.407 excluding
zebra, insect AUC 0.760. Combined with layer 1 and log-mel, mammal AUC was 0.850 against 0.815 for the same seed without
layer 2, but insect AUC was 0.876 against 0.901. Matching was unchanged (0.533 excluding zebra against 0.535).

* **Learned pooling does not beat global pooling.** Alone, layer 2 is clearly worse: −0.072 on matching excluding zebra
  (more than three standard errors, and on every seed), −0.07 insect AUC and −0.046 dcase F1. Added to layer-1 global
  pooling, it leaves matching unchanged (0.521 either way, 0.544 vs 0.545 with log-mel) and costs a little presence
  AUC. With log-mel it also drops zebra from 0.625 to 0.542 (n = 40, about one standard error).
* **The one consistent sign is dcase.** With log-mel, dcase F1 is at least as high on every seed (0.498 vs 0.479 on
  average; per seed +0.039, +0.003, +0.017). That is under one standard error (±0.035) and the trivial `None` answer
  scores 0.45, so it is not a finding.
* **Why it loses information.** Layer 2 explains only part of the layer-1 activity (4.6–6.0 dB SNR). What it captures
  is the *recurring* part, its 64 patterns' rates. Per-atom layer-1 rates already summarise which atoms fire, and the
  clip-specific detail that layer 2 cannot explain is exactly what pooling then drops. Log-binning to 40 ms also discards
  the precise timing that distinguishes sequences. As with the hand-built temporal statistics, longer-range structure is
  estimated from few events per clip (the zebra clips are single 0.25 s calls), so it adds variance more than signal.

Conclusion: a second CSC layer used as pooling does not help on these tasks. Together with the earlier temporal-pooling
study, this suggests the tasks are limited by what layer 1 encodes, or by the evaluation protocol (cosine matching
with no training), more than by how the code is pooled. Raw numbers:
`results/beans_next_l2_k64_l16_h{4,8}_on_ms8-64_40h_b300*.json`, with matching `results/eval_l2_*.log`,
`models/train_l2_*.log` and the layer-2 models `models/bcsc_l2_*.npz`.

### Comparison with published results

The BEANS-Next paper ([arXiv 2610.10663](https://arxiv.org/abs/2610.10663), Tables 4 and 6) evaluates audio-language
models (ALMs) zero-shot from a text prompt. NatureLM-audio T2 and T4 are NatureLM-audio fine-tuned on that
paper's Tier 2 and Tier 4 training data.

**Detection rescored with the benchmark metric.** BEANS-Next scores gibbon and dcase with *label-wise macro-F1*:
for each reference letter (A–C for gibbon, A–D for dcase), F1 is computed over all examples, then averaged over
letters. `None` is the empty set, not a class, so always answering `None` scores 0. `label_macro_f1` in
`benchmarks/beans_next/evaluate.py` follows the benchmark's `multilabel_detection` scorer. "CV threshold" now
chooses the threshold by macro-F1 on the training folds. Results for all 21 dictionaries are in
`results/detection_macro_f1/`, summarised by `python -m benchmarks.beans_next.detection_table`. (These were rescored
after fixing a bug: the prompt's background clip was scored as an extra reference. That moved top-1 by about ±0.01
and the CV thresholds by less; see "Gibbon detection".)

| Method | gibbon macro-F1 | dcase macro-F1 |
|---|---:|---:|
| always `None` | 0.000 | 0.000 |
| always all references | 0.227 | 0.269 |
| every reference from the query's recording project (known from file names) | – | 0.453 |
| AF-Next (ALM, zero-shot) | 0.007 | 0.119 |
| Qwen3-Omni (ALM, zero-shot) | 0.175 | 0.327 |
| NatureLM-audio v1.1 (ALM, zero-shot) | 0.176 | 0.048 |
| NatureLM-audio T4 (fine-tuned on Tier 4) | 0.243 | **0.452** |
| log-mel stats, CV threshold | 0.252 | 0.355 |
| BCSC L=32, 8.3 h, CV threshold (3 seeds) | 0.235 ± 0.008 | 0.411 ± 0.026 |
| BCSC multi-scale, 39.6 h, CV threshold (3 seeds) | 0.237 ± 0.003 | 0.429 ± 0.019 |
| BCSC multi-scale, 39.6 h + log-mel, CV threshold (3 seeds) | 0.238 ± 0.003 | 0.437 ± 0.016 |
| BCSC L=32, 8.3 h + log-mel + band correlations, learned space, CV threshold (3 seeds; a shortcut, see below) | 0.247 ± 0.007 | 0.458 ± 0.014 |
| BCSC L=32, 8.3 h, top-1 reference (3 seeds, no labels) | 0.143 ± 0.021 | 0.410 ± 0.019 |
| *Gibbon detection section (new scores, no labels):* | | |
| log-mel contrast vs background, shared answer | **0.326** | 0.314 |
| BCSC L=32 reconstruction contrast, shared answer (3 seeds) | 0.318 ± 0.001 | 0.301 ± 0.007 |
| BCSC L=32 cosine similarity, background-null threshold per letter (3 seeds) | 0.109 ± 0.041 | 0.424 ± 0.027 |

* **Gibbon detection is not solved by similarity.** Every similarity-threshold method lands at the "say every
  reference is present" score (0.227), and the CV thresholds do almost exactly that (exact-set accuracy 0.03). The
  best published number, NatureLM-audio T4 at 0.243, is also at that level. A label-free detector that contrasts
  the references with the prompt's background clips reaches 0.32–0.33; see "Gibbon detection" below.
* **dcase detection beats the trivial answers, but a shortcut does as well.** Similarity to the references reaches
  0.41–0.44, well above the trivial 0.269 and above every zero-shot ALM (best 0.327). It is within one or two standard
  errors of the fine-tuned NatureLM-audio T4 (0.452). Even the label-free top-1 rule scores 0.410. Mixed-length atoms
  help a little here (0.429–0.438 vs 0.411–0.418 for L = 32), consistently over seeds but within about one standard
  deviation. However, answering with every reference from the query's recording project scores 0.453 [0.404, 0.496],
  level with the fine-tuned model. The learned space does no better than that rule. Within a project, code + log-mel
  similarity separates right from wrong references only partly (AUC 0.657 [0.603, 0.717]); see "Presence and detection
  in the learned space".

**4-way matching** (accuracy; our matching is label-free, like the ALMs'):

| Method | crow | giant otter | unseen species |
|---|---:|---:|---:|
| chance | 0.25 | 0.25 | 0.25 |
| AF-Next | 0.225 | 0.255 | 0.230 |
| Qwen3-Omni | **0.620** | 0.535 | 0.480 |
| NatureLM-audio v1.1 | 0.240 | 0.200 | 0.270 |
| NatureLM-audio T4 (fine-tuned on Tier 4) | **0.715** | **0.645** | **0.650** |
| log-mel stats | 0.435 | 0.460 | 0.530 |
| BCSC L=32, 8.3 h | 0.485 | 0.485 | 0.560 |
| BCSC K=128 L=32, 39.6 h (3 seeds) | 0.555 ± 0.033 | 0.510 ± 0.013 | 0.562 ± 0.008 |
| BCSC multi-scale + log-mel, 8.3 h | 0.485 | 0.545 | 0.610 |
| BCSC L=32, 8.3 h + log-mel + band correlations, learned space (3 seeds) | 0.598 ± 0.010 | 0.520 ± 0.017 | **0.668 ± 0.012** |

In the learned space (see "Matching in a learned space"), label-free matching is level with the fine-tuned
NatureLM-audio T4 on unseen species (0.668 vs 0.650, within noise) and close to the best zero-shot ALM on crow (0.598 vs
0.620). Otter clips are too short for it, so that row keeps cosine matching. Every unseen-species score, published or ours,
includes questions whose right reference was recorded together with the query. We can only split our own scores by this.

Label-free cosine matching beats every zero-shot ALM on unseen species, ties Qwen3-Omni on giant otter (0.545 vs
0.535 with log-mel; 0.485 alone), and trails Qwen3-Omni on crow. The crow task matches expert call-type descriptions, where a general audio-language model has an edge.
It trails the fine-tuned NatureLM-audio T4 by 0.04–0.23. (The K = 64 crow, otter and unseen numbers here are single seeds;
see the seed tables above.) The 128-atom dictionary on 39.6 h, the best posterior-only matcher over 3 seeds (see "K = 128 with
more data"), narrows the crow gap to Qwen3-Omni (0.555 vs 0.620) but is no better on otter or unseen species. With log-mel it
scores 0.523 / 0.547 / 0.578, no better than K = 64. K = 128 does not improve detection (gibbon 0.241 ± 0.008, dcase
0.412 ± 0.005 with the CV threshold), so the detection rows are unchanged.

**Presence** (accuracy, %). These are *not* like-for-like. The ALMs answer zero-shot. NatureLM-audio T2 is
fine-tuned on Tier 2 training data. Our probe is trained on the task's own labels by 5-fold CV, with its L2 strength
chosen by nested CV (mean ± sd over 3 dictionary seeds; `results/presence_nested/`).

| Method | mammal | insect |
|---|---:|---:|
| AF-Next | 67.1 | 75.5 |
| Qwen3-Omni | 65.0 | 73.4 |
| NatureLM-audio v1.1 | 65.2 | 59.3 |
| NatureLM-audio T2 (fine-tuned on Tier 2) | **87.9** | **93.4** |
| log-mel stats, CV probe | 75.2 | 79.9 |
| BCSC L=32, 8.3 h, CV probe | **77.2 ± 1.0** | 79.8 ± 1.3 |
| BCSC L=32, 8.3 h + log-mel, CV probe | 76.6 ± 0.7 | 81.2 ± 1.1 |
| BCSC K=128 L=32, 39.6 h + log-mel, CV probe | 76.4 ± 1.5 | **81.8 ± 1.3** |

A linear probe on a few hundred labelled clips beats the best zero-shot ALM by 7–10 points on mammal and 4–5 on insect but is far below the
supervised NatureLM-audio T2, which was trained on a large labelled corpus.

**Summary.** An unsupervised dictionary of 64 atoms, trained on 8–40 h of audio and encoding at ~100× real time on 4 CPU cores,
matches or beats current zero-shot audio-language models on 4 of the 5 Tier 4 tasks (all except crow). It is level
with a model fine-tuned for those tasks on unseen-species matching and close to it on dcase detection, although
recording conditions answer part of both tasks. On gibbon detection,
a label-free contrast-with-background detector scores 0.32–0.33, the best result we know of on that task.
It beats the fine-tuned NatureLM-audio T4 (0.243) and the trivial "all references" answer (0.227; bootstrap gain
+0.099, 95% interval 0.071–0.132). That gain does not need the sparse code: log-mel contrast does as well as the
BCSC reconstruction. Its "answer all references when a call is detected" rule is also specific to how this task
is built (references A–C are always the same three call types, and 109 of 200 answers are `None`). The fine-tuned
NatureLM-audio models remain clearly ahead on crow and otter matching and on presence.

### Gibbon detection

Every similarity method scored at the "all references present" level on gibbon. So we first looked at the data,
then built a detector around what we found. Code: `benchmarks/beans_next/contrast_detection.py`; results:
`results/detection_contrast/` (JSON and logs), summarised by `python -m benchmarks.beans_next.contrast_table`.

**What the data look like** (200 examples, Hainan gibbon recordings from 4 source recordings):

* The references are always the same three call types in the same order: A = multiple-pulse call,
  B = single-pulse call, C = duet. Each letter has only **2 distinct reference clips** across the whole task.
* Answers: `None` 109, `A` 79, `B` 8, `C` 4. No example has more than one reference present. So the task is
  almost entirely "does the query contain a gibbon call?". B and C have so few positives that their F1 is
  very noisy, yet they carry 2/3 of the macro-F1 weight.
* All clips are 3.96 s (dcase: 1.96 s). evaluate.py's "best-matching query window" is therefore the whole clip.
* 104 of 200 prompts (dcase: 89) also include a **background clip** ("Here is the background environment").
  The old code scored it as an extra reference. That is now fixed: it only changed the top-1 rule, and the CV
  thresholds slightly through the candidate set. All `results/detection_macro_f1/` files were rescored.
* Gibbon calls are faint, narrow-band sweeps and pulses at about 1.2–1.8 kHz (mel bands 20–26). The 4 s clips,
  references included, are dominated by louder birds and insects at 3–4 kHz. On average the `None` queries
  look like the background clips.

**Does similarity carry signal?** Hardly. The cosine similarity of reference A to the query has AUC 0.58–0.66
for "A present" (log-mel 0.657, BCSC 0.55–0.62). The mean within-example rank of the true reference is 1.88–1.97,
against 2.0 for chance. The signal exists, but in a narrow band: one log-mel band at about 1.45 kHz, max over 0.5 s
windows, separates queries with a call from `None` at AUC 0.94. One BCSC atom (L=32 v2) reaches 0.87. Both of these
use labels and are diagnostics only, not methods.

**Contrast detector (no labels).** Use the prompt's roles (reference vs background), not labels, to find the
channels that matter:

1. Represent each clip as channels × frames: log-mel bands, BCSC atom log-energies log(0.01 + E[z²]),
   both stacked, or the 64 bands of the BCSC posterior-mean reconstruction Σ_k d_k ∗ E[z_k] (the dictionary's
   denoised spectrogram).
2. Per channel, take the maximum over the clip of a 0.5 s moving average. Then z-score against all background
   clips of the task.
3. Reference j weights channels by max(z(ref_j), 0), i.e. where it stands out above background. The query
   score is the weighted mean of the query's z. The *pooled* score uses the mean z of the example's references.
4. Threshold, no labels (constant false-alarm rate, CFAR 0.9): score every background clip with the same
   weights. Answer "present" when the query beats 90% of them. For comparison we also report one global
   threshold from 5-fold CV over examples on macro-F1 (uses labels, same protocol as before).
5. Answer rule. **Per letter**: each reference by its own score. **Shared**: when the pooled score fires, answer
   all references. The shared rule suits gibbon, because its references are three call types of one species
   that no score here tells apart (within-example rank is at chance). With label-wise macro-F1, answering B and C
   whenever a call is detected gains more than leaving them out. The shared rule is wrong in general: on dcase,
   where references are different species, it is clearly worse.

Macro-F1, mean ± sd over 3 dictionary seeds (`models/bcsc_k64_l32_median_{v2,s1,s2}`, `models/bcsc_k64_ms8-64_median{,_s1,_s2}`).
Log-mel has no dictionary, so it is a single run.

| Scores | Answer rule | gibbon L=32 | gibbon multi-scale | dcase L=32 | dcase multi-scale |
|---|---|---:|---:|---:|---:|
| always all references | | 0.227 | | 0.269 | |
| NatureLM-audio T4 (fine-tuned on Tier 4) | | 0.243 | | 0.452 | |
| cosine similarity, BCSC (previous method) | per letter, CV threshold | 0.235 ± 0.008 | 0.237 ± 0.001 | 0.411 ± 0.026 | 0.438 ± 0.033 |
| cosine similarity, BCSC | per letter, CFAR 0.9 (no labels) | 0.109 ± 0.041 | 0.107 ± 0.024 | 0.424 ± 0.027 | 0.407 ± 0.033 |
| cosine similarity, BCSC | top-1 (no labels) | 0.143 ± 0.021 | 0.158 ± 0.033 | 0.410 ± 0.019 | 0.426 ± 0.014 |
| contrast, log-mel | shared, CFAR 0.9 (no labels) | **0.326** | | 0.314 | |
| contrast, log-mel | per letter, CFAR 0.9 (no labels) | 0.312 | | 0.304 | |
| contrast, log-mel | shared, CV threshold | 0.318 | | 0.296 | |
| contrast, BCSC atom energies | shared, CFAR 0.9 (no labels) | 0.200 ± 0.052 | 0.128 ± 0.007 | 0.277 ± 0.011 | 0.259 ± 0.043 |
| contrast, BCSC atom energies | shared, CV threshold | 0.232 ± 0.013 | 0.220 ± 0.010 | 0.309 ± 0.013 | 0.292 ± 0.019 |
| contrast, BCSC reconstruction | shared, CFAR 0.9 (no labels) | 0.318 ± 0.001 | 0.320 ± 0.001 | 0.301 ± 0.007 | 0.296 ± 0.004 |
| contrast, BCSC reconstruction | per letter, CFAR 0.9 (no labels) | 0.299 ± 0.009 | 0.284 ± 0.010 | 0.354 ± 0.024 | 0.367 ± 0.005 |
| contrast, BCSC reconstruction | shared, CV threshold | 0.321 ± 0.009 | 0.322 ± 0.009 | 0.334 ± 0.004 | 0.323 ± 0.001 |
| contrast, BCSC reconstruction | per letter, CV threshold | 0.300 ± 0.010 | 0.289 ± 0.014 | 0.403 ± 0.012 | 0.399 ± 0.018 |
| contrast, atom energies + log-mel | shared, CFAR 0.9 (no labels) | 0.313 ± 0.005 | 0.322 ± 0.003 | 0.300 ± 0.013 | 0.277 ± 0.017 |

AUC of the pooled score for "any reference present" on gibbon: log-mel contrast 0.920, BCSC reconstruction
0.909 ± 0.003 (L=32) and 0.899 ± 0.001 (multi-scale), BCSC atom energies 0.650 ± 0.062 and 0.589 ± 0.014, cosine
similarity 0.57–0.64. The full table with all rules, CFAR levels 0.8/0.9/0.95 and diagnostics is printed by
`contrast_table`.

What we learned:

* **Gibbon: clear progress, no labels needed.** The log-mel contrast detector with the shared answer scores
  0.326, against 0.227 for "all references" and 0.243 for the fine-tuned NatureLM-audio T4. A paired bootstrap
  over examples (`python -m benchmarks.beans_next.contrast_bootstrap`) puts the gain over "all references" at
  +0.099, 95% interval [0.071, 0.132]. That is well outside the ±0.03 noise level. The gain is mostly on A, whose F1
  rises from 0.566 to 0.784 (the detector fires on 97 of 200 queries). B and C rise only from 0.08/0.04 to
  0.11/0.08, because nothing separates the call types. The label-free CFAR threshold does as well as the CV
  threshold, and CFAR levels 0.8–0.95 all give 0.31–0.33.
* **Within ±0.03, these are ties:** log-mel, BCSC reconstruction and atoms + log-mel contrast (0.31–0.33), and
  the per-letter vs shared rules on gibbon (0.30–0.31 vs 0.32–0.33).
* **The BCSC code keeps the gibbon calls, but its per-atom energies do not expose them.** Contrast on atom
  energies is weak (AUC 0.59–0.65; F1 at or below trivial). Contrast on the reconstruction from the same posterior
  matches log-mel (AUC 0.90–0.91, F1 0.32). Atoms mix frequency bands. With only 2 noisy reference clips per
  letter, the reference-vs-background contrast selects atoms driven by the louder birds and insects, not the faint
  1.5 kHz band. On the residual (input minus reconstruction) the AUC is 0.77–0.86 (a quick check on the v2 and multi-scale
  dictionaries, not in `results/`), so part of each call is also
  explained as noise. Sparse coding gives no denoising gain on gibbon over plain log-mel.
* **Window length:** 0.25 s / 0.5 s / 1 s windows give log-mel 0.322 / 0.326 / 0.300 and BCSC reconstruction
  (v2) 0.317 / 0.318 / 0.324 (shared, CFAR 0.9). 0.5 s was fixed beforehand; the others are reported only as
  sensitivity checks.
* **dcase does not regress, but the contrast detector is the wrong tool there.** dcase references are different
  species that differ in their *overall* spectra, so whole-clip cosine similarity remains best
  (0.41–0.44 CV threshold). The background clip still helps it. A per-letter label-free CFAR threshold on
  BCSC similarity gives 0.424 ± 0.027 (L=32), level with the CV threshold (0.411 ± 0.026) without using labels.
  In the contrast detector the reconstruction beats atom energies and log-mel on dcase (per letter, CV
  0.40 vs 0.34 / 0.29), but stays below similarity.
* **Not a general recipe.** Choosing "shared" for gibbon and "per letter" for dcase is a decision made per task,
  from the task's structure (all references are one species vs several species). It is not learned from
  labels, but we made it after looking at both tasks. Answering all references when anything fires is a
  property of label-wise macro-F1 with rare classes, not evidence that call types are recognised. Exact-set
  accuracy stays low.

#### Reference-conditioned dictionaries

`benchmarks/beans_next/ref_conditioned.py` (results: `results/detection_refcond/`). For each reference clip:

1. Encode the reference with the base dictionary.
2. Add 4 new atoms of length 32, seeded from the highest-energy windows of the residual x − D E[z] (what the
   generic atoms leave unexplained).
3. Fit the new atoms to the reference by VB-EM for 20 iterations. The base atoms stay frozen: an exact block
   solve for the new atoms given the old ones, and the new atoms' slab hyperparameters are learned from their usage.
4. Score the query by the **evidence gain**: (ELBO with the extended dictionary − ELBO with the base dictionary)
   per observation. The extended model pays the prior cost of the extra atoms, so the gain is positive only where
   the new atoms are worth it. A second score is the posterior energy of the new atoms.

To make this affordable, `BayesianCSC.infer(..., compute_elbo="per_signal")` now returns one ELBO per signal of a
batch; these match single-clip ELBOs to float precision. Thresholds and answer rules are the same as above (CFAR
against background clips scored with the same extended model, or a CV threshold). The pooled score for the shared
rule comes in two forms:

* a dictionary adapted to all references of the example at once (12 new atoms);
* `maxz`: the maximum over letters of each letter's gain, standardised by its own background null.

We added `maxz` **after** seeing that the jointly adapted dictionary pools badly (its 12 new atoms go mostly to the
loudest residuals). Treat it as post hoc. About 6 minutes per dictionary on 4 CPUs. Run on gibbon only; not on dcase.

| Score | Answer rule | gibbon L=32 ×3 | gibbon multi-scale ×3 |
|---|---|---:|---:|
| ELBO gain | per letter, CFAR 0.9 (no labels) | 0.234 ± 0.013 | 0.276 ± 0.009 |
| ELBO gain | per letter, CV threshold | 0.241 ± 0.014 | 0.277 ± 0.007 |
| ELBO gain, jointly adapted pooled score | shared, CFAR 0.9 (no labels) | 0.224 ± 0.043 | 0.250 ± 0.028 |
| ELBO gain, `maxz` pooled score (post hoc) | shared, CFAR 0.9 (no labels) | 0.296 ± 0.008 | 0.314 ± 0.005 |
| ELBO gain, `maxz` pooled score (post hoc) | shared, CV threshold | 0.293 ± 0.006 | 0.305 ± 0.006 |
| new-atom energy, `maxz` pooled score (post hoc) | shared, CFAR 0.9 (no labels) | 0.276 ± 0.005 | 0.291 ± 0.013 |
| *for reference:* log-mel contrast / BCSC reconstruction contrast | shared, CFAR 0.9 | 0.326 / 0.318 ± 0.001 | 0.326 / 0.320 ± 0.001 |

Diagnostics, ELBO gain (L=32 / multi-scale): AUC for "A present" 0.733 ± 0.057 / 0.793 ± 0.019 (cosine similarity
0.58, atom-energy contrast 0.62). AUC for "any present": `maxz` 0.836 ± 0.018 / 0.876 ± 0.017, joint 0.67 / 0.73.
Mean within-example rank of the true reference: 1.81 ± 0.15 / 1.85 ± 0.07 (chance 2.0).

* **The evidence gain is the best score that works directly on the codes.** Its AUC for A (0.73–0.79) is well
  above cosine similarity (0.58) and atom-energy contrast (0.62). With multi-scale dictionaries the per-letter rule
  beats "all references" with no labels (0.276 ± 0.009 vs 0.227).
* **It does not beat the simpler detectors.** Even with the post-hoc `maxz` pooling it reaches 0.30–0.31, at or
  just below log-mel and reconstruction contrast (0.32–0.33), within the ±0.03 noise level. Without `maxz` it is
  0.22–0.28.
* **No real call-type discrimination.** The true reference ranks slightly better than chance (1.81–1.85 vs 2.0;
  one seed reached 1.64), but not enough to help B or C.
* **Sensitive to the adaptation hyperparameters.** These were fixed beforehand at 4 atoms × 32 frames. A single
  check with 2 atoms × 64 frames on the L=32 v2 dictionary collapsed: ELBO-gain AUC for A 0.44, per-letter CFAR
  0.10. That configuration was not tuned further: choosing it on this task would be tuning on the evaluation set.

**Adapting against the background** (`--background-atoms 8`; results `results/detection_refcond/*_bg8.*`):

1. Before any reference is seen, fit 8 atoms (length 32, 20 VB-EM iterations, generic atoms frozen) to a random
   half (52) of the task's background clips, and freeze them.
2. Seed the reference atoms from the residual under generic + background atoms, and fit them on top.
3. Measure the evidence gain against generic + background atoms.

Birds and insects that the background also contains should be explained away, so only reference-specific
content can earn a gain. The other 52 background clips are the CFAR null, so the null is never scored with atoms
fitted to it. Note that this null is half the size of the null in the table above (104 clips). All settings were
fixed beforehand; this is a single configuration, not tuned.

| Score | Answer rule | L=32 ×3, no bg atoms | L=32 ×3, 8 bg atoms | multi-scale ×3, no bg atoms | multi-scale ×3, 8 bg atoms |
|---|---|---:|---:|---:|---:|
| ELBO gain | per letter, CFAR 0.9 | 0.234 ± 0.013 | 0.227 ± 0.018 | 0.276 ± 0.009 | 0.262 ± 0.023 |
| ELBO gain, jointly adapted pooled | shared, CFAR 0.9 | 0.224 ± 0.043 | 0.232 ± 0.016 | 0.250 ± 0.028 | 0.272 ± 0.005 |
| ELBO gain, `maxz` pooled (post hoc) | shared, CFAR 0.9 | 0.296 ± 0.008 | 0.297 ± 0.026 | 0.314 ± 0.005 | 0.319 ± 0.011 |
| ELBO gain, `maxz` pooled (post hoc) | shared, CV threshold | 0.293 ± 0.006 | 0.304 ± 0.021 | 0.305 ± 0.006 | 0.316 ± 0.011 |
| new-atom energy, `maxz` pooled (post hoc) | shared, CFAR 0.9 | 0.276 ± 0.005 | 0.290 ± 0.020 | 0.291 ± 0.013 | 0.288 ± 0.011 |

| Diagnostic (ELBO gain) | L=32, no bg | L=32, bg | multi-scale, no bg | multi-scale, bg |
|---|---:|---:|---:|---:|
| AUC for "A present" (per-letter score) | 0.733 ± 0.057 | 0.681 ± 0.048 | 0.793 ± 0.019 | 0.736 ± 0.030 |
| AUC for "any present", jointly adapted | 0.673 ± 0.069 | 0.716 ± 0.028 | 0.731 ± 0.074 | 0.773 ± 0.006 |
| AUC for "any present", `maxz` | 0.836 ± 0.018 | 0.839 ± 0.061 | 0.876 ± 0.017 | 0.890 ± 0.017 |
| within-example rank of true reference (chance 2.0) | 1.81 ± 0.15 | 1.87 ± 0.15 | 1.85 ± 0.07 | 1.87 ± 0.04 |

* **No clear effect.** Every macro-F1 change is within ±0.03 and within about one seed sd.
* **What moves, moves the expected way, but only on pooled scores.** The jointly adapted pooled score improves
  (AUC 0.67 → 0.72 and 0.73 → 0.77; the multi-scale seeds also agree more closely). That is what explaining away
  should do: with background atoms present, the 12 joint atoms are spent less on the loud shared sounds.
* **The per-letter score gets slightly worse** (AUC for A 0.73 → 0.68 and 0.79 → 0.74). Some gibbon energy in the
  background clips (or call-like background) is absorbed by the background atoms, so a reference atom's gain on
  real calls shrinks too.
* **The best variant still does not beat the simpler detectors.** Multi-scale, `maxz`, CFAR scores 0.319 ± 0.011,
  level with log-mel contrast (0.326) and reconstruction contrast (0.320 ± 0.001), which need no adaptation at all.

#### DTW over code sequences

`benchmarks/beans_next/dtw_detection.py` (results: `results/detection_dtw/`). Pooled features throw away temporal
order, and DTW keeps it. Frames come from the same channels as the contrast detector (BCSC atom log-energies, BCSC
reconstruction bands, or log-mel bands). They are averaged over 40 ms bins and z-scored per channel against all
background-clip frames of the task (no labels); frames are compared by cosine distance. Two variants, both fixed
before running:

* **whole**: DTW between the whole reference and the whole query, scored by accumulated cost / path length;
* **event**: the reference's 1 s window that stands out most from background (largest mean positive z), aligned
  anywhere in the query by subsequence DTW (free start and end).

The pooled score is the max over letters of null-standardised scores (`maxz`), declared in advance this time.
Thresholds are as above. A run takes seconds.

| Frames | Variant | AUC "A" | AUC "any" (maxz) | rank (chance 2.0) | per letter, CFAR 0.9 | shared, CFAR 0.9 | shared, CV |
|---|---|---:|---:|---:|---:|---:|---:|
| log-mel | whole | 0.645 | 0.688 | 1.87 | 0.150 | 0.199 | 0.228 |
| log-mel | event | 0.691 | 0.825 | 1.90 | 0.245 | 0.271 | 0.264 |
| BCSC atoms, L=32 ×3 | whole | 0.541 ± 0.032 | 0.635 ± 0.025 | 1.98 ± 0.12 | 0.089 ± 0.042 | 0.147 ± 0.046 | 0.235 ± 0.006 |
| BCSC atoms, L=32 ×3 | event | 0.609 ± 0.016 | 0.665 ± 0.027 | 1.85 ± 0.08 | 0.160 ± 0.018 | 0.177 ± 0.033 | 0.238 ± 0.010 |
| BCSC atoms, multi-scale ×3 | whole | 0.548 ± 0.019 | 0.609 ± 0.007 | 2.00 ± 0.02 | 0.105 ± 0.031 | 0.146 ± 0.024 | 0.222 ± 0.015 |
| BCSC atoms, multi-scale ×3 | event | 0.612 ± 0.018 | 0.680 ± 0.059 | 1.88 ± 0.09 | 0.185 ± 0.024 | 0.173 ± 0.037 | 0.238 ± 0.014 |
| BCSC reconstruction, L=32 ×3 | whole | 0.673 ± 0.012 | 0.758 ± 0.009 | 1.94 ± 0.02 | 0.173 ± 0.016 | 0.246 ± 0.003 | 0.250 ± 0.006 |
| BCSC reconstruction, L=32 ×3 | event | 0.651 ± 0.015 | 0.845 ± 0.019 | 1.99 ± 0.05 | 0.219 ± 0.003 | 0.285 ± 0.014 | 0.273 ± 0.018 |
| BCSC reconstruction, multi-scale ×3 | whole | 0.656 ± 0.029 | 0.770 ± 0.007 | 1.96 ± 0.05 | 0.165 ± 0.012 | 0.232 ± 0.017 | 0.253 ± 0.004 |
| BCSC reconstruction, multi-scale ×3 | event | 0.638 ± 0.014 | 0.813 ± 0.045 | 1.96 ± 0.02 | 0.241 ± 0.006 | 0.269 ± 0.022 | 0.271 ± 0.017 |

* **DTW over BCSC code sequences does not work on gibbon.** On atom energies it stays at or below "all references"
  (0.147–0.238), with AUC for A 0.54–0.61, no better than cosine similarity of pooled codes (0.58).
* **Event-level alignment beats whole-clip alignment.** Reconstruction or log-mel frames reach 0.27–0.29 (shared, CFAR).
  That is still below the contrast detector on the same frames (0.32–0.33) and below the ELBO gain of
  reference-conditioned atoms (0.30–0.32).
* **Temporal order adds no call-type information.** The true reference ranks at chance (1.85–2.00). The sequences
  that DTW compares are dominated by the same loud non-gibbon sounds as the pooled features, and the faint calls
  barely change the frame-to-frame cosine distance. Whole-clip DTW mostly aligns birds and insects. In the event
  variant, the most salient 1 s of a reference is not reliably the gibbon call. This is our reading, not something
  we checked separately.

#### Separating the three call types

`benchmarks/beans_next/call_types.py` (results: `results/detection_calltypes/`). Measured on the 91 queries that
contain a call (79 A, 8 B, 4 C): given a call, which reference does it match? What the spectrograms show:

* One A reference is a clear rising sweep at about 1–1.5 kHz; the other is faint.
* One B reference is nearly empty; the other is a faint flat tone.
* One C reference is a loud, dense duet; the other is a single tonal sweep.
* Most B queries look like the faint tonal A queries. Two C queries are dense duets and two are faint.

Four label-free assignments, all fixed before running:

* **contrast argmax**: the letter with the highest contrast score.
* **gibbon cosine**: cosine to each reference's background-z profile, on the channels the references jointly
  stand out in.
* **envelope**: nearest reference by gibbon-band envelope shape (peak, fraction of time above the background
  95th percentile, number of onsets, longest run).
* **ELBO-gain argmax**: from the reference-conditioned dictionaries.

"Assigned share" is the fraction of the 91 calls given to each letter. If an assignment carried no information,
each type's recall would be about its assigned share.

| Channels | Assignment | dictionaries | recall A (n=79) | recall B (n=8) | recall C (n=4) | assigned share A/B/C | macro-recall (chance 0.33) | macro-F1, detector + one letter |
|---|---|---|---:|---:|---:|---|---:|---:|
| log-mel | contrast argmax | none | 0.34 | 0.25 | 0.75 | 0.33 / 0.07 / 0.60 | 0.447 | 0.275 |
| log-mel | gibbon cosine | none | 0.44 | 0.25 | 0.00 | 0.45 / 0.09 / 0.46 | 0.231 | 0.265 |
| log-mel | envelope | none | 0.18 | 0.62 | 0.50 | 0.18 / 0.44 / 0.38 | 0.434 | 0.155 |
| BCSC reconstruction | contrast argmax | L=32 ×3 | 0.32 | 0.38 | 0.67 | 0.30 / 0.22 / 0.47 | 0.454 ± 0.035 | 0.218 ± 0.020 |
| BCSC reconstruction | gibbon cosine | L=32 ×3 | 0.44 | 0.38 | 0.42 | 0.41 / 0.14 / 0.45 | 0.410 ± 0.040 | 0.248 ± 0.009 |
| BCSC reconstruction | envelope | L=32 ×3 | 0.18 | 0.62 | 0.25 | 0.19 / 0.41 / 0.40 | 0.352 ± 0.012 | 0.145 ± 0.021 |
| BCSC reconstruction | contrast argmax | multi-scale ×3 | 0.37 | 0.17 | 0.33 | 0.37 / 0.13 / 0.51 | 0.290 ± 0.113 | 0.189 ± 0.013 |
| BCSC reconstruction | gibbon cosine | multi-scale ×3 | 0.40 | 0.25 | 0.42 | 0.38 / 0.12 / 0.49 | 0.354 ± 0.027 | 0.238 ± 0.019 |
| BCSC reconstruction | envelope | multi-scale ×3 | 0.19 | 0.58 | 0.42 | 0.20 / 0.41 / 0.39 | 0.397 ± 0.046 | 0.153 ± 0.016 |
| reference-adapted atoms | ELBO-gain argmax | L=32 ×3 | 0.40 | 0.38 | 0.25 | 0.40 / 0.11 / 0.49 | 0.342 ± 0.040 | 0.221 ± 0.033 |
| reference-adapted atoms | ELBO-gain argmax | multi-scale ×3 | 0.34 | 0.25 | 0.33 | 0.35 / 0.12 / 0.53 | 0.307 ± 0.059 | 0.200 ± 0.016 |

Recalls for the seeded rows are averaged over the 3 dictionaries. The last column is the full benchmark answer:
when the log-mel contrast detector fires (97 queries), answer the single assigned letter. For comparison:
detector + all letters scores **0.326**, detector + always A 0.261.

* **No assignment separates the call types.** Macro-recall ranges from 0.23 to 0.45 against 0.33 for chance. Each
  type's recall tracks how often the method picks that letter at all, the signature of an uninformative
  assignment. Examples: envelope assigns 41–44% of calls to B and recovers 58–62% of B; contrast argmax assigns 60%
  to C and recovers 3 of 4 C.
* **The sample cannot show a real effect anyway.** The Wilson 95% interval for 5 of 8 is [0.31, 0.86] and for 3 of 4
  is [0.30, 0.95]. Even a perfect B/C separator would be indistinguishable from chance at these sizes.
* **Many A calls are assigned to C.** 34–49 of the 79 A calls go to C under contrast, cosine and ELBO gain. One of the
  two C references is a single tonal sweep, much like a multiple-pulse call, so C "wins" whenever that reference
  is drawn.
* **Answering one letter costs macro-F1.** Every single-letter answer scores 0.12–0.28, below detector + all letters
  (0.326), and all but one below detector + always A (0.261). With B and C this rare, label-wise macro-F1 pays more
  for leaving them out than it loses on false positives. Answering all letters stays the best rule until the types
  can be told apart reliably.

Conclusion: within what this task can measure, the three call types are not separable with these unsupervised
features. The 2 references per type are too few, and too unlike each other (one A and one B reference are nearly
empty), to define the types. Settling this would need a call-type corpus with more than a handful of B and C examples.

### Front-end comparison

The first run used a rectified front end (median subtraction, then `max(·, 0)`). That leaves half of all
background bins positive, so the noise is one-sided and biased, which the Gaussian likelihood models
poorly. The default is now unrectified: median subtraction with the lower tail clipped at −3 nepers, so
background is roughly symmetric around 0. The middle 80% of values lie in [−1.05, 1.9] and 1.3% hit the
floor. Same corpus, training schedule and protocol; the dictionary was retrained for each front end.

| | 4-way mean (excl. zebra) | zebra (n=40) | dcase F1 | mammal AUC | insect AUC |
|---|---:|---:|---:|---:|---:|
| BCSC, rectified | 0.505 | 0.475 | 0.429 | 0.802 | 0.865 |
| BCSC, unrectified | 0.500 | 0.350 | 0.470 | 0.820 | 0.877 |
| BCSC + log-mel, rectified | 0.520 | 0.525 | 0.475 | 0.795 | 0.886 |
| BCSC + log-mel, unrectified | **0.552** | **0.550** | 0.457 | **0.817** | **0.899** |

The rectified run is in `results/beans_next_k64_l32.json` (model `models/bcsc_k64_l32.npz`; evaluate it with
`--background median_rect`).

How to read this honestly:

* With n = 200 the standard error of an accuracy near 0.5 is ±0.035, so most single-task differences
  are within noise. Zebra has n = 40 (±0.075), and its calls (~0.25 s) are shorter than the atoms.
* The unrectified front end helps consistently but modestly: the posterior features gain on presence AUC
  and dcase detection, and BCSC + log-mel is best or tied on 6 of 9 rows. On 4-way matching the posterior
  features alone are flat (excluding zebra) and drop sharply on zebra.
* On their own, unsupervised posterior features are roughly on par with hand-crafted log-mel
  statistics. The consistent win is the combination, so the code carries complementary information.
* The front-end comparison above predates the re-seeding fix; both of its runs used the old re-seeding.
* The detection numbers in these tables use per-example set-F1, where always answering `None` scores
  0.45–0.545. Under the benchmark's label-wise macro-F1, always answering `None` scores 0 and the picture
  changes. See "Comparison with published results".
* Audio-language models answer zero-shot from the prompt. Here the matching is label-free, but the presence
  and detection protocols use labels via cross-validation. See the next section for what is comparable.
* The greedy E-step is deterministic but schedule-dependent. A change of kernel schedule moved crow-4way
  from 0.515 to 0.480 with the same dictionary, so treat ±0.03 as the inference-noise floor too.

### PCEN front end

Per-channel energy normalisation (PCEN; Wang et al., 2017) replaces the log with an adaptive gain. Each mel band is
divided by a smoothed running estimate of its own level (time constant 0.4 s) and then root-compressed:
PCEN = (E / (ε + M)^0.98 + 2)^0.5 − 2^0.5. The parameters and the int32 input scaling are librosa's defaults.
PCEN is popular in bioacoustics because stationary background and slow level changes map to ~0 while onsets stand
out. It is computed from the cached log power (mel magnitude = exp(S / 2)), so no audio is re-downloaded
(`--background pcen`, `bcsc.frontend.pcen`; the IIR matches a direct loop to 2·10⁻⁷). The per-band median is
then removed. Compared with the median front end, the background is much tighter and the positive tail heavier:
the middle 80% of values lie in [−0.15, 0.22] (median front end [−1.12, 1.51]), and the skew is 5.0 vs 2.0.

Same configuration as the main table (K = 64, L = 32, 8.3 h corpus, 300 batches), seeds 0–2, compared with the log-mel
seeds `v2`, `s1`, `s2`. "+ log-mel" always means the standard log-mel statistics (`--baseline-background median`),
so only the code's front end changes. Training took 521–569 s. Encoding ran at 88–94× real time.

| Features (3 seeds) | 4-way mean | excl. zebra | zebra (n=40) | gibbon F1 | dcase F1 | mammal AUC | insect AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| BCSC, log-mel | 0.496 ± 0.007 | 0.509 ± 0.015 | 0.458 ± 0.029 | 0.538 ± 0.003 | **0.483 ± 0.008** | **0.831 ± 0.010** | 0.872 ± 0.019 |
| BCSC, PCEN | **0.504 ± 0.019** | **0.514 ± 0.005** | **0.475 ± 0.075** | 0.538 ± 0.008 | 0.471 ± 0.030 | 0.817 ± 0.017 | **0.875 ± 0.006** |
| BCSC, log-mel + log-mel stats | 0.530 ± 0.005 | 0.526 ± 0.012 | 0.542 ± 0.038 | 0.538 ± 0.006 | **0.484 ± 0.022** | **0.831 ± 0.006** | **0.897 ± 0.011** |
| BCSC, PCEN + log-mel stats | **0.541 ± 0.015** | **0.532 ± 0.017** | **0.567 ± 0.014** | 0.540 ± 0.000 | 0.468 ± 0.025 | 0.810 ± 0.018 | 0.896 ± 0.003 |
| BCSC, PCEN + PCEN stats | 0.520 ± 0.011 | 0.516 ± 0.009 | 0.533 ± 0.014 | 0.535 ± 0.005 | 0.465 ± 0.005 | 0.818 ± 0.014 | 0.888 ± 0.006 |
| log-mel stats (baseline) | 0.512 | 0.475 | 0.625 | 0.530 | 0.425 | 0.801 | 0.881 |
| PCEN stats | 0.486 | 0.498 | 0.450 | 0.525 | 0.430 | 0.790 | 0.859 |

* **PCEN does not clearly help.** For the code alone it is a wash: matching excluding zebra 0.514 vs 0.509, insect AUC
  0.875 vs 0.872, but mammal AUC −0.014 and dcase F1 −0.012. With log-mel statistics the 4-way mean is +0.011
  (0.541 vs 0.530), and +0.006 excluding zebra. The paired per-seed differences excluding zebra are +0.017, +0.011 and −0.008.
  Seed 0 alone looked like a gain (+0.031 on the 4-way mean); the other two seeds removed most of it. Mammal AUC is
  lower with PCEN on average (0.810 vs 0.831). Every gap is under one standard error.
* **As a hand-crafted baseline, PCEN statistics are worse than log-mel statistics** (0.486 vs 0.512 on the 4-way mean,
  −0.022 insect AUC), though better excluding zebra (0.498 vs 0.475). Pairing PCEN codes with PCEN statistics is worse than
  pairing them with log-mel statistics (0.520 vs 0.541). Part of the complementarity of code and statistics comes
  from the log statistics keeping absolute level, which PCEN normalises away.
* **A plausible reason (not tested).** The median front end already removes each band's stationary level per clip.
  PCEN's extra adaptation (a 0.4 s running gain) mainly helps with slowly varying background, which may matter less
  for these short, mostly focal clips, so the code ends up encoding much the same events.

Conclusion: PCEN with standard parameters is not a better front end for this model on these tasks. The main table keeps
the median front end. Parameters tuned for bioacoustics (e.g. a longer time constant or a smaller power) were not tried.
Raw numbers: `results/beans_next_k64_l32_pcen{,_s1,_s2}.json` (code on PCEN, log-mel statistics) and
`results/beans_next_k64_l32_pcen{,_s1,_s2}_pcenstats.json` (PCEN statistics), with matching `results/eval_*.log`,
`models/train_k64_l32_pcen*.log` and models.

### Student-t likelihood

The Gaussian noise model is checked against the data first. Residuals of the main-table model on 64 pretraining
crops, standardised by E[β], have excess kurtosis 1.37 and skew −0.08. Their 0.1% and 99.9% quantiles are −3.76 and
+3.58, against ±3.09 for a Gaussian. A Student-t fit gives ν ≈ 8.7 and only +0.012 nats per cell of
log-likelihood. So the noise is mildly heavy-tailed, nearly symmetric, and the −3 floor is hit by only 0.5% of cells.

`BayesianCSC(..., nu=ν)` (`train_dictionary --nu`) makes the likelihood Student-t, as a scale mixture
x ~ N(Dz, (β λ)⁻¹) with λ ~ Gamma(ν/2, ν/2) per cell and q(λ) in closed form:
E[λ] = (ν + 1) / (ν + β E[(x − Dz)²]). Per-cell precisions break the convolutional Gram that the fast greedy E-step
relies on. Each E-step round therefore uses an exact bound. With w = λ̄ / λ_max ≤ 1 and the current fit a₀,
w(x − a)² ≤ (x̃ − a)² + const with x̃ = w x + (1 − w) a₀, tight at a = a₀. The unchanged sweeps run on x̃ at
precision β λ_max, so they maximise a lower bound on the Student-t ELBO. β is then updated from the λ-weighted
residual, and the dictionary M-step uses the same x̃. The first round stays Gaussian. The weights use the tempered
precision during annealing, so structure the dictionary has not yet learned is not discarded as outliers: with untempered
weights, synthetic atom recovery dropped from 0.95 to 0.88. Tests check that the default path is unchanged and that
synthetic atoms are recovered as well as with the Gaussian likelihood. With 10% large outliers, the Gaussian model keeps 50
active positions against 72 on the clean data (outliers inflate its noise estimate); the Student-t keeps 71.

Same configuration as the main table (K = 64, L = 32, 8.3 h, median front end). ν = 8 (the fitted value) uses seeds 0–2,
compared with the Gaussian seeds `v2`, `s1`, `s2`; ν = 3 uses seed 0 only. Training took 670–755 s (Gaussian
476–598 s). Encoding ran at 61–74× real time, against ~90×.

| Features | Seeds | 4-way mean | excl. zebra | zebra (n=40) | dcase F1 | mammal AUC | insect AUC | Held-out EV | Active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BCSC, Gaussian | 3 | **0.496 ± 0.007** | **0.509 ± 0.015** | **0.458 ± 0.029** | **0.483 ± 0.008** | **0.831 ± 0.010** | **0.872 ± 0.019** | **0.763 ± 0.003** | 2.2% |
| BCSC, Student-t ν = 8 | 3 | 0.488 ± 0.002 | 0.506 ± 0.003 | 0.433 ± 0.014 | 0.463 ± 0.055 | 0.822 ± 0.014 | 0.844 ± 0.012 | 0.719 ± 0.001 | 1.3% |
| BCSC, Student-t ν = 3 | 1 | 0.499 | 0.507 | 0.475 | 0.472 | 0.814 | 0.814 | 0.685 | 0.9% |
| + log-mel, Gaussian | 3 | **0.530 ± 0.005** | **0.526 ± 0.012** | 0.542 ± 0.038 | 0.484 ± 0.022 | **0.831 ± 0.006** | **0.897 ± 0.011** | | |
| + log-mel, Student-t ν = 8 | 3 | 0.523 ± 0.010 | 0.514 ± 0.006 | 0.550 ± 0.025 | 0.470 ± 0.009 | 0.821 ± 0.018 | 0.880 ± 0.006 | | |
| + log-mel, Student-t ν = 3 | 1 | 0.545 | 0.535 | 0.575 | 0.495 | 0.807 | 0.875 | | |

"Active" is the fraction of code positions with inclusion probability > 0.5 at the end of training.

* **The Student-t likelihood does not help, and it costs insect presence.** With ν = 8, matching is unchanged or
  slightly worse: 0.506 vs 0.509 alone and 0.514 vs 0.526 with log-mel, excluding zebra. Insect AUC is lower on every
  seed, by 0.019–0.040 alone and 0.012–0.023 with log-mel. Heavier tails make it worse: on seed 0, insect AUC is 0.882
  (Gaussian), 0.855 (ν = 8) and 0.814 (ν = 3). The ν = 3 run ties the Gaussian on matching with log-mel (0.535) and has a
  higher dcase F1 (0.495 vs 0.460, under one standard error), but it is a single seed.
* **What it changes is the code.** Codes get much sparser (2.2% → 1.3% → 0.9% of positions active) and the fit by
  squared error drops (held-out explained variance 0.763 → 0.719 → 0.685). That is by design: cells the model treats
  as outliers are no longer explained. Explained variance is a squared-error measure, which the Student-t model does not
  minimise, so the lower value is not itself a defect.
* **A plausible reason for the insect cost (not tested).** Insect stridulation is often loud, narrowband and
  sustained. Atoms fitted to bird-heavy pretraining audio explain it poorly, so its cells are large residuals, and a
  robust likelihood down-weights exactly those. The Gaussian model spends activations on them, and those activations
  are what the presence probe uses. Here an "outlier" is often signal the dictionary does not cover.

Conclusion: the residuals are only mildly heavy-tailed, and a Student-t likelihood trades a sparser code for less
coverage of rare sounds, at a net cost on these tasks. The main table keeps the Gaussian likelihood. Raw numbers:
`results/beans_next_k64_l32_t{8,8_s1,8_s2,3}.json` and `results/heldout_fit_t.json`, with matching `results/eval_*.log`,
`models/train_k64_l32_t*.log` and models.

### Matching in a learned space

Matching asks whether two clips have the same source. Cosine similarity gives every feature the same weight, including
features that repeat each other and features that change from second to second within one recording. `bcsc/compare.py`
instead models the features of a 3 s crop as *mean + source + crop noise*: two Gaussians whose covariances have a
closed form given crops grouped by recording (the two-covariance or PLDA model of speaker verification). **No labels
are used**, only 2,794 unlabelled recordings. In the model's coordinates every direction is scaled to unit variance and
weighted by its *same-source correlation*, the share of its variance that comes from the source. A clip is the average of
its loudest 3 s crops (at most 10), and clips are compared by cosine. Fitting takes 14 s without a dictionary, and 6 min
with one, nearly all of it encoding.

The log-mel features also gain a new block, **band correlations** (`bcsc.features.band_correlations`): the correlations between
16 broad frequency bands at the same moment and 40 and 160 ms apart, 648 numbers. They describe how the parts of
a call move together, which per-band means, deviations and maxima cannot.

**A dev set that can resolve differences.** The 4-way tasks have 40–200 examples each, too few to choose between
methods, and choosing on them would fit the test set. `results/devset_species.csv` lists 785 recordings of 288 species
(birds, amphibians, insects; median 21 s) from BEANS-Next tasks we do not evaluate, sharing no recording with an
evaluated task. (Nine of them turned out to be among the matcher's 2,794 unlabelled recordings under another id.
Without them the gain below is the same, +0.153 [+0.130, +0.177].) Every recording is a query, and its *expected*
4-way accuracy over all possible confusers has a closed form, so no trials are sampled. Confusers are other species of
the same class or, harder, of the same genus. Chance is 0.25. Brackets are 95% bootstrap intervals over species, and rows
with the code average 3 dictionary seeds (`v2`, `s1`, `s2`).

The previous recipe is code + log-mel statistics under plain cosine, pooled over the whole clip (0.507).

| Features | Cosine, whole clip | Cosine | Whitened | **Same-source** | vs previous recipe | Same-source, same-genus confusers |
|---|---:|---:|---:|---:|---:|---:|
| Log-mel statistics | 0.468 | 0.488 | 0.556 | 0.568 | +0.062 [+0.039, +0.085] | 0.449 |
| Sparse code | 0.499 | 0.509 | 0.587 | 0.600 | +0.093 [+0.072, +0.116] | 0.452 |
| Code + log-mel statistics | 0.507 | 0.519 | 0.606 | 0.625 | +0.119 [+0.096, +0.142] | 0.476 |
| Log-mel statistics + band correlations | 0.456 | 0.481 | 0.641 | 0.647 | +0.141 [+0.117, +0.166] | 0.493 |
| **All three** | 0.479 | 0.503 | 0.647 | **0.660** | **+0.153 [+0.131, +0.177]** | 0.493 |

The first column averages up to 10 evenly spaced crops as a stand-in for whole-clip pooling (0.468 against 0.470 for the
log-mel statistics). The others use the loudest crops. "Whitened" divides out the covariance of the crop features and
ignores which crops share a recording.

* **The space matters more than the features.** With all three features on the same crops, the learned space gains +0.157
  [+0.132, +0.185] over cosine. The band correlations are useless under cosine (−0.007 [−0.029, +0.017]), because 648
  correlated features drown the rest. In the learned space they add +0.079 [+0.058, +0.100] to the log-mel statistics.
* **The sparse code adds a little to the best log-mel features:** +0.012 [+0.002, +0.024] against same-class confusers, but
  nothing against same-genus confusers (+0.000 [−0.011, +0.012]). On its own it beats the log-mel statistics by
  +0.032 [+0.008, +0.057]. Without a dictionary at all, the recipe reaches 0.647.
* **Most of the gain is decorrelation.** On whole recordings, knowing which crops share a recording adds only +0.012
  [+0.001, +0.023] to whitening. On recordings cut to their loudest 1–6 s it adds 0.047–0.051, and every interval
  excludes zero (first seed).
* **Species labels would not improve this model.** Refitting it on the dev set's own labels (species-disjoint folds, log-mel
  features, evenly spaced crops) changes the score by at most +0.005 [−0.002, +0.012].
* **It is not just recognising the microphone.** Counting only partners from another recording session, the gain is
  +0.166 [+0.139, +0.193], as large as overall.
* **It needs about 1 s of audio.** On recordings cut to 1 s the gain is +0.032 [+0.007, +0.056]. At 0.6 s there is none
  (−0.022 [−0.047, +0.003]), and 0.3 s, shorter than an atom, is much worse (−0.108). `evaluate.py --same-source`
  therefore keeps the previous recipe for tasks whose median clip is shorter than 1 s (giant otter 0.64 s, zebra 0.26 s).

**On the benchmark** (accuracy, mean of 3 dictionary seeds, paired bootstrap over examples):

| Task | n | Log-mel statistics, cosine | Previous recipe | Log-mel + band correlations, same-source | **All three, same-source** | vs previous recipe |
|---|---:|---:|---:|---:|---:|---:|
| Unseen species | 200 | 0.530 | 0.573 | 0.640 | **0.668 ± 0.012** | +0.095 [+0.032, +0.160] |
| Crow | 200 | 0.435 | 0.483 | 0.560 | **0.598 ± 0.010** | +0.115 [+0.043, +0.188] |
| Both | 400 | 0.482 | 0.528 | 0.600 | **0.633** | +0.105 [+0.058, +0.153] |

Here the code adds +0.033 [+0.011, +0.057] to the best log-mel features. Giant otter (0.520) and zebra (0.542) keep the
previous recipe. No setting was chosen on these tasks, but this was not the first look at them. Two early prototypes and
an earlier version without a dictionary (evenly spaced crops, more weight on the most stable directions; unseen species
0.585, crow 0.570) were also run. Results: `results/beans_next_same_source_*.json` and, for the previous recipe,
`results/beans_next_cosine_*.json`, with per-example outcomes.

**Part of the unseen-species score comes from recording sessions; the gain apparently does not.** Recordings from one
outing tend to be uploaded together and get neighbouring archive numbers. By the dev set's definition of a session
(same archive, numbers at most 10,000 apart), 46% of the right references come from the query's session, but only 20%
of the wrong ones. 32% of the right references are even within 100 numbers (1% of the wrong ones), and choosing the
reference with the nearest number, without listening, scores 0.549. So scores on this task overstate how well a system
recognises species.

| References from the query's session | n | Previous recipe | All three, same-source | Gain |
|---|---:|---:|---:|---:|
| the right one | 93 | 0.695 | 0.781 | +0.086 [+0.007, +0.165] |
| only wrong ones | 30 | 0.522 | 0.833 | +0.311 [+0.122, +0.489] |
| none | 77 | 0.446 | 0.468 | +0.022 [−0.087, +0.139] |
| *the last two rows together* | 107 | 0.467 | 0.570 | +0.103 [+0.003, +0.202] |

A space that merely recognised sessions would lose where only wrong references share one, but it gains most there.
Where no reference shares the session, these 77 queries are too few to show a gain. The dev set answers this more
precisely: counting only partners from another session, the gain is +0.166 [+0.139, +0.193]. On crow, 5.5% of the
right and 3.0% of the wrong references come from the query's bird in the same year. Without those 11 queries the gain
is +0.122 [+0.046, +0.198]. The file names of otter and zebra clips do not tell. This split was made after the scores
were known (`results/learned_tasks/shortcuts.json`).

**Chosen on the dev set:** averaging the loudest crops instead of evenly spaced ones (+0.018 [+0.006, +0.031] for the
log-mel features), larger floors inside the logs of the pooled code features (+0.020 [+0.013, +0.027] for the code alone),
and the weights. Weighting a direction by its same-source correlation ρ beats the Bayes factor's own weights ρ/(1 − ρ²) by
+0.025 [+0.017, +0.033] with all three features: the latter favour the few directions that hardly change within a
recording, which identify the recording rather than the species. Shrinkage between 0.05 and 0.3 and 4 or 8 fitting crops
per recording change little. Because of these choices the dev scores are slightly optimistic.

**Tried and dropped** (first dictionary seed): correlations between individual atoms (−0.033 [−0.050, −0.016]: 2,080 pairs
that rarely co-occur), and the statistics of the model's denoised reconstruction instead of the log-mel's (−0.006
[−0.012, +0.001]). Measured on an earlier version of the recipe: pooling positive and negative activations separately
(−0.004), matching over small pitch shifts (no change), an exact multi-crop Bayes factor instead of averaged embeddings
(−0.031), and whitening the log-mel noise before coding (−0.011 [−0.022, −0.000]).

### Larger dictionaries in the learned space

Under plain cosine, larger and mixed-length dictionaries and more training audio looked slightly better, but the 4-way
tasks could not resolve the differences (see "K = 128 with more data"). The species dev set can. Each dictionary gets
its own matcher, fitted on the same 2,794 unlabelled recordings with unchanged settings. Every row averages 3
dictionary seeds, and differences are paired by recording.

| Dictionary | All three, same class | vs default | All three, same genus | vs default | Code alone, same class | vs default |
|---|---:|---:|---:|---:|---:|---:|
| **64 atoms of 32 frames, 8.3 h (default)** | 0.660 | | 0.493 | | 0.600 | |
| 64 atoms, mixed lengths, 8.3 h | 0.662 | +0.002 [−0.005, +0.009] | 0.499 | +0.005 [−0.003, +0.014] | 0.612 | +0.012 [+0.001, +0.024] |
| 64 atoms, 39.6 h | 0.659 | −0.001 [−0.005, +0.004] | 0.495 | +0.002 [−0.005, +0.009] | 0.600 | +0.000 [−0.008, +0.009] |
| 64 atoms, mixed lengths, 39.6 h | 0.664 | +0.004 [−0.002, +0.011] | 0.497 | +0.004 [−0.003, +0.010] | 0.619 | +0.019 [+0.007, +0.030] |
| 128 atoms, 8.3 h | 0.668 | +0.009 [+0.002, +0.016] | 0.506 | +0.013 [+0.004, +0.022] | 0.625 | +0.025 [+0.014, +0.035] |
| 128 atoms, 39.6 h | 0.666 | +0.007 [+0.001, +0.013] | 0.501 | +0.008 [−0.001, +0.015] | 0.624 | +0.024 [+0.014, +0.034] |
| **128 atoms, mixed lengths, 39.6 h** | 0.671 | +0.011 [+0.004, +0.019] | 0.511 | +0.018 [+0.009, +0.027] | 0.635 | +0.035 [+0.023, +0.046] |

* **More atoms help a little.** Averaged over the three matched pairs of rows, 128 atoms instead of 64 gain +0.008
  [+0.003, +0.013] with all three features, +0.011 [+0.005, +0.017] against same-genus confusers, and +0.021 [+0.014,
  +0.028] for the code alone.
* **Mixed atom lengths help the code alone** (+0.014 [+0.006, +0.022]). Next to the log-mel features, little of that
  is left (+0.004 [−0.001, +0.008]).
* **More training audio changes nothing:** −0.000 [−0.003, +0.003] for 39.6 h instead of 8.3 h.
* **The best dictionary** has 128 atoms of mixed lengths and 39.6 h of audio: +0.011 [+0.004, +0.019]. It nearly
  doubles what the code adds to the log-mel features, from +0.012 [+0.002, +0.024] to +0.023 [+0.011, +0.036]. Against
  same-genus confusers, where the default code adds nothing, it adds +0.018 [+0.004, +0.032].
* **The band correlations already hold part of what a larger dictionary finds.** Without them (code + log-mel
  statistics) the best dictionary gains twice as much, +0.023 [+0.013, +0.033].
* **The gain does not come from dev recordings in the training audio.** 172 of the 785 are also in the 39.6 h corpus,
  21 of them in the 8.3 h corpus too. On the other 613 the best dictionary gains +0.012 [+0.004, +0.020], and the
  other differences hardly change either.

**On the benchmark the gain does not show.** Only the best dictionary was scored there (mean ± standard deviation over
3 seeds, all three features, paired bootstrap over examples):

| Task | n | Default | 128 atoms, mixed lengths, 39.6 h | Difference |
|---|---:|---:|---:|---:|
| Unseen species | 200 | 0.668 ± 0.012 | 0.645 ± 0.013 | −0.023 [−0.053, +0.007] |
| Crow | 200 | 0.598 ± 0.010 | 0.618 ± 0.018 | +0.020 [−0.015, +0.053] |
| Both | 400 | 0.633 | 0.632 | −0.002 [−0.024, +0.021] |

A gain of 0.01 is too small to see in 400 examples, and a small loss cannot be excluded either. **The default
therefore stays** at 64 atoms trained on 8.3 h. 128 atoms encode at half the speed (40× instead of 82× real time) for
+0.011 on top of the +0.153 that the learned space brought.

The settings of the matcher were chosen with the 64-atom dictionary, which may be a small handicap for the larger
ones. Uniform atoms of 64 frames (8.3 h) were dropped after one seed (+0.004 [−0.004, +0.011]). Results:
`results/devset/` and `results/beans_next_same_source_k128_*.json`. The matchers of these dictionaries are not stored
(4–5 MB each); "Reproducing" has the commands.

### Presence and detection in the learned space

Do band correlations and the same-source space also help the other two task families? **Not in a way we would use.**
Presence does not change on mammals and gets worse on insects. Detection scores higher on DCASE, but only because the
space recognises which project a clip was recorded for, and it does not change on gibbon. Both task families keep their
previous recipes.

`evaluate.py --same-source` now covers them, with the matcher fitted above and none of its settings changed:

* **Presence** (is there a mammal, or an insect, in the clip?). The logistic probe gets the clip embedding that the matcher
  uses, the average of the loudest 3 s crops in same-source coordinates, instead of standardised statistics of the whole
  clip. The probe itself is unchanged: 5-fold CV on the task's labels, L2 strength by nested CV.
* **Few-shot detection** (which of 3–4 reference sounds are in the query?). A reference is scored by its cosine to the query
  in the same-source space instead of the cosine of standardised features.

**Choosing the presence recipe.** The dev data are bird-presence and amphibian-presence, two tasks of the same kind
that we do not evaluate, without the examples that share a recording with an evaluated task or with the audio behind
the dictionary and the matcher (1,362 and 1,365 examples are left). How much extra features help a probe depends on
the number of labels, so it was trained on balanced subsets of 448 and 636 examples, the sizes of mammal- and
insect-presence. The table gives accuracy / AUC averaged over both tasks and both sizes, with 95% intervals over
species (first dictionary seed). It was computed again after the test run, with the stricter source filter described
under "Limitations and next steps". The version on which the recipe was chosen had 67 more examples and ranked the
recipes with the code in the same order.

| Probe input | Log-mel only | With the code | vs current recipe, accuracy | vs current recipe, AUC |
|---|---:|---:|---:|---:|
| Whole clip: code + log-mel statistics (current recipe) | 0.739 / 0.805 | 0.775 / 0.846 | | |
| Whole clip, with band correlations | 0.764 / 0.833 | 0.781 / 0.852 | +0.006 [−0.001, +0.012] | +0.006 [+0.001, +0.011] |
| The same features, mean over the loudest 3 s crops | 0.768 / 0.840 | 0.775 / 0.848 | −0.000 [−0.012, +0.010] | +0.002 [−0.009, +0.011] |
| The same features, maximum over those crops | 0.744 / 0.817 | 0.763 / 0.835 | −0.012 [−0.022, −0.001] | −0.011 [−0.020, −0.001] |
| Loudest crops, whitened | 0.783 / 0.863 | 0.787 / 0.870 | +0.012 [−0.003, +0.026] | +0.024 [+0.009, +0.036] |
| **Loudest crops, same-source** | 0.784 / 0.864 | **0.796 / 0.874** | **+0.021 [+0.005, +0.033]** | **+0.028 [+0.013, +0.040]** |

* **On these tasks the space helps.** Next to the code, band correlations add little and the loudest crops nothing.
  The same crop features score 0.796 in same-source coordinates instead of 0.775 as a standardised average.
* **Log-mel features gain most.** Without a dictionary the learned space lifts the probe from 0.739 to 0.784, level
  with the current recipe with the code (+0.009 [−0.006, +0.023]). The code is worth +0.036 [+0.022, +0.050] in the
  current recipe but only +0.012 [−0.001, +0.024] in the learned space.

**Choosing the detection recipe.** Matching only ranks the references of one query. In detection one threshold serves all
queries, so scores must also be comparable between queries. The dev data are the 785 recordings of the species dev set,
cut to their loudest 1.96 s (the length of every DCASE clip) or 3.96 s (gibbon). Two recordings of one species are a
match, recordings of two species of one class are not. The simulated prompts have 4 (or 3) references, one of which
matches in half of the cases. Their expected F1 has a closed form, so nothing is sampled. Means over both lengths (first
dictionary seed):

| Score | AUC | F1, best threshold | vs current recipe | F1, prompt-based threshold | F1, "same source" threshold |
|---|---:|---:|---:|---:|---:|
| Cosine of code + log-mel statistics (current recipe) | 0.682 | 0.346 | | 0.330 | |
| **Same-source cosine** | 0.741 | **0.440** | **+0.094 [+0.071, +0.117]** | **0.434** | 0.373 |
| … without the code | 0.736 | 0.433 | +0.086 [+0.060, +0.109] | 0.427 | 0.349 |
| … matcher fitted on crops of the clips' own length | 0.747 | 0.446 | +0.100 [+0.074, +0.120] | 0.439 | 0.371 |
| … score-normalised | 0.742 | 0.439 | +0.093 [+0.072, +0.117] | 0.435 | |
| Log Bayes factor | 0.718 | 0.396 | +0.050 [+0.026, +0.071] | 0.386 | 0.301 |
| … score-normalised | 0.746 | 0.445 | +0.098 [+0.075, +0.119] | 0.438 | |

* **The log Bayes factor loses here too**, by 0.044 [0.028, 0.066] to the cosine, although one threshold for all queries is
  what it is built for. Normalising each score by both clips' scores against 1,000 unlabelled recordings repairs it, but
  then it only ties with the cosine (+0.005 [−0.009, +0.017]). Normalising the cosine, or fitting the matcher on crops of
  the clips' own length, changes little as well (at most +0.006, intervals include zero). We kept the simplest, the
  matcher's own cosine, although it is not the nominal best.
* **Two thresholds need no labels.** *Prompt-based*: the references of one prompt are different sounds, so their
  similarities to each other show how high a wrong reference scores. Letting 10% of those pairs pass costs 0.006 against
  the best threshold. *"Same source"*: the score above which two clips more likely than not share a source, calibrated on
  pairs of crops from the same and from different unlabelled recordings. On the dev set it is too strict, because two
  crops of one recording are much more alike (median similarity 0.41–0.46) than two recordings of one species
  (0.10–0.11), and only a quarter of the matches pass. So we chose the prompt-based one.

**On the benchmark** (mean ± standard deviation over 3 dictionary seeds, paired bootstrap over examples; detection is
macro-F1, where answering every reference gives 0.269 on DCASE and 0.227 on gibbon):

| Task | Current recipe | Same-source, log-mel only | Same-source, with the code | vs current recipe |
|---|---:|---:|---:|---:|
| Mammal presence, accuracy | 0.766 ± 0.007 | 0.761 | 0.778 ± 0.009 | +0.011 [−0.019, +0.042] |
| Mammal presence, AUC | 0.848 ± 0.004 | 0.841 | 0.854 ± 0.005 | +0.006 [−0.017, +0.027] |
| Insect presence, accuracy | 0.811 ± 0.009 | 0.775 | 0.792 ± 0.007 | −0.019 [−0.044, +0.006] |
| Insect presence, AUC | 0.898 ± 0.012 | 0.860 | 0.869 ± 0.004 | **−0.029 [−0.049, −0.011]** |
| DCASE detection, threshold from CV | 0.412 ± 0.010 | 0.443 | 0.458 ± 0.014 | **+0.046 [+0.004, +0.089]** |
| DCASE detection, prompt-based threshold | 0.388 ± 0.022 | 0.205 | 0.183 ± 0.011 | **−0.205 [−0.281, −0.131]** |
| Gibbon detection, threshold from CV | 0.247 ± 0.007 | 0.246 | 0.247 ± 0.007 | +0.000 [−0.015, +0.016] |
| Gibbon detection, prompt-based threshold | 0.075 ± 0.013 | 0.113 | 0.144 ± 0.008 | **+0.070 [+0.024, +0.124]** |

* **The presence gain does not carry over** from birds and amphibians to mammals and insects. The dev gain was not an
  artefact of where the clips come from. That was a real risk: 97% of the Xeno-canto clips in bird-presence are
  positive but only 7% in amphibian-presence, so a probe can profit from recognising the archive. Among clips of one
  archive, however, the gain is larger (+0.043 [+0.025, +0.056] AUC). We had no mammal and only 72 insect recordings left
  to tune on, and did not look further for the cause.
* **The DCASE gain is a shortcut.** The prompts mix clips from five recording projects (songbirds, hyenas, meerkats,
  jackdaws, and one labelled "Other Animal"). Of the 125 references that do occur in their query, 123 come from the
  query's own project. Answering *every* reference from the query's project, known from the file names, scores 0.453
  [0.404, 0.496]. The learned space does no better than that (+0.005 [−0.014, +0.022]) and agrees with it on 92% of the
  references. Within a project, one threshold cannot tell right from wrong references in the learned space (AUC 0.460
  [0.404, 0.516]), while it can to some extent with the current recipe (0.657 [0.603, 0.717]). Even inside one query, a
  right reference beats a wrong one from the same project in only 54% of the pairs, against 63% (−0.094 [−0.181, −0.010]).
* **The DCASE interval is also optimistic**, because it treats the examples as independent. Resampling the 19 recordings of
  the queries instead gives [−0.028, +0.125].
* **The dev set could not show this.** There the gain holds when a match must come from another recording session (+0.088
  [+0.060, +0.111] in F1 at the best threshold), so the space does recognise species. But the dev confusers are other
  species from anywhere in the archives, whereas DCASE asks for different calls from the same recorders.
* **Gibbon stays below the trivial answer without labels.** The prompt-based threshold and the top-1 rule (0.161 to 0.216,
  +0.056 [+0.016, +0.096]) both improve, but answering every reference scores 0.227.
* **The label-free threshold chosen on dev fails on DCASE.** In 31% of the pairs of references in one prompt, the two come from
  different recordings of one project. The space finds these nearly as alike (median similarity 0.54) as two cuts of one
  recording (0.59), so the threshold ends up so high that only 16% of the right references pass. The "same source"
  threshold, which lost on dev, would have given 0.444 ± 0.003 on DCASE and 0.252 ± 0.001 on gibbon (calibrated for the
  first dictionary), close to the thresholds fitted on labels. We found that after the test run, so it needs confirming
  on other data, and on DCASE it rests on the same shortcut.

Recipe and thresholds were fixed before the test run, and each test task was scored once. The checks for shortcuts and
the numbers for the rejected threshold were computed afterwards from the stored scores. Nothing was chosen on them.
Results: `results/learned_tasks/`, with per-example outcomes; the checks are in `shortcuts.json`. The current recipe's
insect scores differ by up to 0.009 from earlier sections. Codes that are computed afresh, rounded in the cache or cached
by an earlier version differ slightly, and that can change the L2 strength chosen in a fold.

### Training the dictionary to tell sources apart

The dictionary is trained to reconstruct spectrograms, which is not what matching needs. This experiment trains the
atoms on the matching objective itself. A batch holds two 3 s crops of each of 64 recordings, and the loss is the
negative log posterior probability of the right partner: a softmax over the log Bayes factors of the same-source
model, whose covariances are updated along the way. Like the matcher, it needs no labels.

The gradient has to pass through the E-step. Rather than backpropagating through the sweeps, `bcsc/implicit.py`
differentiates the fixed point they converge to, which takes one linear solve per crop. On small problems it matches
finite differences (`tests/test_implicit.py`). On real crops the fast greedy E-step stops before an exact fixed
point, so there the active set is held fixed. The runs below also skip the solve: each coefficient reacts to its own
atom only.

After every change to the dictionary, the matcher is refitted from scratch on 600 recordings, then scored twice: finding the
partner of 320 held-out recordings among all 320, and the species dev set. All scores are for the code alone. The
reconstruction-trained start is the default dictionary, `v2`.

Two settings were tried on the trained dictionary. In the 500-step run, half of the crops also get another recording's
background mixed in, so that a shared microphone cannot give a pair away. The 240-step run uses exactly the settings of
the white-noise run: clean crops, like the held-out pairs, and steps twice as large (at most 0.03 rad per atom). The
averaged gradient uses clean crops too.

| Dictionary | Held-out pairs: loss | accuracy | Dev set | vs its start |
|---|---:|---:|---:|---:|
| **Trained on reconstruction** (the start) | 2.77 | 0.450 | 0.597 | |
| then 500 steps on same-source pairs (atoms move 0.21 rad) | 2.65 | 0.467 | 0.601 | +0.004 [−0.007, +0.016] |
| then 240 steps with the white-noise run's settings (0.27 rad) | 2.70 | 0.455 | 0.602 | +0.005 [−0.006, +0.017] |
| then 0.2 rad down the averaged gradient | 2.84 | 0.420 | 0.589 | −0.008 [−0.020, +0.004] |
| then 0.2 rad up the averaged gradient | 2.87 | 0.441 | 0.596 | −0.001 [−0.013, +0.011] |
| then 0.2 rad in a random direction | 2.75 | 0.450 | 0.601 | +0.004 [−0.007, +0.014] |
| then 0.2 rad in another random direction | 2.81 | 0.470 | 0.603 | +0.006 [−0.003, +0.016] |
| **White noise** (positive control) | 5.12 | 0.128 | 0.493 | |
| then 100 steps in which only the priors adapt | 7.01 | 0.091 | 0.463 | −0.030 [−0.052, −0.008] |
| then 240 steps on same-source pairs | 4.31 | 0.259 | 0.546 | **+0.053 [+0.027, +0.079]** |

**It does not improve a dictionary that already reconstructs well.**

* **The training works when there is something to learn.** From white-noise atoms it doubles the held-out matching
  accuracy and gains 0.053 on the dev set. Letting only the priors adapt does not, so the atoms are what improves.
* **From the reconstruction-trained dictionary, it does no better than random moves.** The settings that gain 0.053 from
  white noise gain 0.005 here, and two random moves of 0.2 rad change the dev score as much as either training run.
  Only the loss on held-out pairs ends slightly lower than after the random moves (2.65 and 2.70 against 2.75 and 2.81).
* **The gradient is almost all noise.** Gradients from independent batches of 64 pairs have a mean cosine of 0.0014. Averaged
  over 200 batches (21 h of audio), the two halves still agree only at 0.12. A step along that average does not
  lower the loss on held-out pairs once the matcher is refitted.
* **A better learner does not help either.** A small convolutional network trained on the same kind of pairs (half the
  crops with a mixed-in background) finds the held-out partner far more often (0.797), but scores only 0.601 on the dev
  set. That is below the closed-form matcher on log-mel features (0.647, a difference of −0.046 [−0.071, −0.020]), and
  adding the network to it gains nothing reliable (+0.008 [−0.006, +0.023]). Telling recordings apart is a different
  skill from telling species apart, which points to the training signal, not the atoms, as the limit.

So the part of this idea that pays is the closed-form matcher: learning how to *compare* features from unlabelled
recordings, not learning the features. Raw numbers and logs: `results/same_source_training/`.

## Usage

```python
from bcsc.model import BayesianCSC
from bcsc.frontend import LogMel, load_audio, remove_background

y, sr = load_audio("clip.wav")
S = remove_background(LogMel()(y, sr))    # (64, frames) log-mel, per-band median removed
model = BayesianCSC.load("models/bcsc_k64_l32_median_v2.npz")
post = model.infer([S])                   # Posterior: mu=E[z], s=Var[z], pip=γ, beta=E[β]
```

Comparing recordings in the learned space (see "Matching in a learned space"), with the background-subtracted
spectrograms of three recordings `S1`, `S2`, `S3`:

```python
from bcsc.compare import SameSource
from benchmarks.beans_next.matching import CLIP_CROPS, crop_features, loudest_crops

space = SameSource.load("models/same_source_k64_l32_median_v2.npz")      # fitted for the dictionary above
F, clip = crop_features([S1, S2, S3], model, CLIP_CROPS, pick=loudest_crops)
E = space.clip_embeddings(F, clip)                                       # one unit-norm row per recording
similarity = E @ E.T
```

Training a dictionary: `BayesianCSC(n_atoms, atom_len).fit(list_of_spectrograms)`. `atom_len` may be a list of
per-atom lengths (multi-scale dictionary).

## Reproducing

```bash
pip install -e ".[beans,test]"
```

```bash
pytest -q
```

Download and featurise the evaluated tasks (only these clips are fetched; ~5 GB of audio, cached as raw
log-mels; background removal is applied when loading):

```bash
PYTHONPATH=. python -m benchmarks.beans_next.data crow-4way giant-otter-4way zebra-4way unseen-species-4way gibbon-fewshot-detection-balanced dcase-fewshot-detection-balanced mammal-presence insect-presence
```

Fetch the pretraining corpus (8.3 h, 800 clips):

```bash
PYTHONPATH=. python -m benchmarks.beans_next.data --from-list results/pretrain_clips_8h.txt
cp results/pretrain_clips_8h.txt ~/beans_next_data/pretrain_clips.txt
```

To draw a new corpus without any recording used by an evaluated task, sample from other tasks. The stored lists were drawn
with these commands when the filter compared recording ids only. It now also compares file names, so the same commands
give a slightly different sample:

```bash
EVAL="crow-4way giant-otter-4way zebra-4way unseen-species-4way gibbon-fewshot-detection-balanced dcase-fewshot-detection-balanced mammal-presence insect-presence"
PYTHONPATH=. python -m benchmarks.beans_next.data t2-captioning --max-examples 600 --exclude-tasks $EVAL --save-list new_clips.txt
PYTHONPATH=. python -m benchmarks.beans_next.data t3-structural-captioning --max-examples 200 --exclude-tasks $EVAL --save-list new_clips.txt
```

Train (~8 min on 4 cores), evaluate (~25 min), and benchmark the E-step:

```bash
PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --out models/bcsc_k64_l32_median_v2.npz
```

The K = 128 dictionary (~19 min):

```bash
PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --atoms 128 --batches 400 --out models/bcsc_k128_l32_median.npz
```

```bash
PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_k64_l32_median_v2.npz --out results/beans_next_k64_l32_median_v2.json
```

Multi-scale dictionary (16 atoms each of 8, 16, 32, 64 frames; ~9 min), its evaluation, and the per-length ablation:

```bash
PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --atoms 64 --atom-lens 8 16 32 64 --out models/bcsc_k64_ms8-64_median.npz
PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_k64_ms8-64_median.npz --out results/beans_next_k64_ms8-64_median.json
PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_k64_ms8-64_median.npz --methods bcsc@8 bcsc@16 bcsc@32 bcsc@64 bcsc@8+16 bcsc@32+64 both@8+16 both@32+64 --out results/beans_next_k64_ms8-64_bylen.json
```

The 39.6 h corpus is a superset of the 8.3 h list: fetch it, train with the batches scaled by 4.8× and measure held-out fit.

```bash
PYTHONPATH=. python -m benchmarks.beans_next.data --from-list results/pretrain_clips_40h.txt
PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --clips results/pretrain_clips_40h.txt --batches 1430 --out models/bcsc_k64_l32_median_40h.npz
PYTHONPATH=. python -m benchmarks.beans_next.heldout_fit models/bcsc_k64_l32_median_v2.npz models/bcsc_k64_l32_median_40h.npz --out results/heldout_fit.json
```

It was grown from the 8.3 h list with further non-evaluated tasks (`--skip-list` drops examples already in the list):

```bash
cp results/pretrain_clips_8h.txt ~/beans_next_data/pretrain_clips_big.txt
for spec in "t2-captioning 1400" "t3-structural-captioning 800" "t2-behavior 500" "amphibian-presence 400" "f0-mean-seen-taxa 400" "t3-vocalization-presence-binary 300" "t3-species-count-oe 200"; do
  set -- $spec
  PYTHONPATH=. python -m benchmarks.beans_next.data $1 --max-examples $2 --exclude-tasks $EVAL --skip-list ~/beans_next_data/pretrain_clips_big.txt --save-list ~/beans_next_data/pretrain_clips_big.txt
done
```

Train the multi-scale dictionary on the 39.6 h corpus with equal compute (seeds 0, 1, 2) and summarise over seeds:

```bash
for s in 0 1 2; do
  n=k64_ms8-64_median_40h_b300$([ $s = 0 ] || echo _seed$s)
  PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --clips results/pretrain_clips_40h.txt --batches 300 --atom-lens 8 16 32 64 --seed $s --out models/bcsc_$n.npz
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_$n.npz --out results/beans_next_$n.json
done
PYTHONPATH=. python -m benchmarks.beans_next.seed_table "39.6 h, multi-scale" results/beans_next_k64_ms8-64_median_40h_b300{,_seed1,_seed2}.json
```

Detection rescored with the benchmark's label-wise macro-F1 (about 30 s per dictionary), then summarised:

```bash
for m in models/bcsc_*_median*.npz; do s=$(basename $m .npz); PYTHONPATH=. python -m benchmarks.beans_next.evaluate --tasks gibbon-fewshot-detection-balanced dcase-fewshot-detection-balanced --methods bcsc both --model $m --out results/detection_macro_f1/${s#bcsc_}.json; done
```

```bash
PYTHONPATH=. python -m benchmarks.beans_next.detection_table
```

K = 128 on both corpora with equal compute (400 batches, seeds 0–2; ~22–27 min each to train, ~1 h each to evaluate), the presence-probe
check over all cells, and held-out fit:

```bash
for s in 0 1 2; do
  sfx=$([ $s = 0 ] || echo _seed$s)
  for spec in "k128_l32_median_40h_b400$sfx" "k128_ms8-64_median_40h_b400$sfx --atom-lens 8 16 32 64"; do
    set -- $spec; n=$1; shift
    PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --atoms 128 --clips results/pretrain_clips_40h.txt --batches 400 --seed $s "$@" --out models/bcsc_$n.npz
    PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_$n.npz --out results/beans_next_$n.json
  done
done
for s in 1 2; do
  PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --atoms 128 --clips results/pretrain_clips_8h.txt --batches 400 --seed $s --out models/bcsc_k128_l32_median_s$s.npz
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_k128_l32_median_s$s.npz --out results/beans_next_k128_l32_median_s$s.json
done
PYTHONPATH=. python -m benchmarks.beans_next.probe_check models/bcsc_k64_l32_median_{v2,s1,s2,40h_b300,40h_b300_seed1,40h_b300_seed2}.npz models/bcsc_k64_ms8-64_median{,_s1,_s2,_40h_b300,_40h_b300_seed1,_40h_b300_seed2}.npz models/bcsc_k128_l32_median{,_s1,_s2,_40h_b400,_40h_b400_seed1,_40h_b400_seed2}.npz models/bcsc_k128_ms8-64_median_40h_b400{,_seed1,_seed2}.npz --out results/probe_check.json
PYTHONPATH=. python -m benchmarks.beans_next.probe_check --table
for m in models/bcsc_k64_l32_median_{v2,s1,s2,40h_b300,40h_b300_seed1,40h_b300_seed2}.npz models/bcsc_k64_ms8-64_median{,_s1,_s2,_40h_b300,_40h_b300_seed1,_40h_b300_seed2}.npz models/bcsc_k128_l32_median{,_s1,_s2,_40h_b400,_40h_b400_seed1,_40h_b400_seed2}.npz models/bcsc_k128_ms8-64_median_40h_b400{,_seed1,_seed2}.npz; do
  s=$(basename $m .npz); PYTHONPATH=. python -m benchmarks.beans_next.evaluate --tasks mammal-presence insect-presence --model $m --out results/presence_nested/${s#bcsc_}.json
done
PYTHONPATH=. python -m benchmarks.beans_next.presence_table
PYTHONPATH=. python -m benchmarks.beans_next.heldout_fit models/bcsc_k128_l32_median_{s1,s2,40h_b400,40h_b400_seed1,40h_b400_seed2}.npz models/bcsc_k128_ms8-64_median_40h_b400{,_seed1,_seed2}.npz --out results/heldout_fit_k128.json
```

Gibbon detection (contrast detector and background-null thresholds; about 1 min per dictionary):

```bash
python -m benchmarks.beans_next.data gibbon-fewshot-detection-balanced dcase-fewshot-detection-balanced
for m in k64_l32_median_v2 k64_l32_median_s1 k64_l32_median_s2 k64_ms8-64_median k64_ms8-64_median_s1 k64_ms8-64_median_s2; do
  PYTHONPATH=. python -m benchmarks.beans_next.contrast_detection --model models/bcsc_$m.npz --out results/detection_contrast/$m.json; done
PYTHONPATH=. python -m benchmarks.beans_next.contrast_detection --out results/detection_contrast/logmel.json
PYTHONPATH=. python -m benchmarks.beans_next.contrast_table
PYTHONPATH=. python -m benchmarks.beans_next.contrast_bootstrap
for m in k64_l32_median_v2 k64_l32_median_s1 k64_l32_median_s2 k64_ms8-64_median k64_ms8-64_median_s1 k64_ms8-64_median_s2; do
  PYTHONPATH=. python -m benchmarks.beans_next.ref_conditioned --model models/bcsc_$m.npz --out results/detection_refcond/$m.json
  PYTHONPATH=. python -m benchmarks.beans_next.ref_conditioned --background-atoms 8 --model models/bcsc_$m.npz --out results/detection_refcond/${m}_bg8.json; done
for m in k64_l32_median_v2 k64_l32_median_s1 k64_l32_median_s2 k64_ms8-64_median k64_ms8-64_median_s1 k64_ms8-64_median_s2; do
  PYTHONPATH=. python -m benchmarks.beans_next.dtw_detection --model models/bcsc_$m.npz --out results/detection_dtw/$m.json; done
PYTHONPATH=. python -m benchmarks.beans_next.dtw_detection --out results/detection_dtw/logmel.json
PYTHONPATH=. python -m benchmarks.beans_next.call_types --out results/detection_calltypes/summary.json
```

Slower-forgetting M-step on 39.6 h (memory grows to 1000 batches after annealing; L = 32):

```bash
for s in 0 1 2; do
  n=k64_l32_median_40h_b300_mem1000$([ $s = 0 ] || echo _seed$s)
  PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --clips results/pretrain_clips_40h.txt --batches 300 --forget-memory 1000 --seed $s --out models/bcsc_$n.npz
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_$n.npz --out results/beans_next_$n.json
done
PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --clips results/pretrain_clips_40h.txt --batches 1430 --forget-memory 1000 --out models/bcsc_k64_l32_median_40h_b1430_mem1000.npz
```

Student-t likelihood (K = 64, L = 32, 8.3 h, ν = 8):

```bash
for s in 0 1 2; do
  n=k64_l32_t8$([ $s = 0 ] || echo _s$s)
  PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background median --clips results/pretrain_clips_8h.txt --nu 8 --seed $s --out models/bcsc_$n.npz
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_$n.npz --out results/beans_next_$n.json
done
```

PCEN front end (K = 64, L = 32, 8.3 h; the code on PCEN, the baseline statistics on the median log-mel):

```bash
for s in 0 1 2; do
  n=k64_l32_pcen$([ $s = 0 ] || echo _s$s)
  PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --background pcen --clips results/pretrain_clips_8h.txt --seed $s --out models/bcsc_$n.npz
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background pcen --baseline-background median --model models/bcsc_$n.npz --out results/beans_next_$n.json
done
```

Second-layer CSC pooling on the 39.6 h multi-scale dictionaries (layer 2 trained on the 8.3 h clips; ~5 min each):

```bash
for s in 0 1 2; do
  suf=$([ $s = 0 ] || echo _seed$s); n=l2_k64_l16_h4_on_ms8-64_40h_b300$suf
  PYTHONPATH=. python -m benchmarks.beans_next.train_layer2 --layer1 models/bcsc_k64_ms8-64_median_40h_b300$suf.npz --hop 4 --atoms 64 --atom-len 16 --seed $s --out models/bcsc_$n.npz
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --model models/bcsc_k64_ms8-64_median_40h_b300$suf.npz --layer2 models/bcsc_$n.npz --methods bcsc both bcsc:layer2 bcsc:global+layer2 both:global+layer2 --out results/beans_next_$n.json
done
```

Matching in a learned space: fetch the dev set and the unlabelled recordings, fit the matcher (14 s without a dictionary,
about 6 min with one), then score it on the dev set (about 5 min per dictionary) and on the 4-way tasks:

```bash
PYTHONPATH=. python -m benchmarks.beans_next.devset --fetch
PYTHONPATH=. python -m benchmarks.beans_next.data --from-list results/same_source_clips.txt
PYTHONPATH=. python -m benchmarks.beans_next.matching --out models/same_source_logmel.npz
PYTHONPATH=. python -m benchmarks.beans_next.devset --same-source models/same_source_logmel.npz --out results/devset/logmel.json
for n in k64_l32_median_v2 k64_l32_median_s1 k64_l32_median_s2; do
  PYTHONPATH=. python -m benchmarks.beans_next.matching --model models/bcsc_$n.npz --out models/same_source_$n.npz
  PYTHONPATH=. python -m benchmarks.beans_next.devset --model models/bcsc_$n.npz --same-source models/same_source_$n.npz --out results/devset/$n.json
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --tasks crow-4way unseen-species-4way giant-otter-4way zebra-4way --methods logmel+corr both+corr --model models/bcsc_$n.npz --same-source models/same_source_$n.npz --out results/beans_next_same_source_$n.json
done
for t in 0.3 0.6 1 2 3 6; do
  PYTHONPATH=. python -m benchmarks.beans_next.devset --model models/bcsc_k64_l32_median_v2.npz --same-source models/same_source_k64_l32_median_v2.npz --seconds $t --out results/devset/k64_l32_median_v2_${t}s.json
done
# the previous recipe, and paired differences on a benchmark task (mean over the dictionaries)
for n in k64_l32_median_v2 k64_l32_median_s1 k64_l32_median_s2; do
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --tasks crow-4way unseen-species-4way giant-otter-4way zebra-4way --methods logmel both --model models/bcsc_$n.npz --out results/beans_next_cosine_$n.json
done
PYTHONPATH=. python -m benchmarks.beans_next.paired unseen-species-4way "results/beans_next_cosine_k64_*.json::both" "results/beans_next_same_source_k64_*.json::logmel+corr" "results/beans_next_same_source_k64_*.json::both+corr"
```

The averages over dictionary seeds and their intervals come from the per-recording scores in `results/devset/` and the
per-example outcomes that `evaluate.py` writes (bootstrap intervals differ by up to 0.005 between random draws). The split
by recording session comes from `shortcuts.py`, see the commands below. The comparisons behind the choices (weights, floors, crops), the dropped
ideas and the species-label check used exploratory scripts that are not in this repository.

Larger dictionaries in the learned space: fit and score a matcher for each (about 10 min per dictionary with 64 atoms and
20 min with 128), tabulate the dev set, and score the best ones on the benchmark. The stored files of these dictionaries were
computed from cached crop features and leave out the dev rows for whole clips. For the default dictionary this shortcut
reproduces the dev scores to within 0.0001, and for one of the best ones it gives the same benchmark answers as the commands:

```bash
for n in k64_ms8-64_median{,_s1,_s2} k64_l32_median_40h_b300{,_seed1,_seed2} k64_ms8-64_median_40h_b300{,_seed1,_seed2} k128_l32_median{,_s1,_s2} k128_l32_median_40h_b400{,_seed1,_seed2} k128_ms8-64_median_40h_b400{,_seed1,_seed2}; do
  PYTHONPATH=. python -m benchmarks.beans_next.matching --model models/bcsc_$n.npz --out models/same_source_$n.npz
  PYTHONPATH=. python -m benchmarks.beans_next.devset --model models/bcsc_$n.npz --same-source models/same_source_$n.npz --out results/devset/$n.json
done
PYTHONPATH=. python -m benchmarks.beans_next.devset --shared-rows results/pretrain_clips_8h.txt results/pretrain_clips_40h.txt results/same_source_clips.txt --out results/devset_shared_rows.json
R=results/devset   # put --without=pretrain_clips_40h first for the recordings that no training corpus contains
PYTHONPATH=. python -m benchmarks.beans_next.devset_table --contrast="128 atoms:5-1,6-3,7-4" --contrast="mixed lengths:2-1,4-3,7-6" --contrast="39.6 h:3-1,4-2,6-5" \
  "64, 8.3 h" $R/k64_l32_median_{v2,s1,s2}.json -- "64, mixed, 8.3 h" $R/k64_ms8-64_median{,_s1,_s2}.json \
  -- "64, 39.6 h" $R/k64_l32_median_40h_b300{,_seed1,_seed2}.json -- "64, mixed, 39.6 h" $R/k64_ms8-64_median_40h_b300{,_seed1,_seed2}.json \
  -- "128, 8.3 h" $R/k128_l32_median{,_s1,_s2}.json -- "128, 39.6 h" $R/k128_l32_median_40h_b400{,_seed1,_seed2}.json \
  -- "128, mixed, 39.6 h" $R/k128_ms8-64_median_40h_b400{,_seed1,_seed2}.json
for n in k128_ms8-64_median_40h_b400{,_seed1,_seed2}; do
  PYTHONPATH=. python -m benchmarks.beans_next.evaluate --background median --tasks crow-4way unseen-species-4way giant-otter-4way zebra-4way --methods both+corr bcsc --model models/bcsc_$n.npz --same-source models/same_source_$n.npz --out results/beans_next_same_source_$n.json
done
PYTHONPATH=. python -m benchmarks.beans_next.paired unseen-species-4way "results/beans_next_same_source_k64_*.json::both+corr" "results/beans_next_same_source_k128_ms8-64_median_40h_b400*.json::both+corr"
```

Presence and detection in the learned space: fetch the presence dev clips, run the two dev experiments (about 1 h for
presence and 20 min for detection on 2 cores), then the test tasks with the matchers from above (up to 13 min per dictionary):

```bash
PYTHONPATH=. python -m benchmarks.beans_next.presence --fetch
M="--model models/bcsc_k64_l32_median_v2.npz --same-source models/same_source_k64_l32_median_v2.npz"
PYTHONPATH=. python -m benchmarks.beans_next.presence $M --out results/learned_tasks/presence_dev.json
PYTHONPATH=. python -m benchmarks.beans_next.learned_detection $M --own-length --out results/learned_tasks/detection_dev.json
E="python -m benchmarks.beans_next.evaluate --background median --tasks mammal-presence insect-presence gibbon-fewshot-detection-balanced dcase-fewshot-detection-balanced"
PYTHONPATH=. $E --methods logmel --out results/learned_tasks/cosine_logmel.json
PYTHONPATH=. $E --methods logmel+corr --same-source models/same_source_logmel.npz --out results/learned_tasks/same_source_logmel.json
for n in k64_l32_median_v2 k64_l32_median_s1 k64_l32_median_s2; do
  PYTHONPATH=. $E --methods bcsc both --model models/bcsc_$n.npz --out results/learned_tasks/cosine_$n.json
  PYTHONPATH=. $E --methods both+corr --model models/bcsc_$n.npz --same-source models/same_source_$n.npz --out results/learned_tasks/same_source_$n.json
done
# mean over the dictionaries, and paired differences to the first recipe; for detection add the threshold rule
PYTHONPATH=. python -m benchmarks.beans_next.paired mammal-presence "results/learned_tasks/cosine_k64_*.json::both" "results/learned_tasks/same_source_k64_*.json::both+corr" "results/learned_tasks/same_source_logmel.json::logmel+corr"
PYTHONPATH=. python -m benchmarks.beans_next.paired dcase-fewshot-detection-balanced "results/learned_tasks/cosine_k64_*.json::both::cv_threshold_macro" "results/learned_tasks/same_source_k64_*.json::both+corr::cv_threshold_macro" "results/learned_tasks/same_source_k64_*.json::both+corr::reference_null"
# the "same source" threshold: same_source_thresholds in detection_dev.json, 0.218 for 1.96 s (DCASE) and 0.206 for 3.96 s (gibbon)
PYTHONPATH=. python -m benchmarks.beans_next.paired dcase-fewshot-detection-balanced "results/learned_tasks/same_source_k64_*.json::both+corr::cv_threshold_macro" "results/learned_tasks/same_source_k64_*.json::both+corr::0.218"
# does a recipe recognise the sounds, or the recording project (DCASE), the archive (presence) and the session (matching)?
PYTHONPATH=. python -m benchmarks.beans_next.shortcuts "results/learned_tasks/cosine_k64_*.json::both" "results/learned_tasks/same_source_k64_*.json::both+corr" "results/learned_tasks/same_source_logmel.json::logmel+corr" "results/learned_tasks/cosine_logmel.json::logmel" "results/learned_tasks/cosine_k64_*.json::bcsc" --matching "results/beans_next_cosine_k64_*.json::both" "results/beans_next_same_source_k64_*.json::logmel+corr" "results/beans_next_same_source_k64_*.json::both+corr" --out results/learned_tasks/shortcuts.json
```

Training the dictionary to tell sources apart, with its controls (about 2 h in all; `network` needs PyTorch):

```bash
P="python -m benchmarks.beans_next.train_same_source"; export PYTHONPATH=.
$P train --steps 500 --lr 0.015 --out models/bcsc_k64_l32_same_source.npz
$P score models/bcsc_k64_l32_median_v2.npz models/bcsc_k64_l32_same_source.npz --out results/same_source_training/trained.json
$P train --mix 0 --lr 0.03 --steps 240 --out matched.npz                   # the settings of the white-noise run
$P score models/bcsc_k64_l32_median_v2.npz matched.npz --out results/same_source_training/matched.json
$P train --random-init --mix 0 --lr 0.03 --steps 240 --out noise.npz       # also writes noise_init.npz
$P train --random-init --mix 0 --lr 0 --steps 100 --out noise_priors.npz   # only the priors move
$P score noise_init.npz noise_priors.npz noise.npz --out results/same_source_training/positive_control.json
$P average --batches 200 --out gradient.npz
$P step --gradient gradient.npz --out results/same_source_training/step.json
$P network --out results/same_source_training/network.json
```

Temporal pooling sweep:

```bash
PYTHONPATH=. python -m benchmarks.beans_next.evaluate --methods bcsc logmel both bcsc:global+multiscale bcsc:global+modulation bcsc:global+cooc bcsc:global+multiscale+modulation+cooc both:global+multiscale+modulation+cooc --out results/beans_next_k64_temporal.json
```

```bash
PYTHONPATH=. python -m benchmarks.efficiency
```

Data are cached under `~/beans_next_data` (override with `BEANS_NEXT_ROOT`). Downloads are anonymous by
default; set `HF_TOKEN` if Hugging Face throttles them.

## Layout

```
bcsc/model.py        BayesianCSC: priors, Gaussian / Student-t noise, E-steps (greedy CAVI / CG-ARD), ELBOs, online dictionary learning
bcsc/_kernels.py     numba kernels: windowed greedy CAVI and the sequential CAVI reference
bcsc/frontend.py     waveform -> log-mel; background removal (median / median_rect / pcen / none)
bcsc/features.py     chunked batch encoding, global and temporal posterior pooling, log-mel baseline features
bcsc/compare.py      comparing clips in a space learned from unlabelled crops: same-source model, whitening
bcsc/implicit.py     gradient of a loss on the posterior with respect to the atoms, through the E-step's fixed point
bcsc/hierarchy.py    second CSC layer on the layer-1 code (learned pooling): input map, save/load
benchmarks/          BEANS-Next download/featurisation, training, evaluation, held-out fit, presence-probe check and
                     nested-CV presence table, efficiency benchmark
                     (contrast_detection.py: gibbon/dcase detection against the prompt's background clips;
                     devset.py, devset_table.py: species-matching dev set, and its tables averaged over dictionary seeds;
                     matching.py: crop features and the same-source matcher;
                     presence.py, learned_detection.py: dev experiments for presence and detection in the learned space;
                     paired.py: paired comparison of recipes across dictionary seeds;
                     shortcuts.py: do scores recognise the sounds, or the recording project, archive or session?
                     train_same_source.py: training the atoms on same-source pairs, with controls)
tests/               operator/adjoint checks, ELBO monotonicity, noise & sparsity recovery, atom recovery
                     (single and mixed atom lengths)
models/, results/    trained dictionaries (unrectified and rectified front ends), training logs, evaluation outputs
```

## Limitations and next steps

* **The learned matching space needs about 1 s of audio, and its dev set has no mammals.** Otter and zebra matching
  therefore still use plain cosine, and the dev set cannot guide improvements there. The space does not help detection
  or presence (see "Presence and detection in the learned space").
* **Two benchmark tasks can be answered in part from recording conditions.** Of the 125 right references of DCASE
  detection, 123 come from the query's recording project. In unseen species, picking the nearest archive number scores
  0.549. Scores on these tasks overstate how well a system recognises the sounds. The species dev set has a check for
  recording sessions, but not for projects, so it is a poor guide for detection.
* **A few unlabelled training recordings are also in the presence tasks.** Some iNaturalist clips have no recording id
  in one task and one in another, and our filter compared ids only. By file name, which the audio confirms, 4 of the
  800 clips of the 8.3 h corpus, 26 of the 4,763 of the 39.6 h corpus and 23 of the matcher's 2,794 recordings also
  occur in mammal- or insect-presence. No labels were involved, and the matching and detection tasks are not affected.
  The overlap did not help: without the affected examples, code + log-mel accuracy is the same or slightly higher (8.3
  h, 64 atoms: 0.766 and 0.766 on mammals, 0.811 and 0.813 on insects; 39.6 h, 128 atoms: 0.765 and 0.772, 0.820 and
  0.825). `data.py` now compares both, and the stored lists are kept because the models were trained on them.
* **Dictionary learning is non-convex.** On synthetic data (4 true atoms), an over-complete dictionary
  (6 atoms) with atoms longer than the truth and annealing recovers most true atoms at cosine ≥ 0.93.
  Across 5 seeds the worst-recovered atom scored 0.72–0.87. Split/merge moves or atom re-seeding from residuals would help.
* **Front end.** The unrectified front end helps, but log-power background is still skewed (a heavier
  negative tail, hence the −3 floor). PCEN with standard parameters (3 seeds) does not clearly help: +0.006 on matching
  excluding zebra with log-mel statistics, −0.02 mammal AUC. Bioacoustic PCEN parameters are untried. A Student-t
  likelihood (ν = 8, 3 seeds) does not help either: matching is unchanged or slightly lower, and insect AUC is lower
  on every seed, more so with heavier tails.
* **Neither bigger dictionaries, temporal pooling nor 4.8× more training data (39.6 h) clearly pay** (see above),
  and retraining with another seed moves results by about ±0.03. Report averages over several dictionary seeds.
  Multi-scale atoms help only in combination with log-mel: +0.020 on the 4-way mean, consistent over 3 seeds
  but under one test-sample standard error. A uniform L = 64 control (3 seeds) gets the same matching gain but
  lower insect presence AUC, clearly so only without log-mel.
  Multi-scale atoms trained on 39.6 h (3 seeds) do not stack with the data gain. Excluding zebra, with log-mel, they score
  0.545, the same as on 8.3 h, against 0.555 for L = 32 on 39.6 h. A slower-forgetting M-step
  (cumulative average after annealing) does not help either: −0.018 on matching excluding zebra and a slightly worse
  held-out fit, from stale statistics. A learned second-layer CSC pooling does not help either: alone it loses
  0.07 on matching, and next to layer-1 pooling it changes nothing beyond noise. These comparisons all used cosine
  matching. What did pay was changing the comparison itself (see "Matching in a learned space"). In that space 128 atoms gain
  +0.008 [+0.003, +0.013] on the species dev set and more training audio nothing (see "Larger dictionaries in the learned space").
  K = 128 on 39.6 h (3 seeds, equal compute) is the best posterior-only matcher (4-way mean 0.540 vs 0.505 for K = 64,
  about 1.5 standard errors) but adds nothing combined with log-mel (0.562 vs 0.560) or on detection, at half the encoding speed.
* **Presence results outside the nested-CV table in "K = 128 with more data" use a fixed probe L2 strength (α = 10)**, too weak
  for 384+ features (K = 128 probes fit the training folds almost perfectly, AUC 0.995). `evaluate.py` now chooses α by nested
  CV, which raises presence AUC for every dictionary, K = 128 most. The older result files and tables were not regenerated;
  nested-CV presence for the 21 K = 64 / K = 128 dictionaries of that section is in `results/presence_nested/`.
  `--probe-alpha 10` reproduces the old numbers.
* Long recordings are encoded in independent 30 s chunks to bound FFT memory. Atoms straddling a chunk
  boundary are not represented.
