# Bayesian Convolutional Sparse Coding

Fast variational Bayesian convolutional sparse coding (VB-CSC) in NumPy/SciPy + numba, evaluated on
the [BEANS-Next](https://huggingface.co/datasets/EarthSpeciesProject/BEANS-Next) bioacoustics benchmark.

Everything is inferred, including the noise level, sparsity rate and code scale: there is no λ to tune.
On 4 CPU cores the trained model encodes audio at **~119× real time** (18.7 h of BEANS-Next audio in 9.4 min).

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
  examples (this uses labels). Scored with the benchmark's per-example set-F1, where `None` vs `None` = 1.
* **Tier 2 presence** (mammal / insect): logistic-regression probe on clip features, with 5-fold stratified CV (uses labels).

Clip features from the posterior, per atom: log mean `E[z²]`, expected activations per second (Σγ), and
log peak `E[z²]`. That makes 192 features for K = 64.

**Baseline:** per-band mean/std/max of the *same* log-mel input (also 192 features), under the identical
protocol. This isolates what the sparse code adds. Features are standardised per task over all of its
clips (label-free).

**Dictionary training data:** 800 clips (8.3 h) from `t2-captioning` (Xeno-canto + iNaturalist) and
`t3-structural-captioning` (soundscapes). These are tasks we do not evaluate. Any example sharing a source
recording with an evaluated task is removed. No labels are used.

### Results (K = 64 atoms, L = 32 frames = 0.32 s, spike-and-slab)

| Task | n | Metric | Chance / trivial | Log-mel stats | **BCSC posterior** | BCSC + log-mel |
|---|---:|---|---:|---:|---:|---:|
| crow-4way | 200 | acc | 0.25 | 0.440 | **0.480** | 0.490 |
| giant-otter-4way | 200 | acc | 0.25 | 0.470 | 0.470 | **0.520** |
| zebra-4way | 40 | acc | 0.25 | **0.550** | 0.475 | 0.525 |
| unseen-species-4way | 200 | acc | 0.25 | 0.520 | **0.565** | 0.550 |
| *mean of 4-way* | | | 0.25 | 0.495 | 0.498 | **0.521** |
| gibbon-fewshot-detection | 200 | set-F1 (CV thr.) | 0.545 (always `None`) | 0.540 | 0.540 | 0.540 |
| dcase-fewshot-detection | 200 | set-F1 (CV thr.) | 0.450 (always `None`) | 0.435 | 0.429 | **0.475** |
| mammal-presence | 448 | acc / AUC (5-fold probe) | 0.50 | **0.754** / 0.801 | 0.721 / **0.802** | 0.708 / 0.795 |
| insect-presence | 636 | acc / AUC (5-fold probe) | 0.50 | 0.769 / 0.871 | 0.796 / 0.865 | **0.814 / 0.886** |

Raw numbers are in `results/beans_next_k64_l32.json` and the log is in `results/eval_k64_l32.log`.

How to read this honestly:

* With n = 200 the standard error of an accuracy near 0.5 is ±0.035. Most single-task differences
  between columns are within noise. Zebra has n = 40, and its calls (~0.25 s) are shorter than the atoms.
* With an unsupervised 64-atom dictionary, the posterior features roughly match hand-crafted log-mel
  statistics on their own, and combining the two gives the best result on 5 of the 8 tasks. A K = 64 dictionary
  learned from 8 h of audio is small; the larger levers are listed under next steps.
* Neither representation solves few-shot detection: thresholded similarity does not beat always answering `None`.
* These numbers are **not comparable** to the audio-language-model results in the BEANS-Next paper. ALMs
  answer zero-shot from the prompt, while here the matching is label-free but the presence and detection
  protocols use labels via cross-validation.
* The greedy E-step is deterministic but schedule-dependent. A change of kernel schedule moved crow-4way
  from 0.515 to 0.480 with the same dictionary, so treat ±0.03 as the inference-noise floor too.

## Usage

```python
from bcsc.model import BayesianCSC
from bcsc.frontend import LogMel, load_audio

y, sr = load_audio("clip.wav")
S = LogMel()(y, sr)                       # (64, frames) background-subtracted log-mel
model = BayesianCSC.load("models/bcsc_k64_l32.npz")
post = model.infer([S])                   # Posterior: mu=E[z], s=Var[z], pip=γ, beta=E[β]
```

Training a dictionary: `BayesianCSC(n_atoms, atom_len).fit(list_of_spectrograms)`.

## Reproducing

```bash
pip install -e ".[beans,test]"
```

```bash
pytest -q
```

Download and featurise the evaluated tasks (only these clips are fetched; ~5 GB of audio, cached as log-mels):

```bash
PYTHONPATH=. python -m benchmarks.beans_next.data crow-4way giant-otter-4way zebra-4way unseen-species-4way gibbon-fewshot-detection-balanced dcase-fewshot-detection-balanced mammal-presence insect-presence
```

Build the pretraining corpus, excluding any recording used by an evaluated task:

```bash
EVAL="crow-4way giant-otter-4way zebra-4way unseen-species-4way gibbon-fewshot-detection-balanced dcase-fewshot-detection-balanced mammal-presence insect-presence"
PYTHONPATH=. python -m benchmarks.beans_next.data t2-captioning --max-examples 600 --exclude-tasks $EVAL --save-list ~/beans_next_data/pretrain_clips.txt
PYTHONPATH=. python -m benchmarks.beans_next.data t3-structural-captioning --max-examples 200 --exclude-tasks $EVAL --save-list ~/beans_next_data/pretrain_clips.txt
```

Train (~8 min on 4 cores), evaluate (~25 min), and benchmark the E-step:

```bash
PYTHONPATH=. python -m benchmarks.beans_next.train_dictionary --out models/bcsc_k64_l32.npz
```

```bash
PYTHONPATH=. python -m benchmarks.beans_next.evaluate --out results/beans_next_k64_l32.json
```

```bash
PYTHONPATH=. python -m benchmarks.efficiency
```

Data are cached under `~/beans_next_data` (override with `BEANS_NEXT_ROOT`). Downloads are anonymous by
default; set `HF_TOKEN` if Hugging Face throttles them.

## Layout

```
bcsc/model.py        BayesianCSC: priors, E-steps (greedy CAVI / CG-ARD), ELBOs, online dictionary learning
bcsc/_kernels.py     numba kernels: windowed greedy CAVI and the sequential CAVI reference
bcsc/frontend.py     waveform -> background-subtracted log-mel
bcsc/features.py     chunked batch encoding, posterior pooling, log-mel baseline features
benchmarks/          BEANS-Next download/featurisation, training, evaluation, efficiency benchmark
tests/               operator/adjoint checks, ELBO monotonicity, noise & sparsity recovery, atom recovery
models/, results/    trained dictionary, training log, evaluation outputs
```

## Limitations and next steps

* **Dictionary learning is non-convex.** On synthetic data (4 true atoms), an over-complete dictionary
  (6 atoms) with atoms longer than the truth and annealing recovers most true atoms at cosine ≥ 0.93.
  Across 5 seeds the worst-recovered atom scored 0.72–0.87. Split/merge moves or atom re-seeding from residuals would help.
* **Front end.** Median subtraction followed by rectification leaves half the bins positive with biased
  noise, which the Gaussian likelihood models imperfectly. Caching *unrectified* log-mels, and trying
  PCEN or a stricter background threshold, is the most promising change. It needs re-downloading audio,
  because the current cache stores rectified spectrograms.
* **Bigger dictionaries and more data** (K = 128–256, tens of hours) and **temporal pooling** (e.g. code
  statistics over sub-windows, or atom co-occurrence) are the obvious levers for the representation.
* Long recordings are encoded in independent 30 s chunks to bound FFT memory. Atoms straddling a chunk
  boundary are not represented.
