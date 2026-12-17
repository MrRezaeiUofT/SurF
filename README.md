<div align="center">

# SurF: Learning a Time-Rescaling Map for Event-Stream Forecasting Across Datasets

**Mohammad R. Rezaei · Tejas Balaji · Rahul G. Krishnan**

*ICLR 2027*

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://arxiv.org/abs/2605.14069)
[![Project page](https://img.shields.io/badge/Project-page-2a9d8f.svg)](https://mrrezaeiuoft.github.io/SurF/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.14069-b31b1b.svg)](https://arxiv.org/abs/2605.14069)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MrRezaeiUofT/SurF/blob/main/examples/synthetic_example.ipynb)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

[Project page](https://mrrezaeiuoft.github.io/SurF/) · [Paper](https://arxiv.org/abs/2605.14069) · [Results](#results) · [Quick start](#quick-start) · [Paper experiments](#reproducing-the-paper) · [Citation](#citation)

<img src="assets/surf_overview.gif" alt="SurF encoding, generation and zero-shot transfer on synthetic event streams with three event types" width="800"/>

<sub>① <b>Encoding:</b> events of every type → one unit-free Exp(1) noise axis · ② <b>Generation:</b> noise → multi-type events, autoregressively · ③ <b>Zero-shot in-context forecasting</b> on a dataset never seen in training</sub>

</div>

## TL;DR

- The Time Rescaling Theorem maps **every** point process to the same unit-free Exp(1) noise. SurF learns this map, and uses its inverse to generate events.
- No time unit in the target → **one set of weights** trains across datasets recorded in very different clocks.
- Best next-event time RMSE on **5/6** benchmarks, and **zero-shot in-context forecasting** of datasets never seen in training.

<details>
<summary>Abstract</summary>

Irregularly sampled multivariate event streams are hard to model with forecasters built for regularly sampled series: inter-event intervals span orders of magnitude, and time units differ from one corpus to the next. We propose Survival Flows or **SurF**, an event forecasting model built on the fact that the Time Rescaling Theorem (TRT) maps *every* point process to the same i.i.d. unit-rate exponential target. SurF learns the cumulative intensity that realizes this map; its output is unit-free comprising a single set of weights, with no per-dataset parameters, can be learned across heterogeneous event-stream datasets. We build a Transformer encoder to represent three monotone parameterizations of the cumulative intensity function that require no Monte Carlo integration to evaluate the likelihood (two closed-form, one a deterministic per-interval quadrature rule) enabling fast and accurate gradient estimation to learn the map.

On six real-world benchmarks, SurF attains the best next-event time RMSE on 5/6 and closely tails the best on Taxi. Under a leave-one-out protocol, in which the target corpus is excluded from training and model selection, SurF-GLQ attains lower time RMSE than these baselines trained the same way on 5/6 datasets and lower held-out NLL than DTPP on all six; on Amazon, Earthquake and Taobao it even matches or beats the baselines trained on the target corpus.

</details>

## How it works

| | |
|---|---|
| **Encoding** (events → noise) | $`z_i = \Lambda_\theta(\tau_i \mid h_{i-1}) \sim \mathrm{Exp}(1)`$, for any event type, dataset or time unit |
| **Generation** (noise → events) | draw $`z \sim \mathrm{Exp}(1)`$, solve $`\Lambda_\theta(\Delta t \mid h) = z`$, then draw the type $`k \sim p_\theta(k \mid h, \Delta t)`$ |
| **Training** | exact likelihood through $`\Lambda_\theta`$: $`\sum_i \Lambda_\theta(\tau_i \mid h_{i-1}) + \Lambda_\theta(T - t_N \mid h_N) - \sum_i \log \lambda_\theta(\tau_i \mid h_{i-1})`$ |

Three heads for $`\Lambda_\theta`$: **`moe`** (λ decays, closed form) · **`csb`** (λ rises, closed form) · **`glq`** (any shape, Gauss–Legendre quadrature).

## Results

**Next-event prediction:** time RMSE ↓ / type accuracy (%) ↑. **Bold**: best time RMSE.

| Model | Amazon | Retweet | Taxi | Earthquake | StackOverflow | Taobao |
|---|---|---|---|---|---|---|
| RMTPP | 0.620 / 31.9 | 22.31 / 55.9 | 0.371 / 90.5 | 2.087 / 45.1 | 1.376 / 35.0 | 0.531 / 44.2 |
| NHP | 0.621 / 32.9 | 21.90 / 60.0 | 0.369 / 91.5 | 2.294 / 45.2 | 1.372 / 45.0 | 0.531 / 44.2 |
| THP | 0.621 / 33.9 | 22.01 / 58.5 | 0.370 / 91.3 | 2.357 / 45.0 | 1.374 / 45.0 | 0.531 / 46.4 |
| AttNHP | 0.621 / 34.7 | 22.19 / 59.9 | 0.370 / 91.3 | 1.853 / 45.1 | 1.374 / 45.0 | 0.531 / 46.4 |
| IFTPP | 0.618 / 32.5 | 22.18 / 60.3 | 0.377 / 91.4 | 2.550 / 46.7 | 1.374 / 43.2 | 0.531 / 44.6 |
| FullyNN | 0.615 / – | 21.92 / – | 0.373 / – | 2.330 / – | 1.375 / – | 0.529 / – |
| DTPP† | 0.346 / 40.9 | 17.89 / 60.0 | **0.283** / 92.9 | 1.372 / 47.3 | 1.034 / 49.6 | 0.224 / 59.9 |
| NJDTPP | – | 17.50 / 60.8 | 0.296 / 90.8 | 1.420 / 47.2 | 1.112 / 46.9 | 0.130 / 48.6 |
| TimesFM | 0.386 / – | 17.69 / – | 0.316 / – | 1.367 / – | 1.149 / – | 0.131 / – |
| **SurF-MoE** | **0.336** / 34.7 | 16.23 / 59.7 | 0.311 / 89.5 | 1.258 / 47.0 | 1.077 / 45.1 | 0.189 / 60.3 |
| **SurF-CSB** | 0.409 / 33.1 | 15.81 / 59.5 | 0.288 / 90.5 | 1.256 / 47.2 | 1.039 / 44.7 | 0.224 / 57.2 |
| **SurF-GLQ** | 0.409 / 34.2 | **15.78** / 59.8 | 0.286 / 90.9 | **1.228** / 47.3 | **1.018** / 44.6 | **0.126** / 56.2 |

<sub>† DTPP's type prediction sees the true next-event time. FullyNN and TimesFM do not model types. Full tables are in the [paper](https://arxiv.org/abs/2605.14069).</sub>

**Zero-shot in-context forecasting** (leave-one-out: the target dataset is never seen in training): multi-horizon time RMSE ↓. **Bold**: best held-out model.

| Model (target held out) | Amazon | Retweet | Taxi | Earthquake | StackOverflow | Taobao |
|---|---|---|---|---|---|---|
| AttNHP | 1.975 | 19.79 | 0.698 | 1.482 | 1.007 | 0.771 |
| THP | 0.913 | 19.23 | 2.759 | 1.447 | 3.676 | 1.922 |
| DTPP | 1.135 | 19.90 | 0.440 | 1.338 | **0.861** | 0.795 |
| **SurF-MoE** | 0.401 | 19.86 | 0.349 | 1.287 | 0.984 | **0.198** |
| **SurF-CSB** | **0.330** | 19.35 | 0.333 | **1.229** | 0.963 | 0.243 |
| **SurF-GLQ** | 0.332 | **19.10** | **0.310** | 1.241 | 0.893 | 0.200 |
| *For reference: DTPP trained on the target (best of its runs)* | *0.332* | *16.20* | *0.285* | *1.382* | *0.851* | *0.223* |

<details>
<summary>How neural TPPs parameterize the likelihood (Table 1)</summary>

| Method | Parameterizes | Likelihood | Intensity integral | Sampling |
|---|---|---|---|---|
| RMTPP | λ (RNN, exp. decay) | closed-form (parametric) | exact | inverse CDF |
| NHP | λ (CT-LSTM) | MC integral | MC, O(NQ′) | thinning |
| THP | λ (Transformer) | MC / Simpson | MC, O(NQ′) | thinning |
| SAHP | λ (self-attention) | MC | MC, O(NQ′) | thinning |
| IFTPP | density (log-normal mixture) | closed-form | implicit (−log S) | sample density |
| FullyNN | Λ (monotone FFN) | closed-form | exact | bisection at Φ = log 2 (median) |
| **SurF-MoE** | Λ (mixture of exponentials) | **closed-form** | **exact** | Newton on Λ⁻¹ |
| **SurF-CSB** | Λ (cumulative softplus basis) | **closed-form** | **exact** | Newton on Λ⁻¹ |
| **SurF-GLQ** | λ = softplus(f<sub>θ</sub>), Λ via GLQ | per-interval O(Q) | deterministic O(NQ) | Newton on Λ⁻¹ |

</details>

## Quick start

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MrRezaeiUofT/SurF/blob/main/examples/synthetic_example.ipynb)

```bash
pip install -e .
python examples/synthetic_example.py      # all three heads on synthetic data, ~5 min on a GPU
```

```python
import surf
from surf import synthetic                                   # synthetic data generator (known ground truth)

train = synthetic.simulate(500, seed=0, datasets=synthetic.SEEN, unit_jitter=1.0)  # 5 datasets, mixed units
test = synthetic.simulate(100, seed=1)                       # the same 5, plus 1 never seen
model = surf.build_model("glq", train, num_types=synthetic.NUM_TYPES)   # head: "moe", "csb" or "glq"
surf.train(model, train)                                     # SurF loss: exact likelihood through Λθ

z = surf.encode(model, test)                     # noising: z = Λθ(τ | h), which should look Exp(1)
seq = max((s for s in test if s.dataset.name == "bursty"), key=len).prefix(20)
dt = surf.decode(model, seq, [0.1, 0.7, 2.0])    # denoising: solve Λθ(Δt | h) = z after the last event
p = surf.next_type_probs(model, seq, dt)         # pθ(type | h, Δt)
times, types = surf.generate(model, seq, horizon=10, n_samples=30)
```

Own data: `surf.Sequence(times, type_ids, type_range=slice(1, K + 1))`, type ids 1..K (0 = unknown type, time only).

<details>
<summary>Synthetic data example: datasets and results</summary>

[`examples/synthetic_example.ipynb`](examples/synthetic_example.ipynb) trains all three heads on five synthetic datasets in different time units and tests them on a sixth that is never seen in training.

| dataset | process (parameters drawn per sequence) | event types | time unit | |
|---|---|---|---|---|
| bursty | Hawkes: type A triggers B, B triggers C, C triggers A | 3 | ×1 | train + test |
| coupled | Hawkes with two types that excite themselves and each other | 2 | ×5 | train + test |
| regular | Weibull renewal, shape 1.3–3.5 (the hazard rises between events) | 1 | ×0.2 | train + test |
| gamma | Gamma renewal, shape 0.6–4 (clustered to regular) | 1 | ×0.5 | train + test |
| switching | Markov renewal (the type is a fast or slow regime) | 2 | ×20 | train + test |
| unseen | Weibull renewal with shape 1.8, recorded in 5× the time unit of *regular* | 1 (unknown to the model) | ×1 | test only (zero-shot) |

| Encoding: KS distance D from Exp(1) ↓ | bursty | coupled | regular | gamma | switching | unseen (zero-shot) |
|---|---|---|---|---|---|---|
| SurF-MoE | 0.034 | 0.054 | 0.232 | 0.083 | 0.023 | 0.174 |
| SurF-CSB | 0.186 | 0.196 | 0.017 | 0.032 | 0.039 | 0.019 |
| SurF-GLQ | 0.024 | 0.047 | 0.019 | 0.012 | 0.013 | 0.029 |
| true process | 0.023 | 0.025 | 0.012 | 0.010 | 0.029 | 0.008 |

| Generation: next-event time RMSE ↓ / type accuracy ↑ | bursty | coupled | regular | gamma | switching | unseen (zero-shot) |
|---|---|---|---|---|---|---|
| SurF-MoE | 1.81 / 46.5% | 8.77 / 56.9% | 0.090 | 0.442 | 45.8 / 83.3% | 0.533 |
| SurF-CSB | 1.80 / 46.6% | 8.66 / 56.2% | 0.090 | 0.447 | 44.1 / 83.3% | 0.531 |
| SurF-GLQ | 1.79 / 46.5% | 8.78 / 56.9% | 0.091 | 0.443 | 44.0 / 83.3% | 0.539 |
| true process | 1.70 / 47.2% | 7.99 / 60.7% | 0.087 | 0.419 | 37.9 / 83.3% | 0.511 |

"True process" uses the exact intensity that generated the data. D is the KS distance from Exp(1) (0 is perfect). GLQ fits all six datasets; MoE (λ only decays) fails on renewal data, and CSB (λ only rises) on Hawkes bursts.

</details>

## Reproducing the paper

Data: the six benchmarks in [EasyTPP](https://github.com/ant-research/EasyTemporalPointProcess) pickle format, at `<data_dir>/<dataset>/{train,dev,test}.pkl`. Configs: Hydra, in [`config/`](config/).

```bash
pip install -e .
# pre-train one model on all datasets, then fine-tune it on each
python -m surf.main data_dir=/path/to/data results_dir=/path/to/results intensity_variant=glq pretrain=true finetune=true

# next-event and multi-horizon evaluation
python -m surf.forecast train_path=/path/to/results forecast_mode=one_step
python -m surf.forecast train_path=/path/to/results forecast_mode=multi_horizon
```

`intensity_variant`: `glq`, `moe` or `csb`. Zero-shot protocol: `leave_one_out=true` with the target removed from `domains`. Baselines: [`baselines/`](baselines/).

<details>
<summary>Repository structure</summary>

```
surf/           the package: api.py (build_model, train, encode, decode, predict_next, generate),
                synthetic.py (synthetic data generator), plotting.py, model.py (SurF model and heads),
                trainer.py, data.py, main.py (train), forecast.py (evaluate), otd_utils.py, perf_measure.py
config/         Hydra configs for training and evaluation
examples/       synthetic_example.ipynb / synthetic_example.py (start here), make_readme_gif.py
baselines/      neural TPP baselines via EasyTPP (per-dataset, joint, leave-one-out)
hp_tuning/      Optuna hyperparameter search
visualization/  scripts for the paper figures
scripts/        SLURM launchers for training, evaluation and compute-cost runs
assets/         README animation
docs/           project page (static HTML; the per-step clips come from make_readme_gif.py --split)
```

</details>

## Citation

```bibtex
@inproceedings{rezaei2027surf,
  title     = {SurF: Learning a Time-Rescaling Map for Event-Stream Forecasting Across Datasets},
  author    = {Rezaei, Mohammad R. and Balaji, Tejas and Krishnan, Rahul G.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2605.14069}
}
```
