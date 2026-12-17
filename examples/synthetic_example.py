#!/usr/bin/env python
"""SurF on synthetic data: noising, denoising and zero-shot transfer with the three heads.

SurF learns the cumulative intensity Lambda_theta(dt | history) of a multi-type event
stream, and the type of the next event given when it happens, p_theta(k | history, dt):

    noising    z_i = Lambda_theta(tau_i | h_{i-1})         gaps of all types -> i.i.d. Exp(1) noise
    denoising  dt  = Lambda_theta^{-1}(z | h), z ~ Exp(1)   noise -> time of the next event
               k  ~ p_theta(k | h, dt)                       ... and its type

The Exp(1) target has no time unit, so one model can be trained on datasets recorded in
different time units and then applied to a dataset it has never seen. This script trains
SurF with each of its three heads on the five training datasets of ``surf.synthetic`` and
tests it on those and on a sixth dataset that is held out of training:

    dataset    process (parameters drawn per sequence)       types  time unit  role
    ---------  --------------------------------------------  -----  ---------  ---------------------
    bursty     Hawkes, each type triggers the next one         3      x1        train + test
    coupled    2-type Hawkes, self- and cross-excitation       2      x5        train + test
    regular    Weibull renewal, shape 1.3-3.5                  1      x0.2      train + test
    gamma      Gamma renewal, shape 0.6-4                      1      x0.5      train + test
    switching  2-regime Markov renewal (type = regime)         2      x20       train + test
    unseen     Weibull renewal, shape 1.8 (fixed)              1 *    x1        test only (zero-shot)

    * A new dataset's types are not in the model's vocabulary, so they are fed as the null
      type and only event times are predicted (as in the paper's leave-one-out protocol).

The three heads (``--variant``) parameterize Lambda_theta differently:

    moe  mixture of exponentials    lambda decays between events            closed form
    csb  cumulative softplus basis  lambda rises between events             closed form
    glq  free-form lambda           lambda = softplus(f_theta), any shape   Gauss-Legendre quadrature

To mimic pre-training on many real datasets recorded in different clocks, every training
sequence is observed in a random time unit within 10x of its dataset's unit, and half of
the training sequences are shown with their types hidden (the null type), which is how
the unseen dataset is fed.

For every dataset and head it reports, on the events after the first 5 of each test
sequence (the model reads those first to pick up the sequence's time unit):
  * D, the Kolmogorov-Smirnov distance between the CDF of the rescaled gaps and the Exp(1)
    CDF (0 = perfectly calibrated),
  * the next-event time RMSE (mean of 20 decoded gaps, at evenly spaced noise levels), and
  * the next-event type accuracy,
next to the same numbers for the true process (its exact intensity, the best any model can do).

Usage, after ``pip install -e .`` in the repository root (about 5 minutes on a GPU, 15 minutes
on a laptop CPU for all three heads). The notebook examples/synthetic_example.ipynb runs the
same steps cell by cell.

    python examples/synthetic_example.py                  # all three heads
    python examples/synthetic_example.py --variant glq    # one head: moe, csb or glq
    python examples/synthetic_example.py --device cuda    # default: CUDA if available, else CPU

Outputs go to examples/outputs/: surf_<variant>.pt (checkpoints), metrics.json and results.png.
"""

import argparse
import json
import os

import numpy as np
import torch

import surf
from surf import plotting, synthetic

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=("all",) + surf.VARIANTS, default="all")
    ap.add_argument("--n-train", type=int, default=synthetic.N_TRAIN, help="training sequences per seen dataset")
    ap.add_argument("--n-test", type=int, default=100, help="test sequences per dataset")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    os.makedirs(args.out_dir, exist_ok=True)
    device = surf.get_device(args.device)
    train = synthetic.simulate(args.n_train, seed=args.seed, datasets=synthetic.SEEN,
                               unit_jitter=synthetic.UNIT_JITTER)
    test = synthetic.simulate(args.n_test, seed=args.seed + 1)
    print("Datasets:")
    for ds in synthetic.DATASETS:
        s = [x for x in test if x.dataset is ds]
        print(f"  {ds.name:>9s}  {ds.process.label:<30s} {ds.process.n_marks} type(s)  unit x{ds.scale:<4g} "
              f"median gap {np.median(np.concatenate([x.gaps for x in s])):7.3g}   "
              f"{'train + test' if ds.seen else 'test only (zero-shot)'}")

    models, metrics = {}, {}
    for v in (surf.VARIANTS if args.variant == "all" else (args.variant,)):
        torch.manual_seed(args.seed)
        model = surf.build_model(v, train, num_types=synthetic.NUM_TYPES).to(device)
        print(f"\nSurF-{v.upper()}: {surf.HEADS[v]}; {sum(p.numel() for p in model.parameters()) / 1e3:.0f}k "
              f"parameters, device={device}")
        surf.train(model, train, epochs=args.epochs, seed=args.seed)
        models[v], metrics[v] = model, synthetic.evaluate(model, test)
        ckpt = os.path.join(args.out_dir, f"surf_{v}.pt")
        torch.save({"state_dict": {k: x.cpu() for k, x in model.state_dict().items()}, "variant": v}, ckpt)

    print("\nHeld-out test sequences\n")
    print(synthetic.results_table(metrics))
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved checkpoints and metrics.json to {args.out_dir}")
    if not args.no_plot:
        fig_path = os.path.join(args.out_dir, "results.png")
        plotting.plot_results(models, test, metrics, fig_path, seed=args.seed)
        print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
