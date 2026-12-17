"""SurF: learning a time-rescaling map for event-stream forecasting across datasets (ICLR 2027).

    import surf
    from surf import synthetic                       # synthetic data generator with ground truth

    train = synthetic.simulate(500, seed=0, datasets=synthetic.SEEN, unit_jitter=1.0)
    model = surf.build_model("glq", train, num_types=synthetic.NUM_TYPES)
    surf.train(model, train)                         # exact point-process likelihood
    z = surf.encode(model, train[:5])                # noising: events -> Exp(1) noise
    dt = surf.decode(model, train[0], [0.7])         # denoising: noise -> time of the next event
    times, types = surf.generate(model, train[0], horizon=10, n_samples=5)

Modules:
    surf.api        the functions above (also available as surf.<name>)
    surf.model      SurFModel and its three intensity heads (MoE, CSB, GLQ)
    surf.synthetic  synthetic datasets with known intensities, and evaluation against them
    surf.plotting   figures for the synthetic datasets (needs matplotlib)
    surf.data, surf.trainer, surf.main, surf.forecast
                    the pipeline for the paper's benchmarks: python -m surf.main, python -m surf.forecast
"""

from . import synthetic
from .api import (
    HEADS,
    VARIANTS,
    Sequence,
    build_model,
    cumulative_intensity,
    decode,
    encode,
    generate,
    get_device,
    intensity_path,
    invert_cumulative,
    loss,
    make_batch,
    next_type_probs,
    predict_next,
    train,
)
from .model import SurFModel

__version__ = "1.0.0"

__all__ = [
    "HEADS", "VARIANTS", "Sequence", "SurFModel", "build_model", "cumulative_intensity", "decode", "encode",
    "generate", "get_device", "intensity_path", "invert_cumulative", "loss", "make_batch", "next_type_probs",
    "predict_next", "synthetic", "train",
]
