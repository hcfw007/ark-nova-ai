"""Version 4 policy and value network for 2-4 player + Marine Worlds (`encode_multi`)."""
from . import encode_multi, model as model_v3
from .model import entropy, log_probabilities, sample, to_tensors

VERSION = 4


class Net(model_v3.Net):
    """Policy/value network bound to the Version-4 multi-player Marine Worlds encoder."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs, encoder_mod=encode_multi)


__all__ = ["VERSION", "Net", "to_tensors", "log_probabilities", "sample", "entropy"]
