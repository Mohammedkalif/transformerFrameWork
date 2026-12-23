from contextlib import contextmanager

from torch import nn


@contextmanager
def temporary_eval(model: nn.Module):
    """Restore mixed modes without recursively overwriting shared descendants."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training
