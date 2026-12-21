import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def single_threaded_cpu():
    """Tiny correctness tests are faster without thread-pool overhead."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
