import pytest
import torch


@pytest.fixture(scope="module", autouse=True)
def single_threaded_torch():
    # The tiny CPU models spend more time synchronizing worker threads than computing.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
