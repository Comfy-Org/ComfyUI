import numpy as np
import pytest
import torch

from comfy_extras import nodes_dataset as dataset


@pytest.fixture(autouse=True)
def preserve_numpy_state():
    state = np.random.get_state()
    try:
        yield
        np.testing.assert_equal(np.random.get_state(), state)
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("node", [dataset.ShuffleDatasetNode, dataset.ShuffleVideoDatasetNode])
def test_shuffle_keeps_seeded_order(node):
    images = list(torch.arange(6).reshape(6, 1, 1, 1).split(1))
    result = node.execute(images, seed=[42])
    assert [item.item() for item in result.args[0]] == np.random.RandomState(42).permutation(6).tolist()


@pytest.mark.parametrize("node", [dataset.ShuffleImageTextDatasetNode, dataset.ShuffleVideoTextDatasetNode])
def test_shuffle_keeps_seeded_pairs(node):
    items = list(range(6))
    captions = [str(i) for i in items]
    result = node.execute(items, captions, seed=[42])
    order = np.random.RandomState(42).permutation(6).tolist()
    assert result.args == (order, [captions[i] for i in order])
