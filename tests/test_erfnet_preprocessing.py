import numpy as np
import pytest


def test_channel_order_and_per_image_sample_standard_deviation():
    torch = pytest.importorskip("torch")
    from perception.erfnet import preprocess

    rgb = np.array([[[0, 60, 7], [255, 0, 7]]], dtype=np.uint8)
    expected = torch.tensor([[[[-0.70710678, 0.70710678]],
                              [[0.70710678, -0.70710678]],
                              [[0.0, 0.0]]]])
    torch.testing.assert_close(preprocess(rgb), expected)
