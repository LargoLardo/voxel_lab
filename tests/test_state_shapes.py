import torch

from morphovoxel.model_3d import NeuralCA3D


def test_nca_shapes():
    assert NeuralCA3D(5, 8, fire_rate=1)(torch.zeros(2, 5, 8, 9, 10)).shape == (2, 5, 8, 9, 10)

