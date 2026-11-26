import torch

from morphovoxel.damage import damage_3d


def test_damage_clears_all_channels_only_inside_mask():
    state = torch.ones(1, 7, 12, 12, 12)
    damaged, mask = damage_3d(state, 0.25, "sphere")
    assert (damaged[:, :, mask] == 0).all()
    assert torch.equal(damaged[:, :, ~mask], state[:, :, ~mask])

