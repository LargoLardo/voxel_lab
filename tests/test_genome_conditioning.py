import torch

from morphovoxel.genomes import TreeGenome, tree_genome_tensor
from morphovoxel.model_3d import NeuralCA3D
from morphovoxel.seeding import seed_state
from morphovoxel.state import StateLayout


def test_genomes_change_shared_model_updates():
    layout = StateLayout(materials=4, hidden=2)
    model = NeuralCA3D(layout.channels, 8, TreeGenome.model_size(), fire_rate=1)
    state = seed_state(2, 10, layout, dimensions=3)
    genomes = tree_genome_tensor([TreeGenome(), TreeGenome().with_values({"height": 1.0})])
    output = model(state, genomes)
    assert output.shape == state.shape
    assert not torch.equal(output[0], output[1])
