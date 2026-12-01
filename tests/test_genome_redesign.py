import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from morphovoxel.checkpointing import convert_specialist_to_family
from morphovoxel.environment import EnvironmentSpec
from morphovoxel.genomes import (
    ENVIRONMENT_GENE_NAMES,
    FAMILY_GENE_NAMES,
    TREE_FAMILIES,
    TREE_GENE_SPECS,
    TreeGenome,
)
from morphovoxel.model_3d import NeuralCA3D, TreeFamilyNCA3D
from morphovoxel.perception_3d import perceive_3d
from morphovoxel.rollout import rollout
from morphovoxel.state import StateLayout
from morphovoxel.targets import make_tree_target
from morphovoxel.training.family import sample_counterfactual_family_data
from morphovoxel.training.losses import changed_voxel_loss, counterfactual_loss, morphology_loss
from morphovoxel.training.state_pool import StatePool


def _gene_descriptor(name, family, occupancy, materials):
    points = np.argwhere(occupancy)
    branches = np.argwhere(materials == 2)
    if name == "height":
        return float(np.ptp(points[:, 0]) + 1)
    if name == "trunk_thickness":
        return float(len(points))
    if name == "branch_density":
        # Leaves take material precedence over branches. Include their voxels
        # so added foliage covering a stem cannot look like reduced density.
        return float((materials >= 2).sum())
    if name == "branch_inclination":
        mean = float(np.argwhere(materials == 3)[:, 0].mean())
        return mean if family == "weeping" else -mean
    if name == "branch_length":
        return float(np.sqrt(((points[:, 1:] - 8) ** 2).sum(1)).max())
    if name == "canopy_spread":
        return float((materials == 3).sum())
    if name in {"asymmetry", "light_tropism"}:
        return float(points[:, 2].mean())
    return float((materials == 3).sum() / max(1, (materials == 1).sum()))


def test_gene_schema_has_no_taper_and_locks_tropism_to_environment_stage():
    assert "taper" not in {spec.name for spec in TREE_GENE_SPECS}
    assert ENVIRONMENT_GENE_NAMES == ("light_tropism",)
    assert "light_tropism" not in FAMILY_GENE_NAMES


def test_each_gene_has_a_visible_monotonic_target_descriptor():
    values = np.linspace(-1, 1, 5)
    for spec in TREE_GENE_SPECS:
        for family in TREE_FAMILIES:
            environment = EnvironmentSpec(light_direction_x=1.0) if spec.name == "light_tropism" else EnvironmentSpec()
            descriptors = []
            targets = []
            for value in values:
                target, materials = make_tree_target(
                    TreeGenome(family=family).with_values({spec.name: float(value)}), 16, environment,
                )
                targets.append(target)
                descriptors.append(_gene_descriptor(spec.name, family, target, materials))
            assert all(right >= left - 1e-6 for left, right in zip(descriptors, descriptors[1:])), (spec.name, family, descriptors)
            assert descriptors[-1] > descriptors[0]
            assert np.count_nonzero(targets[0] != targets[-1]) >= 16


def test_counterfactual_sampler_changes_exactly_one_gene_and_preserves_nuisance_inputs():
    data = sample_counterfactual_family_data(32, 16, 9, genome_span=0.6)
    assert set(data.condition_ids.tolist()) == set(range(len(TREE_FAMILIES) * len(FAMILY_GENE_NAMES)))
    for index in range(0, len(data.genomes), 2):
        low, high = data.genomes[index : index + 2]
        changed = [name for name in low.values if low.value(name) != high.value(name)]
        assert len(changed) == 1
        assert changed[0] in FAMILY_GENE_NAMES
        assert low.family == high.family and low.style_seed == high.style_seed
        assert data.environment_specs[index] == data.environment_specs[index + 1]
        assert torch.equal(data.environments[index], data.environments[index + 1])
        assert low.value("light_tropism") == high.value("light_tropism") == 0


def test_state_pool_cycles_complete_counterfactual_pairs():
    data = sample_counterfactual_family_data(32, 16, 4)
    states = torch.zeros(64, 2)
    pool = StatePool(states, data.model_genomes, condition_ids=data.condition_ids, pair_ids=data.pair_ids)
    first = pool.sample_stratified_pairs(8, 0)
    second = pool.sample_stratified_pairs(8, 4)
    assert torch.equal(first.pair_ids.view(-1, 2)[:, 0], first.pair_ids.view(-1, 2)[:, 1])
    assert set(first.condition_ids.tolist()).isdisjoint(set(second.condition_ids.tolist()))


def test_family_model_conversion_preserves_specialist_then_genes_receive_gradients():
    source = NeuralCA3D(5, hidden=8, fire_rate=1.0)
    family = TreeFamilyNCA3D(5, hidden=8, genome_size=TreeGenome.model_size(), fire_rate=1.0)
    convert_specialist_to_family(source, family)
    state = torch.zeros(4, 5, 7, 7, 7)
    state[:, 0, 3, 3, 3] = 1
    genomes = torch.stack([TreeGenome(family=name).model_vector() for name in TREE_FAMILIES])
    expected = source(state)
    actual = family(state, genomes)
    assert torch.allclose(actual, expected, atol=1e-6)
    actual.square().mean().backward()
    assert any(layer.weight.grad is not None and bool((layer.weight.grad != 0).any()) for layer in family.film)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Apple GPU unavailable",
))])
@pytest.mark.parametrize("families", [[0, 1, 2, 3, 0, 2], [1, 1]])
def test_batched_family_routing_preserves_outputs_and_gradients(device, families):
    torch.manual_seed(17)
    model = TreeFamilyNCA3D(5, hidden=8, genome_size=15, context_channels=2).to(device)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.1)
    reference = copy.deepcopy(model)
    state = torch.rand(len(families), 5, 5, 5, 5, device=device, requires_grad=True)
    original_state = state.detach().clone().requires_grad_()
    genome = torch.randn(len(families), 15, device=device)
    genome[:, :4] = F.one_hot(torch.tensor(families, device=device), 4)
    genome.requires_grad_()
    original_genome = genome.detach().clone().requires_grad_()
    context = torch.rand(len(families), 2, 5, 5, 5, device=device)
    fire = torch.rand_like(state[:, :1]) < 0.5

    # Independent reference: apply the selected family's original Linear and
    # Conv3d modules to each example, including repeated and absent families.
    hidden = F.relu(reference.shared(torch.cat((perceive_3d(original_state), context), 1)))
    deltas = []
    for sample, family in enumerate(families):
        gamma, beta = reference.film[family](original_genome[sample:sample + 1, 4:]).chunk(2, 1)
        modulated = F.relu(hidden[sample:sample + 1] * (1 + gamma[..., None, None, None]) + beta[..., None, None, None])
        deltas.append(reference.heads[family](modulated))
    before = reference.living_mask(original_state)
    updated = original_state + torch.cat(deltas) * fire * before
    expected = updated * (before & reference.living_mask(updated))
    actual = model(state, genome, context, fire)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(state.grad, original_state.grad, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(genome.grad, original_genome.grad, atol=2e-5, rtol=2e-4)
    assert model.state_dict().keys() == reference.state_dict().keys()
    for parameter, original in zip(model.parameters(), reference.parameters()):
        expected_grad = original.grad if original.grad is not None else torch.zeros_like(original)
        torch.testing.assert_close(parameter.grad, expected_grad, atol=2e-4, rtol=2e-4)


def test_structural_and_counterfactual_losses_reject_a_blurry_average():
    layout = StateLayout(4, 1)
    target = torch.zeros(2, 7, 7, 7)
    target[0, 2:5, 3, 3] = 1
    target[1, 2:5, 2:5, 3] = 1
    materials = torch.zeros_like(target, dtype=torch.long)
    materials[target > 0] = 2
    exact = torch.zeros(2, layout.channels, 7, 7, 7)
    exact[:, 0] = target
    exact[:, layout.material_slice.start + 2] = 8
    blurry = exact.clone()
    blurry[:, 0] = 0.5
    weights = {name: 1.0 for name in (
        "soft_dice", "soft_iou", "distance", "height", "width", "volume", "centroid",
        "trunk_dice", "branch_dice", "leaf_dice",
    )}
    exact_loss, components = morphology_loss(exact, target, materials, layout, weights)
    blurry_loss, _ = morphology_loss(blurry, target, materials, layout, weights)
    assert blurry_loss > exact_loss
    assert set(weights) <= set(components)
    assert counterfactual_loss(exact, target, layout) == 0
    assert counterfactual_loss(blurry, target, layout) > 0


def test_material_dice_penalizes_each_tree_material_independently():
    layout = StateLayout(4, 1)
    target = torch.ones(1, 3, 3, 3)
    materials = torch.ones_like(target, dtype=torch.long)
    materials[:, 1] = 2
    materials[:, 2] = 3
    exact = torch.zeros(1, layout.channels, 3, 3, 3)
    exact[:, 0] = target
    for index in (1, 2, 3):
        exact[:, layout.material_slice.start + index][materials == index] = 12
    wrong = exact.clone()
    wrong[:, layout.material_slice.start + 3] = -12
    _, exact_components = morphology_loss(exact, target, materials, layout)
    _, wrong_components = morphology_loss(wrong, target, materials, layout)
    assert exact_components["trunk_dice"] < 1e-3
    assert exact_components["branch_dice"] < 1e-3
    assert exact_components["leaf_dice"] < 1e-3
    assert wrong_components["leaf_dice"] > exact_components["leaf_dice"]


def test_counterfactual_loss_is_not_diluted_by_world_volume():
    layout = StateLayout(4, 1)

    def loss_for(size):
        target = torch.zeros(2, size, size, size)
        target[1, 1, 1, 1] = 1
        state = torch.zeros(2, layout.channels, size, size, size)
        return counterfactual_loss(state, target, layout)

    assert torch.equal(loss_for(4), loss_for(16))
    assert loss_for(4) == 1


@pytest.mark.parametrize("value", [-2., 3.])
def test_counterfactual_loss_preserves_gradients_outside_occupancy_range(value):
    layout = StateLayout(4, 1)
    target = torch.zeros(2, 2, 2)
    target[1, 0, 0] = 1
    state = torch.zeros(2, layout.channels, 2, 2)
    state[:, 0] = value
    state.requires_grad_()
    counterfactual_loss(state, target, layout).backward()
    assert state.grad[0, 0, 0, 0] > 0
    assert state.grad[1, 0, 0, 0] < 0


@pytest.mark.parametrize("size", [4, 16])
def test_counterfactual_material_swaps_have_gradients_without_silhouette_changes(size):
    layout = StateLayout(4, 1)
    target = torch.ones(2, size, size, size)
    material = torch.ones_like(target, dtype=torch.long)
    material[1, 0, 0, 0] = 3
    state = torch.zeros(2, layout.channels, size, size, size)
    state[:, 0] = target
    state.requires_grad_()
    loss = counterfactual_loss(state, target, layout, material)
    assert loss.item() == pytest.approx(1.)
    loss.backward()
    assert state.grad[0, layout.material_slice.start + 1, 0, 0, 0] < 0
    assert state.grad[1, layout.material_slice.start + 3, 0, 0, 0] < 0
    assert not state.grad[:, :, 1:].any()
    exact = state.detach().clone()
    exact[:, layout.material_slice].scatter_(1, material[:, None], 20.)
    assert counterfactual_loss(exact, target, layout, material) < 1e-6
    # Different labels in empty space carry no material supervision.
    assert counterfactual_loss(state, target * 0, layout, material) == 0


def test_changed_voxel_ablation_matches_the_difference_loss_scale_but_scores_each_member():
    layout = StateLayout(4, 1)
    target = torch.zeros(2, 8, 8, 8)
    target[1, 1, 1, 1] = 1
    state = torch.zeros(2, layout.channels, 8, 8, 8, requires_grad=True)
    loss = changed_voxel_loss(state, target, layout)
    assert loss == counterfactual_loss(state, target, layout) == 1
    loss.backward()
    assert state.grad[1, 0, 1, 1, 1] < 0 and torch.count_nonzero(state.grad) == 1
    # A shared offset gets the change right while both members are wrong.
    shifted = torch.zeros(2, layout.channels, 8, 8, 8)
    shifted[:, 0] = target + .5
    assert counterfactual_loss(shifted, target, layout) == 0
    assert changed_voxel_loss(shifted, target, layout) == 1
    assert changed_voxel_loss(torch.zeros(2, layout.channels, 8, 8, 8), target * 0, layout) == 0
    material = torch.ones_like(target, dtype=torch.long)
    material[1, 0, 0, 0] = 3
    full = torch.ones_like(target)
    exact = torch.zeros(2, layout.channels, 8, 8, 8)
    exact[:, 0] = full
    exact[:, layout.material_slice].scatter_(1, material[:, None], 20.)
    assert changed_voxel_loss(exact, full, layout, material) < 1e-6


def test_rollout_reuses_each_fire_mask_within_a_pair():
    class Recorder:
        fire_rate = 0.5

        def __init__(self):
            self.masks = []

        def __call__(self, state, genome=None, context=None, fire_mask=None):
            self.masks.append(fire_mask.clone())
            return state

    model = Recorder()
    rollout(model, torch.zeros(4, 1, 5, 5, 5), 3, shared_fire_pairs=True)
    assert all(torch.equal(mask[0], mask[1]) and torch.equal(mask[2], mask[3]) for mask in model.masks)
