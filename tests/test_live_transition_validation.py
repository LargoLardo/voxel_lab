import pytest
import torch

from morphovoxel import validation
from morphovoxel.environment import EnvironmentSpec
from morphovoxel.genomes import TreeGenome, tree_genome_from_vector
from morphovoxel.model_3d import NeuralCA3D
from morphovoxel.state import StateLayout
from morphovoxel.targets import make_tree_target


@pytest.mark.parametrize("explode", [False, True])
def test_long_sessions_keep_state_and_catch_delayed_overgrowth(monkeypatch, explode):
    calls = []
    def evolution(model, state, steps, genomes, **kwargs):
        output = state.clone()
        output[:, 5] += steps * .001
        for index, vector in enumerate(genomes):
            genome = tree_genome_from_vector(vector, 42)
            target, materials = make_tree_target(genome, 12, EnvironmentSpec())
            output[index, 0] = torch.as_tensor(target)
            output[index, 1:5] = torch.nn.functional.one_hot(torch.as_tensor(materials).long(), 4).permute(3, 0, 1, 2) * 2
        if explode and output[:, 5].max() > .025:
            output[:, 0] = 1  # Fine early, overgrows after a second edit.
        calls.append((state.clone(), output.clone(), genomes.clone()))
        torch.rand(1)  # Validation must restore the training RNG too.
        return output, []
    monkeypatch.setattr(validation, "rollout", evolution)
    model = NeuralCA3D(6, 4, TreeGenome.model_size())
    rng = torch.get_rng_state().clone()
    report = validation.validate_gene_transition_sessions(
        model, [TreeGenome(family="weeping", style_seed=42)], layout=StateLayout(4, 1),
        world_size=12, fire_seeds=[7], environment=EnvironmentSpec(), source_steps=8, steps=12,
        criteria=validation.ValidationCriteria(min_steps=1, min_recovery_steps=1),
    )
    assert report["accepted"] is not explode
    assert len(report["trials"]) == 27  # 8 genes + unchanged, across 3 phases
    assert model.training
    torch.testing.assert_close(torch.get_rng_state(), rng)
    for before, after in zip(calls[1:], calls[2:]):
        torch.testing.assert_close(before[1], after[0])
    height_values = [float(calls[i][2][1, 4]) for i in (1, 3, 5)]
    assert height_values == [1., -1., 0.]
    assert all(float(call[2][0, 4]) == 0 for call in calls)  # control never edited
    if explode:
        assert all(r["accepted"] for r in report["trials"] if r["phase"] == "increase")
        assert any("target_iou_below_minimum" in r["failure_reasons"] for r in report["trials"])


def test_best_promotion_requires_live_sessions_and_preserves_legacy_checkpoint(tmp_path, monkeypatch):
    from morphovoxel.training import trainer

    def short_validation(model, panel, **kwargs):
        return validation.ValidationReport(tuple(validation.ValidationTrial(
            case, 1, 1, True, False, 0., ("state_bound",),
            dict(target_iou=.8, material_accuracy=.8, late_drift=0., finite_state=1.), {},
        ) for case in panel))
    monkeypatch.setattr(trainer, "validate_panel", short_validation)
    results = iter((False, True, False))
    monkeypatch.setattr(trainer, "validate_gene_transition_sessions",
                        lambda *a, **k: {"accepted": next(results), "trials": []})
    config = dict(run_name="guard", runs_root=str(tmp_path), model_kind="tree_gene",
                  tree_genome=TreeGenome(family="weeping").to_dict(), family_curriculum="gene_transition",
                  device="cpu", world_size=12, batch_size=2, materials=4, hidden_channels=1,
                  model_width=4, fire_rate=1, iterations=2, transition_source_steps=2,
                  rollout_steps=1, persistence_steps=1, validation_steps=1, validation_recovery_steps=1,
                  validation_every=1, validation_fire_seeds=[71], family_style_seeds=[0])
    run = trainer.train(config, dimensions=3, conditional=True)
    best_path = run / "checkpoints/best.pt"
    best = torch.load(best_path, weights_only=False)
    assert best["step"] == 2 and best["validation"]["live_transition"]["accepted"]
    assert (run / "metrics/live_transition_1.json").exists()
    # An old best has no evidence for the new gate: preserve it by a different
    # filename and do not let its old ranking skip the new validation.
    for path in (best_path, run / "checkpoints/latest.pt"):
        payload = torch.load(path, weights_only=False)
        payload["config"].pop("gene_transition_validation_version")
        payload["validation"].pop("live_transition")
        torch.save(payload, path)
    trainer.train({**config, "resume": str(run / "checkpoints/latest.pt"), "iterations": 1}, dimensions=3, conditional=True)
    assert not best_path.exists()
    assert len(list(best_path.parent.glob("best_before_live_session_*.pt"))) == 1
    latest = torch.load(run / "checkpoints/latest.pt", weights_only=False)
    assert not latest["validation"]["live_transition"]["accepted"]
    assert "best_rank" not in latest["transition_state"]
