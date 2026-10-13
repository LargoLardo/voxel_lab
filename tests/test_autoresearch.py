from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from morphovoxel import autoresearch as research
from morphovoxel.config import save_config
from morphovoxel.research_eval import PROTOCOL, _panel, compare, summarize
from morphovoxel.genomes import FAMILY_GENE_NAMES, TreeGenome


def report(iou=.7):
    rows = [dict(case=case, style=42, fire_seed=74001, steps=1024, iou=value,
                 material=1., connected=1., late_drift=0., max_state=3.,
                 finite=True, occupancy_violation=0., gene_response=None if case == "base" else .8)
            for case, value in (("base", .95), ("height:1", iou), ("branch_length:-1", iou))]
    return dict(protocol=PROTOCOL, rows=rows, summary=summarize(rows), confirmation=False, prototype_passed=False)


def test_benchmark_rejects_base_and_individual_gene_regression_despite_better_mean():
    base = report()
    better = report(.8)
    assert compare(better, base, base, retention_eligible=True)["keep"]
    assert not compare(better, base, base, retention_eligible=False)["keep"]
    for index in (0, 2):
        candidate = deepcopy(better)
        candidate["rows"][index]["iou"] -= .2
        candidate["summary"] = summarize(candidate["rows"])
        assert not compare(candidate, base, base, retention_eligible=True)["keep"]
    candidate = deepcopy(better)
    candidate["rows"][0]["max_state"] = 4.5
    candidate["summary"] = summarize(candidate["rows"])
    assert not candidate["summary"]["fresh_passed"]
    assert not compare(candidate, base, base, retention_eligible=True)["keep"]
    candidate = deepcopy(better)
    candidate["rows"].pop()
    with pytest.raises(ValueError, match="coverage"):
        compare(candidate, base, base, retention_eligible=True)


def test_panel_covers_all_genes_and_neutral_and_combinations():
    cases = dict(_panel(TreeGenome(family="weeping", style_seed=42)))
    assert len(cases) == 1 + 4 * len(FAMILY_GENE_NAMES) + 2
    for gene in FAMILY_GENE_NAMES:
        assert cases[f"{gene}:1"].value(gene) == 1
        assert cases[f"{gene}:-1"].value(gene) == -1
    assert not any(cases["base"].genes)


def test_campaign_keeps_rejects_recovers_and_requires_immutable_experiments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    template = dict(family_curriculum="variation", iterations=2, loss_weights={"occupancy": 1.})
    save_config(template, "template.yaml")
    Path("source.pt").write_bytes(b"baseline")
    settings = dict(run_name="research", checkpoint="source.pt", training_config="template.yaml", device="cpu",
                    trials=[dict(id="one", hypothesis="improvement"), dict(id="two", hypothesis="worse")])
    trained = []
    monkeypatch.setattr(research, "_git", lambda *args: "revision" if args[0] == "rev-parse" else "")
    def train(command, check):
        config = research.load_config(command[-1])
        trained.append(config)
        path = Path("runs") / config["run_name"] / "checkpoints/latest.pt"
        path.parent.mkdir(parents=True)
        torch.save({"validation": {"retention": {"eligible": True}}}, path)
    monkeypatch.setattr(research.subprocess, "run", train)
    def evaluate(path, **_):
        result = report(.7 if str(path) == "source.pt" else .8 if "_01" in str(path) else .6)
        return {**result, "sha256": research.file_hash(Path(path))}
    monkeypatch.setattr(research, "evaluate", evaluate)
    result = research.run(settings)
    assert [r["status"] for r in result["trials"]] == ["kept", "rejected"]
    assert trained[1]["initialize_from_checkpoint"] == "runs/research_01/checkpoints/latest.pt"
    assert result["incumbent"] == trained[1]["initialize_from_checkpoint"]
    assert all(c["retain_initialized_base"] and c["transition_retention_tolerance"] == .05 for c in trained)
    assert research.run(settings)["incumbent"] == result["incumbent"]
    assert len(trained) == 2
    assert json.loads(Path("runs/research/research.json").read_text())["status"] == "awaiting_hypothesis"
    assert Path("runs/research/CONTEXT.md").is_file()
    state_path = Path("runs/research/research.json")
    interrupted = json.loads(state_path.read_text())
    interrupted["trials"][-1]["status"] = "running"
    state_path.write_text(json.dumps(interrupted))
    assert research.run(settings)["trials"][-1]["status"] == "interrupted"
    assert len(trained) == 2
    settings["trials"].append(dict(id="transition", hypothesis="not ready", overrides={"family_curriculum": "gene_transition"}))
    # Baseline shape reports deliberately marked not ready.
    stored = Path(result["incumbent_report"])
    current = json.loads(stored.read_text())
    current["summary"]["fresh_passed"] = False
    stored.write_text(json.dumps(current))
    result = research.run(settings)
    assert result["trials"][-1]["status"] == "skipped"
    assert len(trained) == 2
    settings["trials"].append(dict(id="failure", hypothesis="a failed worker cannot become the parent"))
    def fail(*args, **kwargs):
        raise RuntimeError("worker failed")
    monkeypatch.setattr(research.subprocess, "run", fail)
    failed = research.run(settings)
    assert failed["trials"][-1]["status"] == "failed"
    assert failed["incumbent"] == result["incumbent"]
    settings["trials"][0]["hypothesis"] = "rewrite history"
    with pytest.raises(ValueError, match="immutable"):
        research.run(settings)


def test_budget_and_guardrails_are_checked_before_start(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_config(dict(iterations=250, family_curriculum="variation"), "template.yaml")
    settings = dict(run_name="research", checkpoint="missing.pt", training_config="template.yaml",
                    max_total_iterations=100, trials=[dict(id="one", hypothesis="test")])
    with pytest.raises(ValueError, match="budget|max_total"):
        research.run(settings)
    settings["max_total_iterations"] = 1000
    settings["trials"][0]["overrides"] = {"retain_initialized_base": False}
    with pytest.raises(ValueError, match="unsupported"):
        research.run(settings)
    assert not Path("runs/research").exists()


def test_campaign_lock_is_released_and_cannot_be_taken_twice(tmp_path):
    path = tmp_path / ".lock"
    with research.campaign_lock(path):
        with pytest.raises(OSError):
            with research.campaign_lock(path):
                pytest.fail("second writer acquired the lock")
    with research.campaign_lock(path):
        pass
