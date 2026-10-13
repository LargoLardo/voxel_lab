"""Fixed 16³ weeping-tree benchmark; independent of training loss/ranking."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .genomes import FAMILY_GENE_NAMES, tree_genome_tensor
from .lab import LabSession
from .metrics import connected_components, material_accuracy, threshold_iou
from .random_utils import fork_rng
from .seeding import seed_state
from .targets import make_tree_target
from .targets.targets_3d import TREE_TARGET_VERSION
from .validation import ValidationCriteria, validate_gene_transition_sessions

# Change the protocol version when the panel, metrics, or gates change. Never
# compare scores from different protocols or quietly relax a failed criterion.
PROTOCOL = {"version": 1, "world_size": 16, "target_version": TREE_TARGET_VERSION,
            "styles": [42, 970806], "fire_seeds": [100042, 74001],
            "horizons": [128, 256, 512, 1024], "live_steps": 1024,
            "min_base_iou": .9, "min_iou": .7, "min_material": .9,
            "max_drift": .05, "state_limit": 4., "retention_tolerance": .05}


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _panel(base):
    """Endpoints, interiors, and two combined edits; all eight shape genes."""
    cases = [("base", base)]
    for gene in FAMILY_GENE_NAMES:
        cases.extend((f"{gene}:{value:g}", base.with_values({gene: value}))
                     for value in (-1., -.5, .5, 1.))
    cases.extend((f"height+branch:{value:g}", base.with_values({"height": value, "branch_length": value}))
                 for value in (-.75, .75))
    return cases


def summarize(rows: list[dict]) -> dict:
    final = [row for row in rows if row["steps"] == 1024]
    edited = [row for row in final if row["case"] != "base"]
    if not edited:
        raise ValueError("benchmark has no completed gene cases")
    mean_iou = float(np.mean([r["iou"] for r in edited]))
    worst_iou = min(r["iou"] for r in edited)
    max_state = max(r["max_state"] for r in rows)
    violation = max(r["occupancy_violation"] for r in rows)
    drift = float(np.mean([r["late_drift"] for r in final]))
    responses = [r["gene_response"] for r in final if r.get("gene_response") is not None]
    response = float(np.mean(responses)) if responses else 0.
    finite = all(r["finite"] for r in rows)
    reasons = []
    for failed, reason in (
        (not finite, "nonfinite"),
        (max_state > PROTOCOL["state_limit"], "state_bounds"),
        (violation > 0., "occupancy_bounds"),
        (any(r["iou"] < (PROTOCOL["min_base_iou"] if r["case"] == "base" and r["style"] == 42
                        else PROTOCOL["min_iou"]) for r in final), "shape_accuracy"),
        (any(r["material"] < PROTOCOL["min_material"] for r in final), "material_accuracy"),
        (any(r["late_drift"] > PROTOCOL["max_drift"] for r in final), "late_drift"),
        (any(r["connected"] < .85 for r in final), "connectedness"),
        (not responses or min(responses) < .7, "gene_response"),
    ):
        if failed:
            reasons.append(reason)
    return dict(mean_iou=mean_iou, worst_iou=worst_iou, max_state=max_state,
                occupancy_violation=violation, mean_drift=drift, finite=finite, gene_response=response,
                score=.65 * mean_iou + .25 * worst_iou + .1 * response - .1 * drift
                      - .02 * max(0., max_state - 4.) - .5 * violation,
                fresh_passed=not reasons, failures=reasons)


def evaluate(checkpoint: str | Path, *, device: str = "auto", confirmation: bool = False) -> dict:
    """Batched common random numbers; no gradients and no changes to weights."""
    path = Path(checkpoint)
    session = LabSession.from_run(path.parent.parent, requested_device=device, requested_checkpoint=path.name)
    if (session.shape != (16, 16, 16) or session.model_kind != "tree_gene"
            or session.active_tree_genome.family != "weeping"):
        raise ValueError("autoresearch requires a 16³ weeping tree_gene checkpoint")
    rows = []
    # Confirmation is a separate panel, never used to pick research winners.
    seeds = [381907, 912443] if confirmation else PROTOCOL["fire_seeds"]
    with torch.inference_mode(), fork_rng(session.device):
        for style in PROTOCOL["styles"]:
            base = replace(session.active_tree_genome, style_seed=style)
            cases = _panel(base)
            targets = [make_tree_target(g, 16, session.environment_spec) for _, g in cases]
            genes = tree_genome_tensor([g for _, g in cases], device=session.device)
            context = session.context.expand(len(cases), -1, -1, -1, -1) if session.context is not None else None
            conditioning = session.model.prepare_conditioning(genes, context) if context is not None else None
            for seed in seeds:
                torch.manual_seed(seed)
                state = seed_state(1, 16, session.layout, dimensions=3, device=session.device,
                                   seed_size=int(session.config.get("seed_size", 1)),
                                   noise=float(session.config.get("seed_noise", 0)), random_seed=seed).repeat_interleave(len(cases), 0)
                # Aggregate safety on device; transfer only at measurement points.
                maximum = torch.zeros(len(cases), device=session.device)
                finite = torch.ones(len(cases), device=session.device, dtype=torch.bool)
                violation = torch.zeros(len(cases), device=session.device)
                for step in range(1, 1025):
                    fire = (torch.rand_like(state[:1, :1]) <= session.model.fire_rate).expand(len(cases), -1, -1, -1, -1)
                    state = session.model(state, genes, context=context, fire_mask=fire, prepared_conditioning=conditioning)
                    finite &= torch.isfinite(state).flatten(1).all(1)
                    maximum = torch.maximum(maximum, torch.nan_to_num(state, nan=1e6, posinf=1e6, neginf=-1e6).abs().flatten(1).amax(1))
                    occupancy = state[:, 0]
                    violation = torch.maximum(violation, ((occupancy < -1e-4) | (occupancy > 1.0001)
                                                         | ~torch.isfinite(occupancy)).float().flatten(1).mean(1))
                    if step == 896:
                        early = state[:, 0].cpu().numpy() > .5
                    if step not in PROTOCOL["horizons"]:
                        continue
                    array = state.cpu().numpy()
                    maxima, finites, violations = maximum.tolist(), finite.tolist(), violation.tolist()
                    responses = {}
                    for gene_index, _ in enumerate(FAMILY_GENE_NAMES):
                        for low, high in ((1 + gene_index * 4, 4 + gene_index * 4), (2 + gene_index * 4, 3 + gene_index * 4)):
                            left, lm = targets[low]
                            right, rm = targets[high]
                            changed = ((left > .5) != (right > .5)) | ((left > .5) & (right > .5) & (lm != rm))
                            correct = []
                            for item in (low, high):
                                target, materials = targets[item]
                                correct.append(((array[item, 0] > .5) == (target > .5)) & (
                                    (target <= .5) | (array[item, session.layout.material_slice].argmax(0) == materials)))
                            responses[low] = responses[high] = float((correct[0] & correct[1])[changed].mean()) if changed.any() else None
                    for index, (name, _) in enumerate(cases):
                        target, materials = targets[index]
                        mask = array[index, 0] > .5
                        _, connected = connected_components(mask)
                        rows.append(dict(case=name, style=style, fire_seed=seed, steps=step,
                                         iou=threshold_iou(mask, target), connected=connected,
                                         material=material_accuracy(array[index, session.layout.material_slice], materials, target),
                                         volume=int(mask.sum()), target_volume=int((target > .5).sum()),
                                         max_state=maxima[index], finite=finites[index], occupancy_violation=violations[index],
                                         gene_response=responses.get(index),
                                         late_drift=1 - threshold_iou(mask, early[index]) if step == 1024 else None))
                print(f"BENCHMARK style={style} fire_seed={seed} completed", flush=True)
    summary = summarize(rows)
    result = dict(protocol=PROTOCOL, checkpoint=str(path), sha256=session.checkpoint_sha256,
                  confirmation=confirmation, rows=rows, summary=summary, live=None, prototype_passed=False)
    if summary["fresh_passed"]:
        criteria = ValidationCriteria(min_steps=1024, state_limit=4., min_target_iou=.7,
                                      min_material_accuracy=.9, max_late_drift=.05,
                                      min_transition_edit_accuracy=.7)
        result["live"] = validate_gene_transition_sessions(
            session.model, [replace(session.active_tree_genome, style_seed=s) for s in PROTOCOL["styles"]],
            layout=session.layout, world_size=16, fire_seeds=seeds, environment=session.environment_spec,
            source_steps=512, steps=1024, device=session.device, criteria=criteria,
        )
        # The original neutral silhouette must also survive returning from edits.
        base_ok = all(r["target_iou"] >= .9 for r in result["live"]["trials"]
                      if r["style_seed"] == 42 and (r["phase"] == "return_base" or r["gene"] == "unchanged"))
        result["prototype_passed"] = result["live"]["accepted"] and base_ok
    return result


def compare(candidate: dict, incumbent: dict, anchor: dict, *, retention_eligible: bool) -> dict:
    """Protect every base/variant case against both parent and immutable anchor."""
    if any(report["protocol"] != PROTOCOL or report.get("confirmation") for report in (candidate, incumbent, anchor)):
        raise ValueError("incompatible benchmark panels")
    reasons = []
    if not retention_eligible:
        reasons.append("training_base_retention_failed")
    summary = candidate["summary"]
    if not summary["finite"]:
        reasons.append("nonfinite")
    def indexed(report):
        return {(r["case"], r["style"], r["fire_seed"], r["steps"]): r for r in report["rows"]}
    proposed = indexed(candidate)
    for label, report in (("incumbent", incumbent), ("anchor", anchor)):
        reference = indexed(report)
        if proposed.keys() != reference.keys():
            raise ValueError("benchmark case coverage changed")
        for key, old in reference.items():
            new = proposed[key]
            if key[-1] != 1024:
                continue
            if any(new[field] < old[field] - .05 for field in ("iou", "material", "connected")) or new["late_drift"] > old["late_drift"] + .05:
                reasons.append(f"{label}_regression:{key[0]}:style{key[1]}:seed{key[2]}")
            if old.get("gene_response") is not None and (new.get("gene_response") is None or new["gene_response"] < old["gene_response"] - .05):
                reasons.append(f"{label}_gene_response_worse:{key[0]}:style{key[1]}:seed{key[2]}")
        if summary["max_state"] > report["summary"]["max_state"] + .05:
            reasons.append(f"{label}_state_worse")
        if summary["occupancy_violation"] > report["summary"]["occupancy_violation"] + .001:
            reasons.append(f"{label}_occupancy_worse")
    if summary["score"] < incumbent["summary"]["score"] + .002:
        reasons.append("no_meaningful_improvement")
    return dict(keep=not reasons, reasons=reasons, score=summary["score"],
                delta=summary["score"] - incumbent["summary"]["score"])
