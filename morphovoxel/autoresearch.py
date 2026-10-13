"""Bounded train → benchmark → keep/reject loop. Start with AUTORESEARCH.md."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import torch

from .config import load_config, save_config
from .research_eval import PROTOCOL, compare, evaluate, file_hash


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def campaign_lock(path: Path):
    """OS releases the lock after a stopped/crashed process, on Mac and Windows."""
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            if not path.stat().st_size:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def training_config(settings: dict, trial: dict, source: str, run_name: str) -> dict:
    config = load_config(settings["training_config"])
    overrides = trial.get("overrides", {})
    allowed = {"learning_rate", "iterations", "rollout_steps", "persistence_steps",
               "persistence_weight", "fresh_fraction", "gene_focus_weights", "loss_weights",
               "isolated_gene_fraction", "interior_gene_fraction", "family_curriculum",
               "base_transition_fraction", "transition_fresh_fraction", "transition_source_steps",
               "seed_stability_weight", "seed_stability_steps"}
    if set(overrides) - allowed:
        raise ValueError(f"unsupported experiment overrides: {sorted(set(overrides) - allowed)}")
    config.update({key: value for key, value in overrides.items() if key != "loss_weights"})
    config["loss_weights"] = {**config.get("loss_weights", {}), **overrides.get("loss_weights", {})}
    iterations = config.get("iterations", 250)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or not 1 <= iterations <= 1000:
        raise ValueError("each research trial must contain 1–1000 iterations")
    if config.get("family_curriculum") not in {"variation", "gene_transition"}:
        raise ValueError("research supports variation repair and gene transitions only")
    for key in ("resume", "initialize_from_specialist"):
        config.pop(key, None)
    config.update(initialize_from_checkpoint=source, run_name=run_name, runs_root="runs",
                  autoresearch_campaign=settings["run_name"], world_size=16, dimensions=3,
                  environment_conditioning=False, retain_initialized_base=True,
                  transition_retention_tolerance=.05, validation_steps=256,
                  validation_every=iterations, device=settings.get("device", "auto"),
                  live_preview=settings.get("live_preview", True))
    return config


def save_progress(root: Path, state: dict) -> None:
    atomic_json(root / "research.json", state)
    metrics = root / "metrics"
    metrics.mkdir(exist_ok=True)
    fields = ["id", "status", "score", "delta", "checkpoint", "reason", "seconds"]
    with (metrics / "experiments.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(state["trials"])
    (root / "CONTEXT.md").write_text(
        "# Weeping 16³ research handoff\n\nRead `AUTORESEARCH.md` first.\n\n"
        f"Status: {state['status']}\n\nIncumbent: `{state['incumbent']}`\n\n"
        f"Baseline: `{state['baseline']}`\n\n"
        "Inspect `research.json`, `metrics/experiments.csv`, and the numbered benchmark JSON files. "
        "Rejected runs are retained for diagnosis. An incumbent is an experimental improvement, "
        "not a finished model. Append one justified hypothesis to the campaign YAML; "
        "rerun the same command to continue. Completed/failed IDs are never rerun.\n",
        encoding="utf-8",
    )


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def run(settings: dict) -> dict:
    name = settings.get("run_name", "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", name):
        raise ValueError("campaign run_name must be 1–40 letters, digits, underscores or hyphens")
    trials = settings.get("trials")
    if not isinstance(trials, list) or not 1 <= len(trials) <= 20 or any(not isinstance(t, dict) for t in trials):
        raise ValueError("provide 1–20 explicitly budgeted trials")
    ids = [trial.get("id", "") for trial in trials]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[a-z0-9_-]{1,32}", key) for key in ids):
        raise ValueError("trial IDs must be unique lowercase identifiers")
    if any(not isinstance(trial.get("hypothesis"), str) or not trial["hypothesis"].strip() for trial in trials):
        raise ValueError("each trial needs a hypothesis")
    # Validate every config before spending compute or creating a campaign.
    configs = [training_config(settings, trial, settings["checkpoint"], f"{name}_{index:02d}")
               for index, trial in enumerate(trials, 1)]
    budget = settings.get("max_total_iterations", 2000)
    if not isinstance(budget, int) or not 1 <= budget <= 20000 or sum(c["iterations"] for c in configs) > budget:
        raise ValueError("trial queue exceeds max_total_iterations (limit 20000)")
    root = Path("runs") / name
    root.mkdir(parents=True, exist_ok=True)
    with campaign_lock(root / ".lock"):
        return _run_locked(settings, trials, configs, root)


def _run_locked(settings: dict, trials: list[dict], configs: list[dict], root: Path) -> dict:
    contract = dict(protocol=PROTOCOL, checkpoint=settings["checkpoint"],
                    checkpoint_sha256=file_hash(Path(settings["checkpoint"])),
                    training_config_sha256=file_hash(Path(settings["training_config"])),
                    evaluator_sha256=file_hash(Path(__file__).with_name("research_eval.py")),
                    device=settings.get("device", "auto"))
    state_path = root / "research.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["contract"] != contract:
            raise ValueError("campaign baseline, training template, device or benchmark changed; use a new run_name")
        for old, trial in zip(state["trials"], trials):
            if old["spec"] != trial:
                raise ValueError("existing trial definitions are immutable; append a new ID")
        if len(trials) < len(state["trials"]):
            raise ValueError("do not remove recorded trials from the campaign")
        if state["status"] == "prototype_passed":
            return state
        incumbent = json.loads(Path(state["incumbent_report"]).read_text())
        if file_hash(Path(state["incumbent"])) != incumbent["sha256"]:
            raise ValueError("incumbent checkpoint changed since evaluation")
    else:
        if (root / "config.yaml").exists():
            raise ValueError("existing run is not an initialized campaign; use a new name")
        print(f"RESEARCH baseline={settings['checkpoint']}", flush=True)
        baseline = evaluate(settings["checkpoint"], device=settings.get("device", "auto"))
        atomic_json(root / "baseline.json", baseline)
        state = dict(status="running", contract=contract, baseline=settings["checkpoint"],
                     incumbent=settings["checkpoint"], incumbent_report=str(root / "baseline.json"), trials=[])
        incumbent = baseline
        save_progress(root, state)
    anchor = json.loads((root / "baseline.json").read_text())
    save_config(settings, root / "config.yaml")
    state["status"] = "running"
    for index, (trial, config) in enumerate(zip(trials, configs), 1):
        if index <= len(state["trials"]):
            old = state["trials"][index - 1]
            if old["status"] == "running":
                old.update(status="interrupted", reason="previous process stopped; append a new ID to retry")
            continue
        source = state["incumbent"]
        config["initialize_from_checkpoint"] = source
        record = dict(id=trial["id"], spec=trial, status="running", source=source,
                      source_sha256=incumbent["sha256"], revision=_git("rev-parse", "HEAD"),
                      dirty=bool(_git("status", "--porcelain")), config=config)
        state["trials"].append(record)
        save_progress(root, state)
        started = time.monotonic()
        try:
            if config["family_curriculum"] == "gene_transition" and not incumbent["summary"]["fresh_passed"]:
                record.update(status="skipped", reason="fresh growth has not passed; repair variation first")
                continue
            if record["dirty"]:
                raise ValueError("commit code before experiments so results have a reproducible revision")
            config_path = root / f"trial_{index:02d}.yaml"
            save_config(config, config_path)
            print(f"RESEARCH trial={trial['id']} source={source} hypothesis={trial['hypothesis']}", flush=True)
            subprocess.run([sys.executable, "-m", "morphovoxel.train_conditional", "--config", str(config_path)], check=True)
            # Fixed final budget, not an opportunistically chosen best snapshot.
            checkpoint = Path("runs") / config["run_name"] / "checkpoints/latest.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            retained = (payload.get("validation") or {}).get("retention", {}).get("eligible") is True
            del payload
            candidate = evaluate(checkpoint, device=settings.get("device", "auto"))
            if _git("rev-parse", "HEAD") != record["revision"] or _git("status", "--porcelain"):
                raise ValueError("code changed during the experiment; refusing to compare or promote")
            report_path = root / f"trial_{index:02d}_benchmark.json"
            atomic_json(report_path, candidate)
            decision = compare(candidate, incumbent, anchor, retention_eligible=retained)
            record.update(status="kept" if decision["keep"] else "rejected", score=decision["score"],
                          delta=decision["delta"], checkpoint=str(checkpoint), report=str(report_path),
                          reason="; ".join(decision["reasons"]), sha256=candidate["sha256"])
            if decision["keep"]:
                incumbent = candidate
                state.update(incumbent=str(checkpoint), incumbent_report=str(report_path))
                # A new panel confirms readiness only after selection is complete.
                if candidate["prototype_passed"]:
                    confirmation = evaluate(checkpoint, device=settings.get("device", "auto"), confirmation=True)
                    atomic_json(root / f"trial_{index:02d}_confirmation.json", confirmation)
                    if confirmation["prototype_passed"]:
                        state["status"] = "prototype_passed"
            print(f"RESEARCH {record['status']} {trial['id']} delta={decision['delta']:.4f} {record['reason']}", flush=True)
        except Exception as error:
            record.update(status="failed", reason=f"{type(error).__name__}: {error}")
            print(f"RESEARCH failed {trial['id']}: {error}", flush=True)
        except BaseException:
            record.update(status="interrupted", reason="process interrupted; append a new ID to retry")
            state["status"] = "interrupted"
            raise
        finally:
            record["seconds"] = round(time.monotonic() - started, 2)
            save_progress(root, state)
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        if state["status"] == "prototype_passed":
            break
    if state["status"] != "prototype_passed":
        state["status"] = "awaiting_hypothesis"
    save_progress(root, state)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--evaluate", metavar="CHECKPOINT", help="benchmark only; no training")
    parser.add_argument("--output", default="research_evaluation.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings = load_config(args.config)
    def interrupted(_signal, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    if args.evaluate:
        report = evaluate(args.evaluate, device=settings.get("device", "auto"))
        atomic_json(Path(args.output), report)
        print(json.dumps(report["summary"], indent=2))
    else:
        state = run(settings)
        print(f"RESEARCH {state['status']}; incumbent={state['incumbent']}", flush=True)


if __name__ == "__main__":
    main()
