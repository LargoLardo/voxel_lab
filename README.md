# MorphoVoxel

MorphoVoxel is a local workbench for training 3D neural cellular automata (NCAs) that grow voxel trees from a single cell. Every voxel runs the same small learned update rule on its 3×3×3 neighbourhood. A genome steers the shape: a tree family, 9 continuous genes such as height and canopy spread, and a style seed. Genes can also be edited on a fully grown tree to remodel it in place.

The workflow is to train one reliable single-tree specialist, expand it to genome-controlled variation, then optionally add live edits, damage recovery and environmental context.

## Quick start

Requires Python 3.11 or newer.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
.venv/bin/python -m morphovoxel.ui --open   # dashboard at http://127.0.0.1:8765
```

On Windows, use `.venv\Scripts\python` and backslashes in paths. Run all commands from the repository root.

`device: auto` picks CUDA, then Apple Metal (MPS), then CPU. Metal runs are seeded but not bit-for-bit deterministic, so repeated runs, and runs on different devices, can differ slightly.

## Dashboard

The dashboard launches training presets, follows logs and live previews, and opens checkpoints in an interactive 3D viewer where you can place seeds, play or step growth, and erase parts of the tree. The Tree Genome Lab edits genes and environments, validates candidates, and admits them to the Variant Archive. The Autoresearch tab runs bounded experiment campaigns.

- Every active job has Pause, Resume and Stop. Pause keeps the process in memory; it is not a checkpoint, so shutting down still requires resuming from one.
- On macOS and Linux, restarting the dashboard reconnects running and paused jobs.

## Training pipeline

| Stage | Preset | Starts from |
|---|---|---|
| 1. Specialist: one tree type, learned from scratch | `tree_specialist.yaml` | nothing |
| 2. Tree family: basic families, then gene variation | `tree_family.yaml` | specialist `best.pt` |
| 3. Regeneration: training on damaged mature trees | `tree_regeneration.yaml` | family `best.pt` |
| 4. Environment: randomized light, water, obstacles and wind | `tree_environment.yaml` | regeneration `best.pt` |

```sh
.venv/bin/python -m morphovoxel.train --config configs/tree_specialist.yaml        # one stage
.venv/bin/python scripts/run_full_experiment.py --config configs/full_experiment.yaml   # all four; stops on the first failure
```

- Run stages in order, or point a config at a compatible checkpoint. Mismatched model shapes are rejected, never reinterpreted.
- Set `tree_genome.family` (`branching`, `conifer`, `broad_canopy` or `weeping`) to choose the specialist's tree type.
- `configs/smoke_tree_*.yaml` are tiny CPU checks of the pipeline; they don't produce useful models.

**Handoffs.** `initialize_from_checkpoint` copies weights, converting a specialist if needed, and starts a fresh optimizer, pool and curriculum; use it to switch curricula. `resume` continues the same curriculum with its saved optimizer, pool, random state and progress. The two are mutually exclusive.

**Run names.** Use a new `run_name` for each experiment. An existing run directory can only be reused by resuming a checkpoint from that same run.

**Recovering an interrupted run:** set `resume` to its `checkpoints/latest.pt`, remove the initialization settings, and set `iterations` to the number of additional updates.

### Curricula (`family_curriculum`)

| Value | Teaches |
|---|---|
| `full` (preset default) | basic families for the first 25% of updates, then gene variation |
| `basics` | the four families with neutral genes |
| `variation` | gene and style variation; the gene range widens from ±0.15 to ±1 by 45% of the budget |
| `transition` | switching a grown tree to another family in place |
| `gene_transition` | editing one gene on a grown tree in place, and back |

The input checkpoint sets the scope: a specialist trains only its tree type, and a family checkpoint trains all four. Variation and gene transitions inherit the checkpoint's architecture. A typical chain is specialist → basic families → variation → family transitions → gene transitions → regeneration. Use a new run name for each handoff.

## How training works

- **Paired one-gene examples.** Variation batches hold pairs that share style, environment, damage and random update mask, while exactly one gene differs. An extra loss on the voxels where the pair's targets differ, normalized per pair, makes genes with small visible effects count. `counterfactual_weight` sets its weight.
- **Base rehearsal.** One variation batch in four replays the original tree from its own pool. Gene-transition batches split 25% live edits, 25% continued growth, 25% base rehearsal and 25% earlier variation.
- **Retention guard.** The original tree is measured before training. `best.pt` is promoted only if every base and variation group stays within `transition_retention_tolerance: 0.05` of its starting IoU and material accuracy. Gene-transition candidates must also pass long live-edit sessions: grow for 512 steps, then set each gene to +1, then −1, then back to base, running 1,024 steps after each edit.
- **Checkpoints.** `latest.pt` is saved every `validation_every` updates and at the end. `best.pt` may not exist if no candidate passes. Even when it exists, check that its validation report says `accepted: true` before treating it as stable.

## Useful settings

| Setting | Effect |
|---|---|
| `configs/tree_family_finetune.yaml` | 1,000-update fine-tune at learning rate 1e-4 for a plateaued variation checkpoint |
| `retain_initialized_base: true` | also protects the input checkpoint's base-shape gains |
| `gene_focus_weights: {height: 4, branch_length: 2}` | extra paired examples for chosen genes (integer weights 1–16) |
| `hidden_layers: [32, 32]` | multi-layer update network; overrides `model_width` |
| `gradient_accumulation: true`, `gradient_accumulation_steps: N` | larger effective batch at the same memory |
| `loss_weights: {occupancy_range_peak: 0.1}` | extra penalty on the worst occupancy-range violation |
| `seed_stability_weight`, `seed_stability_steps` | penalize state blow-up in the first growth steps |
| `counterfactual_weight: 0`, `counterfactual_loss_mode: changed_voxels`, `base_rehearsal: false` | ablation switches |

## Evaluation

**Training validation.** Validation grows fixed genome panels for 256 or more steps: boundary, random, interpolated and mutated genomes, plus each shape gene at ±0.75. It then damages the trees and lets them regrow. It checks:
- finite, bounded state; connectedness; drift;
- target IoU and material accuracy; damage recovery;
- `gene_response_accuracy`: accuracy on exactly the voxels that should change between paired genomes.

**Fixed research benchmark.** It scores any 16³ single-tree gene checkpoint on 140 rollouts of 1,024 steps each: the base tree, 8 genes at four values and 2 combined edits, across two styles and two random seeds.

```sh
.venv/bin/python -m morphovoxel.autoresearch --config configs/weeping_autoresearch.yaml \
  --evaluate runs/<run>/checkpoints/latest.pt --output runs/<run>/benchmark.json
```

- `scripts/run_ablations.py` trains and scores the ablation study one run at a time, resuming where it stopped. It writes `runs/ABLATIONS/summary.md` with paired bootstrap confidence intervals.
- [AUTORESEARCH.md](AUTORESEARCH.md) describes the gated autoresearch loop and its acceptance criteria.

## GPU guidance

- **Preset sizing:** the full presets use FP32 at 16³. Family training uses batch 8. Regeneration and environment use batch 4 and cap the differentiable horizon at 96 steps, sized for a 6 GB RTX 4050 laptop GPU. Validation runs without gradients.
- **Larger grids and memory errors:** at 24³, start at batch 1–2. On out-of-memory errors, reduce batch size first, then rollout and persistence lengths, then hidden channels or width.
- **Run time:** the full chain takes several hours; plan for an overnight run.
- **CUDA:** install a CUDA PyTorch wheel from the [official selector](https://pytorch.org/get-started/locally/). Check it with `python -c "import torch; print(torch.cuda.is_available())"`.

## Outputs

Each `runs/<name>/` directory holds:
- the exact config;
- versioned checkpoints: `latest.pt`, `best.pt`, `basic_families.pt`;
- loss logs: `logs.csv`, `metrics/per_step.csv`;
- validation results: `metrics/persistence_validation.csv`, `metrics/retention_baseline.json`, `metrics/retention_validation.csv`, `metrics/live_transition_*.json`;
- rollouts, targets and visualizations.

`runs/` is ignored by git, so copy checkpoints separately between machines.

```sh
.venv/bin/python -m morphovoxel.visualize --run-dir runs/<name>   # re-render growth.gif
.venv/bin/python -m morphovoxel.cleanup                           # preview disposable caches and artifacts
.venv/bin/python -m morphovoxel.cleanup --apply                   # delete them
```

Cleanup never touches `.venv`, `runs`, `variant_archive` or `graphify-out`.

## Compatibility

Tree targets are version 5 and genomes are schema version 2. Checkpoints trained on target versions 3–4 still load; resuming them rebuilds their pools and remeasures validation. Older targets and genomes, and mismatched architectures, are rejected.

## Further reading

- [docs/architecture.md](docs/architecture.md): model boundary, curriculum, validation, archive and compatibility details.
- Design references: [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/), [Goal-Guided Neural Cellular Automata](https://arxiv.org/abs/2205.06806), [Neural Cellular Automata Manifold](https://openaccess.thecvf.com/content/CVPR2021/html/Hernandez_Neural_Cellular_Automata_Manifold_CVPR_2021_paper.html), [Growing 3D Artefacts and Functional Machines with Neural Cellular Automata](https://arxiv.org/abs/2103.08737).
