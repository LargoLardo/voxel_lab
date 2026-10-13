# Weeping-tree autoresearch — start here

**Goal: finish the 16×16×16 weeping-tree prototype.** Accurate neutral growth,
responsive shape genes, and stable repeated live edits while retaining the base.
Other families, higher resolutions, ecology, environmental adaptation and damage
recovery are outside this campaign. Light tropism is an environment control;
the benchmark covers the eight shape genes, not light tropism.

## Start / continue

Use the existing `.venv/bin/python` (Windows: `.venv\Scripts\python.exe`). From
the repository root:

```sh
git status --short
cat configs/weeping_autoresearch.yaml
cat runs/WEEPING_RESEARCH_16/CONTEXT.md
.venv/bin/python -m morphovoxel.autoresearch --config configs/weeping_autoresearch.yaml
```

The context file appears after the baseline benchmark. In the dashboard choose
**Autoresearch → Weeping 16³ research loop**. The same job controls pause, resume
or stop the entire process group. Relaunch the same campaign to continue after a
stop. Interrupted/failed IDs remain recorded; append a new ID to retry. A single
OS lock prevents two processes from writing the same campaign. Use a different
run name for independent campaigns. Do not run two GPU experiments concurrently.

This is a bounded experiment executor, not an embedded language model. It trains,
benchmarks and selects automatically for the listed queue, then stops. The AI
reads the evidence, writes the next hypothesis/config or code fix, commits it,
and runs the next loop. It requires no particular AI vendor or API key. Work
continues unattended only through the queued experiments, not indefinite AI work.

## Loop for any AI

1. Read this document, campaign `CONTEXT.md`, `research.json` and
   `metrics/experiments.csv`. Read the per-case benchmark JSON for failures;
   averages alone hide broken genes. Check active dashboard jobs first.
2. Form one small, falsifiable hypothesis from those failures. Append a unique
   trial with a short explanation and overrides to the campaign YAML. The
   initial queue was two 250-update trials; a third seed-stability experiment
   was added from their evidence. The total queue is explicitly capped.
   All trials use fresh optimizers/pools and the currently retained incumbent.
3. Commit code/config changes before running. Each trial records git revision,
   exact effective YAML, source/checkpoint SHA256, full metrics and elapsed time.
   Do not edit code while the worker is running. Test shared training changes.
4. Run the command. It benchmarks the baseline, trains each candidate, benchmarks
   the **final-budget latest.pt**, then keeps or rejects. Trainer `best.pt` uses
   a different short panel and does not override this decision. Rejected weights
   remain available for diagnosis but are never the next trial's parent.
5. Inspect worst cases and base retention, including a visual comparison in
   View Checkpoints. Record observations in a tracked research note, choose the
   next hypothesis and repeat within the user's compute budget. Never describe
   `awaiting_hypothesis` or a kept candidate as a finished prototype.

Trial overrides are deliberately limited to learning rate, iterations, rollout/
persistence lengths and weight, fresh fraction, gene focus, loss weights,
isolated/interior sampling, curriculum, live-pair settings and the opt-in
`seed_stability_weight`/`seed_stability_steps` auxiliary loss. This adds a short
fresh-seed rollout for one current pair, penalizing state/occupancy bounds at
each step without supervising an early seed against a mature tree. It is off by
default and does not replace the ordinary shape/rehearsal losses. The baseline,
benchmark implementation, device and training template are immutable within a
campaign. Changing those requires a new campaign name and baseline evaluation.
Existing trial definitions are immutable; append, do not rewrite history.
MPS is seeded but not bitwise deterministic. Confirm apparent gains on additional
seeds before making scientific claims; small score changes can be noise.

## Acceptance and definition of done

`morphovoxel/research_eval.py` owns versioned, fixed criteria. The panel uses
styles 42 and 970806, two stochastic seeds, all eight genes at −1, −.5, +.5, +1,
two height/branch combinations, and the unchanged base. It records shapes at
128/256/512/1024 steps; drift compares 896→1024. Every step contributes to safety
maxima. Matching cases use common firing masks across models and genes.

An **experimental improvement** needs a score gain of at least .002, passing
the trainer's inherited base-retention guard, no >.05 drop in any final case's
IoU/material/connectedness or >.05 drift increase versus either its parent or
the immutable initial baseline. State and occupancy violations may not worsen
beyond the small numerical allowances in `compare`. This prevents cumulative
base erosion across a chain of candidates. The score weights mean/worst gene
IoU and penalizes drift and bound violations. It is not training loss.

**Prototype benchmark pass** requires:

- Original style42 base IoU ≥.90; every other final shape IoU ≥.70.
- Material accuracy ≥.90, connected-component fraction ≥.85, late drift ≤.05.
  Paired gene-response accuracy ≥.70 on target voxels that actually change;
  identical rasterized pairs are unscored, not counted as successful control.
- Finite values at every fresh-growth step, state magnitude ≤4 and no occupancy
  outside [0,1] beyond 1e-4 tolerance.
- Only after fresh growth passes: neutral512 → max1024 → min1024 → neutral1024
  for each gene, with unchanged controls. The existing live validator checks
  final/late states per edit, target IoU ≥.70, edit accuracy ≥.70 and the same
  stability limits. Original-style unchanged/returned bases must retain ≥.90 IoU.
- Repeat on two separate confirmation seeds, then **human visual inspection**
  of the base and live slider edits. A finite benchmark is not proof of infinite
  stability or arbitrary combined slider sequences. Confirmation seeds cease
  to be unseen once consulted; use new independent seeds for a final claim if
  subsequent experiments were guided by their results.

Do not weaken gates, clamp outputs only for evaluation, change targets to favor
a model, remove difficult genes, or pass a specialist as a gene-capable model.
Failed fresh growth blocks queued `gene_transition` trials. Separate base-only
batches remain one in four in both curricula; `retain_initialized_base: true`
and the original specialist's carried retention limits remain mandatory.

## Where the project is today (2026-10-13)

Read the latest [tracked experiment notes](reports/weeping_autoresearch.md) and
the active campaign artifacts before choosing another experiment.

Backup branch **`backup/pre-autoresearch-2026-10-13`** preserves `f510ffd`.
Work continues on `main`. Initial candidate:
`runs/WEEPING_HEIGHT_BRANCH_REPAIR_1000/checkpoints/latest.pt` (1000 updates).
It is a single-family, genome-conditioned residual NCA: every voxel senses local
neighbors and genes; a small neural network predicts a delta added to state.
Architecture is inherited from the input checkpoint (currently one 64-wide hidden
layer, 8 memory channels). Stochastic firing updates only some cells each step.
Paired examples share family, style and firing noise while changing one gene;
this makes gene effects identifiable instead of allowing one average tree.

That repair improved max-height 1024-step IoU from .324 to .479 on the earlier
matched audit panel, while original-style base remained ~.949. It still fails
endpoint shape/state bounds; shorter branches regressed. Rotated-style bases are
weaker (~.55) even before repair. These old scores use a smaller panel and are
**not directly comparable** to this loop's new all-gene score.

Earlier fixes: fair pool refresh independent of biological age; retained edited
states paired with their destination genes/targets; holds/repeated edits; strong
original-base retention across handoffs; nonneutral live pairs; explicit return
to base; gene-focused endpoint practice. Preserve those shared correctness fixes.
The preceding two commits' fine-tune preset/focus UI now belongs in Autoresearch,
while ordinary Phase 2 retains its curriculum and shared training behavior.

## Code and artifacts

- `morphovoxel/autoresearch.py`: budget/queue, locking, fresh training subprocesses,
  saved context/ledger, comparison and confirmation.
- `morphovoxel/research_eval.py`: batched benchmark and independent retention gates.
- `morphovoxel/training/trainer.py`: training/rehearsal schedule and checkpointing.
- `morphovoxel/training/family.py`: target pairs, gene focus, progressive sampling.
- `morphovoxel/training/transition.py`, `state_pool.py`: evolved-state reuse and
  original base retention. `validation.py`: repeated live sessions.
- `morphovoxel/targets/targets_3d.py`: version5 procedural target semantics.
- `morphovoxel/ui.py`: dashboard, managed process groups, checkpoint viewer.
- `configs/tree_family_finetune.yaml`: manual research/fine-tuning template.
- `runs/<campaign>/`: baseline/numbered benchmark JSON, exact trial YAML,
  `research.json`, generated `CONTEXT.md`, and `metrics/experiments.csv`.
- `runs/<campaign>_01/`, `_02/`, …: ordinary inspectable training runs.

Checkpoints/results are ignored by Git and must be transferred separately to
another machine. Missing input weights are an error, never silent training from
scratch. To benchmark without training:

```sh
.venv/bin/python -m morphovoxel.autoresearch \
  --config configs/weeping_autoresearch.yaml \
  --evaluate runs/WEEPING_HEIGHT_BRANCH_REPAIR_1000/checkpoints/latest.pt \
  --output runs/weeping_benchmark.json
.venv/bin/python -m pytest -o addopts='' -q --tb=short
```
