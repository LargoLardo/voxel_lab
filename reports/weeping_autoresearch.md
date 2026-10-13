# Weeping 16³ research log

Campaign: `runs/WEEPING_RESEARCH_16`. Start instructions: [AUTORESEARCH.md](../AUTORESEARCH.md).
Initial weights: `WEEPING_HEIGHT_BRANCH_REPAIR_1000/latest.pt`.

## 2026-10-13: first loop

The new benchmark covers every shape gene, both endpoints and interiors, two
combined edits, two styles and two firing seeds. It measures safety throughout
growth, not just the mature states. These numbers therefore differ from the
earlier, smaller repair audit.

| Candidate | Mean gene IoU | Worst IoU | Gene response | Peak state | Score | Decision |
|---|---:|---:|---:|---:|---:|---|
| Initial checkpoint | .5600 | .2149 | .3846 | 16.7573 | .0541 | Retained baseline |
| Occupancy peak penalty, 250 updates | .5556 | .2085 | .3830 | 16.4943 | .0318 | Rejected |
| Longer persistence, 250 updates | .5561 | .1983 | .3591 | 16.6068 | .0601 | Rejected |
| Seed stability, 250 updates | .5407 | .2095 | .4006 | 13.8235 | .0807 | Rejected |
| Gentler seed stability, 250 updates | .5597 | .2280 | .3906 | 15.7361 | .0628 | Rejected |

Both candidates passed the trainer's original-base retention check, but weakened
individual gene cases. The second improved the scalar score through lower
occupancy violations/drift; the independent per-case regression gates correctly
prevented that from hiding weaker gene control. Neither candidate became the
parent of a later trial. Baseline original-style base IoU averages .9490;
rotated-style base averages .5576. Asymmetry and combined height/branch edits
are especially weak.

A diagnostic fresh-growth trace (style42, firing seed74001, neutral and max
height) identified the largest spikes at **growth step2**, in hidden channel8:
neutral15.540, max-height16.725. At step64 those maxima have fallen to4.628 and
4.820. Penalizing only the ordinary 24–48-step endpoints leaves the earlier
spike largely unchecked.

The `seed_stability` experiment used 250 updates at LR .000025, a .01-weighted
four-step seed-only bounds loss alongside unchanged mature-shape and base
rehearsal losses. This applies no mature-tree target to the first four steps.
The benchmark/gates remained unchanged. The peak dropped 17.5% and mean gene
response improved, but mean shape accuracy and some individual controls got
worse; occupancy violations also increased. The candidate was rejected.

The final trial within this 1000-update budget used the same seed-stability objective at
LR .000005 (fivefold smaller updates), again starting from the original retained
baseline. It preserved mean gene IoU (.5597 vs .5600), improved original-style
base IoU (.9585 vs .9490) and reduced the early spike 6.1%. However, combined
height/branch growth became disconnected in some cases (largest-component
fraction 1.0→.5504 on rotated style, seed100042). That case's occupancy bounds
also worsened. Several branch/material and gene-response cases regressed, so
the candidate was rejected despite its higher scalar score.
These short trials guide the next hypothesis; they do not establish causal
superiority across training seeds.

## Handoff / next steps

The 1000-update queue is complete. **No candidate was promoted.** Current
incumbent remains `runs/WEEPING_HEIGHT_BRANCH_REPAIR_1000/checkpoints/latest.pt`.
The prototype is not finished, and live-transition training remains blocked by
fresh-growth failures. The dashboard and all four candidate checkpoints remain
available for inspection; there is no unattended AI reasoning process running.

The next experiment should test **broader gene/combination rehearsal**, rather
than further concentrating on height: remove the focus weights and consider
lowering `isolated_gene_fraction` from .75 to .5, while retaining the independent
25% base-only batches, inherited retention guard and fixed benchmark. Combined
height/branch cases and asymmetry are weak already, and the focused pool gives
height/branch mostly isolated endpoint examples. This is a hypothesis to test,
not a demonstrated fix. First compare this sampling change alone; do not stack
another large regularization change on top and then attribute the outcome to
sampling. Keep `seed_stability_weight` off in that comparison, then revisit the
gentle seed penalty if broader shapes improve without regressions.

Do not relax the per-case gates to accept the fourth candidate: its large
connectedness regressions are real even though its average IoU looks unchanged.
Once the fresh panel passes, append a gene-transition trial; the runner will
enforce the prerequisite and subsequently run long repeated edits and separate
confirmation seeds before reporting a prototype benchmark pass.

Validation: 349 tests passed, one skipped; CPU/MPS seed-spike gradients checked.
Dashboard launch, campaign continuation, current-trial preview/statistics and
actual keep/reject decisions were exercised in these real runs.

Full configs, checkpoint hashes, code revisions, per-case failures and timing
are in the campaign's `research.json` and numbered benchmark JSON files.
