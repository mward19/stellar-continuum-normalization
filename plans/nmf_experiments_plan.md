# Mini-batch NMF experiment plan

## Goal

Run a controlled mini-batch NMF grid search on a restricted, representative BOSZ
training set. The grid will vary four factors:

1. number of NMF components;
2. mini-batch size;
3. dense versus sparse matrix format;
4. stopping condition.

The main outcomes are held-out reconstruction quality and optimizer wall time. Save the
results in a long-form table so they can support several heat maps and other plots
later, without rerunning the fits. These should be saved in `./experiment-results`, although the `autodelete` directory should be used for larger data artifacts. For instance, the usual cache directory in `autodelete` should be used for caching.

## Data split and fixed inputs

Create and save one reproducible split before fitting:

- **Training set:** approximately 1/32 of eligible BOSZ physical groups.
- **Validation set:** separate physical groups, fixed across every grid configuration.
- **Optional final test set:** held aside while selecting settings, then evaluated once
  on the selected configuration if a final unbiased estimate is needed.

Sample across temperature, surface gravity, and metallicity. Do not select every 32nd
row: the BOSZ grid is ordered, so a simple stride can leave systematic gaps. Keep
near-duplicate model variants of the same physical `(Teff, logg, [M/H])` group on one
side of the split. The stratified split in
[`sandbox/nmf_subset.ipynb`](../sandbox/nmf_subset.ipynb) is a useful starting point.

Persist the selected IDs, split seed, stratum definitions, and exclusions. Hold the
wavelength grid, resolution, flux preparation, optical-depth data type, train/validation
membership, and numerical thread count fixed across the grid. The same thresholded
training values must be supplied to both the dense and sparse variants.

First confirm that the subset has enough distinct rows for the largest component count
and is representative enough for a useful validation comparison. Treat the 1/32
fraction as an initial scale, not an immutable requirement.

## Threshold and dense/sparse comparison

The current BOSZ preparation threshold sets optical-depth values below `sparse_tol` to
zero. It changes the training target; it is not only a storage option. Use one
deliberately aggressive, fixed threshold for this grid so the dense/sparse format
comparison has a meaningful amount of zero-valued data.

Choose the threshold on the training subset only, before running NMF. Set it to the
smallest positive optical-depth cutoff that leaves about 20% of all entries nonzero;
derive it from the empirical training-value distribution, then report the actual
occupancy because tied values can move it away from 20%. Record the resulting numeric
threshold. If this cutoff removes nearly all meaningful line structure or yields an
uninformative validation result, lower it and restart the entire grid with the new
frozen value. Do not select the threshold by looking for the best validation score.

Apply that exact threshold to the training data for both matrix formats. Sparse format
then tests sparse storage and operations; dense format tests dense storage and
operations on the same zero-heavy values. For the primary validation score, compare
reconstructions with the **unthresholded** held-out optical depths. This makes the
information removed by the aggressive training threshold visible in the score, rather
than rewarding a model for reconstructing a thresholded validation target. Preserve an
unthresholded copy or artifact of validation optical depths for this evaluation.

Report thresholded training occupancy, sparse matrix size, and estimated/actual dense
matrix size. Interpret any sparse speed or memory advantage in light of the chosen
threshold: this experiment deliberately makes sparsity interesting and is not a claim
that the same cutoff is optimal for scientific production training.

## Grid factors

Use a small, explicit factorial grid. A reasonable pilot grid is:

| Factor | Initial levels to consider | Controls held fixed |
|---|---|---|
| Components (`K`) | 8, 16, 32 | Initialization and random seed |
| Mini-batch size | 64, 256, 1024 | Same row order seed and epoch definition |
| Matrix format | dense, sparse | Identical thresholded values and dtype |
| Stopping condition | fixed 100-epoch budget; relative component-change tolerance of 1e-2, 1e-3, or 1e-4 | Common 1,000-epoch safety cap, check every 50 mini-batches, stop after 3 consecutive qualifying checks |

These levels are starting points, not final commitments. Use a pilot to confirm that
the matrix fits the available memory, the batch sizes are valid for the training set,
and the stopping settings produce a useful range of run lengths. Keep the grid small
enough to run to completion. If a level is infeasible, record why and revise the grid
before the full run.

For stopping conditions, distinguish a fixed training budget from convergence-based
stopping. In the convergence-based cases, define the relative component-change
tolerance and required number of consecutive checks in advance, with the same
check interval and a common maximum epoch cap. The maximum cap is a safety limit, not
a successful convergence result. Do not use validation error as the stopping rule in
this first grid; validation is reserved for measurement. Save actual epochs, batches,
checks, and whether the run converged or hit the cap.

The full Cartesian product is 3 × 3 × 2 × 4 = 72 configurations for these example
levels. To bring the total to about 100 jobs, run the full grid once, then add 24
seed-replicate jobs across eight selected configurations (three additional seeds per
configuration). Choose those eight to include both strong candidates and settings
spread across the grid, so the repeat set estimates variability without focusing only
on the apparent winners. Use matched seeds across settings where possible.

## Validation metric

Fit each basis using training spectra only. For each final basis and retained
mini-batch checkpoint, hold the basis fixed and solve nonnegative coefficients for the
validation spectra. Compare the reconstructed optical depth with the unthresholded
validation input.

Use relative Frobenius error as the primary metric:

```text
||X_val − W_val H||_F / ||X_val||_F
```

Lower is better. Also retain absolute optical-depth RMSE and a flux-space RMSE after
converting reconstructed optical depth with `exp(−tau)`. Report global results,
per-spectrum values, and summaries by temperature, gravity, and metallicity strata.
Use the same fixed-basis coefficient-solving algorithm, tolerance, and iteration limit
for every basis, and record coefficient solves that fail or reach their limit.

These are held-out reconstruction metrics, not generic “accuracy” and not direct
continuum-recovery measurements. Do not refer to training residuals as validation
results.

## Checkpoints and timing

Retain mini-batch basis snapshots at a small set of documented training checkpoints,
such as completed epoch boundaries. Capture the basis and cumulative optimizer time,
then run validation scoring after training. This avoids adding validation-solve time to
the optimizer trajectory and avoids changing the mini-batch update schedule. A few
checkpoints per run are sufficient; there is no need to score after every batch.

For each configuration, record:

- data loading and preprocessing wall time;
- NMF optimizer wall time;
- validation coefficient-solving and scoring time;
- total end-to-end wall time;
- per-checkpoint cumulative optimizer time;
- peak or estimated matrix memory and actual matrix occupancy.

Use optimizer wall time for solver-performance plots. Report end-to-end time as
context, since preparation may be reused. Record CPU/environment details, numerical
thread counts, and package versions. Avoid comparing runs made under materially
different machine load where possible.

## Outputs and later plots

Store one row per run and one row per checkpoint in machine-readable long-form output.
Include all four grid factors and their exact values, the training/validation split
hashes, threshold and occupancy, seed, code revision, software versions, convergence
status, iteration/epoch/batch counts, timing fields, and validation metrics. Keep
per-spectrum metrics in a separate linked table or file. Save basis artifact paths for
each final run and checkpoint, or retain enough information to score every checkpoint
after training.

This data layout will support multiple heat maps later. Examples include validation
error at a fixed epoch/time budget, time to a chosen validation-error level, and
convergence status. For time-to-level summaries, configurations that do not reach the
level must be marked as not reached or right-censored at their stopping time. Do not
present them as if they reached the target at that time. Store the raw run records so
future plot choices do not require rerunning NMF.

For the current review, plan one wall-time versus validation-error scatter/trajectory
plot across mini-batch configurations, with individual grid settings identifiable.
Add one CD endpoint as a reference outside the grid, using the same training set,
threshold, and validation protocol at a declared anchor setting (for example, K=16 and
dense format). It is one comparison point, not a fifth grid factor. Avoid overlaying
so many labeled mini-batch trajectories that the plot becomes unreadable; use facets
or a small set of highlighted configurations if necessary. The grid result table
remains the complete record.

## Run sequence

1. Freeze the group-aware train/validation split and all spectral preparation settings.
2. Measure training-matrix occupancy on the training subset, choose and record the
   aggressive optical-depth threshold, and confirm that both formats use identical
   values.
3. Run one small pilot to check memory, runtime, scoring cost, and whether the
   thresholded training target still yields informative unthresholded validation
   reconstruction.
4. Finalize the factor levels and stopping definitions before running the grid.
5. Run all configurations with the frozen inputs and capture mini-batch checkpoints.
6. Score final bases and checkpoints against the same unthresholded validation set.
7. Review aggregate and subgroup metrics, memory use, timing, and convergence status.
   Repeat selected configurations with additional seeds.
8. Record the settings to carry forward and the evidence for that decision. If a final
   test set was reserved, evaluate the selected setting on it once.

## Interpretation limits

This grid measures performance on the sampled BOSZ groups under a deliberately
thresholded training representation. Validation against unthresholded optical depth
reveals some cost of discarded weak absorption, but does not establish performance
across the full BOSZ domain or continuum recovery on observed spectra. NMF component
scaling and ordering are not unique, so compare reconstructed spectra and metrics
rather than matching component indices by appearance.

Follow the AI instructions at /apps/instructions_for_ai_agents/BYU_ORC_AGENTS.md as you perform these experiments.