"""Collect NMF benchmark results and regenerate plots from completed runs."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np
import pandas as pd

from runs.nmf_grid import BASE, BATCHES, EXTENSION, FORMATS, KS, STOPS, write_json

LABELS = ('100 epochs', '1e-2', '1e-3', '1e-4')
COLORS = ('#3274a1', '#dd8452', '#55a868', '#8573a7')


def collect(root):
    endpoints, checkpoints, spectra = [], [], []
    ids = pd.read_csv(root / 'split.csv').query("split == 'validation'")
    for path in sorted((root / 'results').glob('*.json')):
        result = json.loads(path.read_text())
        trace = result.pop('checkpoints')
        summary = {k: v for k, v in result.items() if not isinstance(v, (dict, list))}
        for index, point in enumerate(trace):
            per_spectrum = pd.DataFrame(point.pop('per_spectrum'))
            per_spectrum['source_row'] = ids.source_row.to_numpy()
            for key, value in summary.items():
                per_spectrum[key] = value
            per_spectrum['snapshot'] = index
            per_spectrum['relative_error'] = np.sqrt(
                per_spectrum.tau_squared / per_spectrum.target_squared.replace(0, np.nan))
            spectra.append(per_spectrum)
            row = summary | point | {'snapshot': index}
            checkpoints.append(row)
        endpoints.append(row)
    if not endpoints:
        raise SystemExit('No completed runs to report')
    return (pd.DataFrame(endpoints), pd.DataFrame(checkpoints),
            pd.concat(spectra, ignore_index=True).merge(ids, on='source_row', validate='many_to_one'))


def trajectory(trace, destination):
    base = trace[trace['mode'] == 'base']
    if base.empty:
        base = trace[trace['mode'] == 'pilot']
    styles = dict(zip(BATCHES, ('-', '--', ':')))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, layout='constrained')
    for i, fmt in enumerate(FORMATS):
        for j, k in enumerate(KS):
            ax = axes[i, j]
            subset = base[(base['format'] == fmt) & (base.k == k)]
            for _, run in subset.groupby('task'):
                stop = STOPS.index(run.stop.iloc[0])
                ax.plot(run.optimizer_seconds, run.relative_error, marker='.', color=COLORS[stop],
                        linestyle=styles[run.batch_size.iloc[0]], alpha=0.8, linewidth=1.2)
            if fmt == 'dense' and k == 16:
                cd = trace[trace['mode'] == 'cd']
                if len(cd):
                    ax.scatter(cd.optimizer_seconds, cd.relative_error, marker='D', color='black',
                               label='CD reference', zorder=5)
                    ax.legend(fontsize=8)
            ax.set(title=f'{fmt.capitalize()} · K={k} · {subset.task.nunique()} runs', xscale='log')
            if i == len(FORMATS) - 1:
                ax.set_xlabel('Optimizer wall time (s)')
            ax.grid(alpha=0.2)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, label=l) for l, c in zip(LABELS, COLORS)]
    handles += [Line2D([], [], color='0.25', linestyle=s, label=f'Batch {b}')
                for b, s in styles.items()]
    fig.legend(handles=handles, loc='outside lower center', ncols=7, fontsize=8)
    fig.supylabel('Relative validation optical-depth error')
    fig.suptitle('BOSZ held-out reconstruction · 3800–4200 Å')
    fig.savefig(destination / 'trajectory.png', dpi=170)
    plt.close(fig)


def heatmaps(base, metric, title, destination, log=False):
    values = base[metric].to_numpy()
    low, high = min(values), max(values)
    if low == high:
        low, high = low * 0.99, high * 1.01
    norm = LogNorm(low, high) if log else Normalize(low, high)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True, sharey=True, layout='constrained')
    cmap = plt.get_cmap('viridis').with_extremes(bad='#ededed')
    for i, fmt in enumerate(FORMATS):
        for j, (stop, label) in enumerate(zip(STOPS, LABELS)):
            ax = axes[i, j]
            part = base[(base['format'] == fmt) & (base.stop == stop)]
            matrix = part.pivot(index='k', columns='batch_size', values=metric).reindex(index=KS, columns=BATCHES)
            im = ax.imshow(matrix, norm=norm, cmap=cmap, aspect='auto')
            for iy, ix in np.ndindex(matrix.shape):
                value = matrix.iloc[iy, ix]
                if np.isfinite(value):
                    ax.text(ix, iy, f'{value:.3g}', ha='center', va='center',
                            color='white' if norm(value) < 0.55 else 'black', fontsize=8)
            ax.set_xticks(range(len(BATCHES)), BATCHES)
            ax.set_yticks(range(len(KS)), KS)
            if not i:
                ax.set_title(label)
            if not j:
                ax.set_ylabel(f'{fmt.capitalize()} · components')
            if i == 1:
                ax.set_xlabel('Batch size')
    fig.colorbar(im, ax=axes.ravel().tolist(), label=title, shrink=0.8)
    fig.suptitle(f'{title} at exit · BOSZ mini-batch grid ({len(base)}/72)')
    fig.savefig(destination / f'{metric}.png', dpi=170)
    plt.close(fig)


def rank_extension(trace, destination):
    dense = trace[(trace['format'] == 'dense') & trace.stop.isin(('0.01', '0.001'))]
    dense = dense[((dense['mode'] == 'base') & (dense.k == 32)) | (dense['mode'] == 'extension')]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, layout='constrained')
    for i, stop in enumerate(('0.01', '0.001')):
        for j, batch in enumerate(BATCHES):
            ax = axes[i, j]
            matching = dense[(dense.stop == stop) & (dense.batch_size == batch)]
            for color, k in zip(COLORS, (32, 48, 64)):
                run = matching[matching.k == k]
                if len(run):
                    ax.plot(run.optimizer_seconds, run.relative_error, '.-', color=color, label=f'K={k}')
            if len(matching):
                ax.legend(fontsize=8)
            ax.set(title=f'Batch {batch} · tolerance {stop}', xscale='log')
            ax.grid(alpha=0.2)
            if i == 1:
                ax.set_xlabel('Optimizer wall time (s)')
    fig.supylabel('Relative validation optical-depth error')
    fig.suptitle('Dense mini-batch rank follow-up')
    fig.savefig(destination / 'rank_extension.png', dpi=170)
    plt.close(fig)


def pick_repeats(base, root):
    if len(base) != len(BASE):
        raise SystemExit(f'Replicate selection requires {len(BASE)} base results, found {len(base)}')
    fast = base.sort_values(['optimizer_seconds', 'relative_error', 'task'])
    best = base.sort_values(['relative_error', 'optimizer_seconds', 'task'])
    tied_best = fast[fast.relative_error <= best.relative_error.iloc[0] + 0.0001]
    picks = list(dict.fromkeys([int(fast.task.iloc[0]), int(tied_best.task.iloc[0])]))
    for k in KS:
        for fmt in FORMATS:
            matching = best[(best.k == k) & (best['format'] == fmt)]
            candidates = matching[~matching.task.isin(picks)]
            near_best = candidates[candidates.relative_error <= 1.01 * matching.relative_error.min()]
            if len(near_best):
                candidates = near_best.sort_values(['optimizer_seconds', 'relative_error', 'task'])
            picks.append(int(candidates.task.iloc[0]))
    for task in fast.task:
        if len(picks) == 8:
            break
        if task not in picks:
            picks.append(int(task))
    write_json(root / 'repeat_selection.json', picks)


def write_report(endpoints, trace, spectra, root, destination):
    meta = json.loads((root / 'prepared.json').read_text())
    base = endpoints[endpoints['mode'] == 'base']
    repeats = endpoints[endpoints['mode'] == 'repeat']
    extensions = endpoints[endpoints['mode'] == 'extension']
    cd = endpoints[endpoints['mode'] == 'cd']
    pilots = endpoints[endpoints['mode'] == 'pilot']
    lines = [
        '# BOSZ NMF benchmark',
        '',
        f'Grid coverage is **{len(base)}/72** base runs and **{len(repeats)}/24** seed repeats.',
        '',
    ]
    mini = endpoints[endpoints['mode'].isin(('base', 'repeat', 'extension'))]
    if len(cd) and len(mini):
        reference = cd.iloc[0]
        best_mini = mini.loc[mini.relative_error.idxmin()]
        lines.extend([
            f'**CD reference.** At K={reference.k}, CD reached relative validation error '
            f'{reference.relative_error:.5f} in {reference.optimizer_seconds:.1f} s. '
            f'The lowest completed mini-batch endpoint was {best_mini.relative_error:.5f} '
            f'in {best_mini.optimizer_seconds:.1f} s at K={best_mini.k}, batch size '
            f'{best_mini.batch_size}, {best_mini["format"]} format and stop {best_mini.stop} '
            f'(seed {best_mini.seed}).',
            '',
        ])
    lines.extend([
        '## Method',
        '',
        f'The training matrix contains {meta["shape"][0]:,} spectra and '
        f'{meta["shape"][1]:,} wavelength pixels between 3800 and 4200 Å. '
        f'The same {meta["validation_rows"]} held-out spectra were used for every run. '
        'The train and validation sets use disjoint temperature, gravity and metallicity groups.',
        '',
        f'The training optical-depth cutoff was {meta["threshold"]:.4g}, equivalent to '
        f'zeroing absorption shallower than {(1-np.exp(-meta["threshold"]))*100:.1f}% '
        f'in normalized flux. The retained density was {meta["density"]:.2%} and the '
        f'training array used {meta["dense_bytes"]/2**30:.2f} GiB in dense format or '
        f'{meta["sparse_bytes"]/2**30:.2f} GiB in CSR. This benchmark measures compute '
        'and reconstruction under that aggressive cutoff. Generalizing to production '
        'training would require measuring milder thresholds.',
        '',
        'Validation holds the basis fixed and solves nonnegative coefficients on '
        'unthresholded spectra. Relative optical-depth error and flux RMSE are lower '
        'when reconstruction improves. Times include initialization and optimizer updates. '
        'Matrix loading and validation have separate timings. Wall time can vary across '
        'Slurm nodes, even at the same CPU count.',
        '',
        'Mini-batch runs cross K = 8, 16, and 32 with batch sizes 64, 256, and 1024 '
        'and both matrix formats. The stopping settings are a fixed 100 epochs or '
        'relative basis change tolerances of 0.01, 0.001, and 0.0001. A tolerance run '
        'checks every 50 updates, requires three consecutive qualifying checks, and '
        'has a 1,000-epoch cap. The same check interval represents more spectra for '
        'larger batches, so the tolerance interacts with batch size.',
        '',
        '## Pilot and CD reference',
        '',
    ])
    for row in pilots.itertuples():
        lines.append(f'- The {row.format} pilot ran {row.epoch:.0f} epochs in '
                     f'{row.optimizer_seconds:.1f} s with relative error {row.relative_error:.5f}.')
    for row in cd.itertuples():
        lines.append(f'- Dense CD at K={row.k} ended after {row.iterations:.0f} iterations '
                     f'({row.reason}) in {row.optimizer_seconds:.1f} s with relative '
                     f'error {row.relative_error:.5f} and flux RMSE {row.flux_rmse:.5f}.')
    if len(base):
        lines.extend(['', '## Grid endpoints', '',
                      '| Completed run | K | Batch | Format | Stop | Time (s) | Relative error | Flux RMSE |',
                      '|---|---:|---:|---|---|---:|---:|---:|'])
        for label, field in [('Lowest error', 'relative_error'), ('Shortest runtime', 'optimizer_seconds')]:
            row = base.loc[base[field].idxmin()]
            lines.append(f'| {label} | {row.k} | {row.batch_size} | {row["format"]} | {row.stop} | '
                         f'{row.optimizer_seconds:.1f} | {row.relative_error:.5f} | {row.flux_rmse:.5f} |')
        lines.extend(['', '| Stop | Converged | Epoch cap | Fixed budget |',
                      '|---|---:|---:|---:|'])
        for stop, label in zip(STOPS, LABELS):
            reasons = base[base.stop == stop].reason.value_counts()
            lines.append(f'| {label} | {reasons.get("converged", 0)} | '
                         f'{reasons.get("epoch_cap", 0)} | {reasons.get("fixed_budget", 0)} |')
        pairs = base.pivot(index=['k', 'batch_size', 'stop'], columns='format',
                           values=['optimizer_seconds', 'relative_error']).dropna()
        if len(pairs) and all((m, f) in pairs for m in ('optimizer_seconds', 'relative_error') for f in FORMATS):
            ratio = pairs['optimizer_seconds']['sparse'] / pairs['optimizer_seconds']['dense']
            delta = pairs['relative_error']['sparse'] - pairs['relative_error']['dense']
            lines.extend(['', f'Across {len(pairs)} matched settings, the median sparse/dense '
                          f'optimizer time ratio was {ratio.median():.2f} and the median '
                          f'sparse minus dense relative error was {delta.median():+.5f}.'])
        if len(cd):
            reference = cd.iloc[0]
            comparable = base[base.k == reference.k]
            faster = comparable[comparable.optimizer_seconds < reference.optimizer_seconds]
            lower = comparable[comparable.relative_error <= reference.relative_error]
            dominates = faster[faster.relative_error <= reference.relative_error]
            lines.extend(['', f'At K={reference.k}, {len(faster)}/{len(comparable)} completed '
                          f'mini-batch settings finished sooner than the CD reference, '
                          f'{len(lower)}/{len(comparable)} matched or improved its relative '
                          f'validation error, and {len(dominates)}/{len(comparable)} did both.'])
            lines.extend(['', '## Rank and wall time', '',
                          f'The time budget in this table is the observed CD fit time '
                          f'of {reference.optimizer_seconds:.1f} s. The within-budget '
                          'column uses the best recorded mini-batch checkpoint available '
                          'by that time, including checkpoints from runs that continued '
                          'past the budget.',
                          '', '| Components | Completed runs | Best exit error | Best error within budget |',
                          '|---:|---:|---:|---:|'])
            for k in KS:
                matching = base[base.k == k]
                eligible = trace[(trace['mode'] == 'base') & (trace.k == k)
                                 & (trace.optimizer_seconds <= reference.optimizer_seconds)]
                at_exit = f'{matching.relative_error.min():.5f}' if len(matching) else '—'
                within = f'{eligible.relative_error.min():.5f}' if len(eligible) else '—'
                lines.append(f'| {k} | {len(matching)} | {at_exit} | {within} |')
        best = base.loc[base.relative_error.idxmin()]
        held_out = spectra[(spectra['mode'] == 'base') & (spectra.task == best.task)
                           & (spectra.snapshot == best.snapshot)].copy()
        held_out['temperature'] = pd.cut(
            held_out.teff.str[1:].astype(float), [0, 4000, 5500, 7000, 8001], right=False)
        by_temp = held_out.groupby('temperature', observed=True).agg(
            count=('source_row', 'size'), squared_error=('tau_squared', 'sum'),
            squared_target=('target_squared', 'sum'))
        lines.extend(['', '## Held-out reconstruction by temperature', '',
                      'These are the endpoint scores for the completed setting with the lowest '
                      'overall relative validation error.',
                      '', '| Temperature (K) | Spectra | Relative error |', '|---|---:|---:|'])
        for interval, group in by_temp.iterrows():
            score = np.sqrt(group.squared_error / group.squared_target)
            lines.append(f'| {interval.left}–{interval.right} | {int(group["count"])} | {score:.5f} |')
    if len(repeats):
        joined = pd.concat([base, repeats])
        matches = ['k', 'batch_size', 'format', 'stop']
        seed_stats = joined.groupby(matches).agg(
            seeds=('seed', 'nunique'), min_error=('relative_error', 'min'),
            max_error=('relative_error', 'max'), min_time=('optimizer_seconds', 'min'),
            max_time=('optimizer_seconds', 'max'))
        seed_stats = seed_stats[seed_stats.seeds > 1]
        spread = seed_stats.max_error - seed_stats.min_error
        lines.extend(['', '## Seed variation', '',
                      'The repeats include the fastest base endpoint and the fastest '
                      'endpoint within 0.0001 of the lowest base error. '
                      'For each rank and format, the selection also favors the fastest '
                      'unused setting within 1% of that group’s best error. If no unused '
                      'setting meets that rule, it selects the best remaining error.',
                      '',
                      f'Across {len(spread)} settings with multiple seeds, the median '
                      f'maximum minus minimum relative error was {spread.median():.5f}.',
                      '', '| K | Batch | Format | Stop | Seeds | Relative error range | Time range (s) |',
                      '|---:|---:|---|---|---:|---:|---:|'])
        for row in seed_stats.reset_index().itertuples(index=False):
            lines.append(f'| {row.k} | {row.batch_size} | {row.format} | {row.stop} | '
                         f'{row.seeds} | {row.min_error:.5f}–{row.max_error:.5f} | '
                         f'{row.min_time:.1f}–{row.max_time:.1f} |')
    if len(extensions):
        best_extension = extensions.loc[extensions.relative_error.idxmin()]
        lines.extend(['', '## Rank follow-up', '',
                      f'{len(extensions)}/{len(EXTENSION)} settings at K=48 and K=64 '
                      'have finished. In the first 11 matched comparisons at the boundary '
                      'of the base grid, K=32 improved on K=16 both at exit and at the best '
                      'checkpoint within the CD time budget. The follow-up uses dense '
                      'matrices, three batch sizes, and tolerances 0.01 and 0.001.',
                      '', f'The lowest follow-up error was {best_extension.relative_error:.5f} '
                      f'with K={best_extension.k}, batch size {best_extension.batch_size}, and '
                      f'tolerance {best_extension.stop}. It took {best_extension.optimizer_seconds:.1f} s '
                      f'and its flux RMSE was {best_extension.flux_rmse:.5f}.',
                      '', '| Components | Completed runs | Best exit error | Best error within CD time |',
                      '|---:|---:|---:|---:|'])
        for k in (48, 64):
            runs = extensions[extensions.k == k]
            eligible = trace[(trace['mode'] == 'extension') & (trace.k == k)]
            if len(cd):
                eligible = eligible[eligible.optimizer_seconds <= cd.iloc[0].optimizer_seconds]
            else:
                eligible = eligible.iloc[:0]
            at_exit = f'{runs.relative_error.min():.5f}' if len(runs) else '—'
            within = f'{eligible.relative_error.min():.5f}' if len(eligible) else '—'
            lines.append(f'| {k} | {len(runs)} | {at_exit} | {within} |')
    lines.extend(['', '## Artifacts', '', '- [Validation trajectory](trajectory.png)',
                  '- [Run endpoints](endpoints.csv)', '- [Checkpoint metrics](checkpoints.csv)',
                  '- [Per-spectrum metrics](validation_spectra.csv)'])
    if len(base):
        lines.extend(['- [Validation error by setting](relative_error.png)',
                      '- [Optimizer time by setting](optimizer_seconds.png)'])
    if len(extensions):
        lines.append('- [Dense rank follow-up](rank_extension.png)')
    (destination / 'README.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--pick-repeats', action='store_true')
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    endpoints, trace, spectra = collect(args.root)
    for name, table in [('endpoints', endpoints), ('checkpoints', trace), ('validation_spectra', spectra)]:
        table.to_csv(args.destination / f'{name}.csv', index=False)
    trajectory(trace, args.destination)
    base = endpoints[endpoints['mode'] == 'base']
    if len(base):
        heatmaps(base, 'relative_error', 'Relative validation error', args.destination)
        heatmaps(base, 'optimizer_seconds', 'Optimizer wall time (s)', args.destination, log=True)
    if (trace['mode'] == 'extension').any():
        rank_extension(trace, args.destination)
    write_report(endpoints, trace, spectra, args.root, args.destination)
    if args.pick_repeats:
        pick_repeats(base, args.root)


if __name__ == '__main__':
    main()
