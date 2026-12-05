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

from runs.nmf_grid import BASE, BATCHES, FORMATS, KS, STOPS, write_json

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
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True, sharey=True, layout='constrained')
    for ax, fmt in zip(axes, FORMATS):
        subset = base[base['format'] == fmt]
        for _, run in subset.groupby('task'):
            stop = STOPS.index(run.stop.iloc[0])
            highlight = (run.k.iloc[0], run.batch_size.iloc[0]) == (16, 256)
            ax.plot(run.optimizer_seconds, run.relative_error, marker='.', color=COLORS[stop],
                    alpha=0.98 if highlight or len(subset.task.unique()) <= 4 else 0.22,
                    linewidth=1.8 if highlight else 0.9)
        for stop, label, color in zip(STOPS, LABELS, COLORS):
            if stop in subset.stop.values:
                ax.plot([], [], color=color, label=label)
        if not trace[trace['mode'] == 'cd'].empty:
            cd = trace[trace['mode'] == 'cd']
            ax.scatter(cd.optimizer_seconds, cd.relative_error, marker='D', color='black',
                       label='CD reference', zorder=5)
        if len(subset) or len(ax.collections):
            ax.legend(fontsize=8)
        ax.set(title=f'{fmt.capitalize()} · {subset.task.nunique()} runs',
               xlabel='Optimizer wall time (s)', xscale='log')
        ax.grid(alpha=0.2)
    axes[0].set_ylabel('Relative validation optical-depth error')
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


def pick_repeats(base, root):
    if len(base) != len(BASE):
        raise SystemExit(f'Replicate selection requires {len(BASE)} base results, found {len(base)}')
    fast = base.sort_values(['optimizer_seconds', 'relative_error', 'task'])
    best = base.sort_values(['relative_error', 'optimizer_seconds', 'task'])
    picks = list(dict.fromkeys([int(fast.task.iloc[0]), int(best.task.iloc[0])]))
    for k in KS:
        for fmt in FORMATS:
            candidate = best[(best.k == k) & (best['format'] == fmt) & ~best.task.isin(picks)]
            picks.append(int(candidate.task.iloc[0]))
    for task in fast.task:
        if len(picks) == 8:
            break
        if task not in picks:
            picks.append(int(task))
    write_json(root / 'repeat_selection.json', picks)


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
    if args.pick_repeats:
        pick_repeats(base, args.root)


if __name__ == '__main__':
    main()
