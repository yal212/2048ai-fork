"""
Benchmark every saved checkpoint of one or more runs on the same seeded games,
and plot mean score against generation, with the simple baselines as reference lines.

Training fitness is measured on a few random games per network, so it is noisy.
This gives a cleaner learning curve: each checkpoint (the best network of that
generation) plays the same N seeded games, picking the most likely legal move.

Run from the project folder:
    python experiments/benchmark_checkpoints.py \\
        --run e2=training_data/e2_... --run e3=training_data/e3_... \\
        --run e4=training_data/e4_...:small.py \\
        --baselines experiments/results/e1_baselines.json \\
        --games 100 --csv experiments/results/checkpoints.csv --out experiments/results/checkpoints.png
"""

import argparse
import copy
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

import benchmark  # noqa: E402
from config import MODEL_CONFIG, load_config  # noqa: E402

DEFAULT_MODEL = copy.deepcopy(MODEL_CONFIG)  # snapshot: MODEL_CONFIG is changed in place below

SERIES_COLORS = ['#257de0', '#f47230', '#00b894']  # categorical slots 1-3, fixed order
TEXT, TEXT_SECONDARY, GRID, REFERENCE = '#191919', '#666666', '#e6e6e6', '#9c9c9c'


def parse_run(spec):
    """'label=folder' or 'label=folder:model_config.py'."""
    label, rest = spec.split('=', 1)
    folder, _, model_config = rest.partition(':')
    return label, folder, model_config or None


def benchmark_run(label, folder, model_config, games):
    MODEL_CONFIG.clear()
    MODEL_CONFIG.update(DEFAULT_MODEL)
    if model_config:
        load_config(model_config, 'model', MODEL_CONFIG, verbose=False)
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, 'generation_*_model.pkl'))):
        generation = int(re.search(r'generation_(\d+)_model', path).group(1))
        policy = benchmark.make_model_policy(path, sample=False)
        results = [benchmark.play_game(policy, seed, 10_000) for seed in range(games)]
        summary = benchmark.summarize(label, results, 0.0)
        rows.append({'run': label, 'generation': generation,
                     'mean_score': round(summary['mean_score'], 1),
                     'sem_score': round(summary['sem_score'], 1),
                     'median_score': summary['median_score'],
                     'mean_moves': round(summary['mean_moves'], 1),
                     'reached_256': summary['reached_256'],
                     'reached_512': summary['reached_512']})
        print(f"{label} generation {generation:4d}: mean score {summary['mean_score']:7.1f} "
              f"(± {summary['sem_score']:.0f}), reached 256 in {100 * summary['reached_256']:.0f}%")
    return rows


def plot(rows, labels, baselines, games, out_path):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=144)
    last_generation = max(r['generation'] for r in rows)

    for name, value in baselines.items():
        # Reference line stops at the last generation; its label sits in the space to the right
        ax.hlines(value, 0, last_generation, color=REFERENCE, linewidth=0.8,
                  linestyle=(0, (4, 3)), zorder=1)

    for label, color in zip(labels, SERIES_COLORS):
        run_rows = [r for r in rows if r['run'] == label]
        x = [r['generation'] for r in run_rows]
        y = [r['mean_score'] for r in run_rows]
        sem = [r['sem_score'] for r in run_rows]
        ax.fill_between(x, [a - b for a, b in zip(y, sem)], [a + b for a, b in zip(y, sem)],
                        color=color, alpha=0.12, linewidth=0, zorder=2)
        ax.plot(x, y, color=color, linewidth=1.2, marker='o', markersize=4,
                markeredgecolor='white', markeredgewidth=1, label=label, zorder=3)
        if len(labels) > 1:  # short direct label (first word) left of the first point
            ax.annotate(label.split()[0], (x[0], y[0]), xytext=(-7, 0), textcoords='offset points',
                        ha='right', va='center', fontsize=7.5, color=TEXT_SECONDARY)

    ax.set_title(f'Checkpoint score on {games} fixed seeded games (mean ± standard error)',
                 loc='left', fontsize=10, color=TEXT)
    ax.set_xlabel('Generation', fontsize=8.5, color=TEXT_SECONDARY)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, last_generation * 1.2)

    # Reference-line labels, nudged apart when two baselines are close
    y_min, y_max = ax.get_ylim()
    min_gap = 0.05 * (y_max - y_min)
    previous = None
    for name, value in sorted(baselines.items(), key=lambda item: item[1]):
        label_y = value if previous is None else max(value, previous + min_gap)
        ax.annotate(f'{name} {value:,.0f}', (last_generation, label_y), xytext=(6, 0),
                    textcoords='offset points', va='center', fontsize=7.5, color=TEXT_SECONDARY)
        previous = label_y
    ticks = MaxNLocator(integer=True, steps=[1, 2, 5, 10]).tick_values(0, last_generation)
    ax.set_xticks([t for t in ticks if 0 <= t <= last_generation])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    if len(labels) > 1:
        ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc='upper left',
                  bbox_to_anchor=(0, -0.14), ncol=len(labels))
    fig.tight_layout()
    fig.savefig(out_path, facecolor='white')
    print(f'Wrote {out_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--run', action='append', required=True,
                        help="label=folder or label=folder:model_config.py (repeat, at most 3)")
    parser.add_argument('--baselines', help='JSON from benchmark.py, drawn as reference lines')
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--from-csv', action='store_true',
                        help='Only redraw the chart from an existing --csv (no games are played)')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    runs = [parse_run(spec) for spec in args.run]
    if len(runs) > len(SERIES_COLORS):
        parser.error(f'At most {len(SERIES_COLORS)} runs per chart')

    if args.from_csv:
        with open(args.csv, newline='') as f:
            rows = [{**r, 'generation': int(r['generation']), 'mean_score': float(r['mean_score']),
                     'sem_score': float(r['sem_score'])} for r in csv.DictReader(f)]
    else:
        rows = []
        for label, folder, model_config in runs:
            rows += benchmark_run(label, folder, model_config, args.games)
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'Wrote {args.csv}')

    baselines = {}
    if args.baselines:
        # Same seeds as the checkpoints: the first --games games of each baseline
        with open(args.baselines) as f:
            per_game = json.load(f)['games']
        for policy, results in per_game.items():
            scores = [g['score'] for g in results if g['seed'] < args.games]
            baselines[policy] = sum(scores) / len(scores)
    plot(rows, [label for label, _, _ in runs], baselines, args.games, args.out)


if __name__ == '__main__':
    main()
