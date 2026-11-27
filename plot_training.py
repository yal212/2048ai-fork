"""
Plot learning curves from one or more training runs.

Reads training_data/<experiment>/generation_performence_metrics.csv and draws
three small panels that share the generation axis: best fitness, population
mean fitness, and the best agent's mean game score. Each run is one line.

Examples:
    python plot_training.py training_data/<exp> --out curve.png
    python plot_training.py runA runB runC --labels "σ 0.2" "σ 0.02" "small, σ 0.02" --out ablation.png
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use('Agg')  # write files only; no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

METRICS_FILE = 'generation_performence_metrics.csv'  # (sic) name used by utils.py

# Categorical slots 1-3 of the validated reference palette, always in this order
SERIES_COLORS = ['#257de0', '#f47230', '#00b894']
TEXT = '#191919'
TEXT_SECONDARY = '#666666'
GRID = '#e6e6e6'

PANELS = [
    ('best_fitness', 'Best fitness'),
    ('avg_fitness', 'Population mean fitness'),
    ('best_score', "Best agent's mean score"),
]


def read_metrics(path):
    if os.path.isdir(path):
        path = os.path.join(path, METRICS_FILE)
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return {key: [float(row[key]) for row in rows] for key in rows[0]}


def plot(runs, labels, out_path, title=None):
    if len(runs) > len(SERIES_COLORS):
        raise SystemExit(f'At most {len(SERIES_COLORS)} runs per chart; split them into several charts.')

    fig, axes = plt.subplots(1, len(PANELS), figsize=(12, 3.6), dpi=144, sharex=True)
    for ax, (key, panel_title) in zip(axes, PANELS):
        ends = []
        for metrics, label, color in zip(runs, labels, SERIES_COLORS):
            x, y = metrics['generation'], metrics[key]
            ax.plot(x, y, color=color, linewidth=1.2, label=label)
            ends.append((y[-1], x[-1], label.split()[0]))
        ax.set_title(panel_title, loc='left', fontsize=10, color=TEXT)
        ax.set_xlabel('Generation', fontsize=8.5, color=TEXT_SECONDARY)
        ax.set_ylim(bottom=0)
        if len(runs) > 1:
            # Short direct label (first word) at each line's end, nudged apart when close
            y_min, y_max = ax.get_ylim()
            previous = None
            for y_end, x_end, short in sorted(ends):
                label_y = y_end if previous is None else max(y_end, previous + 0.06 * (y_max - y_min))
                ax.annotate(short, (x_end, label_y), xytext=(4, 0), textcoords='offset points',
                            va='center', fontsize=7.5, color=TEXT_SECONDARY)
                previous = label_y
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
        ax.grid(axis='y', color=GRID, linewidth=0.6)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        last = max(metrics['generation'][-1] for metrics in runs)
        first = min(metrics['generation'][0] for metrics in runs)
        # Space to the right of the last generation for the end-of-line labels
        ax.set_xlim(first, last + (0.1 if len(runs) > 1 else 0.02) * max(last - first, 1))
        ticks = MaxNLocator(integer=True, steps=[1, 2, 5, 10]).tick_values(first, last)
        ax.set_xticks([t for t in ticks if first <= t <= last])

    if len(runs) > 1:
        fig.legend(labels=labels, loc='upper right', ncol=len(runs), frameon=False,
                   fontsize=8.5, labelcolor=TEXT)
    if title:
        fig.suptitle(title, x=0.01, ha='left', fontsize=11.5, color=TEXT)
    fig.tight_layout(rect=(0, 0, 0.97, 0.93 if (title or len(runs) > 1) else 1))
    fig.savefig(out_path, facecolor='white')
    print(f'Wrote {out_path}')


def main():
    parser = argparse.ArgumentParser(description='Plot learning curves from training runs')
    parser.add_argument('runs', nargs='+', help='Experiment folders or metrics CSV files')
    parser.add_argument('--labels', nargs='+', help='One label per run (default: folder names)')
    parser.add_argument('--title', help='Chart title')
    parser.add_argument('--out', default='learning_curve.png', help='Output PNG path')
    args = parser.parse_args()

    labels = args.labels or [os.path.basename(os.path.normpath(run)) for run in args.runs]
    if len(labels) != len(args.runs):
        parser.error('Give exactly one label per run')
    plot([read_metrics(run) for run in args.runs], labels, args.out, args.title)


if __name__ == '__main__':
    main()
