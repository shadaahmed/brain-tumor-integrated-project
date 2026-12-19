"""A3: compare the two fusion methods with the best shared A2 classifier and all four fusion candidates.
Run from the project root: python -m src.compare_fusion
Reads existing evaluation CSVs; does not load models or retrain anything.
"""
import csv
import math
from pathlib import Path

METRICS = ('accuracy', 'precision', 'recall', 'f1')
LABELS = ('Accuracy', 'Precision', 'Recall', 'F1-score')
MEMBERS = ('ayah', 'layan', 'retaj', 'shada')
RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'fusion'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def number(value, field):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Invalid {field}: {value}')
    return value


def cv_values(rows):
    if len(rows) != 4 or {r['metric'] for r in rows} != set(METRICS):
        raise ValueError('Expected one CV summary row for each of the four metrics.')
    return {r['metric']: (number(r['mean'], 'CV mean'), number(r['std'], 'CV std'))
            for r in rows}


def test_values(rows):
    if len(rows) != 1:
        raise ValueError('Expected one test metrics row per method.')
    return {k: number(rows[0][k], k) for k in METRICS}


def compare(directory=RESULTS):
    directory = Path(directory)
    cv = read_rows(directory / 'model_cv_summary.csv')
    test = read_rows(directory / 'model_test_metrics.csv')
    individual_cv = {m: cv_values([r for r in cv if r['model'] == m]) for m in MEMBERS}
    # Select the reference using CV, not the held-out test set.
    best = max(MEMBERS, key=lambda m: individual_cv[m]['accuracy'][0])
    methods = [
        ('Feature-Level Fusion',
         cv_values(read_rows(directory / 'feature_cv_summary.csv')),
         test_values(read_rows(directory / 'feature_test_metrics.csv'))),
        ('Model-Level Fusion',
         cv_values([r for r in cv if r['model'] == 'Model-Level Fusion']),
         test_values([r for r in test if r['model'] == 'Model-Level Fusion'])),
        (f'{best.title()} (best of four)', individual_cv[best],
         test_values([r for r in test if r['model'] == best])),
    ]
    full_methods = [
        (f'{m.title()} (best of four)' if m == best else m.title(), individual_cv[m],
         test_values([r for r in test if r['model'] == m]))
        for m in MEMBERS
    ] + methods[:2]
    output = directory / 'comparison'
    output.mkdir(parents=True, exist_ok=True)
    columns = ['Method'] + [f'CV {m} (Mean +/- SD)' for m in LABELS] + [f'Test {m}' for m in LABELS]
    for suffix, group in (('', methods), ('_all_models', full_methods)):
        with (output / f'fusion_comparison{suffix}.csv').open('w', encoding='utf-8-sig', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            for name, cv_metrics, test_metrics in group:
                writer.writerow([name] + [f'{cv_metrics[k][0]:.2%} +/- {cv_metrics[k][1]:.2%}' for k in METRICS]
                                + [f'{test_metrics[k]:.2%}' for k in METRICS])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    colors = ('#0072B2', '#009E73', '#D55E00')
    x = np.arange(len(METRICS))
    width = 0.24
    for stage in ('cv', 'test'):
        fig, ax = plt.subplots(figsize=(10, 5.4), layout='constrained')
        for i, (name, cv_metrics, test_metrics) in enumerate(methods):
            means = np.array([100 * (cv_metrics[k][0] if stage == 'cv' else test_metrics[k]) for k in METRICS])
            stds = np.array([100 * cv_metrics[k][1] for k in METRICS]) if stage == 'cv' else np.zeros(4)
            pos = x + (i - 1) * width
            ax.bar(pos, means, width=width * .94, color=colors[i], label=name,
                   yerr=stds if stage == 'cv' else None, capsize=3 if stage == 'cv' else 0,
                   error_kw={'elinewidth': .9, 'capthick': .9})
            for px, value, sd in zip(pos, means, stds):
                ax.text(px, value + sd + .65, f'{value:.2f}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(x, LABELS)
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel('Score (%)')
        ax.set_title('Shared 5-fold cross-validation (mean ± SD)' if stage == 'cv' else 'Held-out test set (450 images)', pad=12)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='lower center', bbox_to_anchor=(.5, -.20), ncol=3, frameon=False, fontsize=9)
        fig.savefig(output / f'fusion_{stage}_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    # Full comparison: four individual classifiers plus the two fusion methods.
    # Horizontal dot plots make small differences and CV uncertainty visible.
    for stage in ('cv', 'test'):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained', sharey=True)
        ys = np.arange(len(full_methods))
        colors_full = ['#D55E00' if '(best of four)' in name else
                       '#009E73' if 'Fusion' in name else '#789bbd'
                       for name, _, _ in full_methods]
        for k, label, ax in zip(METRICS, LABELS, axes.flat):
            values = [100 * (cv[k][0] if stage == 'cv' else test[k]) for _, cv, test in full_methods]
            errors = [100 * cv[k][1] if stage == 'cv' else 0 for _, cv, _ in full_methods]
            low = min(v - e for v, e in zip(values, errors))
            high = max(v + e for v, e in zip(values, errors))
            left = max(0, math.floor(low - 1))
            right = max(101, math.ceil(high + 1)) + 3
            for y, value, error, color in zip(ys, values, errors, colors_full):
                ax.errorbar(value, y, xerr=error if stage == 'cv' else None,
                            fmt='o', color=color, capsize=3, markersize=6)
                ax.text(value + error + .22, y, f'{value:.2f}%', va='center', fontsize=8)
            ax.set_xlim(left, right)
            ax.set_yticks(ys, [name for name, _, _ in full_methods])
            ax.set_title(label)
            ax.set_xlabel('Score (%) — zoomed scale')
            ax.grid(axis='x', alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0, 0].invert_yaxis()
        fig.suptitle('All four shared A2 classifiers and both fusion methods\n' +
                     ('5-fold CV (mean ± SD)' if stage == 'cv' else 'Held-out test set (450 images)'), fontsize=13)
        fig.savefig(output / f'fusion_{stage}_comparison_all_models.png', dpi=300,
                    bbox_inches='tight', facecolor='white')
        plt.close(fig)

    print(f'Best single model among the four shared A2 candidates (by CV accuracy): {best}')
    for name, cv_metrics, test_metrics in full_methods:
        print(f'{name}: CV accuracy {cv_metrics["accuracy"][0]:.2%} +/- {cv_metrics["accuracy"][1]:.2%}; '
              f'Test accuracy {test_metrics["accuracy"]:.2%}')
    print(f'Saved comparison files: {output}')
    print('If another single model has stronger results under the same CV/test protocol, update the reference before final reporting.')


if __name__ == '__main__':
    compare()
