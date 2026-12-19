"""Evaluate the existing equal-weight model-level fusion on shared A2 splits.
CV requires each member's five original fold-specific checkpoints, NOT final models.
"""
import argparse
import gc
from pathlib import Path

import numpy as np
import keras

from config import MODELS_DIR
from src.classification_preprocessing import preprocess_assignment_2
from src.fusion import FUSION_MODELS
from src.feature_fusion import DATA, OUT, load_splits, metrics, save_csv

MEMBERS = tuple(FUSION_MODELS)


def scores_for(member, path, rows, batch=8):
    print(f'Loading {member}: {path}', flush=True)
    model = keras.models.load_model(path, compile=False)
    chunks = []
    for i in range(0, len(rows), batch):
        x = np.concatenate([preprocess_assignment_2(DATA / r['key'], member) for r in rows[i:i+batch]], axis=0)
        p = np.asarray(model(x, training=False))
        if p.shape == (len(x), 1):
            p = p[:, 0]
        elif p.shape == (len(x), 2):
            p = p[:, 1]
        else:
            raise ValueError(f'Unexpected prediction shape: {p.shape}')
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f'Invalid class probabilities: {member}')
        chunks.append(p)
    del model
    keras.backend.clear_session()
    gc.collect()
    return np.concatenate(chunks)


def evaluate(rows, paths):
    y = np.array([r['label'] for r in rows])
    p = {m: scores_for(m, paths[m], rows) for m in MEMBERS}
    p['Model-Level Fusion'] = np.mean(np.stack([p[m] for m in MEMBERS]), axis=0)
    results = [dict(model=m, **metrics(y, (s >= .5).astype(int))) for m,s in p.items()]
    return results, p


def cv(dev, indices):
    root = Path(MODELS_DIR) / 'fusion_cv'
    filename_patterns = {
        'ayah': 'densenet121_fold{i}.keras',
        'layan': 'fold_{i}.keras',
        'retaj': 'T3_2_fold{i}_finetune.keras',
        'shada': 'fold_{i}.keras',
    }
    paths = {
        i: {m: root / m / filename_patterns[m].format(i=i) for m in MEMBERS}
        for i in range(1, 6)
    }
    missing = [str(p) for group in paths.values() for p in group.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('Original fold-trained checkpoints required; do not substitute final models:\n' + '\n'.join(missing))
    all_results = []
    for i, (_, b) in enumerate(indices, 1):
        results, _ = evaluate([dev[j] for j in b], paths[i])
        all_results.extend([dict(fold=i, **r) for r in results])
    save_csv(OUT / 'model_cv_folds.csv', all_results)
    summary = []
    for m in (*MEMBERS, 'Model-Level Fusion'):
        rows = [r for r in all_results if r['model'] == m]
        for k in ('accuracy','precision','recall','f1'):
            v = [r[k] for r in rows]
            summary.append(dict(model=m, metric=k, mean=float(np.mean(v)), std=float(np.std(v, ddof=1))))
    save_csv(OUT / 'model_cv_summary.csv', summary)
    best = max((r for r in summary if r['metric']=='accuracy' and r['model'] in MEMBERS), key=lambda r:r['mean'])
    print('Best of four fusion candidates by CV mean accuracy:', best['model'], flush=True)
    print('Compare with any other stronger single model using the same shared CV/test protocol.')


def test(rows):
    paths = {m: Path(MODELS_DIR) / m / 'assignment_2' / filename for m,filename in FUSION_MODELS.items()}
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(p)
    results, p = evaluate(rows, paths)
    save_csv(OUT / 'model_test_metrics.csv', results)
    save_csv(OUT / 'model_test_predictions.csv', [dict(filepath=r['key'], label=r['label'], **{m:float(v[i]) for m,v in p.items()}) for i,r in enumerate(rows)])
    for r in results:
        print(r, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('cv','test'), required=True)
    args = parser.parse_args()
    dev, held_out, indices = load_splits()
    if args.stage == 'cv':
        cv(dev, indices)
    else:
        test(held_out)
