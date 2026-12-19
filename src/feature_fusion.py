"""A3: HOG + frozen EfficientNetB0 embeddings, with shared 5-fold CV.
Run from the project root: python -m src.feature_fusion --train
Educational use only; not for medical diagnosis.
"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path, PurePosixPath
from time import perf_counter

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import A2_CLASSIFICATION, MODELS_DIR, BASE_DIR

DATA = Path(A2_CLASSIFICATION)
OUT = Path(BASE_DIR) / 'results' / 'fusion'
ARTIFACT = Path(MODELS_DIR) / 'fusion' / 'feature_fusion.joblib'


def read_rows(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        # Replace the Colab prefix without changing split membership.
        parts = PurePosixPath(row['filepath'].replace('\\', '/')).parts
        folder, filename = parts[-2:]
        label = int(row['label'])
        if (folder, label) not in [('no', 0), ('yes', 1)]:
            raise ValueError(f'Unexpected label/path: {row}')
        row['key'] = f'{folder}/{filename}'
        row['label'] = label
        if not (DATA / row['key']).is_file():
            raise FileNotFoundError(DATA / row['key'])
    return rows


def load_splits():
    train, val, test = [read_rows(f'{s}_split.csv') for s in ('train', 'val', 'test')]
    if [len(s) for s in (train, val, test)] != [2100, 450, 450]:
        raise ValueError('Unexpected shared split counts.')
    keys = [set(r['key'] for r in s) for s in (train, val, test)]
    if any(len(k) != len(s) for k, s in zip(keys, (train, val, test))):
        raise ValueError('Duplicate paths inside split.')
    if any(keys[i] & keys[j] for i, j in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError('Split overlap detected.')
    dev = train + val
    labels = {r['key']: r['label'] for r in dev}
    folds = read_rows('stratified_5fold_splits.csv')
    if len(folds) != 12750 or {r['fold'] for r in folds} != set('12345'):
        raise ValueError('Unexpected shared fold counts.')
    index = {r['key']: i for i, r in enumerate(dev)}
    indices = []
    all_valid = []
    for fold in range(1, 6):
        current = [r for r in folds if int(r['fold']) == fold]
        a = [r for r in current if r['split'] == 'train']
        b = [r for r in current if r['split'] == 'val']
        ka, kb = [{r['key'] for r in group} for group in (a, b)]
        if len(current) != 2550 or len(a) != len(ka) or len(b) != len(kb) or len(ka) != 2040 or len(kb) != 510 or ka & kb or ka | kb != set(index):
            raise ValueError(f'Invalid shared fold {fold}.')
        if any(labels[r['key']] != r['label'] for r in current):
            raise ValueError(f'Label mismatch in fold {fold}.')
        indices.append((np.array([index[r['key']] for r in a]), np.array([index[r['key']] for r in b])))
        all_valid.extend(kb)
    if len(all_valid) != len(set(all_valid)) or set(all_valid) != set(index):
        raise ValueError('Each development image must be validated exactly once.')
    return dev, test, indices


@lru_cache(maxsize=1)
def extractor():
    import keras
    # Fresh ImageNet weights: independent of all MRI train/validation/test splits.
    base = keras.applications.EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3),
        pooling='avg',
    )
    base.trainable = False
    return base


def features(images):
    from src.classification_preprocessing import preprocess_assignment_1, preprocess_assignment_2
    from src.feature_extraction import shada_hog
    h = np.stack([shada_hog(preprocess_assignment_1(im, 'shada')) for im in images])
    x = np.concatenate([preprocess_assignment_2(im, 'shada') for im in images], axis=0)
    d = np.asarray(extractor()(x, training=False), dtype=np.float32)
    if h.shape != (len(images), 26244) or d.shape != (len(images), 1280):
        raise ValueError(f'Unexpected HOG/deep shapes: {h.shape}, {d.shape}')
    v = np.concatenate((h, d), axis=1).astype(np.float32, copy=False)
    if not np.isfinite(v).all():
        raise ValueError('Non-finite fused features.')
    return v


def extract_rows(rows, batch=8):
    x = np.empty((len(rows), 27524), dtype=np.float32)
    for i in range(0, len(rows), batch):
        x[i:i+batch] = features([DATA / r['key'] for r in rows[i:i+batch]])
        if (i // batch) % 25 == 0 or i + batch >= len(rows):
            print(f'Features: {min(i+batch, len(rows))}/{len(rows)}', flush=True)
    return x


def new_classifier():
    # Fit scaling ONLY on each training fold. Logistic regression gives probabilities
    # directly, avoiding a separate SVM calibration procedure.
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver='liblinear', max_iter=1000, random_state=42))


def metrics(y, pred):
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0))


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def train():
    dev, test, folds = load_splits()
    print('Shared splits verified: 2100 train, 450 validation, 450 test; 5 folds.', flush=True)
    print('Extracting HOG + frozen ImageNet EfficientNetB0 features...', flush=True)
    x = extract_rows(dev)
    y = np.array([r['label'] for r in dev])
    scores = []
    for i, (a, b) in enumerate(folds, 1):
        clf = new_classifier().fit(x[a], y[a])
        score = {'fold': i, **metrics(y[b], clf.predict(x[b]))}
        scores.append(score); print(score, flush=True)
        del clf
    save_csv(OUT / 'feature_cv_folds.csv', scores)
    summary = [{'metric': k, 'mean': float(np.mean([r[k] for r in scores])), 'std': float(np.std([r[k] for r in scores], ddof=1))} for k in ('accuracy','precision','recall','f1')]
    save_csv(OUT / 'feature_cv_summary.csv', summary)
    print('CV summary:', summary, flush=True)
    # Same final-training protocol as original A2: train+val, test held out.
    clf = new_classifier().fit(x, y)
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, ARTIFACT)
    del x, y
    xt = extract_rows(test)
    yt = np.array([r['label'] for r in test])
    prob = clf.predict_proba(xt)[:, list(clf.classes_).index(1)]
    pred = (prob >= .5).astype(int)
    result = metrics(yt, pred)
    save_csv(OUT / 'feature_test_metrics.csv', [result])
    save_csv(OUT / 'feature_test_predictions.csv', [dict(filepath=r['key'], label=r['label'], tumor_probability=float(p), prediction=int(c)) for r,p,c in zip(test,prob,pred)])
    print('Test metrics:', result, flush=True)
    print('Test confusion matrix:\n', confusion_matrix(yt, pred, labels=[0,1]))
    print('Saved:', ARTIFACT, flush=True)


@lru_cache(maxsize=1)
def classifier():
    return joblib.load(ARTIFACT)


def predict_feature_fusion(image):
    start = perf_counter()
    clf = classifier()
    p = float(clf.predict_proba(features([image]))[0, list(clf.classes_).index(1)])
    c = int(p >= .5)
    return dict(method='HOG + frozen EfficientNetB0 + Logistic Regression', status='ok', class_id=c, class_name='Tumor' if c else 'No Tumor', tumor_probability=p, confidence=p if c else 1-p, inference_time_ms=round((perf_counter()-start)*1000,2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train', action='store_true')
    group.add_argument('--image', type=Path)
    args = parser.parse_args()
    if args.train:
        train()
    else:
        print(predict_feature_fusion(args.image))
