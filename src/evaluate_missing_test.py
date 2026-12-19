"""Evaluate remaining saved A2 classification checkpoints on the original held-out test set.
No training, model selection, calibration, or change to fusion results.
Run from project root: python -m src.evaluate_missing_test --member shada
"""
import argparse
import csv
import gc
from pathlib import Path
import numpy as np
import keras
from sklearn.metrics import confusion_matrix
from config import BASE_DIR
from src.classification import model_path
from src.classification_preprocessing import preprocess_assignment_2
from src.feature_fusion import DATA, load_splits, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--member', choices=['shada','ayah','layan','retaj'])
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive')
    path = Path(BASE_DIR) / 'results' / 'about_model_results.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        rows = list(reader)
    pending = [r for r in rows if r['status']=='Test metrics pending' and r['task']=='Classification' and r['assignment']=='2' and (args.member is None or r['member'].lower()==args.member)]
    if not pending:
        print('No pending test results for selection.'); return
    _, test, _ = load_splits()
    y = np.array([r['label'] for r in test])
    for r in pending:
        m, filename = r['member'].lower(), r['model']
        print(f'Evaluating {m}: {filename}', flush=True)
        model = None
        try:
            model = keras.models.load_model(model_path(m, 2, filename), compile=False)
            predictions = []
            for i in range(0,len(test),args.batch):
                batch = test[i:i+args.batch]
                x = np.concatenate([preprocess_assignment_2(DATA / item['key'],m) for item in batch])
                p = np.asarray(model(x,training=False))
                if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
                    raise ValueError('Invalid probability output')
                if p.shape == (len(batch),1):
                    predictions.extend((p[:,0]>=.5).astype(int))
                elif p.shape == (len(batch),2):
                    predictions.extend(np.argmax(p,axis=1))
                else:
                    raise ValueError(f'Unexpected output shape: {p.shape}')
                if (i//args.batch+1)%10==0 or i+len(batch)==len(test):
                    print(f'  {i+len(batch)}/{len(test)} images',flush=True)
            pred = np.asarray(predictions, dtype=int)
            result = metrics(y, pred)
            # Preserve evidence for the final report without a second test run.
            evidence = path.parent / 'missing_test' / m
            evidence.mkdir(parents=True, exist_ok=True)
            stem = Path(filename).stem
            with (evidence / f'{stem}_predictions.csv').open('w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['filepath', 'true_label', 'predicted_label'])
                writer.writerows((item['key'], int(actual), int(predicted)) for item, actual, predicted in zip(test, y, pred))
            cm = confusion_matrix(y, pred, labels=[0, 1])
            with (evidence / f'{stem}_confusion_matrix.csv').open('w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['actual / predicted', 'No Tumor (0)', 'Tumor (1)'])
                writer.writerow(['No Tumor (0)', *cm[0]])
                writer.writerow(['Tumor (1)', *cm[1]])
            for k in ('accuracy','precision','recall','f1'):
                r[k]=float(result[k])
            r.update(status='Integrated checkpoint test',test_images=len(test),source='Shared A2 held-out test; src.evaluate_missing_test',notes='Tumor-positive metrics; original saved checkpoint, no retraining.')
            tmp=path.with_suffix('.tmp')
            with tmp.open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
            tmp.replace(path)
            print({k:r[k] for k in ('accuracy','precision','recall','f1')},flush=True)
        finally:
            del model
            keras.backend.clear_session()
            gc.collect()
    print('Saved:',path)

if __name__=='__main__':
    main()
