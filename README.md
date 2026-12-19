# Brain Tumor Analysis Using Computer Vision
CPCS432 — Artificial Intelligence II

**Educational use only. Not for medical diagnosis or clinical decision-making.**

## 1. Project overview
The project integrates four members' MRI analysis models into one modular Python pipeline and a Streamlit application:

- Classification: 45 saved models (32 Assignment 1 classical/CNN models and 13 Assignment 2 transfer-learning models).
- Detection: SSD300, Faster R-CNN, RetinaNet and YOLOv8n.
- Segmentation: YOLOv8n-seg, FCN-ResNet50, DeepLabV3+ and U-Net.
- Feature-level fusion: 26,244 HOG features concatenated with 1,280 frozen ImageNet EfficientNetB0 features, standardized and classified using logistic regression.
- Model-level fusion: equal-weight averaging of the four improved Assignment 2 classifiers' tumor probabilities.

Inference uses the saved weights and fitted preprocessing components. No retraining is needed to run the application.

## 2. Project layout

```text
brain-tumor-integrated-project/
  app.py                         Streamlit application
  main.py                        Command-line entry point
  config.py                      Paths, labels and settings
  requirements.txt               Full dependency list
  requirements-web.txt           Web dependency list
  requirements-tested.txt        Snapshot of tested environment
  src/
    pipeline.py                  Unified analyze() function and CLI
    classification.py            Classification inference
    classification_preprocessing.py
    feature_extraction.py
    detection.py                 Detection inference
    detection_preprocessing.py
    segmentation.py              Segmentation inference
    segmentation_preprocessing.py
    feature_fusion.py            Feature-level fusion
    fusion.py                    Model-level fusion
    evaluate_model_fusion.py     Shared-fold and test evaluation
    evaluate_missing_test.py    Held-out evaluation of saved A2 checkpoints
    compare_fusion.py            Comparison tables and figures
    web_support.py               Upload validation and model serving
  models/                        Saved weights, scalers and vocabularies
  dataset/                       Original datasets and split files
  results/                       Evaluation and inference outputs
    about_model_results.csv      Test metrics for all 53 individual models
    fusion/                     Fusion evaluation and comparison outputs
    missing_test/               Predictions and confusion matrices for added A2 evaluations
  about_model_results_template.csv
```

Keep the original directory structure, saved model files, scalers, SIFT vocabulary and split CSVs intact. Run the commands from the project root.

## 3. Environment setup (Windows / PowerShell)

Python 3.12 is used. The existing working environment uses TensorFlow 2.20.0 and Keras 3.15.1. If `.venv312` is already set up, activate it and check dependencies; do not reinstall or upgrade working packages unnecessarily.

```powershell
.\.venv312\Scripts\Activate.ps1
python -m pip check
```

For a fresh CPU environment, install Python 3.12, then run:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
```

If PowerShell blocks activation, allow it for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv312\Scripts\Activate.ps1
```

The fresh-install commands are setup instructions, not a separately verified clean-environment reproduction. For reproducibility, capture the exact versions from the working environment with:

```powershell
python -m pip freeze | Set-Content -Encoding ascii requirements-tested.txt
```

Keep this snapshot with the project. CPU PyTorch wheels may require the PyTorch CPU index when recreating that environment. Some torchvision backbone builders and the frozen EfficientNetB0 extractor may download pretrained weights on the first run if they are not already cached.

### Compatibility note
Some Assignment 1 scikit-learn models and scalers were saved with version 1.6.1; the tested runtime reported version 1.10.0. Deserialization produced `InconsistentVersionWarning`, but all 45 classifiers completed the smoke tests. Cross-version persistence is not guaranteed; successful smoke tests do not establish numerical equivalence to original training results. Preserve the original artifacts and environment information. Do not downgrade the shared environment without checking compatibility with the fusion artifact.

## 4. Run the web application

```powershell
python -m streamlit run app.py
```

Open the local URL shown by Streamlit (usually http://localhost:8501).

The default low-memory mode loads four improved classifiers and the feature fusion pipeline at startup. Other selected models are loaded before their first inference and cached for subsequent requests. The full startup mode requests all models at initialization on machines with sufficient RAM:

```powershell
python -m streamlit run app.py -- --preload-all
```

The low-memory mode is recommended for the 8 GB development laptop. Full preloading of all 53 individual models is available as an option but has not been verified on that hardware. Model caches persist until server shutdown; stop with Ctrl+C and restart to release memory. If memory is limited, analyze smaller selections rather than attempting all 53 at once.

Upload one anonymized JPEG, PNG, BMP or TIFF image (up to 10 MB and 16 million pixels). Select tasks, individual models and fusion methods, then click **Analyze image**. Model-level fusion automatically includes all four improved classifiers. Original uploaded bytes are validated and temporarily stored for inference, then removed. Results include labels, confidence scores, bounding boxes, binary masks, overlays, model comparison and timings. Model-loading and inference failures are displayed.

### Web verification

The local application was tested with the following scenarios:

| Scenario | Observed outcome |
| --- | --- |
| Four improved classifiers and both fusion methods | 4/4 individual models completed, zero failures, both fusion results displayed |
| Repeated analysis of the same image | Five cached pipelines remained available; measured analysis time was 4.23 s and 3.37 s on the two runs |
| Invalid image file with a .jpg extension | Clear error message displayed; analysis button disabled |
| Combined classification, detection and segmentation | 9/9 individual models completed (four classifiers, three detectors and two segmenters), both fusion results displayed, zero execution failures; analysis time 15.24 s |
| Segmentation dataset image with all four segmenters | All four binary masks and overlays displayed; positive-pixel counts matched the prior CLI test |

These are functional tests on the development laptop, not clinical validation. The timings are illustrative measurements from individual runs.

For SVM models without `predict_proba`, the signed decision margin is displayed instead of a probability. It indicates the side of the decision boundary and the strength of the decision in the model's score units; it is not a calibrated confidence percentage and should not be compared numerically across models as a probability.

## 5. Unified command-line program (Part A)

The unified entry point is `src.pipeline.analyze()`. `main.py` is a convenience launcher for the same CLI. To view the available options:

```powershell
python -m src.pipeline --help
```

Run all three tasks for one member (a smaller selection for limited RAM):

```powershell
python -m src.pipeline "dataset\assignment_2\classification\yes\y18.jpg" --member shada --assignment 2 --output results/unified/shada
```

The member filter limits classification, detection and segmentation to that member. The assignment filter applies only to classification. Model-level fusion requires all four improved classifiers and will be unavailable in this member-filtered run; feature-level fusion is still attempted.

To reproduce the successful combined integration test with all four improved classifiers, both fusion methods, one detector and one segmenter:

```powershell
python -c "from src.pipeline import analyze, print_progress, save_results; from src.fusion import FUSION_MODELS; image=r'dataset\assignment_2\classification\yes\y18.jpg'; r=analyze(image, classification_models=[f'{m}_{f}' for m,f in FUSION_MODELS.items()], detection_members=['shada'], segmentation_members=['shada'], progress=print_progress); print('Summary:', r['summary']); print('Fusion:', r['fusion']); print('Task timings:', r['task_time_ms']); print('Saved:', save_results(image,r,'results/unified/a4_test'))"
```

The integration test completed six individual model predictions and two fusion workflows without execution errors. Results are saved as `results.json`, detection previews, segmentation masks and overlays. Individual-model counts exclude fusion; inspect the two fusion status fields separately. Total time includes loading and preprocessing; per-model inference and fusion aggregation times are also reported.

For a machine with sufficient memory, the unrestricted CLI requests all 53 individual models and both fusion methods:

```powershell
python -m src.pipeline "dataset\assignment_2\classification\yes\y18.jpg" --output results/unified/all_models
```

This all-at-once configuration has not been verified on the development laptop. Individual model and selected combined-task tests were performed instead.

## 6. Fusion evaluation and saved results (A3)

Both fusion workflows were evaluated with the shared stratified 5-fold development splits (2,550 images) and the held-out 450-image Br35H test set. Feature fusion was trained using training-fold data for fitting preprocessing and the classifier. Model fusion uses the four corresponding saved fold classifiers and the four final classifiers for test evaluation. The saved comparison selects the best of these four individual candidates by mean CV accuracy (Retaj). If another eligible classifier has a stronger result under the identical protocol, update the reference before final reporting.

| Method | CV accuracy (mean +/- SD) | Test accuracy |
| --- | ---: | ---: |
| Feature-level fusion | 98.08% +/- 1.09% | 98.67% |
| Model-level fusion | 98.75% +/- 0.75% | 98.67% |
| Retaj (best of four shared candidates) | 98.75% +/- 0.64% | 98.67% |

Evaluation CSVs are stored in `results/fusion/`. Regenerate the comparisons from the existing CSVs without loading or retraining models:

```powershell
python -m src.compare_fusion
```

The comparison directory contains the three-method and all-six-method CSV/PNG outputs, including accuracy, precision, recall and F1-score for CV and test results. Preserve these files for the final report.

## 7. About page and evaluation results

The About page lists the datasets, individual models and evaluation metrics, and reads the saved fusion CSVs. The completed `results/about_model_results.csv` contains held-out test metrics for all 53 individual models: 32 Assignment 1 classifiers, 13 Assignment 2 classifiers, four detectors and four segmenters. The exported About table was checked to contain 53 entries with no pending test metrics. The two fusion evaluations are stored separately in `results/fusion/`.

Forty entries contain test results reported in the original assignments; thirteen contain results from direct evaluation of the saved integrated Assignment 2 checkpoints on the shared 450-image Br35H test set. Nine previously missing checkpoint evaluations were completed without additional training or tuning. The script `src/evaluate_missing_test.py` evaluates pending entries using the original shared test split; the new predictions and confusion matrices are stored in `results/missing_test/`. The completed CSV records each metric's source and evaluation status. Keep these evaluation files with the project; rerunning evaluation is not required to launch the application.

Reported assignment results and direct checkpoint evaluations are distinguished in the table. Do not substitute single-image confidence or smoke-test results for held-out test metrics.

## 8. Demo (3–5 minutes)

1. Show the Analyze page. Demonstrate a tumor and a no-tumor image with the improved classifiers and both fusion methods.
2. Demonstrate detection using an image from the detection dataset; show box labels, confidence and timing.
3. Demonstrate segmentation using an MRI from the segmentation dataset, not its ground-truth mask; show masks and overlays.
4. Show model comparison, About, measured metrics and the educational-use disclaimer.

Public deployment is optional. Submit the README, dependency files, saved model artifacts and code together with the other required deliverables.
