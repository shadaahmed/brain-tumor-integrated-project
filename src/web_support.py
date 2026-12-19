"""Validation, startup loading, and visualization helpers for the local web app."""
import io
from pathlib import Path
from threading import RLock
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from PIL import Image, ImageDraw
from config import BASE_DIR, MEMBERS

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
FORMATS = {"JPEG": ".jpg", "PNG": ".png", "BMP": ".bmp", "TIFF": ".tif"}
DETECTORS = dict(ayah="SSD300", layan="Faster R-CNN", retaj="RetinaNet", shada="YOLOv8n")
SEGMENTERS = dict(ayah="YOLOv8n-seg", layan="FCN-ResNet50", retaj="DeepLabV3+", shada="U-Net")
LOCK = RLock()
READY = set()


def validate_upload(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Upload a nonempty image of at most 10 MB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in FORMATS:
                raise ValueError("Supported formats: JPEG, PNG, BMP and TIFF.")
            if im.width * im.height > MAX_PIXELS:
                raise ValueError("Image exceeds 16 million pixels.")
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError("Please upload a single image, not a multi-frame file.")
            suffix = FORMATS[im.format]
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            rgb = np.array(im.convert("RGB"))
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or damaged image file.") from exc
    return rgb, suffix


def required_classifiers(selected, fusion):
    from src.fusion import FUSION_MODELS
    return list(dict.fromkeys(list(selected) + ([f"{m}_{f}" for m,f in FUSION_MODELS.items()] if "model_level" in fusion else [])))


def initialize(classifiers, detection, segmentation, fusion, notify=None):
    """Preload each requested model before inference; reuse cached instances."""
    jobs = [("classification", m) for m in required_classifiers(classifiers, fusion)]
    jobs += [("detection", m) for m in detection] + [("segmentation", m) for m in segmentation]
    if "feature_level" in fusion:
        jobs.append(("fusion", "feature_level"))
    errors = []
    with LOCK:
        for task, name in jobs:
            key = (task, name)
            if key in READY:
                continue
            if notify:
                notify(f"Loading {task}: {name}")
            try:
                if task == "classification":
                    from src.classification import load_classification_model, MODEL_REGISTRY, load_scaler, load_sift_kmeans
                    load_classification_model(name)
                    member, assignment, _, feature = MODEL_REGISTRY[name]
                    if assignment == 1 and feature != "cnn":
                        if (member, feature) == ("layan", "sift"):
                            load_sift_kmeans()
                        else:
                            load_scaler(member, feature)
                elif task == "detection":
                    from src.detection import load_detection_model
                    load_detection_model(name)
                elif task == "segmentation":
                    from src.segmentation import load_segmentation_model
                    load_segmentation_model(name)
                else:
                    from src.feature_fusion import classifier, extractor
                    classifier(); extractor()
                READY.add(key)
            except Exception as exc:
                errors.append(f"{task} / {name}: {type(exc).__name__}: {exc}")
    return errors


def run_analysis(data, classifiers, detection, segmentation, fusion, threshold, progress=None):
    """Preserve original bytes for each model's training-time decoder."""
    from src.pipeline import analyze
    rgb, suffix = validate_upload(data)
    tasks = []
    if classifiers or fusion: tasks.append("classification")
    if detection: tasks.append("detection")
    if segmentation: tasks.append("segmentation")
    if not tasks: raise ValueError("Select at least one model or fusion method.")
    with LOCK, TemporaryDirectory(prefix="brain_mri_") as temp:
        path = Path(temp) / ("upload" + suffix)
        path.write_bytes(data)
        result = analyze(path, tasks=tasks, classification_models=classifiers,
                         detection_members=detection, segmentation_members=segmentation,
                         fusion_methods=fusion, confidence=threshold, progress=progress)
    return rgb, result


def boxes_preview(rgb, predictions):
    im = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(im)
    for p in predictions:
        box = p["box"]
        draw.rectangle(box, outline="#ff405a", width=max(2, im.width // 200))
        draw.text((box[0], max(0, box[1]-12)), f"{p['class_name']} {p['confidence']:.0%}", fill="#ff405a", stroke_width=1, stroke_fill="black")
    return im


def mask_preview(rgb, mask):
    overlay = rgb.copy()
    fg = np.asarray(mask, dtype=bool)
    overlay[fg] = (0.5 * rgb[fg] + 0.5 * np.array([255, 50, 80])).astype(np.uint8)
    return overlay
