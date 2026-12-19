"""Unified MRI analysis: classification, detection, and segmentation.

Run from the project root:
    python -m src.pipeline "dataset/assignment_2/classification/no/no0.jpg" --member layan --assignment 1
    python -m src.pipeline "dataset/assignment_2/classification/no/no0.jpg"

For the future UI/backend:
    results = analyze(image, tasks=("classification", "detection", "segmentation"))

Educational use only. Not for medical diagnosis.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from config import MEMBERS

TASKS = ("classification", "detection", "segmentation")


def _read_rgb(image):
    """Validate the input and obtain an original-size RGB uint8 image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            rgb = np.array(source.convert("RGB"))
    elif isinstance(image, Image.Image):
        rgb = np.array(image.convert("RGB"))
    else:
        array = np.asarray(image)
        if array.dtype != np.uint8:
            raise ValueError("NumPy images must contain uint8 pixels.")
        if array.ndim == 2:
            rgb = np.repeat(array[:, :, None], 3, axis=2)
        elif array.ndim == 3 and array.shape[2] in (3, 4):
            rgb = array[:, :, :3].copy()
        else:
            raise ValueError("Expected a grayscale, RGB or RGBA image.")
    if not rgb.size:
        raise ValueError("Empty image.")
    return np.ascontiguousarray(rgb)


def _failure(member, error):
    return {
        "member": member,
        "status": "failed",
        "error": f"{type(error).__name__}: {error}",
    }


def analyze(image, tasks=None, member=None, assignment=None, confidence=None,
            progress=None, classification_models=None, detection_members=None,
            segmentation_members=None, fusion_methods=None):
    """Analyze one image with the requested tasks and members.

    By default, runs all 53 existing models plus classification fusion.
    'assignment' filters the
    classification models only (1 or 2); detection/segmentation are A2.
    Inputs: image path, PIL image, or RGB uint8 NumPy array.
    Outputs: structured predictions, original-size binary masks, and timing.
    Individual model failures are retained in the results.
    """
    tasks = TASKS if tasks is None else (
        (tasks,) if isinstance(tasks, str) else tuple(tasks)
    )
    if not tasks or not set(tasks).issubset(TASKS):
        raise ValueError(f"Choose one or more of: {TASKS}")
    members = tuple(m.lower() for m in MEMBERS)
    if member is not None:
        member = member.lower()
        if member not in members:
            raise ValueError(f"Unknown member: {member}")
        members = (member,)
    if assignment not in (None, 1, 2):
        raise ValueError("Assignment must be 1 or 2.")
    if confidence is not None and not 0 <= confidence <= 1:
        raise ValueError("Detection confidence must be between 0 and 1.")

    # Optional exact model selection for the web application; legacy CLI unchanged.
    def select_members(selected):
        chosen = members if selected is None else tuple(dict.fromkeys(selected))
        if not set(chosen).issubset(members):
            raise ValueError("Invalid member selection.")
        return chosen

    det_owners = select_members(detection_members)
    seg_owners = select_members(segmentation_members)
    fusion_methods = ("model_level", "feature_level") if fusion_methods is None else tuple(fusion_methods)
    if not set(fusion_methods).issubset({"model_level", "feature_level"}):
        raise ValueError("Unknown fusion method.")

    started = perf_counter()
    rgb = _read_rgb(image)
    height, width = rgb.shape[:2]
    # Keep the file path when available so classification retains its
    # original OpenCV / TensorFlow decoding as used during training.
    classification_input = image if isinstance(image, (str, Path)) else rgb

    results = {
        "image_width": width,
        "image_height": height,
        "classification": [],
        "detection": [],
        "segmentation": [],
        "fusion": {
            "model_level": {"status": "not_requested"},
            "feature_level": {"status": "not_requested"},
        },
        "task_time_ms": {},
    }

    def add(task, result):
        results[task].append(result)
        if progress is not None:
            progress(task, result)

    if "classification" in tasks:
        t = perf_counter()
        from src.classification import (iter_classification_predictions, MODEL_REGISTRY,
                                        predict_classification)
        from src.fusion import FUSION_MODELS, fuse_model_predictions

        if classification_models is None:
            for result in iter_classification_predictions(
                classification_input, member=member, assignment=assignment
            ):
                add("classification", result)
        else:
            selected = list(dict.fromkeys(classification_models))
            # Model-level fusion requires these four models even when not individually selected.
            if "model_level" in fusion_methods:
                selected = list(dict.fromkeys(selected + [f"{m}_{f}" for m, f in FUSION_MODELS.items()]))
            cache = {}
            for name in selected:
                if name not in MODEL_REGISTRY:
                    raise ValueError(f"Unknown classification model: {name}")
                owner, number, filename, _ = MODEL_REGISTRY[name]
                if owner not in members or (assignment is not None and number != assignment):
                    raise ValueError(f"Model conflicts with member/assignment filter: {name}")
                try:
                    result = predict_classification(classification_input, name, cache=cache)
                    result["status"] = "ok"
                except Exception as error:
                    result = {**_failure(owner, error), "assignment": number, "model": filename}
                add("classification", result)
        results["task_time_ms"]["classification"] = round((perf_counter() - t) * 1000, 2)

        if "model_level" in fusion_methods:
            try:
                results["fusion"]["model_level"] = fuse_model_predictions(results["classification"])
            except Exception as error:
                results["fusion"]["model_level"] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}

        if "feature_level" in fusion_methods:
            try:
                from src.feature_fusion import predict_feature_fusion
                results["fusion"]["feature_level"] = predict_feature_fusion(classification_input)
            except Exception as error:
                results["fusion"]["feature_level"] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}

    if "detection" in tasks:
        t = perf_counter()
        for owner in det_owners:
            try:
                from src.detection import load_detection_model, predict_detection
                load_detection_model(owner)
                start = perf_counter()
                result = dict(predict_detection(rgb, owner, confidence=confidence))
                result["inference_time_ms"] = round((perf_counter() - start) * 1000, 2)
                result["status"] = "ok"
            except Exception as error:
                result = _failure(owner, error)
            add("detection", result)
        results["task_time_ms"]["detection"] = round((perf_counter() - t) * 1000, 2)

    if "segmentation" in tasks:
        t = perf_counter()
        for owner in seg_owners:
            try:
                from src.segmentation import predict_segmentation
                start = perf_counter()
                result = dict(predict_segmentation(rgb, owner))
                elapsed_ms = (perf_counter() - start) * 1000
                mask = np.asarray(result["mask"])
                if mask.shape != (height, width):
                    raise ValueError(f"Unexpected mask shape: {mask.shape}")
                if not np.isin(mask, [0, 1]).all():
                    raise ValueError("Segmentation mask is not binary.")
                result["mask"] = mask.astype(np.uint8)
                result["member"] = owner
                result["status"] = "ok"
                # The segmentation module already reports inference seconds.
                result["inference_time_ms"] = round(
                    float(result["inference_time"]) * 1000
                    if "inference_time" in result else elapsed_ms, 2
                )
            except Exception as error:
                result = _failure(owner, error)
            add("segmentation", result)
        results["task_time_ms"]["segmentation"] = round((perf_counter() - t) * 1000, 2)

    attempted = sum(len(results[task]) for task in tasks)
    successful = sum(
        item.get("status") == "ok" for task in tasks for item in results[task]
    )
    results["summary"] = {
        "attempted": attempted,
        "successful": successful,
        "failed": attempted - successful,
    }
    results["total_time_ms"] = round((perf_counter() - started) * 1000, 2)
    return results


def print_progress(task, result):
    """Display individual outcomes immediately during CPU inference."""
    name = f"{task} | {result['member']} | {result.get('model', '')}"
    if result["status"] != "ok":
        print(f"FAILED | {name} | {result['error']}", flush=True)
        return
    if task == "classification":
        confidence = result.get("confidence")
        score = (
            f"{confidence:.2%} confidence" if confidence is not None
            else f"margin={result['decision_score']:.4f} (not a probability)"
            if result.get("decision_score") is not None else "confidence unavailable"
        )
        detail = f"{result['class_name']} | {score}"
    elif task == "detection":
        detail = f"{len(result['predictions'])} boxes"
    else:
        detail = f"mask={result['mask'].shape}, positive pixels={result['mask'].sum()}"
    print(f"OK | {name} | {detail} | {result['inference_time_ms']:.2f} ms", flush=True)


def save_results(image, results, directory):
    """Save a JSON report and separate PNG previews, without large mask arrays."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rgb = _read_rgb(image)
    report = dict(results)
    report["segmentation"] = []
    report["detection"] = []

    detection_dir = directory / "detection"
    detection_dir.mkdir(exist_ok=True)
    for result in results["detection"]:
        entry = dict(result)
        if entry["status"] == "ok":
            preview = Image.fromarray(rgb.copy())
            draw = ImageDraw.Draw(preview)
            for prediction in entry["predictions"]:
                box = prediction["box"]
                draw.rectangle(box, outline="red", width=2)
                draw.text((box[0], max(0, box[1] - 12)),
                          f"{prediction['class_name']} {prediction['confidence']:.0%}",
                          fill="red")
            path = detection_dir / f"{entry['member']}_boxes.png"
            preview.save(path)
            entry["preview_path"] = str(path)
        report["detection"].append(entry)

    segmentation_dir = directory / "segmentation"
    segmentation_dir.mkdir(exist_ok=True)
    for result in results["segmentation"]:
        entry = dict(result)
        if entry["status"] == "ok":
            mask = entry.pop("mask")
            mask_path = segmentation_dir / f"{entry['member']}_mask.png"
            overlay_path = segmentation_dir / f"{entry['member']}_overlay.png"
            Image.fromarray(mask * 255).save(mask_path)
            overlay = rgb.copy()
            foreground = mask.astype(bool)
            overlay[foreground] = (
                0.5 * rgb[foreground] + 0.5 * np.array([255, 0, 0])
            ).astype(np.uint8)
            Image.fromarray(overlay).save(overlay_path)
            entry["mask_path"] = str(mask_path)
            entry["overlay_path"] = str(overlay_path)
        report["segmentation"].append(entry)

    def json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Unsupported result type: {type(value).__name__}")

    report_path = directory / "results.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=json_default, allow_nan=False)
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--task", nargs="+", choices=TASKS)
    parser.add_argument("--member", choices=MEMBERS)
    parser.add_argument("--assignment", type=int, choices=[1, 2],
                        help="Filter classification models only.")
    parser.add_argument("--confidence", type=float, help="Detection threshold.")
    parser.add_argument("--output", type=Path, default=Path("results/unified"))
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")

    print(f"Analyzing: {args.image}", flush=True)
    results = analyze(
        args.image, tasks=args.task, member=args.member, assignment=args.assignment,
        confidence=args.confidence, progress=print_progress,
    )
    path = save_results(args.image, results, args.output)
    summary = results["summary"]
    print(f"\nSuccessful predictions: {summary['successful']}/{summary['attempted']}")
    print(f"Failed predictions: {summary['failed']}")
    print(f"Total time (including loading/preprocessing): {results['total_time_ms']/1000:.2f}s")
    print(f"Results: {path.resolve()}")
    fused = results["fusion"]["model_level"]
    if fused["status"] == "ok":
        print(f"Model fusion: {fused['class_name']} | {fused['confidence']:.2%} confidence")
    elif fused["status"] == "unavailable":
        print("Model fusion unavailable: requires all four improved A2 classifiers.")
    feature_fused = results["fusion"]["feature_level"]
    if feature_fused["status"] == "ok":
        print(f"Feature fusion: {feature_fused['class_name']} | "
              f"{feature_fused['confidence']:.2%} confidence | "
              f"{feature_fused['inference_time_ms']:.2f} ms")
    elif feature_fused["status"] == "failed":
        print(f"Feature fusion failed: {feature_fused['error']}")
    if summary["failed"] or feature_fused["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()