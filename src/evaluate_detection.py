"""
Evaluate all four detection models on the shared test split.

Run from the project root:
    python -m src.evaluate_detection

Reports:
- detection_map_results.csv
- detection_map_summary.txt

Metrics:
- mAP@[0.50:0.95] (COCO-style, IoU thresholds 0.50 to 0.95)
- mAP@0.50
- mAP@0.75

All models are evaluated on the same images and ground-truth boxes.
The test split is used only for final evaluation; do not tune thresholds
or model settings based on these results.
"""

from pathlib import Path

import pandas as pd
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from src.detection_preprocessing import load_split, load_detection_sample
from src.detection import predict_detection, load_all_detection_models


MEMBERS = ["ayah", "layan", "retaj", "shada"]
CONFIDENCE_THRESHOLD = 0.25


def make_ground_truth(sample):
    """Build a TorchMetrics target using shared dataset class IDs 0..3."""
    return {
        "boxes": torch.as_tensor(sample["boxes"], dtype=torch.float32),
        "labels": torch.as_tensor(sample["labels"], dtype=torch.int64),
    }


def make_predictions(result):
    """Build TorchMetrics predictions using shared dataset class IDs 0..3."""
    predictions = result["predictions"]

    if not predictions:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "scores": torch.zeros((0,), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }

    return {
        "boxes": torch.tensor(
            [item["box"] for item in predictions], dtype=torch.float32
        ),
        "scores": torch.tensor(
            [item["confidence"] for item in predictions], dtype=torch.float32
        ),
        "labels": torch.tensor(
            [item["class_id"] for item in predictions], dtype=torch.int64
        ),
    }


def new_metric():
    return MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        iou_thresholds=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        class_metrics=False,
    )


def evaluate_member(member, test_df):
    metric = new_metric()
    processed = 0
    failed = []

    print(f"\nEvaluating {member.upper()} on {len(test_df)} images...")

    for row_index in range(len(test_df)):
        try:
            sample = load_detection_sample(test_df.iloc[row_index])

            # Empty annotations are valid for object detection and are retained.
            target = make_ground_truth(sample)
            result = predict_detection(
                sample["image"],
                member,
                confidence=CONFIDENCE_THRESHOLD,
            )
            prediction = make_predictions(result)

            metric.update([prediction], [target])
            processed += 1

        except Exception as error:
            failed.append((row_index, f"{type(error).__name__}: {error}"))
            print(
                f"  Skipped row {row_index}: "
                f"{type(error).__name__}: {error}"
            )

    if processed == 0:
        raise RuntimeError(
            f"{member} had no successfully evaluated images. "
            f"First errors: {failed[:3]}"
        )

    values = metric.compute()

    result = {
        "model": member,
        "images_evaluated": processed,
        "images_skipped": len(failed),
        "mAP_50_95": float(values["map"].item()),
        "mAP_50": float(values["map_50"].item()),
        "mAP_75": float(values["map_75"].item()),
    }

    return result, failed


def main():
    print("Loading shared detection test split...")
    test_df = load_split("test")

    if test_df.empty:
        raise RuntimeError("The shared detection test split is empty.")

    print("Test images in CSV:", len(test_df))
    print("Original split counts:")
    print(test_df["orig_split"].value_counts().to_string())

    print("\nChecking model loading...")
    loading_results = load_all_detection_models()
    for member, status in loading_results.items():
        print(f"{member}: {status}")

    failed_loads = {
        member: status
        for member, status in loading_results.items()
        if status != "loaded"
    }
    if failed_loads:
        raise RuntimeError(
            "Some detection models failed to load. Fix these before evaluation: "
            f"{failed_loads}"
        )

    all_results = []
    all_failures = {}

    for member in MEMBERS:
        result, failures = evaluate_member(member, test_df)
        all_results.append(result)
        all_failures[member] = failures

        print(
            f"  {member}: "
            f"mAP@0.50:0.95={result['mAP_50_95']:.4f}, "
            f"mAP@0.50={result['mAP_50']:.4f}, "
            f"mAP@0.75={result['mAP_75']:.4f}, "
            f"evaluated={result['images_evaluated']}, "
            f"skipped={result['images_skipped']}"
        )

    output_dir = Path("results") / "detection"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(all_results)
    csv_path = output_dir / "detection_map_results.csv"
    results_df.to_csv(csv_path, index=False)

    summary_path = output_dir / "detection_map_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("Detection evaluation on the shared test split\n")
        file.write("============================================\n")
        file.write(f"Test CSV rows: {len(test_df)}\n")
        file.write(f"Confidence threshold: {CONFIDENCE_THRESHOLD}\n")
        file.write("Class IDs: 0 Glioma, 1 Meningioma, 2 No Tumor, 3 Pituitary\n\n")
        file.write(results_df.to_string(index=False))
        file.write("\n\nSkipped-image details\n")
        for member, failures in all_failures.items():
            file.write(f"\n{member} ({len(failures)} skipped)\n")
            for row_index, error in failures:
                file.write(f"  Row {row_index}: {error}\n")

    print("\nEvaluation finished.")
    print("\nFinal results:")
    print(results_df.to_string(index=False))
    print(f"\nCSV saved to: {csv_path}")
    print(f"Summary saved to: {summary_path}")

    if any(result["images_skipped"] > 0 for result in all_results):
        print(
            "\nWARNING: Some images were skipped. Do not report these metrics "
            "as a full-test-set comparison until the errors are resolved."
        )


if __name__ == "__main__":
    main()