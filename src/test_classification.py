"""Run one MRI image through the classification models.

From project root:
    python -m src.test_classification "sample.jpg"
    python -m src.test_classification "sample.jpg" --member layan
"""

import argparse
from pathlib import Path

from src.classification import iter_classification_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to one MRI image")
    parser.add_argument("--member", choices=["ayah", "layan", "retaj", "shada"])
    parser.add_argument("--assignment", choices=[1, 2], type=int)
    args = parser.parse_args()

    image = Path(args.image)
    if not image.is_file():
        parser.error(f"Image does not exist: {image}")

    print("Image:", image)
    print("Running classification models...")

    results = iter_classification_predictions(
        image, member=args.member, assignment=args.assignment
    )

    successes = 0
    total = 0

    for result in results:
        total += 1
        name = f"{result['member']} / A{result['assignment']} / {result['model']}"

        if result["status"] == "failed":
            print(f"FAILED | {name} | {result['error']}", flush=True)
            continue

        successes += 1
        if result["confidence"] is not None:
            score = f"{result['confidence']:.2%} confidence"
        elif result["decision_score"] is not None:
            score = f"margin={result['decision_score']:.4f} (not a probability)"
        else:
            score = "confidence unavailable"

        print(
            f"OK | {name} | {result['class_name']} | "
            f"{score} | {result['inference_time_ms']:.2f} ms",
            flush=True,
        )

    print(f"\nSuccessful predictions: {successes}/{total}")
    print(f"Failed predictions: {total - successes}")

    if successes != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()