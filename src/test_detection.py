"""
Run one shared test image through all four detection models.

Run from the project root:
    python -m src.test_detection
"""

from src.detection_preprocessing import load_split, load_detection_sample
from src.detection import predict_detection, load_all_detection_models


def main():
    print("Loading shared test split...")
    test_df = load_split("test")

    if test_df.empty:
        raise RuntimeError("The shared test CSV contains no rows.")

    # Pick the first test image that has at least one ground-truth box.
    selected_sample = None
    selected_index = None

    for index in range(len(test_df)):
        sample = load_detection_sample(test_df.iloc[index])
        if len(sample["boxes"]) > 0:
            selected_sample = sample
            selected_index = index
            break

    if selected_sample is None:
        raise RuntimeError("No annotated image was found in the test split.")

    print(f"Test images available: {len(test_df)}")
    print(f"Selected test row: {selected_index}")
    print(f"Image: {selected_sample['image_path']}")
    print(f"Image size: {selected_sample['image_width']} x {selected_sample['image_height']}")
    print(f"Ground-truth boxes: {len(selected_sample['boxes'])}")
    print(f"Ground-truth labels: {selected_sample['labels'].tolist()}")

    print("\nLoading all detection models...")
    print(load_all_detection_models())

    print("\nRunning one-image inference...")
    for member in ["ayah", "layan", "retaj", "shada"]:
        print(f"\n--- {member.upper()} ---")
        try:
            result = predict_detection(
                selected_sample["image"],
                member,
                confidence=0.25,
            )
            print("Model:", result["model"])
            print("Predictions:", len(result["predictions"]))
            for prediction in result["predictions"][:10]:
                print(
                    prediction["class_name"],
                    f"confidence={prediction['confidence']:.3f}",
                    "box=",
                    [round(value, 1) for value in prediction["box"]],
                )
        except Exception as error:
            print(f"FAILED: {type(error).__name__}: {error}")

    print("\nOne-image inference test finished.")


if __name__ == "__main__":
    main()