"""Score-level (soft-voting) fusion of the four members' improved classifiers.

Run one MRI image:
    python -m src.fusion "dataset/assignment_2/classification/no/no0.jpg"

All four inputs must be probabilities of class 1 (Tumor), not predicted-class
confidence or SVM margins. Educational use only; not for medical diagnosis.
"""
import argparse
import math
from pathlib import Path
from time import perf_counter

# One improved A2 architecture per member; equal weights are fixed in advance.
# Names match src.classification.MODEL_REGISTRY and its returned predictions.
FUSION_MODELS = {
    "ayah": "densenet121_improved.keras",
    "layan": "resnet50_improved.keras",
    "retaj": "T3_2_final_finetune_model.keras",
    "shada": "EfficientNetB0_Improved.keras",
}


def fuse_model_predictions(predictions):
    """Fuse existing classifier results; never load or rerun a model here."""
    start = perf_counter()
    selected = {}
    for prediction in predictions:
        member = prediction.get("member")
        if member in FUSION_MODELS and prediction.get("model") == FUSION_MODELS[member]:
            if member in selected:
                raise ValueError(f"Duplicate fusion model result: {member}")
            selected[member] = prediction

    scores = {}
    unavailable = []
    for member, filename in FUSION_MODELS.items():
        result = selected.get(member)
        if result is None or result.get("status") != "ok":
            unavailable.append(f"{member}/{filename}")
            continue
        score = result.get("tumor_probability")
        if score is None:
            unavailable.append(f"{member}/{filename}: no tumor probability")
            continue
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid tumor probability from {member}: {score}")
        scores[member] = score

    common = {
        "method": "equal_weight_probability_average",
        "models": dict(FUSION_MODELS),
        "tumor_probabilities": scores,
    }
    if unavailable:
        return {
            **common,
            "status": "unavailable",
            "missing_models": unavailable,
            "error": "All four selected models must succeed before fusion.",
        }

    probability = sum(scores.values()) / len(FUSION_MODELS)
    class_id = int(probability >= 0.5)
    return {
        **common,
        "status": "ok",
        "class_id": class_id,
        "class_name": "Tumor" if class_id else "No Tumor",
        "tumor_probability": probability,
        "confidence": probability if class_id else 1 - probability,
        "weights": {member: 0.25 for member in FUSION_MODELS},
        "inference_time_ms": round((perf_counter() - start) * 1000, 3),
    }


def predict_model_fusion(image, progress=None):
    """Run only the four selected classifiers and fuse their predictions."""
    from src.classification import predict_classification

    predictions = []
    cache = {}
    start = perf_counter()
    for member, filename in FUSION_MODELS.items():
        try:
            prediction = predict_classification(
                image, f"{member}_{filename}", cache=cache
            )
            prediction["status"] = "ok"
        except Exception as exc:
            prediction = {
                "member": member,
                "model": filename,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        predictions.append(prediction)
        if progress is not None:
            progress(prediction)

    result = fuse_model_predictions(predictions)
    result["total_time_ms"] = round((perf_counter() - start) * 1000, 2)
    result["individual_predictions"] = predictions
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")

    def show(result):
        if result["status"] == "ok":
            print(f"{result['member']} | {result['model']} | "
                  f"P(Tumor)={result['tumor_probability']:.2%}", flush=True)
        else:
            print(f"FAILED | {result['member']} | {result['error']}", flush=True)

    result = predict_model_fusion(args.image, progress=show)
    if result["status"] != "ok":
        print(result["error"])
        raise SystemExit(1)
    print(f"\nFused prediction: {result['class_name']}")
    print(f"Fused confidence: {result['confidence']:.2%}")
    print(f"Total time: {result['total_time_ms']/1000:.2f}s")


if __name__ == "__main__":
    main()