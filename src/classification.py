from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import tensorflow as tf

from config import MODELS_DIR, CLASS_NAMES

from src.feature_extraction import extract_features

from src.classification_preprocessing import (
    preprocess_assignment_1,
    preprocess_assignment_2,
    prepare_cnn,
)


# ==========================================
# 1. CLASSIFICATION MODEL CONFIGURATION
# ==========================================

FEATURES = {
    "ayah": ("lbp", "orb"),
    "layan": ("hog", "sift"),
    "retaj": ("lbp", "orb"),
    "shada": ("hog", "gabor"),
}


TRANSFER_MODELS = {

    "ayah": [
        "transfer_latest.keras",
        "densenet121_finetuned.keras",
        "densenet121_improved.keras",
    ],

    "layan": [
        "resnet50_transfer_learning.keras",
        "resnet50_finetuned.keras",
        "resnet50_improved.keras",
        "resnet50_final.keras",
    ],

    "retaj": [
        "T2_1_feature_extraction_model.keras",
        "T2_2_fine_tuning_model.keras",
        "T3_2_final_finetune_model.keras",
    ],

    "shada": [
        "EfficientNetB0_Feature.keras",
        "EfficientNetB0_FineTune.keras",
        "EfficientNetB0_Improved.keras",
    ],
}


# ==========================================
# 2. REGISTER ALL CLASSIFICATION MODELS
# ==========================================

def build_registry():

    registry = {}

    for member, features in FEATURES.items():

        for feature in features:

            for classifier in ("ann", "knn", "svm"):

                if member == "shada":

                    extension = (
                        "keras" if classifier == "ann"
                        else "joblib"
                    )

                    feature_name = (
                        "Gabor" if feature == "gabor"
                        else "HOG"
                    )

                    filename = (
                        f"{classifier.upper()}_"
                        f"{feature_name}.{extension}"
                    )

                else:

                    extension = (
                        "keras" if classifier == "ann"
                        else "pkl"
                    )

                    filename = (
                        f"{classifier}_{feature}.{extension}"
                    )

                registry[f"{member}_{filename}"] = (
                    member, 1, filename, feature
                )

        # CNN models
        if member == "shada":

            cnn_names = [
                "CNN_No_Dropout.keras",
                "CNN_With_Dropout.keras"
            ]

        else:

            cnn_names = [
                "cnn_without_dropout.keras",
                "cnn_with_dropout.keras"
            ]

        for filename in cnn_names:

            registry[f"{member}_{filename}"] = (
                member, 1, filename, "cnn"
            )

        # Assignment 2 models
        for filename in TRANSFER_MODELS[member]:

            registry[f"{member}_{filename}"] = (
                member, 2, filename, "deep"
            )

    return registry


MODEL_REGISTRY = build_registry()

classification_models = {}
scalers = {}
vocabularies = {}


# ==========================================
# 3. MODEL PATH
# ==========================================

def model_path(member, assignment, filename):

    folder = (
        Path(MODELS_DIR)
        / member
        / f"assignment_{assignment}"
    )

    path = folder / filename

    if path.is_file():
        return path

    matches = [
        file for file in folder.rglob("*")
        if file.is_file()
        and file.name.lower() == filename.lower()
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        raise ValueError(f"Multiple copies: {filename}")

    raise FileNotFoundError(f"Missing: {path}")


# ==========================================
# 4. LOAD INDIVIDUAL CLASSIFICATION MODEL
# ==========================================

def load_classification_model(model_name):

    if model_name not in classification_models:

        member, assignment, filename, _ = (
            MODEL_REGISTRY[model_name]
        )

        path = model_path(
            member, assignment, filename
        )

        if path.suffix.lower() == ".keras":

            model = tf.keras.models.load_model(
                path,
                compile=False
            )

        else:

            model = joblib.load(path)

        classification_models[model_name] = model

    return classification_models[model_name]


# ==========================================
# 5. LOAD SCALERS
# ==========================================

def load_scaler(member, feature):

    if member == "shada":

        filename = (
            "HOG_Scaler.joblib"
            if feature == "hog"
            else "Gabor_Scaler.joblib"
        )

    else:

        filename = f"scaler_{feature}.pkl"

    name = f"{member}_{filename}"

    if name not in scalers:

        path = model_path(member, 1, filename)

        scalers[name] = joblib.load(path)

    return scalers[name]


# ==========================================
# 6. LOAD SIFT KMEANS
# ==========================================
class SIFTCodebook:

    def __init__(self, centers):
        self.cluster_centers_ = centers
        self.n_clusters = len(centers)

    def predict(self, descriptors):

        distances = np.sum(
            (descriptors[:, None, :] -
             self.cluster_centers_[None, :, :]) ** 2,
            axis=2
        )

        return np.argmin(distances, axis=1)


def load_sift_kmeans():

    if "layan" not in vocabularies:

        path = model_path(
            "layan", 1, "sift_kmeans_centers.npy"
        )

        centers = np.load(path, allow_pickle=False)

        if centers.shape != (100, 128):
            raise ValueError("Incorrect SIFT vocabulary shape")

        vocabularies["layan"] = SIFTCodebook(centers)

    return vocabularies["layan"]



# ==========================================
# 7. LOAD ALL CLASSIFICATION MODELS
# ==========================================

def load_all_classification_models():

    for name in MODEL_REGISTRY:

        try:

            load_classification_model(name)

            print("Loaded:", name)

        except Exception as error:

            print("Failed:", name, error)

    for member, features in FEATURES.items():

        for feature in features:

            if member == "layan" and feature == "sift":
                continue

            try:

                load_scaler(member, feature)

            except Exception as error:

                print("Scaler failed:", member, feature, error)

    try:

        load_sift_kmeans()

    except Exception as error:

        print("KMeans failed:", error)

    print(
        "Classification models:",
        len(classification_models),
        "/45"
    )

    print("Scalers:", len(scalers), "/7")
    print("SIFT KMeans:", len(vocabularies), "/1")

    return classification_models


# ==========================================
# 8. PREPARE MODEL INPUT
# ==========================================

def prepare_model_input(image, model_name, cache):

    member, assignment, filename, feature = (
        MODEL_REGISTRY[model_name]
    )

    # Assignment 2: transfer learning models
    if assignment == 2:

        key = (member, 2)

        if key not in cache:

            cache[key] = preprocess_assignment_2(
                image, member
            )

        return cache[key]

    # Assignment 1: grayscale preprocessing
    key = (member, "gray")

    if key not in cache:

        cache[key] = preprocess_assignment_1(
            image, member
        )

    gray = cache[key]

    # CNN models
    if feature == "cnn":

        return prepare_cnn(gray)

    # Handcrafted feature extraction
    key = (member, feature)

    if key not in cache:

        kmeans = None

        if key == ("layan", "sift"):

            kmeans = load_sift_kmeans()

        vector = extract_features(
            gray, member, feature, kmeans
        )

        cache[key] = vector.reshape(1, -1)

    raw = cache[key]

    # SIFT KNN scales internally.
    # SIFT ANN and SVM use raw histograms.
    if key == ("layan", "sift"):

        return raw.copy()

    # Apply the original trained scaler
    scaler = load_scaler(member, feature)

    return scaler.transform(raw.copy())


# ==========================================
# 9. CHECK INPUT DIMENSIONS
# ==========================================

def check_input_shape(model, x):

    if hasattr(model, "input_shape"):

        expected = model.input_shape[1:]

        if tuple(x.shape[1:]) != tuple(expected):

            raise ValueError(
                f"Expected {expected}, got {x.shape[1:]}"
            )

    elif hasattr(model, "n_features_in_"):

        if x.shape[1] != model.n_features_in_:

            raise ValueError(
                f"Expected {model.n_features_in_} features, "
                f"got {x.shape[1]}"
            )


# ==========================================
# 10. CLASSIFICATION PREDICTION
# ==========================================

def predict_classification(
    image, model_name, cache=None
):

    member, assignment, filename, _ = (
        MODEL_REGISTRY[model_name]
    )

    model = load_classification_model(model_name)

    if cache is None:

        cache = {}

    x = prepare_model_input(
        image, model_name, cache
    )

    check_input_shape(model, x)

    start = perf_counter()

    confidence = None
    tumor_probability = None
    decision_score = None
    confidence_type = "unavailable"

    # Keras models
    if filename.lower().endswith(".keras"):

        probabilities = np.asarray(
            model(x, training=False)
        ).reshape(-1)

        # Sigmoid output
        if probabilities.size == 1:

            tumor_probability = float(
                probabilities[0]
            )

            class_id = int(
                tumor_probability >= 0.5
            )

            confidence = (
                tumor_probability
                if class_id == 1
                else 1 - tumor_probability
            )

        # Softmax output
        elif probabilities.size == 2:

            class_id = int(
                np.argmax(probabilities)
            )

            confidence = float(
                probabilities[class_id]
            )

            tumor_probability = float(
                probabilities[1]
            )

        else:

            raise ValueError(
                "Unexpected model output shape."
            )

        confidence_type = "model_probability"

    # Scikit-learn models
    else:

        class_id = int(model.predict(x)[0])

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(x)[0]

            classes = list(model.classes_)

            confidence = float(
                probabilities[classes.index(class_id)]
            )

            tumor_probability = float(
                probabilities[classes.index(1)]
            )

            confidence_type = "model_probability"

        elif hasattr(model, "decision_function"):

            decision_score = float(
                np.asarray(
                    model.decision_function(x)
                ).reshape(-1)[0]
            )

            confidence_type = "decision_margin"

    if class_id not in CLASS_NAMES:
        raise ValueError(f"Unexpected class: {class_id}")

    for value in (confidence, tumor_probability):

        if value is not None:

            if not np.isfinite(value) or not 0 <= value <= 1:

                raise ValueError("Invalid probability.")

    if decision_score is not None:

        if not np.isfinite(decision_score):

            raise ValueError("Invalid decision score.")

    inference_time = (
        perf_counter() - start
    ) * 1000

    return {

        "member": member,

        "assignment": assignment,

        "model": filename,

        "class_id": class_id,

        "class_name": CLASS_NAMES[class_id],

        "confidence": confidence,

        "confidence_type": confidence_type,

        "tumor_probability": tumor_probability,

        "decision_score": decision_score,

        "inference_time_ms": round(
            inference_time, 2
        ),
    }


# ==========================================
# 11. RUN CLASSIFICATION MODELS
# ==========================================

def iter_classification_predictions(
    image, member=None, assignment=None
):

    cache = {}

    for name, details in MODEL_REGISTRY.items():

        owner, number, filename, _ = details

        if member is not None and owner != member:

            continue

        if assignment is not None and number != assignment:

            continue

        try:

            result = predict_classification(
                image, name, cache
            )

            result["status"] = "ok"

        except Exception as error:

            result = {

                "member": owner,

                "assignment": number,

                "model": filename,

                "status": "failed",

                "error": str(error)
            }

        yield result


# ==========================================
# 12. RETURN ALL PREDICTIONS
# ==========================================

def predict_all_classification(
    image, member=None, assignment=None
):

    return list(
        iter_classification_predictions(
            image, member, assignment
        )
    )