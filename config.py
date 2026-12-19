import os

# Main project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model directory
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Dataset directory
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Assignment 1 datasets
A1_AYA_SHADA = os.path.join(
    DATASET_DIR, "assignment_1", "classification_aya_shatha"
)

A1_LAYAN_RETAJ = os.path.join(
    DATASET_DIR, "assignment_1", "classification_layan_retaj"
)

# Assignment 2 datasets
A2_CLASSIFICATION = os.path.join(
    DATASET_DIR, "assignment_2", "classification"
)

A2_DETECTION = os.path.join(
    DATASET_DIR, "assignment_2", "detection"
)

A2_SEGMENTATION = os.path.join(
    DATASET_DIR, "assignment_2", "segmentation", "kaggle_3m"
)

# Image settings
IMAGE_SIZE = (224, 224)

# Classification labels
CLASS_NAMES = {
    0: "No Tumor",
    1: "Tumor"
}

# Detection labels
DETECTION_CLASSES = {
    0: "Glioma",
    1: "Meningioma",
    2: "No Tumor",
    3: "Pituitary"
}

# Detection settings
DETECTION_IMAGE_SIZE = 300
DETECTION_CONFIDENCE = 0.25

DETECTION_DIR = A2_DETECTION

DETECTION_MODEL_DIR = MODELS_DIR

DETECTION_CONFIDENCE = 0.25

MEMBERS = ["ayah", "layan", "retaj", "shada"]



