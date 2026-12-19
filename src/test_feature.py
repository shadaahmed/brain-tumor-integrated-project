import cv2

from src.feature_extraction import (
    ayah_lbp,
    ayah_orb,
    layan_hog,
    retaj_lbp,
    retaj_orb,
    shada_hog,
    shada_gabor
)


# Load a sample MRI image in grayscale
image = cv2.imread(
    "dataset/assignment_1/classification_aya_shatha/train/glioma/glioma_train_00001.jpg",
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    print("Image not found. Check sample.jpg")
    exit()


# Resize for each member's original input size
image_128 = cv2.resize(image, (128, 128))
image_224 = cv2.resize(image, (224, 224))


# Extract features
features = {
    "Ayah LBP": ayah_lbp(image_224),
    "Ayah ORB": ayah_orb(image_224),
    "Layan HOG": layan_hog(image_128),
    "Retaj LBP": retaj_lbp(image_128),
    "Retaj ORB": retaj_orb(image_128),
    "Shada HOG": shada_hog(image_224),
    "Shada Gabor": shada_gabor(image_224)
}


# Display feature dimensions
for name, result in features.items():

    print(name, ":", result.shape)