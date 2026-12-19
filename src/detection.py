"""
Detection model integration.

Models:
- Ayah: SSD300-VGG16 (Torchvision)
- Layan: Faster R-CNN ResNet50-FPN (Torchvision)
- Retaj: RetinaNet ResNet50-FPN-V2 (Torchvision)
- Shada: YOLOv8n (Ultralytics)

Shared dataset class IDs:
0 Glioma, 1 Meningioma, 2 No Tumor, 3 Pituitary.

Torchvision model labels reserve 0 for background, so their foreground
labels are converted from 1..4 back to shared IDs 0..3 at output.
YOLO already uses IDs 0..3.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import MODELS_DIR, MEMBERS, DETECTION_CONFIDENCE
from src.detection_preprocessing import (
    prepare_image_for_model,
    CLASS_NAMES,
)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DETECTION_CHECKPOINTS = {
    "ayah": ("ssd", Path(MODELS_DIR) / "ayah" / "assignment_2" / "ssd_best.pth"),
    "layan": (
        "faster_rcnn",
        Path(MODELS_DIR) / "layan" / "assignment_2" / "best_faster_rcnn.pth",
    ),
    "retaj": (
        "retinanet",
        Path(MODELS_DIR) / "retaj" / "assignment_2" / "retinanet_best_weights.pth",
    ),
    "shada": (
        "yolo",
        Path(MODELS_DIR) / "shada" / "assignment_2" / "YOLOv8n_best.pt",
    ),
}

DETECTION_MEMBERS = [member.lower() for member in MEMBERS]
LOADED_MODELS = {}
FAILED_MODELS = {}


def _load_state_dict(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def _build_ssd(checkpoint_path):
    from torchvision.models.detection import ssd300_vgg16
    from torchvision.models.detection.ssd import SSDClassificationHead
    from torchvision.models.detection._utils import retrieve_out_channels

    model = ssd300_vgg16(weights=None)
    in_channels = retrieve_out_channels(model.backbone, (300, 300))
    anchors = model.anchor_generator.num_anchors_per_location()
    model.head.classification_head = SSDClassificationHead(
        in_channels=in_channels,
        num_anchors=anchors,
        num_classes=5,  # background + 4 tumor classes
    )
    model.load_state_dict(_load_state_dict(checkpoint_path), strict=True)
    return model


def _build_faster_rcnn(checkpoint_path):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    # Matches Layan's notebook: DEFAULT pretrained backbone, fixed 320 input,
    # then a 5-class predictor (background + 4 tumor classes).
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        min_size=320,
        max_size=320,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 5)
    model.load_state_dict(_load_state_dict(checkpoint_path), strict=True)
    return model


def _build_retinanet(checkpoint_path):
    from torchvision.models.detection import retinanet_resnet50_fpn_v2
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead

    model = retinanet_resnet50_fpn_v2(weights=None)
    in_channels = model.backbone.out_channels
    anchors = model.head.classification_head.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=in_channels,
        num_anchors=anchors,
        num_classes=5,  # notebook uses len(classes) + 1; foreground labels 1..4
    )
    model.load_state_dict(_load_state_dict(checkpoint_path), strict=True)
    return model


def _build_yolo(checkpoint_path):
    if YOLO is None:
        raise ImportError("Ultralytics is missing. Install it with: pip install ultralytics")
    return YOLO(str(checkpoint_path))


def load_detection_model(member):
    member = member.lower()

    if member in LOADED_MODELS:
        return LOADED_MODELS[member]
    if member not in DETECTION_CHECKPOINTS:
        raise ValueError(f"Unknown detection member: {member}")

    model_type, checkpoint_path = DETECTION_CHECKPOINTS[member]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    builders = {
        "ssd": _build_ssd,
        "faster_rcnn": _build_faster_rcnn,
        "retinanet": _build_retinanet,
        "yolo": _build_yolo,
    }
    model = builders[model_type](checkpoint_path)

    if model_type != "yolo":
        model.to(DEVICE)
        model.eval()

    LOADED_MODELS[member] = {
        "type": model_type,
        "model": model,
        "checkpoint": str(checkpoint_path),
    }
    FAILED_MODELS.pop(member, None)
    return LOADED_MODELS[member]


def load_all_detection_models():
    results = {}
    for member in DETECTION_MEMBERS:
        try:
            load_detection_model(member)
            results[member] = "loaded"
        except Exception as exc:
            FAILED_MODELS[member] = str(exc)
            results[member] = f"failed: {exc}"
    return results


def _read_rgb(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return np.asarray(im.convert("RGB"))
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("Expected an RGB image with shape (H, W, 3).")
    if array.shape[2] == 4:
        array = array[:, :, :3]
    if array.dtype != np.uint8:
        if array.size == 0:
            raise ValueError("Image array is empty.")
        if np.nanmax(array) <= 1.0:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _standardize_predictions(boxes, labels, scores, member, threshold):
    predictions = []
    for box, label, score in zip(boxes, labels, scores):
        score = float(score)
        if score < threshold:
            continue

        label = int(label)
        # Torchvision labels: 1..4; YOLO labels: 0..3.
        class_id = label if member == "shada" else label - 1
        if class_id not in CLASS_NAMES:
            continue

        x1, y1, x2, y2 = map(float, box)
        predictions.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "confidence": score,
            "box": [x1, y1, x2, y2],
        })

    predictions.sort(key=lambda item: item["confidence"], reverse=True)
    return predictions


def predict_detection(image, member, confidence=None):
    """
    Predict one image with one member's detector.

    `image` may be a path, PIL image, or RGB NumPy array.
    Output boxes use original-image pixel coordinates (xmin, ymin, xmax, ymax).
    """
    member = member.lower()
    loaded = load_detection_model(member)
    model_type = loaded["type"]
    model = loaded["model"]

    threshold = (
        float(confidence)
        if confidence is not None
        else float(DETECTION_CONFIDENCE)
    )

    rgb = _read_rgb(image)
    height, width = rgb.shape[:2]

    if model_type == "yolo":
        # Shada's notebook passes OpenCV BGR arrays to Ultralytics.
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        result = model.predict(
            source=bgr,
            conf=threshold,
            imgsz=640,
            verbose=False,
            device=0 if DEVICE.type == "cuda" else "cpu",
        )[0]

        if result.boxes is None or len(result.boxes) == 0:
            predictions = []
        else:
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            labels = result.boxes.cls.detach().cpu().numpy().astype(int)
            scores = result.boxes.conf.detach().cpu().numpy()
            predictions = _standardize_predictions(
                boxes, labels, scores, member, threshold
            )

    else:
        # This function reproduces the training-time external preprocessing:
        # RetinaNet explicitly resizes to 384; SSD/Faster R-CNN receive
        # original-size RGB tensors and perform their own internal resizing.
        image_tensor = prepare_image_for_model(rgb, model_type).to(DEVICE)

        with torch.inference_mode():
            output = model([image_tensor])[0]

        boxes = output["boxes"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()

        if model_type == "retinanet":
            # RetinaNet received a 384x384 tensor; restore original image scale.
            boxes[:, [0, 2]] *= width / 384.0
            boxes[:, [1, 3]] *= height / 384.0

        predictions = _standardize_predictions(
            boxes, labels, scores, member, threshold
        )

    for prediction in predictions:
        x1, y1, x2, y2 = prediction["box"]
        prediction["box"] = [
            max(0.0, min(float(width), x1)),
            max(0.0, min(float(height), y1)),
            max(0.0, min(float(width), x2)),
            max(0.0, min(float(height), y2)),
        ]

    return {
        "member": member,
        "model": model_type,
        "image_width": width,
        "image_height": height,
        "predictions": predictions,
    }


def get_detection_status():
    status = {}
    for member in DETECTION_MEMBERS:
        if member in LOADED_MODELS:
            status[member] = {
                "status": "loaded",
                "model": LOADED_MODELS[member]["type"],
                "checkpoint": LOADED_MODELS[member]["checkpoint"],
            }
        elif member in FAILED_MODELS:
            status[member] = {
                "status": "failed",
                "error": FAILED_MODELS[member],
            }
        else:
            model_type, checkpoint_path = DETECTION_CHECKPOINTS[member]
            status[member] = {
                "status": "not_loaded",
                "model": model_type,
                "checkpoint_exists": checkpoint_path.is_file(),
                "checkpoint": str(checkpoint_path),
            }
    return status