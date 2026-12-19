"""Shared detection preprocessing reconstructed from the original project cache.

Dataset labels: 0 Glioma, 1 Meningioma, 2 No Tumor, 3 Pituitary.
YOLO labels are normalized xywh; output boxes are original pixel xyxy.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from config import DATASET_DIR, DETECTION_CLASSES

CLASS_NAMES = dict(DETECTION_CLASSES)
CLASS_TO_ID = {name: idx for idx, name in CLASS_NAMES.items()}
DETECTION_DIR = Path(DATASET_DIR) / 'assignment_2' / 'detection'
DETECTION_DATA_DIR = DETECTION_DIR / 'data'
CSV_FILES = {s: DETECTION_DIR / f'detection_{s}_split.csv' for s in ('train', 'val', 'test')}
COLAB_DATASET_PREFIX = '/content/brain_tumor_clean/'


def resolve_dataset_path(csv_path):
    if pd.isna(csv_path) or not str(csv_path).strip():
        raise ValueError('Empty dataset path in split CSV.')
    raw = str(csv_path).strip().replace('\\', '/')
    if raw.startswith(COLAB_DATASET_PREFIX):
        return DETECTION_DATA_DIR / raw[len(COLAB_DATASET_PREFIX):]
    path = Path(raw)
    if path.is_file():
        return path
    parts = raw.split('/')
    for marker in ('Train', 'Val'):
        if marker in parts:
            return DETECTION_DATA_DIR.joinpath(*parts[parts.index(marker):])
    if not path.is_absolute():
        for root in (DETECTION_DIR, DETECTION_DATA_DIR):
            candidate = root / path
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f'Cannot resolve detection dataset path: {csv_path}')


def load_split(split):
    split = split.lower()
    if split not in CSV_FILES:
        raise ValueError("split must be 'train', 'val', or 'test'.")
    path = CSV_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f'Split CSV not found: {path}')
    df = pd.read_csv(path)
    required = {'image_path', 'label_path', 'class_name', 'class_id', 'orig_split'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'{path.name} is missing columns: {sorted(missing)}')
    df['local_image_path'] = df['image_path'].apply(resolve_dataset_path)
    df['local_label_path'] = df['label_path'].apply(resolve_dataset_path)
    return df


def read_yolo_annotations(label_path, image_width, image_height):
    # A missing label file is not silently treated as an empty ground truth.
    path = Path(label_path)
    if not path.is_file():
        raise FileNotFoundError(f'Annotation not found: {path}')
    boxes, labels = [], []
    with path.open(encoding='utf-8-sig') as f:
        for line_number, line in enumerate(f, 1):
            values = line.split()
            if not values:
                continue
            if len(values) != 5:
                raise ValueError(f'Invalid YOLO annotation at {path}, line {line_number}: expected 5 values.')
            class_value, cx, cy, bw, bh = map(float, values)
            if not np.isfinite([class_value, cx, cy, bw, bh]).all():
                raise ValueError(f'Non-finite coordinates in {path}, line {line_number}')
            class_id = int(class_value)
            if class_id != class_value or class_id not in CLASS_NAMES:
                raise ValueError(f'Invalid class ID {class_value} in {path}')
            if not all(0 <= v <= 1 for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
                raise ValueError(f'YOLO coordinates outside expected range in {path}, line {line_number}')
            x1, x2 = np.clip([(cx-bw/2)*image_width, (cx+bw/2)*image_width], 0, image_width)
            y1, y2 = np.clip([(cy-bh/2)*image_height, (cy+bh/2)*image_height], 0, image_height)
            boxes.append([x1,y1,x2,y2]); labels.append(class_id)
    return np.asarray(boxes,dtype=np.float32).reshape(-1,4), np.asarray(labels,dtype=np.int64)


def load_detection_sample(row):
    image_path = Path(row['local_image_path'] if 'local_image_path' in row else resolve_dataset_path(row['image_path']))
    label_path = Path(row['local_label_path'] if 'local_label_path' in row else resolve_dataset_path(row['label_path']))
    with Image.open(image_path) as source:
        image = np.array(source.convert('RGB'))
    height, width = image.shape[:2]
    boxes, labels = read_yolo_annotations(label_path, width, height)
    return dict(image=image, boxes=boxes, labels=labels, image_path=str(image_path), label_path=str(label_path), image_width=width, image_height=height, class_name=str(row['class_name']), class_id=int(row['class_id']))


def prepare_image_for_model(image, model_type):
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert('RGB'))
    rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected an RGB uint8 image.')
    if model_type == 'yolo':
        return rgb
    if model_type == 'retinanet':
        rgb = np.asarray(Image.fromarray(rgb).resize((384,384), resample=Image.Resampling.BILINEAR))
    elif model_type not in ('ssd','faster_rcnn'):
        raise ValueError("model_type must be 'ssd', 'faster_rcnn', 'retinanet', or 'yolo'.")
    return torch.from_numpy(np.array(rgb, dtype=np.float32, order='C') / 255.0).permute(2,0,1).contiguous()


def prepare_target_for_model(boxes, labels, model_type, original_size=None):
    if model_type not in ('ssd','faster_rcnn','retinanet'):
        raise ValueError('Expected a torchvision detector.')
    boxes = torch.as_tensor(boxes,dtype=torch.float32).clone().reshape(-1,4)
    labels = torch.as_tensor(labels,dtype=torch.int64) + 1
    if model_type == 'retinanet':
        if original_size is None:
            raise ValueError('original_size=(width, height) is required for RetinaNet.')
        width,height = original_size
        boxes[:, [0,2]] *= 384/width
        boxes[:, [1,3]] *= 384/height
    return {'boxes':boxes,'labels':labels}


def check_split_files(split):
    df = load_split(split)
    missing_images = [str(p) for p in df['local_image_path'] if not Path(p).is_file()]
    missing_labels = [str(p) for p in df['local_label_path'] if not Path(p).is_file()]
    return dict(rows=len(df), images_checked=len(df), labels_checked=len(df), missing_images=missing_images, missing_labels=missing_labels)


if __name__ == '__main__':
    for split in CSV_FILES:
        print(split, check_split_files(split))
