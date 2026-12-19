from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from config import MODELS_DIR
from src.segmentation_preprocessing import prepare_segmentation_image, prepare_tensor, restore_mask

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINTS = {'ayah':'best.pt','layan':'best_fcn.pth','retaj':'deeplabv3plus_best_weights.pth','shada':'UNet_best.pth'}
NAMES = {'ayah':'YOLOv8n-seg','layan':'FCN-ResNet50','retaj':'DeepLabV3+','shada':'U-Net'}
LOADED_MODELS = {}


def load_segmentation_model(member):
    member = member.lower()
    if member in LOADED_MODELS:
        return LOADED_MODELS[member]
    path = Path(MODELS_DIR) / member / 'assignment_2' / CHECKPOINTS[member]
    if member == 'ayah':
        from ultralytics import YOLO
        model = YOLO(str(path))
        if model.task != 'segment':
            raise ValueError(f'{path} is not a segmentation checkpoint')
    else:
        if member == 'layan':
            from torchvision.models.segmentation import fcn_resnet50
            model = fcn_resnet50(weights=None, weights_backbone=None, num_classes=2)
        else:
            import segmentation_models_pytorch as smp
            if member == 'retaj':
                model = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=1)
            else:
                model = smp.Unet(encoder_name='resnet34', encoder_weights=None, in_channels=3, classes=1, activation=None)
        state = torch.load(path, map_location='cpu', weights_only=True)
        if 'model_state_dict' in state:
            state = state['model_state_dict']
        model.load_state_dict(state, strict=True)
        model.to(DEVICE).eval()
    LOADED_MODELS[member] = model
    return model


def load_all_segmentation_models():
    status = {}
    for member in CHECKPOINTS:
        try:
            load_segmentation_model(member)
            status[member] = 'loaded'
        except Exception as exc:
            status[member] = f'{type(exc).__name__}: {exc}'
    return status


def predict_segmentation(image, member):
    member = member.lower()
    image = prepare_segmentation_image(image)
    model = load_segmentation_model(member)
    start = perf_counter()
    with torch.inference_mode():
        if member == 'ayah':
            result = model.predict(source=image[:,:,::-1].copy(), imgsz=256, conf=.25, iou=.7, retina_masks=True, device=str(DEVICE), verbose=False)[0]
            mask = np.zeros(image.shape[:2], dtype=np.uint8) if result.masks is None else np.any(result.masks.data.cpu().numpy() > .5, axis=0).astype(np.uint8)
        else:
            x = prepare_tensor(image).to(DEVICE)
            output = model(x)
            if member == 'layan':
                mask = output['out'].argmax(dim=1)[0].cpu().numpy()
            else:
                mask = (output.sigmoid()[0,0] >= .5).cpu().numpy()
        mask = restore_mask(mask, image)
    return {'member':member,'model':NAMES[member],'mask':mask,'inference_time':perf_counter()-start}