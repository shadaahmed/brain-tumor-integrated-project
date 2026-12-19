from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from src.segmentation import predict_segmentation, load_all_segmentation_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='Path to one MRI image (not its mask)')
    args = parser.parse_args()
    image = np.array(Image.open(args.image).convert('RGB'))
    out = Path('results/segmentation')
    out.mkdir(parents=True, exist_ok=True)
    status = load_all_segmentation_models()
    print(status, flush=True)
    for member, state in status.items():
        if state != 'loaded':
            continue
        try:
            result = predict_segmentation(image, member)
            mask = np.asarray(result['mask'])
            assert mask.shape == image.shape[:2], 'Incorrect mask dimensions'
            assert np.isin(mask, [0, 1]).all(), 'Mask is not binary'
            overlay = image.copy()
            foreground = mask.astype(bool)
            overlay[foreground] = (0.5 * image[foreground] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
            Image.fromarray(mask.astype(np.uint8)*255).save(out / f'{member}_mask.png')
            Image.fromarray(overlay).save(out / f'{member}_overlay.png')
            print(f"{member}: mask={mask.shape}, tumor pixels={mask.sum()}, inference={result['inference_time']:.3f}s", flush=True)
        except Exception as exc:
            print(f'{member}: ERROR: {exc}', flush=True)
    print(f'Outputs: {out.resolve()}')


if __name__ == '__main__':
    main()