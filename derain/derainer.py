#!/usr/bin/env python3
"""
De-rainer Inference Script

Remove rain/water droplets from images using a trained model.

Usage:
    python derainer.py --input rainy.jpg --output clean.jpg
    python derainer.py --input images/ --output output/
    python derainer.py --input video.mp4 --output clean_video.mp4
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF

from derainer_model import get_model


class DeRainer:
    """De-rainer for removing rain/water droplets from images."""

    def __init__(
        self,
        model_path: str,
        model_type: str = "unet",
        device: str = "cuda",
        tile_size: int = 512,
        tile_overlap: int = 64
    ):
        """
        Initialize the de-rainer.

        Args:
            model_path: Path to trained model checkpoint
            model_type: Model architecture ("unet" or "resnet")
            device: Inference device
            tile_size: Size of tiles for processing large images
            tile_overlap: Overlap between tiles to avoid seams
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap

        # Load model
        self.model = get_model(model_type).to(self.device)

        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model from epoch {checkpoint.get('epoch', '?')}, "
                  f"PSNR: {checkpoint.get('psnr', '?'):.2f} dB")
        else:
            self.model.load_state_dict(checkpoint)

        self.model.eval()
        print(f"De-rainer ready on {self.device}")

    @torch.no_grad()
    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Remove rain from an image.

        Args:
            image: Input image (BGR, uint8)

        Returns:
            De-rained image (BGR, uint8)
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]

        # For small images, process directly
        if h <= self.tile_size and w <= self.tile_size:
            return self._process_single(image_rgb)

        # For large images, use tiling
        return self._process_tiled(image_rgb)

    def _process_single(self, image_rgb: np.ndarray) -> np.ndarray:
        """Process a single image without tiling."""
        # Pad to multiple of 32 for U-Net
        h, w = image_rgb.shape[:2]
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32

        if pad_h > 0 or pad_w > 0:
            image_rgb = np.pad(
                image_rgb,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode='reflect'
            )

        # To tensor
        tensor = TF.to_tensor(image_rgb).unsqueeze(0).to(self.device)

        # Inference
        output = self.model(tensor)

        # To numpy
        output = output.squeeze(0).cpu().numpy()
        output = np.transpose(output, (1, 2, 0))
        output = (output * 255).clip(0, 255).astype(np.uint8)

        # Remove padding
        if pad_h > 0 or pad_w > 0:
            output = output[:h, :w]

        # Convert back to BGR
        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    def _process_tiled(self, image_rgb: np.ndarray) -> np.ndarray:
        """Process a large image using overlapping tiles."""
        h, w = image_rgb.shape[:2]

        # Calculate tile positions
        step = self.tile_size - self.tile_overlap
        tiles_y = list(range(0, max(1, h - self.tile_size + 1), step))
        tiles_x = list(range(0, max(1, w - self.tile_size + 1), step))

        # Add final tile position if needed
        if len(tiles_y) == 0 or tiles_y[-1] + self.tile_size < h:
            tiles_y.append(max(0, h - self.tile_size))
        if len(tiles_x) == 0 or tiles_x[-1] + self.tile_size < w:
            tiles_x.append(max(0, w - self.tile_size))

        # Remove duplicates and sort
        tiles_y = sorted(set(tiles_y))
        tiles_x = sorted(set(tiles_x))

        # Output and weight accumulators
        output = np.zeros((h, w, 3), dtype=np.float32)
        weights = np.zeros((h, w), dtype=np.float32)

        for y in tiles_y:
            for x in tiles_x:
                # Extract tile (may be smaller at edges)
                tile_h = min(self.tile_size, h - y)
                tile_w = min(self.tile_size, w - x)
                tile = image_rgb[y:y + tile_h, x:x + tile_w]

                # Process tile
                processed = self._process_single(tile)
                processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB).astype(np.float32)

                # Create blend weight matching tile size
                blend = self._create_blend_weight(tile_h, tile_w)

                # Accumulate with blending
                output[y:y + tile_h, x:x + tile_w] += processed * blend[:, :, np.newaxis]
                weights[y:y + tile_h, x:x + tile_w] += blend

        # Normalize by weights
        weights = np.maximum(weights, 1e-6)
        output = output / weights[:, :, np.newaxis]
        output = output.clip(0, 255).astype(np.uint8)

        return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    def _create_blend_weight(self, height: int, width: int = None) -> np.ndarray:
        """Create a 2D cosine window for tile blending."""
        if width is None:
            width = height
        y = np.linspace(0, np.pi, height)
        x = np.linspace(0, np.pi, width)
        window_y = (1 - np.cos(y)) / 2
        window_x = (1 - np.cos(x)) / 2
        window_2d = np.outer(window_y, window_x)
        return window_2d.astype(np.float32)


def process_image(derainer: DeRainer, input_path: str, output_path: str):
    """Process a single image."""
    image = cv2.imread(input_path)
    if image is None:
        print(f"Error: Could not read {input_path}")
        return

    result = derainer.process(image)
    cv2.imwrite(output_path, result)
    print(f"Saved: {output_path}")


def process_directory(derainer: DeRainer, input_dir: str, output_dir: str):
    """Process all images in a directory."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    images = [f for f in input_path.iterdir() if f.suffix.lower() in extensions]

    print(f"Found {len(images)} images")

    for img_path in sorted(images):
        out_path = output_path / f"derained_{img_path.name}"
        process_image(derainer, str(img_path), str(out_path))


def process_video(derainer: DeRainer, input_path: str, output_path: str):
    """Process a video file."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open {input_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Create writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    print(f"Processing {total_frames} frames...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        result = derainer.process(frame)
        writer.write(result)

        if frame_count % 30 == 0:
            print(f"  Processed {frame_count}/{total_frames} frames")

    cap.release()
    writer.release()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Remove rain/water droplets from images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input image, directory, or video"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output path (default: input_derained.ext)"
    )
    parser.add_argument(
        "--model", "-m",
        default="derainer_output/best_derainer.pth",
        help="Path to trained model"
    )
    parser.add_argument(
        "--model-type",
        default="unet",
        choices=["unet", "resnet"],
        help="Model architecture"
    )
    parser.add_argument(
        "--device", "-d",
        default="cuda",
        help="Inference device"
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=512,
        help="Tile size for large images"
    )

    args = parser.parse_args()

    # Initialize derainer
    derainer = DeRainer(
        model_path=args.model,
        model_type=args.model_type,
        device=args.device,
        tile_size=args.tile_size
    )

    input_path = Path(args.input)

    # Determine output path
    if args.output:
        output = args.output
    else:
        if input_path.is_dir():
            output = str(input_path) + "_derained"
        else:
            output = f"{input_path.stem}_derained{input_path.suffix}"

    # Process based on input type
    if input_path.is_dir():
        process_directory(derainer, str(input_path), output)
    elif input_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv'}:
        process_video(derainer, str(input_path), output)
    else:
        process_image(derainer, str(input_path), output)


if __name__ == "__main__":
    main()
