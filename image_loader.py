from pathlib import Path
from typing import List
import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

def list_image_files(input_dir: str | Path) -> List[Path]:
    """Return sorted image paths from input_dir."""

    input_path = Path(input_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_path}"
        )

    files = [
        path for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    return sorted(files)


def load_image(path: str | Path) -> np.ndarray:
    """Read an image without changing its original dimensions."""

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read image: {path}")

    return image


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Save an image without resizing it."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not save image: {path}")
