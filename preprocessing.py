from __future__ import annotations
import argparse
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from image_loader import load_image, save_image

SIDES = ("top", "bottom", "left", "right")
# ----------------------------------------------------------------------------
# Single-image steps
# ----------------------------------------------------------------------------

def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale."""

    if image.ndim == 2:
        return image

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(
    gray: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 0
) -> np.ndarray:
    """Reduce noise before edge detection."""

    if kernel_size <= 0:
        return gray.copy()

    if kernel_size % 2 == 0:
        kernel_size += 1

    return cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigma)


def detect_edges(
    blurred: np.ndarray,
    low: int = 30,
    high: int = 90,
    auto: bool = False,
    auto_sigma: float = 0.33,
) -> np.ndarray:
    """Detect image edges using Canny."""

    if auto:
        median = float(np.median(blurred))

        low = int(max(0, (1.0 - auto_sigma) * median))
        high = int(min(255, (1.0 + auto_sigma) * median))

        high = max(high, low + 1)

    return cv2.Canny(blurred, low, high)


def extract_borders(
    image: np.ndarray,
    width: int = 1
) -> Dict[str, np.ndarray]:
    """Extract the four borders of a fragment."""

    if width < 1:
        raise ValueError("border width must be >= 1")

    if width > min(image.shape[:2]):
        raise ValueError("Border width is larger than the fragment dimensions")

    return {
        "top": image[:width, ...].copy(),
        "bottom": image[-width:, ...].copy(),
        "left": image[:, :width, ...].copy(),
        "right": image[:, -width:, ...].copy(),
    }


def preprocess_fragment(
    image: np.ndarray,
    size: Optional[Tuple[int, int]] = None,
    blur_kernel: int = 5,
    canny_low: int = 30,
    canny_high: int = 90,
    border_width: int = 1,
) -> Dict[str, object]:
    """
    Preprocess one image fragment without resizing by default.

    Returns:
        color: Original BGR image
        gray: Grayscale image
        blurred: Gaussian blurred image
        edges: Canny edge map
        borders: Borders of color, gray and edges representations
    """

    # Resize only if a size is explicitly provided.
    if size is not None:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    gray = to_grayscale(image)

    blurred = apply_gaussian_blur(
        gray,
        blur_kernel
    )

    edges = detect_edges(
        blurred,
        canny_low,
        canny_high
    )

    return {
        "color": image,
        "gray": gray,
        "blurred": blurred,
        "edges": edges,

        "borders": {
            "color": extract_borders(image, border_width),
            "gray": extract_borders(gray, border_width),
            "edges": extract_borders(edges, border_width),
        },
    }


# ----------------------------------------------------------------------------
# Whole-dataset processing
# ----------------------------------------------------------------------------

def make_preview(
    results: List[Dict[str, object]],
    grid_size: int,
    key: str = "edges"
) -> np.ndarray:
    """Create a preview of all fragments in shuffled order."""

    tiles = []

    for item in results:

        tile = item[key]

        if tile.ndim == 2:
            tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)

        tile = cv2.copyMakeBorder(
            tile,
            2, 2, 2, 2,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 255)
        )

        tiles.append(tile)

    rows = [
        np.hstack(
            tiles[r * grid_size:(r + 1) * grid_size]
        )
        for r in range(grid_size)
    ]

    return np.vstack(rows)


def process_sample(
    sample_dir: Path,
    output_dir: Path,
    size: Optional[Tuple[int, int]],
    blur_kernel: int,
    canny_low: int,
    canny_high: int,
    border_width: int,
    save_preview: bool,
) -> int:
    """Process all fragments belonging to one sample."""

    shuffled_dir = sample_dir / "shuffled"

    fragment_files = sorted(
        shuffled_dir.glob("fragment_*.png")
    )

    if not fragment_files:
        raise FileNotFoundError(
            f"No fragments in {shuffled_dir}"
        )

    out = output_dir / sample_dir.name

    results: List[Dict[str, object]] = []

    border_arrays: Dict[str, np.ndarray] = {}

    for file in fragment_files:

        # Load the fragment without resizing when size is None.
        fragment = load_image(file)

        if fragment is None:
            raise ValueError(f"Could not load image: {file}")

        result = preprocess_fragment(
            fragment,
            size=size,
            blur_kernel=blur_kernel,
            canny_low=canny_low,
            canny_high=canny_high,
            border_width=border_width,
        )

        results.append(result)

        # Save all preprocessing outputs.
        for step in ("color", "gray", "blurred", "edges"):

            save_image(
                out / step / file.name,
                result[step]
            )

        # Save extracted borders.
        for rep, sides in result["borders"].items():

            for side, strip in sides.items():

                border_arrays[
                    f"{file.stem}_{side}_{rep}"
                ] = strip

    # Save border data.
    np.savez_compressed(
        out / "borders.npz",
        **border_arrays
    )

    # Save previews.
    if save_preview:

        grid = int(round(len(results) ** 0.5))

        if grid * grid == len(results):

            save_image(
                out / "preview_edges.png",
                make_preview(results, grid, "edges")
            )

            save_image(
                out / "preview_color.png",
                make_preview(results, grid, "color")
            )

    # Copy Ground Truth metadata.
    metadata_file = sample_dir / "metadata.json"

    if metadata_file.exists():

        (out / "metadata.json").write_text(
            metadata_file.read_text(encoding="utf-8"),
            encoding="utf-8"
        )

    return len(results)


# ----------------------------------------------------------------------------
# Dataset processing
# ----------------------------------------------------------------------------

def preprocess_dataset(
    input_dir: str,
    output_dir: str,
    fragment_size: Optional[int] = None,
    blur_kernel: int = 5,
    canny_low: int = 30,
    canny_high: int = 90,
    border_width: int = 1,
    save_preview: bool = True,
) -> None:
    """
    Preprocess all generated samples.

    By default, original fragment dimensions are preserved.
    """

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():

        raise FileNotFoundError(
            f"Input directory does not exist: {input_path}"
        )

    samples = sorted(
        p for p in input_path.iterdir()
        if (p / "shuffled").is_dir()
    )

    if not samples:

        raise FileNotFoundError(
            f"No generated samples found in {input_path}"
        )

    # No resizing by default.
    size = (
        (fragment_size, fragment_size)
        if fragment_size is not None and fragment_size > 0
        else None
    )

    total_fragments = 0
    done = 0

    for sample in samples:

        try:

            count = process_sample(
                sample,
                output_path,
                size,
                blur_kernel,
                canny_low,
                canny_high,
                border_width,
                save_preview,
            )

            total_fragments += count
            done += 1

            print(
                f"Processed: {sample.name} "
                f"({count} fragments)"
            )

        except Exception as error:

            print(
                f"Skipped {sample.name}: {error}"
            )

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = {
        "input_dir": str(input_path),
        "output_dir": str(output_path),
        "fragment_size": fragment_size,
        "resize_applied": size is not None,
        "blur_kernel": blur_kernel,
        "canny_low": canny_low,
        "canny_high": canny_high,
        "border_width": border_width,
        "num_samples": done,
        "num_fragments": total_fragments,
    }

    (output_path / "preprocessing_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        f"\nDone. {done} samples, "
        f"{total_fragments} fragments -> {output_path}"
    )


# ----------------------------------------------------------------------------
# Command-line arguments
# ----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Preprocess image fragments without resizing"
    )

    parser.add_argument(
        "--input-dir",
        default="data/generated"
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed"
    )

    parser.add_argument(
        "--fragment-size",
        type=int,
        default=0,
        help="Resize every fragment to N x N (0 keeps original dimensions)"
    )

    parser.add_argument(
        "--blur-kernel",
        type=int,
        default=5,
        help="Gaussian kernel size (0 = no blur)"
    )

    parser.add_argument(
        "--canny-low",
        type=int,
        default=30
    )

    parser.add_argument(
        "--canny-high",
        type=int,
        default=90
    )

    parser.add_argument(
        "--border-width",
        type=int,
        default=1
    )

    parser.add_argument(
        "--no-preview",
        action="store_true"
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    preprocess_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        fragment_size=args.fragment_size or None,
        blur_kernel=args.blur_kernel,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        border_width=args.border_width,
        save_preview=not args.no_preview,
    )
