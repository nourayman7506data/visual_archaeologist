
from __future__ import annotations

import cv2
import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from image_loader import list_image_files, load_image, save_image


def split_into_fragments(image, grid_size: int) -> List[Tuple[int, int, object]]:
    """Split an image into grid_size x grid_size pieces."""

    height, width = image.shape[:2]

    # Calculate the largest dimensions divisible by grid_size.
    usable_height = (height // grid_size) * grid_size
    usable_width = (width // grid_size) * grid_size

    if usable_height == 0 or usable_width == 0:
        raise ValueError("Image dimensions are too small for the selected grid size")

    # Crop only the extra pixels from the bottom and right edges.
    image = image[:usable_height, :usable_width]

    fragment_height = usable_height // grid_size
    fragment_width = usable_width // grid_size

    fragments = []

    for row in range(grid_size):
        for col in range(grid_size):

            y0 = row * fragment_height
            y1 = (row + 1) * fragment_height

            x0 = col * fragment_width
            x1 = (col + 1) * fragment_width

            crop = image[y0:y1, x0:x1].copy()

            fragments.append((row, col, crop))

    return fragments


def make_one_sample(
    image_path: Path,
    output_dir: Path,
    grid_size: int,
    image_size: int,
    rng: random.Random,
) -> Dict:

    """Create one sample directory and return its metadata."""

    image_id = image_path.stem

    sample_dir = output_dir / image_id
    original_dir = sample_dir / "original"
    shuffled_dir = sample_dir / "shuffled"

    original_dir.mkdir(parents=True, exist_ok=True)
    shuffled_dir.mkdir(parents=True, exist_ok=True)

    # Load the image without resizing.
    image = load_image(image_path)

    if image is None:
        raise ValueError("Could not load image")

    original_height, original_width = image.shape[:2]

    # Split the image while preserving its original dimensions.
    fragments = split_into_fragments(image, grid_size)

    # Get the actual dimensions used after removing extra pixels.
    fragment_height = fragments[0][2].shape[0]
    fragment_width = fragments[0][2].shape[1]

    final_height = fragment_height * grid_size
    final_width = fragment_width * grid_size

    # Save the cropped original image without resizing.
    processed_original = image[:final_height, :final_width]
    save_image(original_dir / "image.png", processed_original)

    indices = list(range(len(fragments)))
    rng.shuffle(indices)

    fragment_metadata = []

    for shuffled_position, original_index in enumerate(indices):

        original_row, original_col, crop = fragments[original_index]

        output_name = f"fragment_{shuffled_position:02d}.png"

        save_image(shuffled_dir / output_name, crop)

        fragment_metadata.append(
            {
                "filename": output_name,
                "shuffled_position": shuffled_position,
                "original_index": original_index,
                "original_row": original_row,
                "original_col": original_col,
                "original_position": original_index,
            }
        )

    metadata = {
        "image_id": image_id,
        "source_filename": image_path.name,
        "source_path": str(image_path),

        "original_image_size": {
            "width": original_width,
            "height": original_height,
        },

        "image_size": {
            "width": final_width,
            "height": final_height,
        },

        "fragment_size": {
            "width": fragment_width,
            "height": fragment_height,
        },

        "removed_pixels": {
            "right": original_width - final_width,
            "bottom": original_height - final_height,
        },

        "grid_size": {
            "rows": grid_size,
            "columns": grid_size,
        },

        "number_of_fragments": grid_size * grid_size,
        "shuffle_order": indices,
        "fragments": fragment_metadata,

        "created_at_utc": datetime.now(timezone.utc).isoformat(),

        "note": (
            "Original image dimensions are preserved as much as possible. "
            "Extra pixels from the bottom and right edges are cropped "
            "only when dimensions are not divisible by grid_size."
        ),
    }

    with (sample_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    return metadata


def generate_dataset(
    input_dir: str,
    output_dir: str,
    grid_size: int = 4,
    image_size: int | None = None,
    seed: int = 42,
) -> None:

    """Generate all samples found in input_dir without resizing images."""

    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    output_path.mkdir(parents=True, exist_ok=True)

    image_files = list_image_files(input_path)

    if not image_files:
        raise FileNotFoundError(f"No supported images found in {input_path}")

    rng = random.Random(seed)

    all_metadata = []

    for image_path in image_files:

        try:

            metadata = make_one_sample(
                image_path=image_path,
                output_dir=output_path,
                grid_size=grid_size,
                image_size=image_size,
                rng=rng,
            )

            all_metadata.append(metadata)

            print(
                f"Generated: {image_path.name} | "
                f"Original size: "
                f"{metadata['original_image_size']['width']}x"
                f"{metadata['original_image_size']['height']} | "
                f"Fragment size: "
                f"{metadata['fragment_size']['width']}x"
                f"{metadata['fragment_size']['height']}"
            )

        except Exception as error:

            print(f"Skipped {image_path}: {error}")

    summary = {
        "input_dir": str(input_path),
        "output_dir": str(output_path),
        "grid_size": grid_size,
        "resize_applied": False,
        "seed": seed,
        "num_source_images": len(all_metadata),
        "num_fragments_per_image": grid_size * grid_size,
        "samples": [item["image_id"] for item in all_metadata],
    }

    with (output_path / "dataset_summary.json").open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=2, ensure_ascii=False)

    print(f"\nDone. Generated {len(all_metadata)} image samples.")

    print(f"Summary: {output_path / 'dataset_summary.json'}")


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Generate shuffled image fragments without resizing"
    )

    parser.add_argument("--input-dir", default="data/original")
    parser.add_argument("--output-dir", default="data/generated")

    parser.add_argument(
        "--grid-size",
        type=int,
        default=4,
        help="4 means 4x4 = 16 fragments",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    generate_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        grid_size=args.grid_size,
        seed=args.seed,
    )
