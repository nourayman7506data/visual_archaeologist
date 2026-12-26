import json
import cv2
import numpy as np
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "features_output"

# Feature settings
ORB_FEATURES = 500
SIDE_WIDTH = 5

def extract_orb_features(gray_image, orb):
    """Extract ORB keypoints and descriptors from a grayscale image."""

    keypoints, descriptors = orb.detectAndCompute(gray_image, None)

    if descriptors is None:
        descriptors = np.empty((0, 32), dtype=np.uint8)

    keypoint_data = np.array([
        [
            point.pt[0],
            point.pt[1],
            point.size,
            point.angle,
            point.response
        ]
        for point in keypoints
    ], dtype=np.float32)

    if len(keypoint_data) == 0:
        keypoint_data = np.empty((0, 5), dtype=np.float32)

    return keypoint_data, descriptors


def extract_side_features(gray_image, edge_mask):
    """Extract grayscale and edge information from the four sides."""

    side_features = {
        "top_gray": np.mean(gray_image[:SIDE_WIDTH, :], axis=0),
        "top_edges": np.mean(edge_mask[:SIDE_WIDTH, :], axis=0),

        "bottom_gray": np.mean(gray_image[-SIDE_WIDTH:, :], axis=0),
        "bottom_edges": np.mean(edge_mask[-SIDE_WIDTH:, :], axis=0),

        "left_gray": np.mean(gray_image[:, :SIDE_WIDTH], axis=1),
        "left_edges": np.mean(edge_mask[:, :SIDE_WIDTH], axis=1),

        "right_gray": np.mean(gray_image[:, -SIDE_WIDTH:], axis=1),
        "right_edges": np.mean(edge_mask[:, -SIDE_WIDTH:], axis=1)
    }

    return side_features


def extract_all_features(gray_image, edge_image, orb):
    """Extract all visual features from one fragment."""

    keypoints, descriptors = extract_orb_features(gray_image, orb)

    # Convert the edge image to a binary mask
    edge_mask = edge_image > 0

    # Edge features
    edge_density = np.count_nonzero(edge_mask) / edge_mask.size

    horizontal_distribution = np.mean(edge_mask, axis=1)
    vertical_distribution = np.mean(edge_mask, axis=0)

    # Side features
    side_features = extract_side_features(gray_image, edge_mask)

    features = {
        "keypoints": keypoints,
        "descriptors": descriptors,
        "edge_density": float(edge_density),
        "horizontal_distribution": horizontal_distribution,
        "vertical_distribution": vertical_distribution
    }

    features.update(side_features)

    return features


def process_sample(sample_dir, orb):
    """Process all fragments belonging to one sample."""

    gray_dir = sample_dir / "gray"
    edges_dir = sample_dir / "edges"

    if not gray_dir.exists():
        raise FileNotFoundError(f"Gray directory not found: {gray_dir}")

    if not edges_dir.exists():
        raise FileNotFoundError(f"Edges directory not found: {edges_dir}")

    all_features = {}

    summary = {
        "sample_name": sample_dir.name,
        "total_fragments": 0,
        "fragments": {}
    }

    fragment_paths = sorted(gray_dir.glob("fragment_*.png"))

    if not fragment_paths:
        raise FileNotFoundError(
            f"No processed fragments found in: {gray_dir}"
        )

    for fragment_path in fragment_paths:

        fragment_name = fragment_path.stem
        edge_path = edges_dir / fragment_path.name

        gray_image = cv2.imread(
            str(fragment_path),
            cv2.IMREAD_GRAYSCALE
        )

        edge_image = cv2.imread(
            str(edge_path),
            cv2.IMREAD_GRAYSCALE
        )

        if gray_image is None:
            raise FileNotFoundError(
                f"Could not read: {fragment_path}"
            )

        if edge_image is None:
            raise FileNotFoundError(
                f"Could not read: {edge_path}"
            )

        if gray_image.shape != edge_image.shape:
            raise ValueError(
                f"Image dimensions do not match for {fragment_name}"
            )

        features = extract_all_features(
            gray_image,
            edge_image,
            orb
        )

        # Store features using the fragment name
        for feature_name, feature_value in features.items():

            key = fragment_name + "_" + feature_name
            all_features[key] = feature_value

        # Store a short summary
        summary["fragments"][fragment_name] = {
            "keypoint_count": len(features["keypoints"]),
            "edge_density": features["edge_density"],
            "descriptor_shape": list(features["descriptors"].shape)
        }

        summary["total_fragments"] += 1

    return all_features, summary


def process_dataset():
    """Extract and save features for all processed samples."""

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Processed data directory not found: {INPUT_DIR}"
        )

    sample_dirs = sorted(
        folder for folder in INPUT_DIR.iterdir()
        if folder.is_dir()
    )

    if not sample_dirs:
        raise FileNotFoundError(
            f"No samples found in: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Feature Extraction started!")
    print("Input directory:", INPUT_DIR)
    print("Total samples found:", len(sample_dirs))

    # Create ORB detector once and reuse it
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)

    for sample_dir in sample_dirs:

        print("\nProcessing:", sample_dir.name)

        all_features, summary = process_sample(
            sample_dir,
            orb
        )

        sample_output_dir = OUTPUT_DIR / sample_dir.name
        sample_output_dir.mkdir(parents=True, exist_ok=True)

        # Save numerical features
        np.savez_compressed(
            sample_output_dir / "features.npz",
            **all_features
        )

        # Save summary
        with open(
            sample_output_dir / "features_summary.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("Fragments processed:", summary["total_fragments"])
        print("Features saved successfully!")

    print("\nFeature extraction completed!")


if __name__ == "__main__":
    process_dataset()
