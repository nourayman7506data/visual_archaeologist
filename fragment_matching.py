import json
from pathlib import Path
import cv2
import numpy as np

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
FEATURES_DIR = PROJECT_ROOT / "features_output"
OUTPUT_DIR = PROJECT_ROOT / "matching_output"

def resolve_project_path(path: str | Path) -> Path:
    """Resolve a relative path from the project root."""

    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def load_sample(
    sample_name: str,
    features_root: str | Path = "features_output"
) -> dict:
    """Load and organize the feature data of one sample."""

    root_path = resolve_project_path(features_root)
    sample_dir = root_path / sample_name

    npz_path = sample_dir / "features.npz"
    summary_path = sample_dir / "features_summary.json"

    if not npz_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {npz_path}"
        )

    summary = {}

    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as file:
            summary = json.load(file)

    with np.load(npz_path, allow_pickle=False) as npz_data:

        total_fragments = int(
            summary.get("total_fragments", 16)
        )

        fragments = {}

        for idx in range(total_fragments):

            prefix = f"fragment_{idx:02d}"

            required_keys = [
                f"{prefix}_keypoints",
                f"{prefix}_descriptors",
                f"{prefix}_edge_density",
                f"{prefix}_top_gray",
                f"{prefix}_top_edges",
                f"{prefix}_bottom_gray",
                f"{prefix}_bottom_edges",
                f"{prefix}_left_gray",
                f"{prefix}_left_edges",
                f"{prefix}_right_gray",
                f"{prefix}_right_edges",
                f"{prefix}_horizontal_distribution",
                f"{prefix}_vertical_distribution",
            ]

            missing_keys = [
                key for key in required_keys
                if key not in npz_data
            ]

            if missing_keys:
                raise KeyError(
                    f"Missing features for {prefix}: {missing_keys}"
                )

            fragments[idx] = {
                "id": idx,
                "name": prefix,

                "keypoints": npz_data[f"{prefix}_keypoints"],
                "descriptors": npz_data[f"{prefix}_descriptors"],

                "edge_density": float(
                    npz_data[f"{prefix}_edge_density"]
                ),

                "sides": {
                    "top": {
                        "gray": npz_data[f"{prefix}_top_gray"],
                        "edges": npz_data[f"{prefix}_top_edges"],
                    },
                    "bottom": {
                        "gray": npz_data[f"{prefix}_bottom_gray"],
                        "edges": npz_data[f"{prefix}_bottom_edges"],
                    },
                    "left": {
                        "gray": npz_data[f"{prefix}_left_gray"],
                        "edges": npz_data[f"{prefix}_left_edges"],
                    },
                    "right": {
                        "gray": npz_data[f"{prefix}_right_gray"],
                        "edges": npz_data[f"{prefix}_right_edges"],
                    },
                },

                "distributions": {
                    "horizontal": npz_data[
                        f"{prefix}_horizontal_distribution"
                    ],
                    "vertical": npz_data[
                        f"{prefix}_vertical_distribution"
                    ],
                },
            }

    return {
        "sample_name": sample_name,
        "total_fragments": total_fragments,
        "summary": summary,
        "fragments": fragments,
    }


def compute_edge_compatibility(
    frag_a: dict,
    side_a: str,
    frag_b: dict,
    side_b: str,
    gray_weight: float = 0.7,
    edge_weight: float = 0.3,
) -> float:
    """Calculate the compatibility score between two fragment sides."""

    gray_a = np.asarray(
        frag_a["sides"][side_a]["gray"],
        dtype=np.float32
    )

    gray_b = np.asarray(
        frag_b["sides"][side_b]["gray"],
        dtype=np.float32
    )

    edges_a = np.asarray(
        frag_a["sides"][side_a]["edges"],
        dtype=np.float32
    )

    edges_b = np.asarray(
        frag_b["sides"][side_b]["edges"],
        dtype=np.float32
    )

    # Check that corresponding sides have matching dimensions
    if gray_a.shape != gray_b.shape:
        raise ValueError(
            f"Grayscale side dimensions do not match: "
            f"{gray_a.shape} vs {gray_b.shape}"
        )

    if edges_a.shape != edges_b.shape:
        raise ValueError(
            f"Edge side dimensions do not match: "
            f"{edges_a.shape} vs {edges_b.shape}"
        )

    if gray_a.size == 0 or edges_a.size == 0:
        raise ValueError("Cannot compare empty fragment sides.")

    if gray_weight < 0 or edge_weight < 0:
        raise ValueError("Feature weights cannot be negative.")

    total_weight = gray_weight + edge_weight

    if total_weight == 0:
        raise ValueError("The total feature weight cannot be zero.")

    # Grayscale compatibility
    gray_diff = np.mean(
        np.abs(gray_a - gray_b)
    ) / 255.0

    gray_score = float(
        np.clip(1.0 - gray_diff, 0.0, 1.0)
    )

    # Edge compatibility
    max_edge_val = max(
        float(np.max(edges_a)),
        float(np.max(edges_b)),
        1.0
    )

    norm_edges_a = edges_a / max_edge_val
    norm_edges_b = edges_b / max_edge_val

    edge_diff = np.mean(
        np.abs(norm_edges_a - norm_edges_b)
    )

    edge_score = float(
        np.clip(1.0 - edge_diff, 0.0, 1.0)
    )

    # Combine grayscale and edge scores
    score = (
        gray_weight * gray_score +
        edge_weight * edge_score
    ) / total_weight

    return float(np.clip(score, 0.0, 1.0))


def compute_orb_compatibility(
    frag_a: dict,
    frag_b: dict,
    max_good_matches: int = 20
) -> float | None:
    """Calculate ORB descriptor compatibility between two fragments."""

    desc_a = frag_a.get("descriptors")
    desc_b = frag_b.get("descriptors")

    if desc_a is None or desc_b is None:
        return None

    desc_a = np.asarray(desc_a)
    desc_b = np.asarray(desc_b)

    if desc_a.ndim != 2 or desc_b.ndim != 2:
        return None

    if len(desc_a) < 2 or len(desc_b) < 2:
        return None

    if desc_a.dtype != np.uint8:
        desc_a = desc_a.astype(np.uint8)

    if desc_b.dtype != np.uint8:
        desc_b = desc_b.astype(np.uint8)

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=True
    )

    matches = matcher.match(desc_a, desc_b)

    if not matches:
        return 0.0

    good_matches = [
        match for match in matches
        if match.distance < 60
    ]

    score = len(good_matches) / float(max_good_matches)

    return float(np.clip(score, 0.0, 1.0))


def build_matching_matrices(
    sample: dict,
    orb_weight: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Build horizontal and vertical fragment compatibility matrices."""

    if not 0.0 <= orb_weight <= 1.0:
        raise ValueError("ORB weight must be between 0 and 1.")

    fragments = sample["fragments"]
    n = len(fragments)

    horizontal_matrix = np.zeros(
        (n, n),
        dtype=np.float32
    )

    vertical_matrix = np.zeros(
        (n, n),
        dtype=np.float32
    )

    edge_weight = 1.0 - orb_weight

    for i in range(n):
        for j in range(n):

            if i == j:
                horizontal_matrix[i, j] = -1.0
                vertical_matrix[i, j] = -1.0
                continue

            # Compare the right side of A with the left side of B
            h_edge = compute_edge_compatibility(
                fragments[i],
                "right",
                fragments[j],
                "left"
            )

            # Compare the bottom side of A with the top side of B
            v_edge = compute_edge_compatibility(
                fragments[i],
                "bottom",
                fragments[j],
                "top"
            )

            # Calculate the ORB compatibility score
            orb_score = compute_orb_compatibility(
                fragments[i],
                fragments[j]
            )

            if orb_score is not None:

                h_score = (
                    edge_weight * h_edge +
                    orb_weight * orb_score
                )

                v_score = (
                    edge_weight * v_edge +
                    orb_weight * orb_score
                )

            else:
                h_score = h_edge
                v_score = v_edge

            horizontal_matrix[i, j] = float(
                np.clip(h_score, 0.0, 1.0)
            )

            vertical_matrix[i, j] = float(
                np.clip(v_score, 0.0, 1.0)
            )

    return horizontal_matrix, vertical_matrix


def rank_candidates(
    matrix: np.ndarray,
    top_k: int = 3
) -> dict[int, list[tuple[int, float]]]:
    """Rank the most compatible candidate fragments for each fragment."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    n = matrix.shape[0]
    rankings = {}

    for i in range(n):

        candidates = [
            (j, float(matrix[i, j]))
            for j in range(n)
            if j != i and matrix[i, j] >= 0.0
        ]

        candidates.sort(
            key=lambda item: item[1],
            reverse=True
        )

        rankings[i] = candidates[:top_k]

    return rankings


def list_samples(
    features_root: str | Path = "features_output"
) -> list[str]:
    """Return the sorted names of all available feature samples."""

    root_path = resolve_project_path(features_root)

    if not root_path.exists():
        raise FileNotFoundError(
            f"Features directory not found: {root_path}"
        )

    return sorted([
        folder.name
        for folder in root_path.iterdir()
        if folder.is_dir()
        and (folder / "features.npz").exists()
    ])


def process_all_samples(
    features_root: str | Path = "features_output",
    output_dir: str | Path = "matching_output",
    orb_weight: float = 0.15,
    top_k: int = 3,
) -> dict[str, dict]:
    """Process all samples and save matching matrices and rankings."""

    if not 0.0 <= orb_weight <= 1.0:
        raise ValueError("ORB weight must be between 0 and 1.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    out_root = resolve_project_path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    sample_names = list_samples(features_root)

    if not sample_names:
        raise FileNotFoundError(
            "No feature samples were found."
        )

    all_results = {}

    for sample_name in sample_names:

        print(f"\nProcessing sample: {sample_name}")

        sample = load_sample(
            sample_name,
            features_root=features_root
        )

        h_mat, v_mat = build_matching_matrices(
            sample,
            orb_weight=orb_weight
        )

        h_top = rank_candidates(
            h_mat,
            top_k=top_k
        )

        v_top = rank_candidates(
            v_mat,
            top_k=top_k
        )

        sample_out_dir = out_root / sample_name
        sample_out_dir.mkdir(parents=True, exist_ok=True)

        # Save compatibility matrices
        np.savez_compressed(
            sample_out_dir / "matching_matrices.npz",
            horizontal_matrix=h_mat,
            vertical_matrix=v_mat,
        )

        # Prepare candidate rankings
        rankings_payload = {
            "sample_name": sample_name,
            "total_fragments": sample["total_fragments"],
            "orb_weight": orb_weight,
            "top_k": top_k,

            "horizontal_top_candidates": {
                str(fragment_id): [
                    {
                        "candidate": candidate,
                        "score": score
                    }
                    for candidate, score in items
                ]
                for fragment_id, items in h_top.items()
            },

            "vertical_top_candidates": {
                str(fragment_id): [
                    {
                        "candidate": candidate,
                        "score": score
                    }
                    for candidate, score in items
                ]
                for fragment_id, items in v_top.items()
            },
        }

        with (
            sample_out_dir / "matching_rankings.json"
        ).open("w", encoding="utf-8") as file:

            json.dump(
                rankings_payload,
                file,
                indent=4,
                ensure_ascii=False
            )

        all_results[sample_name] = {
            "horizontal_matrix": h_mat,
            "vertical_matrix": v_mat,
            "horizontal_top": h_top,
            "vertical_top": v_top,
        }

        print("Fragments processed:", sample["total_fragments"])
        print("Matching results saved successfully!")

    return all_results


if __name__ == "__main__":

    samples = list_samples()
    results = process_all_samples()

    print("\nMatching completed!")
    print("Total samples found:", len(samples))
    print("Processed samples count:", len(results))
