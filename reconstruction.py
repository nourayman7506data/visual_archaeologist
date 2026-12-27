from pathlib import Path
import cv2
import numpy as np
import feature_extraction as fe
import fragment_matching as fm
from preprocessing import preprocess_fragment

GRID = 4
N = GRID * GRID

GENERATED_DIR = "data/generated"
MATCHING_DIR = "matching_output"

BLUR_KERNEL = 5
CANNY_LOW = 30
CANNY_HIGH = 90
ORB_WEIGHT = 0.15

# ---------- 1) Arrangement & Optimization ----------

def normalize(S):
    """Normalize scores row-wise and column-wise to reduce hub bias."""

    S = np.asarray(S, dtype=float).copy()

    if S.shape != (N, N):
        raise ValueError(f"Expected a {(N, N)} matrix, got {S.shape}.")

    np.fill_diagonal(S, np.nan)

    row_mean = np.nanmean(S, axis=1, keepdims=True)
    row_std = np.nanstd(S, axis=1, keepdims=True)

    col_mean = np.nanmean(S, axis=0, keepdims=True)
    col_std = np.nanstd(S, axis=0, keepdims=True)

    row_scores = (S - row_mean) / (row_std + 1e-9)
    col_scores = (S - col_mean) / (col_std + 1e-9)

    result = (row_scores + col_scores) / 2.0

    np.fill_diagonal(result, -1e3)

    return np.nan_to_num(
        result,
        nan=-1e3,
        posinf=1e3,
        neginf=-1e3
    )


def grid_score(order, H, V):
    """Calculate the total compatibility score of a 4x4 arrangement."""

    score = 0.0

    for idx, piece_id in enumerate(order):

        row, col = divmod(idx, GRID)

        if col > 0:
            score += float(H[order[idx - 1], piece_id])

        if row > 0:
            score += float(V[order[idx - GRID], piece_id])

    return score


def beam_search(H, V, beam_width=1000):
    """Find a promising arrangement using Beam Search."""

    if beam_width <= 0:
        raise ValueError("beam_width must be greater than zero.")

    beams = [([k], 0.0) for k in range(N)]

    for pos in range(1, N):

        row, col = divmod(pos, GRID)

        candidates = []

        for order, score in beams:

            used = set(order)

            for k in range(N):

                if k in used:
                    continue

                gain = 0.0

                if col > 0:
                    gain += float(H[order[pos - 1], k])

                if row > 0:
                    gain += float(V[order[pos - GRID], k])

                candidates.append(
                    (order + [k], score + gain)
                )

        candidates.sort(key=lambda x: -x[1])

        beams = candidates[:beam_width]

    if not beams:
        raise RuntimeError("Beam Search could not find an arrangement.")

    return beams[0][0]


def refine_by_swaps(order, H, V):
    """Improve the arrangement using pairwise swaps."""

    order = order[:]

    best_score = grid_score(order, H, V)

    improved = True

    while improved:

        improved = False

        for i in range(N):

            for j in range(i + 1, N):

                order[i], order[j] = order[j], order[i]

                new_score = grid_score(order, H, V)

                if new_score > best_score + 1e-9:

                    best_score = new_score
                    improved = True

                else:

                    order[i], order[j] = order[j], order[i]

    return order


def solve_arrangement(H, V, beam_width=1000):
    """Return the reconstructed 4x4 grid of piece indices."""

    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)

    if H.shape != (N, N) or V.shape != (N, N):
        raise ValueError(
            f"Expected {(N, N)} matrices, got H={H.shape}, V={V.shape}."
        )

    if not np.all(np.isfinite(H)) or not np.all(np.isfinite(V)):
        raise ValueError("Matching matrices contain invalid values.")

    H_normalized = normalize(H)
    V_normalized = normalize(V)

    order = beam_search(
        H_normalized,
        V_normalized,
        beam_width=beam_width
    )

    order = refine_by_swaps(
        order,
        H_normalized,
        V_normalized
    )

    return np.array(order, dtype=int).reshape(GRID, GRID)


# ---------- 2) Assembly & Evaluation ----------

def prepare_piece(piece):
    """
    Prepare a piece for assembly without resizing it.
    All pieces must have the same original dimensions.
    """

    if piece is None or not isinstance(piece, np.ndarray):
        raise ValueError("Invalid image piece.")

    if piece.size == 0:
        raise ValueError("An image piece is empty.")

    if piece.ndim == 2:
        piece = cv2.cvtColor(piece, cv2.COLOR_GRAY2BGR)

    elif piece.ndim == 3:

        if piece.shape[2] == 4:
            piece = cv2.cvtColor(piece, cv2.COLOR_BGRA2BGR)

        elif piece.shape[2] != 3:
            raise ValueError(
                f"Unsupported number of image channels: {piece.shape[2]}"
            )

    else:
        raise ValueError("Unsupported image dimensions.")

    return piece


def validate_piece_dimensions(pieces):
    """Check that all pieces have identical dimensions without resizing."""

    if len(pieces) != N:
        raise ValueError(f"Expected {N} pieces, got {len(pieces)}.")

    prepared = [prepare_piece(piece) for piece in pieces]

    reference_shape = prepared[0].shape[:2]

    for idx, piece in enumerate(prepared):

        if piece.shape[:2] != reference_shape:
            raise ValueError(
                f"Piece {idx} has dimensions {piece.shape[:2]}, "
                f"but expected {reference_shape}. "
                "All pieces must have identical dimensions. "
                "Resizing is disabled."
            )

    return prepared


def assemble_image(pieces, grid):
    """Assemble 16 equally sized pieces into a 4x4 image."""

    pieces = validate_piece_dimensions(pieces)

    grid = np.asarray(grid, dtype=int)

    if grid.shape != (GRID, GRID):
        raise ValueError(f"Expected a {(GRID, GRID)} grid.")

    if sorted(grid.flatten().tolist()) != list(range(N)):
        raise ValueError("Grid must contain every piece index exactly once.")

    rows = []

    for row in grid:

        row_pieces = [pieces[k] for k in row]

        rows.append(cv2.hconcat(row_pieces))

    return cv2.vconcat(rows)


def evaluate(grid, gt):

    if gt is None:
        return None

    predicted = np.asarray(grid, dtype=int).flatten()
    expected = np.asarray(gt, dtype=int).flatten()

    if predicted.shape != expected.shape:
        raise ValueError("Prediction and ground truth have different sizes.")

    return float(np.mean(predicted == expected))


# ---------- 3) Pipeline Integration ----------

def compute_hv_from_pieces(pieces, orb_weight=ORB_WEIGHT):
    """Run preprocessing, feature extraction, and fragment matching."""

    pieces = validate_piece_dimensions(pieces)

    orb = cv2.ORB_create(nfeatures=fe.ORB_FEATURES)

    fragments = {}

    for idx, piece in enumerate(pieces):

        prep = preprocess_fragment(
            piece,
            size=None,
            blur_kernel=BLUR_KERNEL,
            canny_low=CANNY_LOW,
            canny_high=CANNY_HIGH,
            border_width=1
        )

        features = fe.extract_all_features(
            prep["gray"],
            prep["edges"],
            orb
        )

        fragments[idx] = {
            "id": idx,
            "name": f"fragment_{idx:02d}",

            "keypoints": features["keypoints"],
            "descriptors": features["descriptors"],

            "edge_density": features["edge_density"],

            "sides": {
                side: {
                    "gray": features[f"{side}_gray"],
                    "edges": features[f"{side}_edges"]
                }
                for side in ("top", "bottom", "left", "right")
            },

            "distributions": {
                "horizontal": features["horizontal_distribution"],
                "vertical": features["vertical_distribution"]
            }
        }

    sample = {
        "sample_name": "runtime",
        "total_fragments": N,
        "fragments": fragments
    }

    return fm.build_matching_matrices(
        sample,
        orb_weight=orb_weight
    )


def reconstruct_from_pieces(
    pieces,
    gt=None,
    H=None,
    V=None,
    orb_weight=ORB_WEIGHT
):
    """Reconstruct 16 pieces using matching matrices."""

    pieces = validate_piece_dimensions(pieces)

    if (H is None) != (V is None):
        raise ValueError(
            "Both horizontal and vertical matrices must be provided together."
        )

    if H is None and V is None:

        H, V = compute_hv_from_pieces(
            pieces,
            orb_weight=orb_weight
        )

    grid = solve_arrangement(H, V)

    reconstructed_image = assemble_image(
        pieces,
        grid
    )

    accuracy = evaluate(grid, gt)

    return grid, reconstructed_image, accuracy


