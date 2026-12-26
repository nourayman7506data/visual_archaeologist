import json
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
    """Calculate the fraction of correctly positioned pieces."""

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


# ---------- 4) Option 1: Saved Sample ----------

def list_available_samples(generated_root=GENERATED_DIR):
    """Return available generated samples."""

    root = Path(generated_root)

    if not root.exists():
        return []

    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and (path / "shuffled").is_dir()
    )


def load_ground_truth(sample_dir):
    """Load the correct arrangement from sample metadata."""

    meta_path = Path(sample_dir) / "metadata.json"

    if not meta_path.exists():
        return None

    meta = json.loads(
        meta_path.read_text(encoding="utf-8")
    )

    if "shuffle_order" in meta:

        shuffle_order = np.asarray(
            meta["shuffle_order"],
            dtype=int
        )

        if (
            shuffle_order.shape == (N,)
            and sorted(shuffle_order.tolist()) == list(range(N))
        ):
            return np.argsort(shuffle_order)

        raise ValueError("Invalid shuffle_order in metadata.")

    fragments = meta.get("fragments", [])

    if len(fragments) == N:

        gt = [-1] * N

        for item in fragments:

            original_position = int(item["original_position"])
            shuffled_position = int(item["shuffled_position"])

            if not (0 <= original_position < N):
                raise ValueError("Invalid original_position in metadata.")

            if not (0 <= shuffled_position < N):
                raise ValueError("Invalid shuffled_position in metadata.")

            gt[original_position] = shuffled_position

        if sorted(gt) == list(range(N)):
            return np.array(gt, dtype=int)

    return None


def reconstruct_from_saved_sample(
    sample_name,
    generated_root=GENERATED_DIR,
    matching_root=MATCHING_DIR,
    orb_weight=ORB_WEIGHT
):
    """Return original image, pieces, grid, reconstructed image, and accuracy."""

    sample_dir = Path(generated_root) / sample_name

    shuffled_dir = sample_dir / "shuffled"

    paths = sorted(shuffled_dir.glob("fragment_*.png"))

    if len(paths) != N:
        raise FileNotFoundError(
            f"Expected {N} pieces in {shuffled_dir}, found {len(paths)}."
        )

    pieces = []

    for path in paths:

        piece = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR
        )

        if piece is None:
            raise ValueError(f"Could not read image: {path}")

        pieces.append(piece)

    original_path = sample_dir / "original" / "image.png"

    original_image = None

    if original_path.exists():

        original_image = cv2.imread(
            str(original_path),
            cv2.IMREAD_COLOR
        )

        if original_image is None:
            raise ValueError(f"Could not read original image: {original_path}")

    gt = load_ground_truth(sample_dir)

    H, V = None, None

    matrix_path = (
        Path(matching_root)
        / sample_name
        / "matching_matrices.npz"
    )

    if matrix_path.exists():

        with np.load(matrix_path, allow_pickle=False) as mats:

            if (
                "horizontal_matrix" in mats.files
                and "vertical_matrix" in mats.files
            ):

                H = mats["horizontal_matrix"].astype(float)
                V = mats["vertical_matrix"].astype(float)

    grid, reconstructed_image, accuracy = reconstruct_from_pieces(
        pieces,
        gt=gt,
        H=H,
        V=V,
        orb_weight=orb_weight
    )

    return (
        original_image,
        pieces,
        grid,
        reconstructed_image,
        accuracy
    )


# ---------- 5) Option 2: Uploaded User Image ----------

def extract_scattered_pieces(
    photo_bgr,
    expected_count=N,
    bg_is_light=None,
    min_area_ratio=0.005
):
    """Extract pieces scattered on a plain background."""

    if photo_bgr is None or photo_bgr.size == 0:
        raise ValueError("Invalid uploaded image.")

    gray = cv2.cvtColor(
        photo_bgr,
        cv2.COLOR_BGR2GRAY
    )

    if bg_is_light is None:

        border = np.concatenate([
            gray[0],
            gray[-1],
            gray[:, 0],
            gray[:, -1]
        ])

        bg_is_light = float(np.median(border)) > 127

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    thresh_type = (
        cv2.THRESH_BINARY_INV
        if bg_is_light
        else cv2.THRESH_BINARY
    )

    _, mask = cv2.threshold(
        blur,
        0,
        255,
        thresh_type + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = (
        photo_bgr.shape[0]
        * photo_bgr.shape[1]
        * min_area_ratio
    )

    boxes = [
        cv2.boundingRect(contour)
        for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]

    if len(boxes) != expected_count:
        raise ValueError(
            f"Detected {len(boxes)} pieces, expected {expected_count}."
        )

    boxes.sort(key=lambda box: (box[1], box[0]))

    pieces = [
        photo_bgr[y:y + h, x:x + w].copy()
        for x, y, w, h in boxes
    ]

    return validate_piece_dimensions(pieces)


def split_shuffled_grid_image(image_bgr):
    """Split a shuffled 4x4 grid image without resizing or cropping."""

    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Invalid uploaded image.")

    height, width = image_bgr.shape[:2]

    if height % GRID != 0 or width % GRID != 0:
        raise ValueError(
            "Image dimensions must be divisible by 4. "
            "The image will not be resized or cropped."
        )

    piece_height = height // GRID
    piece_width = width // GRID

    pieces = []

    for row in range(GRID):

        for col in range(GRID):

            piece = image_bgr[
                row * piece_height:(row + 1) * piece_height,
                col * piece_width:(col + 1) * piece_width
            ].copy()

            pieces.append(piece)

    return pieces


def reconstruct_from_scattered_photo(
    photo_bgr,
    bg_is_light=None,
    orb_weight=ORB_WEIGHT
):
    """Reconstruct pieces scattered on a plain background."""

    pieces = extract_scattered_pieces(
        photo_bgr,
        expected_count=N,
        bg_is_light=bg_is_light
    )

    grid, reconstructed_image, _ = reconstruct_from_pieces(
        pieces,
        gt=None,
        orb_weight=orb_weight
    )

    return pieces, grid, reconstructed_image


def reconstruct_from_shuffled_image(
    image_bgr,
    orb_weight=ORB_WEIGHT
):
    """Reconstruct an uploaded shuffled 4x4 grid image."""

    pieces = split_shuffled_grid_image(image_bgr)

    grid, reconstructed_image, _ = reconstruct_from_pieces(
        pieces,
        gt=None,
        orb_weight=orb_weight
    )

    return pieces, grid, reconstructed_image
