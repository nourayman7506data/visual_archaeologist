from __future__ import annotations

import argparse
import csv
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import reconstruction as R
from dataset_generator import split_into_fragments
from image_loader import load_image, list_image_files

GRID = R.GRID
N = R.N


def position_error(grid, gt) -> float:
    """Average Manhattan distance between predicted and correct positions."""

    predicted = np.asarray(grid, dtype=int).flatten()
    expected = np.asarray(gt, dtype=int).flatten()

    position_of = {piece: index for index, piece in enumerate(predicted)}

    total = 0
    for correct_index, piece in enumerate(expected):
        predicted_index = position_of[piece]
        total += abs(predicted_index // GRID - correct_index // GRID)
        total += abs(predicted_index % GRID - correct_index % GRID)

    return total / len(expected)


def summarize(rows):
    """Aggregate the per-trial rows into one summary dictionary."""

    if not rows:
        return {}

    accuracies = [row["piece_accuracy"] for row in rows]
    exact = [row["exact_match"] for row in rows]
    errors = [row["mean_position_error"] for row in rows]
    times = [row["seconds"] for row in rows]

    return {
        "trials": len(rows),
        "mean_piece_accuracy": float(np.mean(accuracies)),
        "median_piece_accuracy": float(np.median(accuracies)),
        "min_piece_accuracy": float(np.min(accuracies)),
        "max_piece_accuracy": float(np.max(accuracies)),
        "solved_rate": float(np.mean(exact)),
        "solved_count": int(np.sum(exact)),
        "mean_position_error": float(np.mean(errors)),
        "mean_seconds": float(np.mean(times)),
    }


def evaluate_saved_samples(generated_dir: Path):
    """Rebuild every generated sample and score it against metadata.json."""

    rows = []

    for name in R.list_available_samples(generated_dir):

        sample_dir = generated_dir / name

        started = time.perf_counter()
        _, _, grid, _, accuracy = R.reconstruct_from_saved_sample(
            name, generated_root=str(generated_dir)
        )
        seconds = time.perf_counter() - started

        gt = R.load_ground_truth(sample_dir)

        if accuracy is None:
            continue

        rows.append(
            {
                "mode": "saved_sample",
                "image": name,
                "shuffle_seed": "",
                "piece_accuracy": round(float(accuracy), 4),
                "exact_match": int(round(float(accuracy), 4) == 1.0),
                "mean_position_error": round(position_error(grid, gt), 3),
                "seconds": round(seconds, 2),
            }
        )

        print(
            f"[sample] {name:<45} accuracy={accuracy:.3f}  "
            f"time={seconds:.2f}s"
        )

    return rows


def evaluate_extra_shuffles(input_dir: Path, shuffles: int, seed: int):
    """Split every original image and rebuild it under `shuffles` new shuffles."""

    rows = []
    rng = random.Random(seed)

    for image_path in list_image_files(input_dir):

        image = load_image(image_path)
        fragments = split_into_fragments(image, GRID)
        crops = [crop for _, _, crop in fragments]

        for trial in range(shuffles):

            indices = list(range(N))
            rng.shuffle(indices)

            pieces = [crops[index] for index in indices]
            gt = np.argsort(indices)

            started = time.perf_counter()
            grid, _, accuracy = R.reconstruct_from_pieces(pieces, gt=gt)
            seconds = time.perf_counter() - started

            rows.append(
                {
                    "mode": "extra_shuffle",
                    "image": image_path.stem,
                    "shuffle_seed": seed + trial,
                    "piece_accuracy": round(float(accuracy), 4),
                    "exact_match": int(round(float(accuracy), 4) == 1.0),
                    "mean_position_error": round(position_error(grid, gt), 3),
                    "seconds": round(seconds, 2),
                }
            )

        trial_rows = [row for row in rows if row["image"] == image_path.stem]
        print(
            f"[shuffles] {image_path.stem:<40} "
            f"mean_accuracy={np.mean([r['piece_accuracy'] for r in trial_rows]):.3f} "
            f"({shuffles} trials)"
        )

    return rows



def evaluate_stress_test(shuffles: int = 5, seed: int = 7):
    """Rebuild low-information synthetic images to show where the method breaks."""

    import cv2

    size = 400
    cases = {}

    gradient = np.tile(np.linspace(0, 255, size).astype(np.uint8), (size, 1))
    cases["smooth gradient"] = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)

    noise_rng = np.random.default_rng(seed)
    cases["random noise"] = noise_rng.integers(0, 255, (size, size, 3), dtype=np.uint8)

    board = np.zeros((size, size, 3), np.uint8)
    for row in range(0, size, 20):
        for col in range(0, size, 20):
            if (row // 20 + col // 20) % 2 == 0:
                board[row:row + 20, col:col + 20] = 255
    cases["repetitive checkerboard"] = board

    cases["blank gray"] = np.full((size, size, 3), 128, np.uint8)

    rows = []
    rng = random.Random(seed)

    for name, image in cases.items():

        crops = [crop for _, _, crop in split_into_fragments(image, GRID)]
        accuracies = []

        for _ in range(shuffles):

            indices = list(range(N))
            rng.shuffle(indices)

            pieces = [crops[index] for index in indices]
            gt = np.argsort(indices)

            started = time.perf_counter()
            grid, _, accuracy = R.reconstruct_from_pieces(pieces, gt=gt)
            seconds = time.perf_counter() - started

            accuracies.append(accuracy)

            rows.append(
                {
                    "mode": "stress_test",
                    "image": name,
                    "shuffle_seed": "",
                    "piece_accuracy": round(float(accuracy), 4),
                    "exact_match": int(round(float(accuracy), 4) == 1.0),
                    "mean_position_error": round(position_error(grid, gt), 3),
                    "seconds": round(seconds, 2),
                }
            )

        print(f"[stress] {name:<26} mean_accuracy={np.mean(accuracies):.3f}")

    return rows


def write_csv(rows, path: Path) -> None:
    fieldnames = [
        "mode", "image", "shuffle_seed",
        "piece_accuracy", "exact_match", "mean_position_error", "seconds",
    ]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_markdown(rows, summary, path: Path, shuffles: int, seed: int) -> None:
    lines = [
        "# Visual Archaeologist - Evaluation Summary",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Trials: {summary.get('trials', 0)}"
        + (f" (extra shuffles: {shuffles} per image, seed {seed})" if shuffles else ""),
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Mean piece accuracy | {summary.get('mean_piece_accuracy', 0):.2%} |",
        f"| Median piece accuracy | {summary.get('median_piece_accuracy', 0):.2%} |",
        f"| Best trial | {summary.get('max_piece_accuracy', 0):.2%} |",
        f"| Worst trial | {summary.get('min_piece_accuracy', 0):.2%} |",
        f"| Fully solved images | {summary.get('solved_count', 0)} / {summary.get('trials', 0)}"
        f" ({summary.get('solved_rate', 0):.2%}) |",
        f"| Mean position error (cells) | {summary.get('mean_position_error', 0):.2f} |",
        f"| Mean reconstruction time | {summary.get('mean_seconds', 0):.2f} s |",
        "",
        "## Per trial",
        "",
        "| Image | Mode | Seed | Piece accuracy | Exact match | Position error | Time (s) |",
        "|---|---|---|---|---|---|---|",
    ]

    for row in rows:
        lines.append(
            f"| {row['image']} | {row['mode']} | {row['shuffle_seed']} | "
            f"{row['piece_accuracy']:.2%} | {row['exact_match']} | "
            f"{row['mean_position_error']} | {row['seconds']} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the reconstruction pipeline")

    parser.add_argument("--generated-dir", default=R.GENERATED_DIR)
    parser.add_argument("--input-dir", default="data/original")
    parser.add_argument("--shuffles", type=int, default=0,
                        help="extra random shuffles per original image")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--csv", default="evaluation_results.csv")
    parser.add_argument("--md", default="evaluation_summary.md")
    parser.add_argument("--skip-saved", action="store_true",
                        help="do not evaluate the saved samples in data/generated")
    parser.add_argument("--stress", action="store_true",
                        help="also run low-information synthetic cases (failure analysis)")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    rows = []

    if not args.skip_saved:
        rows += evaluate_saved_samples(Path(args.generated_dir))

    if args.shuffles > 0:
        rows += evaluate_extra_shuffles(Path(args.input_dir), args.shuffles, args.seed)

    if args.stress:
        rows += evaluate_stress_test(5, args.seed)

    if not rows:
        print("No trials were run. Generate a dataset first: python dataset_generator.py")
        return

    summary = summarize(rows)

    write_csv(rows, Path(args.csv))
    write_summary_markdown(rows, summary, Path(args.md), args.shuffles, args.seed)

    print()
    print("=" * 62)
    print(f"Trials                : {summary['trials']}")
    print(f"Mean piece accuracy   : {summary['mean_piece_accuracy']:.2%}")
    print(f"Median piece accuracy : {summary['median_piece_accuracy']:.2%}")
    print(f"Fully solved          : {summary['solved_count']}/{summary['trials']} "
          f"({summary['solved_rate']:.2%})")
    print(f"Mean position error   : {summary['mean_position_error']:.2f} cells")
    print(f"Mean time per image   : {summary['mean_seconds']:.2f} s")
    print("=" * 62)
    print(f"Saved: {args.csv} and {args.md}")


if __name__ == "__main__":
    main()
