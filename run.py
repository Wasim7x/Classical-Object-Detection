"""Application entry point.

Start the web interface:
    python run.py

Process one image from the command line (outputs go to output/):
    python run.py --image input/sample_image.jpg

Process and evaluate against ground-truth boxes:
    python run.py --image input/sample_image.jpg --ground-truth input/sample_ground_truth.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config.settings import OUTPUT_DIR, PROJECT_ROOT, SETTINGS
from src.detection import DetectionResult, detect_objects, round_floats
from src.evaluation import evaluate_detections, format_evaluation, load_ground_truth
from src.image_loader import ImageLoadError, load_image
from src.visualization import create_mask_visualization, draw_detections, save_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classical apple and orange detector (OpenCV only, no deep learning)."
    )
    parser.add_argument(
        "--image", type=Path, help="process this image instead of starting the web server"
    )
    parser.add_argument(
        "--ground-truth", type=Path, help="ground-truth JSON for evaluation (with --image)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR, help="folder for CLI outputs"
    )
    parser.add_argument("--host", default=SETTINGS.web.host, help="web server host")
    parser.add_argument("--port", type=int, default=SETTINGS.web.port, help="web server port")
    parser.add_argument(
        "--debug",
        action="store_true",
        default=SETTINGS.web.debug,
        help="reload the server on code changes and log at debug level",
    )
    return parser


def print_detections(result: DetectionResult) -> None:
    """Print one line per detection followed by the class counts."""
    print(f"{'ID':<4}{'Class':<9}{'Score':<7}{'x':>6}{'y':>6}{'w':>6}{'h':>6}  Note")
    for detection in result.detections:
        x, y, width, height = detection.bbox
        score = "-" if detection.confidence is None else f"{detection.confidence:.2f}"
        print(
            f"{detection.object_id:<4}{detection.label:<9}{score:<7}"
            f"{x:>6}{y:>6}{width:>6}{height:>6}  {detection.classification.reason}"
        )
    counts = result.counts
    print(
        f"Total: {counts['total']}  Apples: {counts['apple']}  Oranges: {counts['orange']}  "
        f"Unknown: {counts['unknown']}  ({result.processing_time_ms:.0f} ms)"
    )


def run_cli(image_path: Path, output_dir: Path, ground_truth_path: Path | None) -> int:
    """Detect objects in one image, save the outputs and print a summary."""
    try:
        image = load_image(image_path)
        ground_truth = load_ground_truth(ground_truth_path) if ground_truth_path else None
    except (ImageLoadError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    result = detect_objects(image, SETTINGS)
    annotated = draw_detections(image, result.detections, SETTINGS.visualization)
    mask_view = create_mask_visualization(
        result.segmentation, result.detections, SETTINGS.visualization
    )

    stem = image_path.stem
    annotated_path = save_image(
        annotated, output_dir / f"{stem}_annotated.jpg", SETTINGS.visualization.jpeg_quality
    )
    mask_path = save_image(mask_view, output_dir / f"{stem}_mask.png")
    report = result.to_dict()

    print_detections(result)
    if ground_truth is not None:
        evaluation = evaluate_detections(result.detections, ground_truth)
        report["evaluation"] = round_floats(evaluation)
        print(format_evaluation(evaluation))

    report_path = output_dir / f"{stem}_detections.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {annotated_path}\n       {mask_path}\n       {report_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ground_truth and not args.image:
        parser.error("--ground-truth requires --image")
    if args.image:
        return run_cli(args.image, args.output_dir, args.ground_truth)

    import uvicorn

    uvicorn.run(
        "app:create_app",
        factory=True,
        app_dir=str(PROJECT_ROOT),
        host=args.host,
        port=args.port,
        reload=args.debug,
        log_level="debug" if args.debug else "info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
