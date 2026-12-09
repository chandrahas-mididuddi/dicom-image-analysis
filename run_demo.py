"""Demo entry point: generate synthetic DICOMs, train the tiny UNet for
a few steps, evaluate it, and run a batch over the generated files.

Usage:
    python run_demo.py [--count N] [--size 64] [--steps 5] [--out DIR]

Runs offline, no API keys. All data is synthetic.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from dicom_image_analysis import (
    evaluate,
    generate_dataset,
    process_folder,
    train_demo,
)
from dicom_image_analysis.model import count_parameters


def main() -> None:
    parser = argparse.ArgumentParser(description="DICOM image analysis demo.")
    parser.add_argument("--count", type=int, default=8, help="synthetic files to generate")
    parser.add_argument("--size", type=int, default=64, help="image size (square)")
    parser.add_argument("--steps", type=int, default=30, help="training steps")
    parser.add_argument("--out", default=None, help="output dir (default: temp dir)")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="dicom_demo_"))
    input_dir = out_dir / "dicoms"
    masks_dir = out_dir / "masks"

    paths = generate_dataset(input_dir, count=args.count, size=args.size)
    print(f"Generated {len(paths)} synthetic DICOM files in {input_dir}")

    result = train_demo(steps=args.steps, size=args.size)
    model = result["model"]
    print(f"TinyUNet parameters: {count_parameters(model):,}")
    losses = result["losses"]
    print(f"Training loss: {losses[0]:.4f} (step 1) -> {losses[-1]:.4f} (step {len(losses)})")

    scores = evaluate(model, count=args.count, size=args.size)
    print(
        f"Eval on {scores['n_images']} fresh synthetic images: "
        f"mean IoU = {scores['mean_iou']:.3f} "
        "(synthetic shapes only — not a clinical accuracy figure)"
    )

    summary = process_folder(input_dir, masks_dir, model=model)
    print(
        f"Batch: {summary['processed']}/{summary['total_files']} files processed, "
        f"{summary['failed']} failed. Masks + summary.json in {masks_dir}"
    )
    print("\nStart the viewer with:")
    print("  uvicorn dicom_image_analysis.app:app --reload")


if __name__ == "__main__":
    main()
