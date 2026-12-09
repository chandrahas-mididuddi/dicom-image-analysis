"""Batch processing: run the model over a folder of DICOM files and
write one PNG mask per file plus a JSON summary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .dicom_io import read_dicom
from .inference import mask_stats, mask_to_png_bytes, predict_mask
from .model import TinyUNet


def process_folder(
    input_dir: str | os.PathLike,
    output_dir: str | os.PathLike,
    model: TinyUNet | None = None,
) -> dict:
    """Process every ``.dcm`` file in ``input_dir``.

    Writes ``<stem>_mask.png`` for each file and ``summary.json`` into
    ``output_dir``. Returns the summary dict. Files that fail to read
    are counted in ``failed`` with their error message, and processing
    continues with the rest.
    """
    model = model or TinyUNet()
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() == ".dcm")
    processed, failed = [], []
    for path in files:
        try:
            data = read_dicom(path)
            mask = predict_mask(model, data["pixels"])
            (output_dir / f"{path.stem}_mask.png").write_bytes(mask_to_png_bytes(mask))
            processed.append(
                {"file": path.name, "mask_png": f"{path.stem}_mask.png", **mask_stats(mask)}
            )
        except Exception as exc:  # keep going; one bad file must not stop the batch
            failed.append({"file": path.name, "error": str(exc)})

    summary = {
        "total_files": len(files),
        "processed": len(processed),
        "failed": len(failed),
        "results": processed,
        "errors": failed,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
