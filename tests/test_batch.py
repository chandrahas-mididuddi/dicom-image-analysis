"""Tests for the batch processing script."""

import json

from dicom_image_analysis import generate_dataset, process_folder


def test_process_folder_writes_masks_and_summary(tmp_path):
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    generate_dataset(input_dir, count=3, size=32, seed=20)

    summary = process_folder(input_dir, output_dir)

    assert summary["total_files"] == 3
    assert summary["processed"] == 3
    assert summary["failed"] == 0
    assert (output_dir / "summary.json").exists()
    assert json.loads((output_dir / "summary.json").read_text()) == summary
    for i in range(3):
        assert (output_dir / f"synthetic_{i:03d}_mask.png").exists()
    assert all("foreground_pixels" in r for r in summary["results"])


def test_process_folder_skips_bad_file_but_continues(tmp_path):
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    generate_dataset(input_dir, count=2, size=32, seed=30)
    (input_dir / "broken.dcm").write_bytes(b"not a dicom file")

    summary = process_folder(input_dir, output_dir)

    assert summary["total_files"] == 3
    assert summary["processed"] == 2
    assert summary["failed"] == 1
    assert summary["errors"][0]["file"] == "broken.dcm"


def test_process_folder_empty_input(tmp_path):
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    summary = process_folder(input_dir, tmp_path / "out")
    assert summary["total_files"] == 0
    assert summary["processed"] == 0
