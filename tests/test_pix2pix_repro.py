from pathlib import Path
import subprocess
import sys

import pytest

from src.models.evaluate import evaluate_and_export_onnx


def test_evaluation_rejects_missing_checkpoint(tmp_path):
    checkpoint = tmp_path / 'missing.pth'
    output = tmp_path / 'candidate.onnx'
    with pytest.raises(FileNotFoundError, match='Cannot evaluate missing checkpoint'):
        evaluate_and_export_onnx(checkpoint_path=str(checkpoint), onnx_output_path=str(output))
    assert not output.exists()


def test_failed_validation_removes_previous_pass_marker(tmp_path):
    report = tmp_path / 'data-validation.txt'
    report.write_text('passed\n', encoding='utf-8')
    script = Path(__file__).resolve().parents[1] / 'src/data/validate_data.py'
    failure = subprocess.run([sys.executable, str(script), '--data-dir', str(tmp_path / 'empty'),
                              '--report', str(report)], capture_output=True, text=True)
    assert failure.returncode == 1
    assert not report.exists()
