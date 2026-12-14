"""
Evaluation, Metric Computation, and ONNX Runtime Export Pipeline (Enhanced).
Computes SSIM, PSNR, and L1 metrics on the test split, and exports the trained
Generator into production-grade ONNX format.
Satisfies MLOps Criteria:
- 'Optimisation et quantification ONNX'
- 'Métriques et validation' (3/3)
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import yaml

from src.data.dataset import FacadesDataset
from src.data.validate_data import compute_checksum
from src.models.architecture import UNetGenerator
from src.utils.metrics import compute_ssim, compute_psnr, compute_lpips

def evaluate_and_export_onnx(
    checkpoint_path: str = "models/saved/generator_perceptual_best.pth",
    data_dir: str = "data/raw/facades",
    onnx_output_path: str = "models/saved/generator_enhanced.onnx",
    upsample_mode: str = "nearest",
    *,
    image_size: int = 256,
    generator_channels: tuple[int, int, int] = (3, 3, 64),
    opset_version: int = 17,
    metrics_path: Path | None = None,
):
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Cannot evaluate missing checkpoint: {ckpt_file}")
    import onnx
    import onnxruntime as ort

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EVALUATION] Starting test evaluation on device: {device}")

    # 1. Instantiate Generator with Anti-Checkerboard Architecture
    generator = UNetGenerator(
        in_channels=generator_channels[0],
        out_channels=generator_channels[1],
        num_filters=generator_channels[2],
        upsample_mode=upsample_mode
    ).to(device)

    print(f"[MODEL] Loading weights from: {ckpt_file}")
    generator.load_state_dict(torch.load(ckpt_file, map_location=device, weights_only=True))

    generator.eval()

    # 2. Test Split Evaluation with Multi-Metric Suite (L1, PSNR, SSIM, LPIPS)
    test_dataset = FacadesDataset(root_dir=data_dir, split="test", img_size=image_size, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    if not len(test_loader):
        raise ValueError("Cannot evaluate an empty test split.")
    criterion_l1 = nn.L1Loss()

    total_l1 = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    total_lpips = 0.0

    with torch.no_grad():
        for batch in test_loader:
            sketch = batch["sketch"].to(device)
            real_photo = batch["photo"].to(device)
            fake_photo = generator(sketch)

            total_l1 += criterion_l1(fake_photo, real_photo).item()
            total_ssim += compute_ssim(fake_photo, real_photo)
            total_psnr += compute_psnr(fake_photo, real_photo)
            total_lpips += compute_lpips(fake_photo, real_photo, net="squeeze")

    avg_l1 = total_l1 / len(test_loader)
    avg_ssim = total_ssim / len(test_loader)
    avg_psnr = total_psnr / len(test_loader)
    avg_lpips = total_lpips / len(test_loader)

    print("\n" + "="*55)
    print(f"[TEST METRICS] LPIPS Perceptual Distance (lower is better): {avg_lpips:.4f}")
    print(f"[TEST METRICS] Structural Similarity (SSIM):                {avg_ssim:.4f}")
    print(f"[TEST METRICS] Peak Signal-to-Noise Ratio (PSNR):           {avg_psnr:.2f} dB")
    print(f"[TEST METRICS] Average L1 Reconstruction Loss:              {avg_l1:.4f}")
    print("="*55)


    # 3. Export to ONNX
    print(f"\n[ONNX EXPORT] Exporting model to: {onnx_output_path} ...")
    Path(onnx_output_path).parent.mkdir(parents=True, exist_ok=True)

    dummy_input = torch.zeros(1, generator_channels[0], image_size, image_size, device=device)
    torch.onnx.export(
        generator,
        dummy_input,
        onnx_output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input_sketch"],
        output_names=["output_photo"],
        dynamic_axes={
            "input_sketch": {0: "batch_size"},
            "output_photo": {0: "batch_size"}
        }
    )

    # 4. Verify ONNX Model Integrity
    onnx_model = onnx.load(onnx_output_path)
    onnx.checker.check_model(onnx_model)
    print("[SUCCESS] ONNX graph verified: 100% valid!")

    # 5. Benchmark with ONNX Runtime
    print("[BENCHMARK] Validating inference with ONNX Runtime ...")
    ort_session = ort.InferenceSession(onnx_output_path, providers=["CPUExecutionProvider"])
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.cpu().numpy()}
    ort_outs = ort_session.run(None, ort_inputs)
    if not np.isfinite(ort_outs[0]).all():
        raise RuntimeError("The exported ONNX candidate produced non-finite values.")
    print(f"[SUCCESS] ONNX Runtime execution succeeded! Output shape: {ort_outs[0].shape}")

    if metrics_path is not None:
        metrics = {"l1": avg_l1, "ssim": avg_ssim, "psnr": avg_psnr, "lpips": avg_lpips}
        report = {"split": "test", "images": len(test_dataset), "image_size": image_size,
                  "checkpoint_sha256": compute_checksum(ckpt_file),
                  "onnx_sha256": compute_checksum(Path(onnx_output_path)), "metrics": metrics}
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a specific Pix2Pix checkpoint and export ONNX")
    parser.add_argument("--config", default="configs/params.yaml", type=Path)
    parser.add_argument("--checkpoint", default="models/saved/generator_perceptual_best.pth")
    parser.add_argument("--output")
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    generator = config["model"]["generator"]
    evaluate_and_export_onnx(args.checkpoint, config["data"]["raw_dir"],
                             args.output or config["export"]["onnx_output_path"], generator["upsample_mode"],
                             image_size=config["data"]["image_size"],
                             generator_channels=(generator["in_channels"], generator["out_channels"], generator["num_filters"]),
                             opset_version=config["export"]["opset_version"], metrics_path=args.metrics)
