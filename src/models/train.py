"""
Training Pipeline with Centralized MLflow Tracking (Enhanced Experiment 2).
Features:
- 200 Epochs Training on RTX 3050 GPU.
- U-Net with Upsample + Conv (eliminating checkerboard artifacts).
- Synchronized Scale Jittering & Random Crop Augmentation.
- SSIM (Structural Similarity) & PSNR Multi-Metric Evaluation.
- MLflow Tracking & Comparison with Baseline.
"""

import argparse
import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import copy
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import mlflow
import mlflow.pytorch

from src.data.dataset import FacadesDataset
from src.models.architecture import UNetGenerator, PatchGANDiscriminator, weights_init_normal
from src.models.losses import FeatureMatchingLoss, PerceptualLoss
from src.utils.seed import seed_everything
from src.utils.metrics import compute_ssim, compute_psnr, compute_lpips

class ModelEMA:
    """Exponential Moving Average for Generator weights to stabilize cGAN convergence."""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, model_p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)
        for ema_b, model_b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(model_b)

def load_config(config_path: str = "configs/params.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train(config_path: str = "configs/params.yaml", epochs_override: int = None, candidate_dir: Path | None = None):
    config = load_config(config_path)
    seed_everything(config["project"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] Training will run on: {device}")

    # Output directories
    models_dir = candidate_dir or Path("models/saved")
    samples_dir = candidate_dir / "samples" if candidate_dir else Path("models/samples")
    models_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset & Dataloaders with Advanced Augmentation
    use_aug = config["data"].get("augmentation", True)
    color_jitter = config["data"].get("color_jitter", False)
    train_dataset = FacadesDataset(
        root_dir=config["data"]["raw_dir"],
        split="train",
        img_size=config["data"]["image_size"],
        augment=use_aug,
        color_jitter=color_jitter
    )
    val_dataset = FacadesDataset(
        root_dir=config["data"]["raw_dir"],
        split="val",
        img_size=config["data"]["image_size"],
        augment=False,
        color_jitter=False
    )


    batch_size = config["training"]["batch_size"]
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    if not len(train_loader) or not len(val_loader):
        raise ValueError("Training requires a full training batch and a nonempty validation split.")

    print(f"[DATA] Train samples: {len(train_dataset)} (Augmentation: {use_aug}), Val samples: {len(val_dataset)}")

    # 2. Architectures with Anti-Checkerboard Upsample Mode
    upsample_mode = config["model"]["generator"].get("upsample_mode", "nearest")
    generator = UNetGenerator(
        in_channels=config["model"]["generator"]["in_channels"],
        out_channels=config["model"]["generator"]["out_channels"],
        num_filters=config["model"]["generator"]["num_filters"],
        upsample_mode=upsample_mode
    ).to(device)

    discriminator = PatchGANDiscriminator(
        in_channels=config["model"]["discriminator"]["in_channels"],
        num_filters=config["model"]["discriminator"]["num_filters"],
        use_spectral_norm=config["model"]["discriminator"]["use_spectral_norm"]
    ).to(device)

    generator.apply(weights_init_normal)
    discriminator.apply(weights_init_normal)

    # 3. Loss Functions
    criterion_GAN = nn.MSELoss()  # LSGAN objective
    criterion_pixelwise = nn.L1Loss()
    criterion_fm = FeatureMatchingLoss()
    criterion_perc = PerceptualLoss(net="squeeze").to(device)

    lambda_l1 = config["training"].get("lambda_l1", 30.0)
    lambda_fm = config["training"].get("lambda_fm", 10.0)
    lambda_perc = config["training"].get("lambda_perc", 10.0)

    # 4. Optimizers & LR Decay Schedulers
    optimizer_G = torch.optim.Adam(
        generator.parameters(),
        lr=config["training"]["lr_g"],
        betas=(config["training"]["beta1"], config["training"]["beta2"])
    )
    optimizer_D = torch.optim.Adam(
        discriminator.parameters(),
        lr=config["training"]["lr_d"],
        betas=(config["training"]["beta1"], config["training"]["beta2"])
    )

    epochs = epochs_override if epochs_override is not None else config["training"]["epochs"]
    if epochs < 1:
        raise ValueError("Training requires at least one epoch.")
    decay_start = config["training"].get("lr_decay_start_epoch", epochs // 2)

    def lr_lambda(ep):
        if ep < decay_start:
            return 1.0
        return max(0.0, 1.0 - (ep - decay_start) / float(epochs - decay_start + 1))

    scheduler_G = torch.optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=lr_lambda)
    scheduler_D = torch.optim.lr_scheduler.LambdaLR(optimizer_D, lr_lambda=lr_lambda)

    use_ema = config["training"].get("use_ema", True)
    ema_decay = config["training"].get("ema_decay", 0.999)
    generator_ema = ModelEMA(generator, decay=ema_decay) if use_ema else None

    # 5. MLflow Tracking Setup
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["project"]["experiment_name"])

    run_name = config["project"].get("run_name", "pix2pix_perceptual_sharpness_100ep")

    with mlflow.start_run(run_name=run_name) as run:
        from src.tracking.tags import tag_training_run
        tag_training_run('facade', 'CMP', 'UNet-PatchGAN', config['data']['image_size'],
                         variant='perceptual-ema' if use_ema else 'perceptual')
        print(f"[MLFLOW] Run '{run_name}' started with ID: {run.info.run_id}")
        
        # Log all hyperparameters
        mlflow.log_params({
            "epochs": epochs,
            "batch_size": batch_size,
            "lr_g": config["training"]["lr_g"],
            "lr_d": config["training"]["lr_d"],
            "lr_decay_start_epoch": decay_start,
            "use_ema": use_ema,
            "ema_decay": ema_decay if use_ema else None,
            "lambda_l1": lambda_l1,
            "lambda_fm": lambda_fm,
            "lambda_perc": lambda_perc,
            "beta1": config["training"]["beta1"],
            "image_size": config["data"]["image_size"],
            "upsample_mode": upsample_mode,
            "data_augmentation": use_aug,
            "color_jitter": color_jitter,
            "generator_arch": config["model"]["generator"]["architecture"],
            "discriminator_arch": config["model"]["discriminator"]["architecture"],
            "use_spectral_norm": config["model"]["discriminator"]["use_spectral_norm"]
        })

        best_val_lpips = float("inf")
        best_val_lpips_ema = float("inf")
        candidate = models_dir / "candidate.pth" if candidate_dir else None
        candidate_saved = False


        for epoch in range(1, epochs + 1):
            generator.train()
            discriminator.train()
            
            epoch_loss_g = 0.0
            epoch_loss_d = 0.0
            epoch_loss_pixel = 0.0

            for i, batch in enumerate(train_loader):
                real_a = batch["sketch"].to(device) # Condition (Layout)
                real_b = batch["photo"].to(device)  # Target (Real Photo)

                patch_h, patch_w = 32, 32
                valid = torch.ones((real_a.size(0), 1, patch_h, patch_w), device=device)
                fake = torch.zeros((real_a.size(0), 1, patch_h, patch_w), device=device)

                # ------------------
                #  Train Generator
                # ------------------
                optimizer_G.zero_grad()
                fake_b = generator(real_a)

                # 1. Adversarial GAN loss & Feature Matching
                pred_fake, fake_features = discriminator.forward_features(real_a, fake_b)
                loss_GAN = criterion_GAN(pred_fake, valid)

                with torch.no_grad():
                    _, real_features = discriminator.forward_features(real_a, real_b)
                loss_FM = criterion_fm(real_features, fake_features)

                # 2. Pixelwise L1 loss (reduced weight to prevent blur)
                loss_pixel = criterion_pixelwise(fake_b, real_b)

                # 3. Deep Perceptual LPIPS Loss (forces sharp edges, mullions, textures)
                loss_perc = criterion_perc(fake_b, real_b)

                # Total Generator loss
                loss_G = loss_GAN + lambda_l1 * loss_pixel + lambda_fm * loss_FM + lambda_perc * loss_perc

                loss_G.backward()
                optimizer_G.step()
                if generator_ema is not None:
                    generator_ema.update(generator)

                # ---------------------
                #  Train Discriminator
                # ---------------------
                optimizer_D.zero_grad()
                pred_real = discriminator(real_a, real_b)
                loss_real = criterion_GAN(pred_real, valid)

                pred_fake = discriminator(real_a, fake_b.detach())
                loss_fake = criterion_GAN(pred_fake, fake)
                loss_D = 0.5 * (loss_real + loss_fake)

                loss_D.backward()
                optimizer_D.step()

                epoch_loss_g += loss_G.item()
                epoch_loss_d += loss_D.item()
                epoch_loss_pixel += loss_pixel.item()

            num_batches = len(train_loader)
            avg_loss_g = epoch_loss_g / num_batches
            avg_loss_d = epoch_loss_d / num_batches
            avg_loss_pixel = epoch_loss_pixel / num_batches

            # Step Learning Rate Schedulers (Linear decay)
            scheduler_G.step()
            scheduler_D.step()

            # Validation step with SSIM, PSNR, and LPIPS
            generator.eval()
            val_l1 = 0.0
            val_ssim = 0.0
            val_psnr = 0.0
            val_lpips = 0.0
            val_lpips_ema = 0.0

            with torch.no_grad():
                for val_batch in val_loader:
                    v_real_a = val_batch["sketch"].to(device)
                    v_real_b = val_batch["photo"].to(device)
                    v_fake_b = generator(v_real_a)

                    val_l1 += criterion_pixelwise(v_fake_b, v_real_b).item()
                    val_ssim += compute_ssim(v_fake_b, v_real_b)
                    val_psnr += compute_psnr(v_fake_b, v_real_b)
                    val_lpips += compute_lpips(v_fake_b, v_real_b, net="squeeze")

                    if generator_ema is not None:
                        v_fake_ema = generator_ema.ema_model(v_real_a)
                        val_lpips_ema += compute_lpips(v_fake_ema, v_real_b, net="squeeze")

            avg_val_l1 = val_l1 / len(val_loader)
            avg_val_ssim = val_ssim / len(val_loader)
            avg_val_psnr = val_psnr / len(val_loader)
            avg_val_lpips = val_lpips / len(val_loader)
            avg_val_lpips_ema = (val_lpips_ema / len(val_loader)) if generator_ema is not None else 0.0

            cur_lr = scheduler_G.get_last_lr()[0]
            ema_str = f" | EMA LPIPS: {avg_val_lpips_ema:.4f}" if generator_ema is not None else ""
            print(f"[EPOCH {epoch:03d}/{epochs}] LR: {cur_lr:.6f} | Loss_G: {avg_loss_g:.2f} | Loss_D: {avg_loss_d:.4f} | LPIPS: {avg_val_lpips:.4f}{ema_str} | SSIM: {avg_val_ssim:.4f} | PSNR: {avg_val_psnr:.2f} dB | Val_L1: {avg_val_l1:.4f}")

            # Log metrics to MLflow
            metrics_dict = {
                "loss_G": avg_loss_g,
                "loss_D": avg_loss_d,
                "loss_pixel_train": avg_loss_pixel,
                "val_l1": avg_val_l1,
                "val_ssim": avg_val_ssim,
                "val_psnr": avg_val_psnr,
                "val_lpips": avg_val_lpips,
                "lr_g": cur_lr
            }
            if generator_ema is not None:
                metrics_dict["val_lpips_ema"] = avg_val_lpips_ema
            mlflow.log_metrics(metrics_dict, step=epoch)

            # Save visual comparison sample every save_sample_freq epochs
            if epoch % config["training"]["save_sample_freq"] == 0 or epoch == 1 or epoch == epochs:
                with torch.no_grad():
                    sample_batch = next(iter(val_loader))
                    s_real_a = sample_batch["sketch"].to(device)
                    s_real_b = sample_batch["photo"].to(device)
                    s_fake_b = generator(s_real_a)

                    # Denormalize from [-1, 1] to [0, 1]
                    s_real_a = (s_real_a + 1.0) / 2.0
                    s_real_b = (s_real_b + 1.0) / 2.0
                    s_fake_b = (s_fake_b + 1.0) / 2.0

                    # Grid: Sketch (Left) -> Generated (Middle) -> Ground Truth (Right)
                    comparison = torch.cat((s_real_a[:2], s_fake_b[:2], s_real_b[:2]), dim=0)
                    sample_img_path = samples_dir / f"perceptual_epoch_{epoch:03d}.png"
                    save_image(comparison, sample_img_path, nrow=2, normalize=False)
                    
                    # Log image artifact directly into MLflow
                    mlflow.log_artifact(str(sample_img_path), artifact_path="visual_samples")
                    print(f"  -> Visual sample logged: {sample_img_path.name}")

            # Checkpoint best model based on LPIPS (perceptual sharpness)
            if avg_val_lpips < best_val_lpips:
                best_val_lpips = avg_val_lpips
                if candidate is None or generator_ema is None:
                    torch.save(generator.state_dict(), candidate or models_dir / "generator_perceptual_best.pth")
                    candidate_saved = candidate is not None
                    print(f"  -> [CHECKPOINT] New best LPIPS model saved (LPIPS: {best_val_lpips:.4f}, SSIM: {avg_val_ssim:.4f})")

            # Checkpoint best EMA model
            if generator_ema is not None and avg_val_lpips_ema < best_val_lpips_ema:
                best_val_lpips_ema = avg_val_lpips_ema
                torch.save(generator_ema.ema_model.state_dict(), candidate or models_dir / "generator_perceptual_ema_best.pth")
                candidate_saved = candidate is not None
                print(f"  -> [CHECKPOINT] New best EMA model saved (LPIPS: {best_val_lpips_ema:.4f})")


        if candidate is not None:
            if not candidate_saved:
                raise RuntimeError("No candidate checkpoint met the validation criteria.")
            mlflow.log_artifact(str(candidate), artifact_path="candidate")
            return

        # Preserve registration for standalone historical training runs.
        print("[MLFLOW] Registering Enhanced Generator model ...")
        generator_cpu = generator.to("cpu")
        mlflow.pytorch.log_model(
            pytorch_model=generator_cpu,
            artifact_path="generator_model",
            serialization_format="pickle",
            registered_model_name=config["mlflow"]["registered_model_name"]
        )
        print("[SUCCESS] Enhanced training pipeline and Model Registry registration completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Pix2Pix facade model")
    parser.add_argument("epochs", nargs="?", type=int)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--candidate-dir", type=Path)
    args = parser.parse_args()
    train(args.config, args.epochs, args.candidate_dir)
