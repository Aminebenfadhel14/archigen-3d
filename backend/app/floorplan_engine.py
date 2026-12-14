"""
Production Floorplan Inference, Vectorization, 3D Extrusion, and Facade Bridge Engine.
Performs:
1. Deep-learning floorplan segmentation using MultiTask UNet++:
   - Structural elements (walls, internal/external, doors, windows) -> 5 classes
   - Semantic room types (living room, bedroom, kitchen, bath, etc.) -> 12 classes
2. Geometric vectorization & rectilinear polygon simplification.
3. Facade Bridge texture synthesis for exterior walls via Pix2Pix.
4. Three.js 3D extrusion scene generation with textured materials.
"""

import sys
import threading
import os
from pathlib import Path

def get_project_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p.parent, p.parent.parent, p.parent.parent.parent]:
        if (parent / "models").exists() and (parent / "src").exists():
            return parent
    return Path("/app") if Path("/app").exists() else p.parent.parent.parent

PROJECT_ROOT = get_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, Any, Optional
import io
from PIL import Image
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    import segmentation_models_pytorch as smp
    from safetensors.torch import load_file
    from src.floorplan.models import MultiTaskFloorplanUNet
    HAS_TORCH = True
except (ImportError, Exception):
    HAS_TORCH = False
    torch = None

import onnxruntime as ort
from scipy.special import softmax

from src.floorplan.vectorizer import FloorplanVectorizer, ROOM_NAMES, score_room_polygon
from src.floorplan.room_classification import read_plan_room_labels, refine_room_classifications
from src.floorplan.extruder_3d import Floorplan3DExtruder
from src.bridge.facade_bridge import FacadeBridge
from src.models.artifacts import require_artifacts, verify_model, ModelArtifactError

class FloorplanPipeline:
    _instance = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        multitask_weights_path: Optional[str] = None,
        baseline_weights_path: str = "models/saved/floorplan_baseline/best.safetensors",
        device: Optional[str] = None,
        prefer_onnx: bool = False
    ):
        # A clean checkout must never infer from missing, stale or partial weights.
        require_artifacts('runtime', PROJECT_ROOT)
        self.device = None
        self.baseline_model = None
        self.multitask_model = None
        self.fallback_model = None
        self.fallback_model_name = None
        self.onnx_multitask = None
        self.onnx_fallback = None
        self.is_multitask = False
        self.prefer_onnx = prefer_onnx or (not HAS_TORCH) or os.getenv('ARCHIGEN_FLOORPLAN_BACKEND') == 'onnx'
        self.checkpoint_hashes = {}

        import hashlib
        def file_sha256(p: Optional[Path]) -> Optional[str]:
            if p and p.exists():
                with open(p, "rb") as f:
                    return hashlib.sha256(f.read()).hexdigest()
            return None

        # 1. Always attempt loading production ONNX models (Primary Champion & Fallback Router)
        onnx_candidates = [
            PROJECT_ROOT / "models/saved/floorplan_unetpp/floorplan_multitask.onnx",
            Path("/app/models/saved/floorplan_unetpp/floorplan_multitask.onnx")
        ]
        chosen_onnx = next((c for c in onnx_candidates if c.exists()), None)
        if chosen_onnx:
            try:
                self.onnx_multitask = ort.InferenceSession(str(chosen_onnx), providers=['CPUExecutionProvider'])
                self.is_multitask = True
                print(f"[FLOORPLAN ENGINE] Loaded ONNX MultiTask UNet++ from {chosen_onnx.name} via ONNX Runtime")
            except Exception as e:
                print(f"[FLOORPLAN ENGINE] Error loading ONNX model: {e}")

        fb_onnx_candidates = [
            PROJECT_ROOT / "models/saved/floorplan_unetpp/floorplan_fallback.onnx",
            Path("/app/models/saved/floorplan_unetpp/floorplan_fallback.onnx")
        ]
        chosen_fb_onnx = next((c for c in fb_onnx_candidates if c.exists()), None)
        if chosen_fb_onnx:
            try:
                self.onnx_fallback = ort.InferenceSession(str(chosen_fb_onnx), providers=['CPUExecutionProvider'])
                self.fallback_model_name = chosen_fb_onnx.stem
                print(f"[FLOORPLAN ENGINE] Loaded ONNX Fallback Router from {chosen_fb_onnx.name}")
            except Exception as e:
                print(f"[FLOORPLAN ENGINE] Warning loading ONNX fallback: {e}")

        # 2. If PyTorch is available and not in forced ONNX mode, load PyTorch models
        if HAS_TORCH and not self.prefer_onnx:
            if device is not None:
                self.device = torch.device(device)
            else:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Resolve multitask weights candidate
            if multitask_weights_path is None:
                candidates = [
                    PROJECT_ROOT / "models/saved/floorplan_unetpp/multitask_resnet34_finetuned_best.pth",
                ]
                chosen_mt = None
                for cand in candidates:
                    if cand.exists():
                        chosen_mt = cand
                        break
                multitask_weights_path = str(chosen_mt or candidates[0])
            elif not Path(multitask_weights_path).is_absolute():
                multitask_weights_path = str(PROJECT_ROOT / multitask_weights_path)

            # Load Baseline ResNet-34 UNet
            base_file = Path(baseline_weights_path)
            if not base_file.is_absolute():
                base_file = PROJECT_ROOT / baseline_weights_path
            if base_file.exists():
                try:
                    verify_model(base_file, PROJECT_ROOT)
                    baseline = smp.Unet(encoder_name="resnet34", encoder_weights=None, classes=4).to(self.device)
                    state_dict = load_file(str(base_file))
                    baseline.load_state_dict(state_dict)
                    self.baseline_model = baseline.eval()
                    print(f"[FLOORPLAN ENGINE] Loaded baseline structure model from {base_file}")
                except ModelArtifactError:
                    raise
                except Exception as e:
                    print(f"[FLOORPLAN ENGINE] Error loading baseline weights: {e}")

            # Load Multi-Task UNet++
            mt_file = Path(multitask_weights_path)
            if mt_file.exists():
                try:
                    verify_model(mt_file, PROJECT_ROOT)
                    ckpt = torch.load(str(mt_file), map_location=self.device, weights_only=False)
                    multitask = MultiTaskFloorplanUNet(
                        encoder_name="resnet34",
                        encoder_weights=None,
                        num_struct_classes=5,
                        num_room_classes=12
                    ).to(self.device)
                    multitask.load_state_dict(ckpt["model_state_dict"])
                    self.multitask_model = multitask.eval()
                    self.is_multitask = True
                    print(f"[FLOORPLAN ENGINE] Loaded MultiTask UNet++ from {mt_file} on {self.device}")
                except ModelArtifactError:
                    raise
                except Exception as e:
                    print(f"[FLOORPLAN ENGINE] Warning loading multitask weights: {e}")

            # Load Fallback Routing Model
            fallback_candidates = [
                PROJECT_ROOT / "models/saved/floorplan_unetpp/multitask_resnet34_blend_alpha_0_3.pth",
            ]
            chosen_fb = None
            for fb_cand in fallback_candidates:
                if fb_cand.exists():
                    try:
                        verify_model(fb_cand, PROJECT_ROOT)
                        ckpt_fb = torch.load(str(fb_cand), map_location=self.device, weights_only=False)
                        fallback = MultiTaskFloorplanUNet(
                            encoder_name="resnet34",
                            encoder_weights=None,
                            num_struct_classes=5,
                            num_room_classes=12
                        ).to(self.device)
                        sd_fb = ckpt_fb.get("model_state_dict", ckpt_fb)
                        fallback.load_state_dict(sd_fb)
                        self.fallback_model = fallback.eval()
                        self.fallback_model_name = fb_cand.stem
                        chosen_fb = fb_cand
                        print(f"[FLOORPLAN ENGINE] Loaded Fallback Router model from {fb_cand.name}")
                        break
                    except ModelArtifactError:
                        raise
                    except Exception as e:
                        print(f"[FLOORPLAN ENGINE] Warning loading fallback model: {e}")

            self.model = self.baseline_model or self.multitask_model
            self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(self.device)
            self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(self.device)

            self.checkpoint_hashes = {
                "engine_mode": "PyTorch CUDA" if (self.device and self.device.type == "cuda") else "PyTorch CPU",
                "primary_model": mt_file.name if mt_file and mt_file.exists() else None,
                "primary_sha256": file_sha256(mt_file),
                "fallback_loaded": self.fallback_model is not None,
                "fallback_model": getattr(self, "fallback_model_name", None),
                "fallback_sha256": file_sha256(chosen_fb) if chosen_fb else None,
                "facade_model": "generator_perceptual_best.pth",
                "facade_sha256": file_sha256(PROJECT_ROOT / "models/saved/generator_perceptual_best.pth")
            }
        else:
            self.checkpoint_hashes = {
                "engine_mode": "ONNX Runtime CPU",
                "primary_model": chosen_onnx.name if chosen_onnx else None,
                "primary_sha256": file_sha256(chosen_onnx),
                "fallback_loaded": self.onnx_fallback is not None,
                "fallback_model": chosen_fb_onnx.name if chosen_fb_onnx else None,
                "fallback_sha256": file_sha256(chosen_fb_onnx),
                "facade_model": "generator_perceptual_ema.onnx",
                "facade_sha256": file_sha256(PROJECT_ROOT / "models/saved/generator_perceptual_ema.onnx")
            }

        self.mean_np = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self.std_np = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

        self.vectorizer = FloorplanVectorizer()
        self.extruder = Floorplan3DExtruder()

        # A missing native checkpoint uses the same champion ONNX, not an older model.
        facade_onnx = PROJECT_ROOT / "models/saved/generator_perceptual_ema.onnx"

        facade_pth = PROJECT_ROOT / "models/saved/generator_perceptual_ema_best.pth"

        self.bridge = FacadeBridge(
            onnx_model_path=str(facade_onnx),
            pytorch_model_path=str(facade_pth),
            prefer_cuda=(self.device is not None and getattr(self.device, "type", None) == "cuda")
        )
        facade_engine = self.bridge.inference_engine
        if self.multitask_model is None and self.onnx_multitask is not None:
            self.checkpoint_hashes.update(engine_mode='ONNX Runtime CPU',
                primary_model=chosen_onnx.name, primary_sha256=file_sha256(chosen_onnx),
                fallback_loaded=self.onnx_fallback is not None,
                fallback_model=chosen_fb_onnx.name if chosen_fb_onnx else None,
                fallback_sha256=file_sha256(chosen_fb_onnx))
        if facade_engine is not None:
            facade_path = self.bridge.pytorch_model_path if self.bridge.device_name.startswith('PyTorch') else self.bridge.onnx_model_path
            self.checkpoint_hashes.update(facade_model=facade_path.name, facade_sha256=file_sha256(facade_path))
        if getattr(facade_engine, "neural_style", False):
            self.checkpoint_hashes["facade_model"] = facade_engine.path.name
            self.checkpoint_hashes["facade_sha256"] = file_sha256(facade_engine.path)
            self.checkpoint_hashes["facade_resolution"] = facade_engine.resolution
            self.checkpoint_hashes["facade_experimental"] = True

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            # Startup warmup and the first HTTP request can arrive together.
            # They must share one set of models on the 4GB GPU.
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def process_image(
        self,
        image_bytes: bytes,
        scale_override: Optional[float] = None,
        num_floors: int = 1,
        front_wall_id: Optional[str] = None,
        style: Optional[str] = "Modern Minimalist",
        use_tta: bool = False,
        tta_mode: str = "none",
        front_only: bool = True,
        reference_rooms=None,
    ) -> Dict[str, Any]:
        """
        Takes raw image bytes, runs multi-task segmentation, vectorizes to polygons,
        synthesizes facade textures for exterior walls, and produces 3D scene data.

        Parameters:
        - use_tta: When True, applies test-time augmentation (defaults to 4_fold).
        - tta_mode: "none" (ultra-fast single pass), "4_fold" (+1.56% mIoU), or "8_fold" (+1.70% mIoU, D4 dihedral).
        - front_only: When True, generates photorealistic neural texture strictly for the front facade,
                      reducing P95 latency tail from 710ms down to ~34ms.
        """
        raw_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        iw, ih = raw_img.size

        # Aspect-ratio preserving letterbox pad to 512x512
        size = 512
        scale = min(size / iw, size / ih)
        nw, nh = int(iw * scale), int(ih * scale)
        pad_x = (size - nw) // 2
        pad_y = (size - nh) // 2

        resized = raw_img.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(resized, (pad_x, pad_y))
        source_gray = np.asarray(canvas.convert("L"))

        active_mode = "single_pass"
        room_probabilities = None
        use_onnx = self.prefer_onnx or (not HAS_TORCH) or (self.multitask_model is None and self.baseline_model is None)

        if (not use_onnx) and HAS_TORCH:
            # Tensor conversion
            tensor = TF.to_tensor(canvas).to(self.device)
            tensor = (tensor - self.mean) / self.std
            tensor = tensor.unsqueeze(0)

            with torch.no_grad():
                if self.multitask_model is not None:
                    effective_tta = tta_mode
                    if use_tta and effective_tta == "none":
                        effective_tta = "4_fold"

                    if effective_tta == "none" or self.device.type != "cuda":
                        outputs = self.multitask_model(tensor)
                        prob_s = F.softmax(outputs["struct"], dim=1)
                        prob_r = F.softmax(outputs["room"], dim=1)
                        active_mode = "single_pass"
                    elif effective_tta == "4_fold":
                        # 4-Fold TTA (Original + H-Flip + V-Flip + 180 Rotation)
                        out0 = self.multitask_model(tensor)
                        prob_s = F.softmax(out0["struct"], dim=1)
                        prob_r = F.softmax(out0["room"], dim=1)

                        t_h = torch.flip(tensor, dims=[3])
                        out_h = self.multitask_model(t_h)
                        prob_s += torch.flip(F.softmax(out_h["struct"], dim=1), dims=[3])
                        prob_r += torch.flip(F.softmax(out_h["room"], dim=1), dims=[3])

                        t_v = torch.flip(tensor, dims=[2])
                        out_v = self.multitask_model(t_v)
                        prob_s += torch.flip(F.softmax(out_v["struct"], dim=1), dims=[2])
                        prob_r += torch.flip(F.softmax(out_v["room"], dim=1), dims=[2])

                        t_hv = torch.flip(tensor, dims=[2, 3])
                        out_hv = self.multitask_model(t_hv)
                        prob_s += torch.flip(F.softmax(out_hv["struct"], dim=1), dims=[2, 3])
                        prob_r += torch.flip(F.softmax(out_hv["room"], dim=1), dims=[2, 3])

                        prob_s /= 4.0
                        prob_r /= 4.0
                        active_mode = "4_fold_tta"
                    elif effective_tta == "8_fold":
                        # Dihedral D4 8-Fold TTA (4 flips/rotations + transpose symmetries)
                        transforms = [
                            (lambda t: t, lambda p: p),
                            (lambda t: torch.flip(t, dims=[3]), lambda p: torch.flip(p, dims=[3])),
                            (lambda t: torch.flip(t, dims=[2]), lambda p: torch.flip(p, dims=[2])),
                            (lambda t: torch.flip(t, dims=[2, 3]), lambda p: torch.flip(p, dims=[2, 3])),
                            (lambda t: t.transpose(2, 3), lambda p: p.transpose(2, 3)),
                            (lambda t: torch.flip(t, dims=[3]).transpose(2, 3), lambda p: torch.flip(p.transpose(2, 3), dims=[3])),
                            (lambda t: torch.flip(t, dims=[2]).transpose(2, 3), lambda p: torch.flip(p.transpose(2, 3), dims=[2])),
                            (lambda t: torch.flip(t, dims=[2, 3]).transpose(2, 3), lambda p: torch.flip(p.transpose(2, 3), dims=[2, 3])),
                        ]
                        accum_s = None
                        accum_r = None
                        for fwd, inv in transforms:
                            t_aug = fwd(tensor)
                            out_aug = self.multitask_model(t_aug)
                            p_s = inv(F.softmax(out_aug["struct"], dim=1))
                            p_r = inv(F.softmax(out_aug["room"], dim=1))
                            accum_s = p_s if accum_s is None else accum_s + p_s
                            accum_r = p_r if accum_r is None else accum_r + p_r

                        prob_s = accum_s / 8.0
                        prob_r = accum_r / 8.0
                        active_mode = "8_fold_tta"
                    else:
                        outputs = self.multitask_model(tensor)
                        prob_s = F.softmax(outputs["struct"], dim=1)
                        prob_r = F.softmax(outputs["room"], dim=1)
                        active_mode = "single_pass"

                    struct_pred = torch.argmax(prob_s, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                    room_pred = torch.argmax(prob_r, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                    room_probabilities = prob_r[0].cpu().numpy()

                    # Map 5-class structure (bg, wall_int, wall_ext, door, win) to 4-class for vectorizer
                    mask_4class = np.zeros_like(struct_pred)
                    mask_4class[(struct_pred == 1) | (struct_pred == 2)] = 1
                    mask_4class[struct_pred == 3] = 2
                    mask_4class[struct_pred == 4] = 3
                elif self.baseline_model is not None:
                    logits = self.baseline_model(tensor)
                    mask_4class = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                    struct_pred = None
                    room_pred = None
                else:
                    mask_4class = np.zeros((size, size), dtype=np.uint8)
                    struct_pred = None
                    room_pred = None
        elif self.onnx_multitask is not None:
            # High-speed CPU inference with ONNX Runtime
            arr = np.array(canvas, dtype=np.float32) / 255.0
            arr = arr.transpose(2, 0, 1)
            arr = (arr - self.mean_np) / self.std_np
            tensor_np = np.expand_dims(arr, 0)

            effective_tta = tta_mode
            if use_tta and effective_tta == "none":
                effective_tta = "4_fold"

            if effective_tta == "4_fold":
                t0 = tensor_np
                t_h = tensor_np[:, :, :, ::-1]
                t_v = tensor_np[:, :, ::-1, :]
                t_hv = tensor_np[:, :, ::-1, ::-1]

                out0 = self.onnx_multitask.run(None, {'input': t0})
                out_h = self.onnx_multitask.run(None, {'input': t_h})
                out_v = self.onnx_multitask.run(None, {'input': t_v})
                out_hv = self.onnx_multitask.run(None, {'input': t_hv})

                prob_s = (
                    softmax(out0[0], axis=1) +
                    softmax(out_h[0], axis=1)[:, :, :, ::-1] +
                    softmax(out_v[0], axis=1)[:, :, ::-1, :] +
                    softmax(out_hv[0], axis=1)[:, :, ::-1, ::-1]
                ) / 4.0

                prob_r = (
                    softmax(out0[1], axis=1) +
                    softmax(out_h[1], axis=1)[:, :, :, ::-1] +
                    softmax(out_v[1], axis=1)[:, :, ::-1, :] +
                    softmax(out_hv[1], axis=1)[:, :, ::-1, ::-1]
                ) / 4.0
                active_mode = "onnx_4_fold_tta"
            elif effective_tta == "8_fold":
                # Same D4 transforms/inverses as the CUDA implementation.
                accumulated = None
                for transpose in (False, True):
                    for vertical, horizontal in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                        augmented = tensor_np[:, :, ::vertical, ::horizontal]
                        if transpose:
                            augmented = augmented.swapaxes(2, 3)
                        outputs = self.onnx_multitask.run(None, {'input': np.ascontiguousarray(augmented)})
                        probabilities = [softmax(value, axis=1) for value in outputs]
                        if transpose:
                            probabilities = [value.swapaxes(2, 3) for value in probabilities]
                        probabilities = [value[:, :, ::vertical, ::horizontal] for value in probabilities]
                        accumulated = probabilities if accumulated is None else [a + b for a, b in zip(accumulated, probabilities)]
                prob_s, prob_r = [value / 8.0 for value in accumulated]
                active_mode = "onnx_8_fold_tta"
            else:
                outs = self.onnx_multitask.run(None, {'input': tensor_np})
                prob_s = softmax(outs[0], axis=1)
                prob_r = softmax(outs[1], axis=1)
                active_mode = "onnx_single_pass"

            struct_pred = np.argmax(prob_s, axis=1).squeeze(0).astype(np.uint8)
            room_pred = np.argmax(prob_r, axis=1).squeeze(0).astype(np.uint8)
            room_probabilities = prob_r[0]

            mask_4class = np.zeros_like(struct_pred)
            mask_4class[(struct_pred == 1) | (struct_pred == 2)] = 1
            mask_4class[struct_pred == 3] = 2
            mask_4class[struct_pred == 4] = 3
        else:
            raise ModelArtifactError('No trained floorplan model loaded. Run `python scripts/models.py pull --profile runtime`.')

        # 2. Geometric Vectorization
        layout = self.vectorizer.vectorize(
            mask=mask_4class,
            struct_mask=struct_pred,
            room_mask=room_pred,
            scale_override_m_per_px=scale_override,
            room_probabilities=room_probabilities,
            source_gray=source_gray,
        )

        model_routed = "champion_v1_1"
        fallback_triggered = False

        # Fallback Routing: triggered only on genuine structural collapses
        # (0 detected rooms, invalid building shell, or single-room artifact under 8.0 m2).
        primary_rooms = layout.get("rooms", [])
        primary_area = layout.get("metadata", {}).get("total_surface_m2", 0.0)
        is_shell_valid = layout.get("metadata", {}).get("is_building_shell_valid", False)

        is_collapse = (len(primary_rooms) == 0) or (not is_shell_valid) or (len(primary_rooms) == 1 and primary_area < 8.0)

        if is_collapse:
            if (not use_onnx) and HAS_TORCH and self.fallback_model is not None:
                with torch.no_grad():
                    fb_out = self.fallback_model(tensor)
                    fb_prob_s = F.softmax(fb_out["struct"], dim=1)
                    fb_prob_r = F.softmax(fb_out["room"], dim=1)
                    fb_struct = torch.argmax(fb_prob_s, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                    fb_room = torch.argmax(fb_prob_r, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

                    fb_m4 = np.zeros_like(fb_struct)
                    fb_m4[(fb_struct == 1) | (fb_struct == 2)] = 1
                    fb_m4[fb_struct == 3] = 2
                    fb_m4[fb_struct == 4] = 3

                    fb_room_probabilities = fb_prob_r[0].cpu().numpy()
                    fb_layout = self.vectorizer.vectorize(
                        mask=fb_m4,
                        struct_mask=fb_struct,
                        room_mask=fb_room,
                        scale_override_m_per_px=scale_override,
                        room_probabilities=fb_room_probabilities,
                        source_gray=source_gray,
                    )
                    fb_rooms = fb_layout.get("rooms", [])
                    fb_shell_valid = fb_layout.get("metadata", {}).get("is_building_shell_valid", False)

                    if len(fb_rooms) > len(primary_rooms) or (not is_shell_valid and fb_shell_valid):
                        layout = fb_layout
                        room_probabilities = fb_room_probabilities
                        model_routed = getattr(self, "fallback_model_name", "fallback_adapted")
                        fallback_triggered = True
            elif self.onnx_fallback is not None:
                # High-speed ONNX Fallback execution
                if 'tensor_np' not in locals():
                    arr = np.array(canvas, dtype=np.float32) / 255.0
                    arr = arr.transpose(2, 0, 1)
                    arr = (arr - self.mean_np) / self.std_np
                    tensor_np = np.expand_dims(arr, 0)

                fb_outs = self.onnx_fallback.run(None, {'input': tensor_np})
                fb_prob_s = softmax(fb_outs[0], axis=1)
                fb_prob_r = softmax(fb_outs[1], axis=1)
                fb_struct = np.argmax(fb_prob_s, axis=1).squeeze(0).astype(np.uint8)
                fb_room = np.argmax(fb_prob_r, axis=1).squeeze(0).astype(np.uint8)

                fb_m4 = np.zeros_like(fb_struct)
                fb_m4[(fb_struct == 1) | (fb_struct == 2)] = 1
                fb_m4[fb_struct == 3] = 2
                fb_m4[fb_struct == 4] = 3

                fb_layout = self.vectorizer.vectorize(
                    mask=fb_m4,
                    struct_mask=fb_struct,
                    room_mask=fb_room,
                    scale_override_m_per_px=scale_override,
                    room_probabilities=fb_prob_r[0],
                    source_gray=source_gray,
                )
                fb_rooms = fb_layout.get("rooms", [])
                fb_shell_valid = fb_layout.get("metadata", {}).get("is_building_shell_valid", False)

                if len(fb_rooms) > len(primary_rooms) or (not is_shell_valid and fb_shell_valid):
                    layout = fb_layout
                    room_probabilities = fb_prob_r[0]
                    model_routed = self.fallback_model_name or "floorplan_fallback"
                    fallback_triggered = True

        # The adapted model can recover room types even when the primary model
        # already produced a valid building. Preserve that building's geometry.
        adapted_probabilities = None
        needs_room_types = any(
            room["room_type"] == "Unclassified Room"
            or room.get("classification_method") == "regional_probability"
            for room in layout.get("rooms", [])
        )
        if needs_room_types and not fallback_triggered:
            if not use_onnx and HAS_TORCH and self.fallback_model is not None:
                with torch.inference_mode():
                    adapted_output = self.fallback_model(tensor)
                    adapted_probabilities = F.softmax(adapted_output["room"], dim=1)[0].cpu().numpy()
            elif self.onnx_fallback is not None:
                if "tensor_np" not in locals():
                    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
                    tensor_np = np.expand_dims((arr - self.mean_np) / self.std_np, 0)
                adapted_output = self.onnx_fallback.run(None, {"input": tensor_np})
                adapted_probabilities = softmax(adapted_output[1], axis=1)[0]

        refine_room_classifications(
            layout, room_probabilities, adapted_probabilities,
            text_labels=read_plan_room_labels(raw_img), image_transform=(scale, pad_x, pad_y),
        )

        if "metadata" not in layout:
            layout["metadata"] = {}
        layout["metadata"]["routing"] = {
            "model_used": model_routed,
            "fallback_triggered": fallback_triggered
        }

        # 3. Facade Bridge: synthesize textures for exterior walls
        facade_meta = self.bridge.process_layout_facades(
            layout=layout,
            front_wall_id=front_wall_id,
            num_floors=num_floors,
            front_only=front_only,
            style=style
        )

        # 4. 3D Scene Generation
        threejs_scene = self.extruder.generate_threejs_scene_data(layout)

        reference_confidences = None
        if reference_rooms is not None:
            room_classes = {name: index for index, name in ROOM_NAMES.items() if index}
            reference_confidences = {}
            for region in reference_rooms:
                class_id = room_classes.get(region.room_type)
                reference_confidences[region.id] = (
                    score_room_polygon(room_probabilities, class_id, region.polygon_px)
                    if room_probabilities is not None and class_id is not None else None
                )

        return {
            "layout": layout,
            "reference_room_confidences": reference_confidences,
            "threejs_scene": threejs_scene,
            "front_wall_id": facade_meta.get("front_wall_id"),
            "exterior_walls_count": facade_meta.get("exterior_walls_count", 0),
            "inference_mode": active_mode,
            "wall_mask": (mask_4class == 1).astype(np.uint8)
        }
