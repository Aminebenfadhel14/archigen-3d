"""Selected Kaggle V3 inference. Optional dependencies load only in the worker."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
BASE_REVISION = '451f4fe16113bff5a5d2269ed5ad43b0592e9a14'
BASE_FILES = ('model_index.json', 'scheduler/scheduler_config.json',
    'tokenizer/merges.txt', 'tokenizer/special_tokens_map.json',
    'tokenizer/tokenizer_config.json', 'tokenizer/vocab.json',
    'text_encoder/config.json', 'text_encoder/model.fp16.safetensors',
    'unet/config.json', 'unet/diffusion_pytorch_model.fp16.safetensors',
    'vae/config.json', 'vae/diffusion_pytorch_model.fp16.safetensors')
WEIGHTS = {
    'controlnet/diffusion_pytorch_model.safetensors': 'd8365c3c045ee3f4028907bdcbe8a9f9e05aa430f770a94c131595555f4b48ed',
    'lora/facade_lora.safetensors': '88375e863323db4c27fa62c3a54f9ee37a8746fb0f86dbe83ccfaa73662ef17e',
}


def model_directory():
    return Path(os.getenv('ARCHIGEN_FACADE_V3_DIR', ROOT / 'models/saved/facade_v3')).resolve()


def base_cache_path():
    cache=Path(os.getenv('HF_HUB_CACHE',Path(os.getenv('HF_HOME',Path.home()/'.cache/huggingface'))/'hub'))
    return cache/('models--'+BASE_MODEL.replace('/','--'))/'snapshots'/BASE_REVISION


def validate_model(directory=None, verify_weights=True):
    root = Path(directory or model_directory())
    if not (root/'model.json').is_file():
        raise FileNotFoundError('Kaggle V3 weights are not installed. Run python scripts/setup_facade_v3.py --archive PATH.zip.')
    metadata = json.loads((root/'model.json').read_text(encoding='utf-8'))
    config = metadata.get('config', {})
    if (metadata.get('architecture') != 'sd15_semantic10_material_lora_v3'
            or metadata.get('selected_step') != 1000 or metadata.get('completed_optimizer_steps') != 1500
            or not metadata.get('improved_selection_score') or metadata.get('quality_status', '').startswith('SMOKE')
            or config.get('conditioning') != 'facade_semantic7_material_rgb_v3' or config.get('resolution') != 512
            or config.get('base_model') != BASE_MODEL or config.get('base_revision') != BASE_REVISION):
        raise ValueError('V3 must be the selected, trained Kaggle version-3 checkpoint at step 1000.')
    for name, expected in WEIGHTS.items():
        key = 'lora_sha256' if name.startswith('lora/') else 'weights_sha256'
        path = root/name
        if metadata.get(key) != expected or not path.is_file() or path.stat().st_size < 1024:
            raise ValueError('Missing or incorrect V3 asset: '+name)
        if verify_weights:
            with path.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                    raise ValueError('V3 asset checksum mismatch: '+name)
    if json.loads((root/'controlnet/config.json').read_text())['conditioning_channels'] != 10:
        raise ValueError('V3 requires ten conditioning channels.')
    return metadata


class FacadeV3Runtime:
    def __init__(self, directory=None):
        self.root = Path(directory or model_directory())
        self.metadata = validate_model(self.root)
        self.config = self.metadata['config']
        self.pipeline = None

    def load(self):
        import psutil
        import torch
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, DPMSolverMultistepScheduler
        from src.models.facade_diffusion import gpu_memory
        if not torch.cuda.is_available():
            raise RuntimeError('Kaggle V3 requires a local CUDA GPU. Pix2Pix is available for CPU inference.')
        if psutil.virtual_memory().available < 4*1024**3:
            raise RuntimeError('V3 needs at least 4 GiB of free system RAM after loading Python. Close unused apps and try again.')
        gpu = gpu_memory()
        headroom = min(3500,gpu['total_mib'])-gpu['used_mib']-256
        if headroom < 768:
            raise RuntimeError('V3 needs more free GPU memory. Finish other GPU generation jobs and try again.')
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(headroom/gpu['total_mib'],0)
        options = dict(torch_dtype=torch.float16,use_safetensors=True,low_cpu_mem_usage=True,local_files_only=True)
        control = ControlNetModel.from_pretrained(self.root/'controlnet',**options)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(BASE_MODEL,revision=BASE_REVISION,
            variant='fp16',controlnet=control,safety_checker=None,requires_safety_checker=False,
            feature_extractor=None,**options)
        pipe.load_lora_weights(str(self.root/'lora'),weight_name='facade_lora.safetensors')
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.enable_sequential_cpu_offload(gpu_id=0)
        pipe.enable_vae_slicing();pipe.enable_vae_tiling();pipe.set_progress_bar_config(disable=True)
        self.pipeline = pipe

    def generate(self, labels, reference, seed=42):
        import time
        import cv2
        import numpy as np
        import torch
        from src.models.facade_diffusion import gpu_memory
        labels = np.asarray(labels,dtype=np.uint8)
        if labels.shape != (512,512) or labels.max() > 5 or reference.size != (512,512):
            raise ValueError('V3 needs aligned 512-pixel labels and material reference.')
        edge = np.zeros(labels.shape,np.uint8)
        for index in np.unique(labels):
            edge |= cv2.Canny((labels==index).astype(np.uint8)*255,100,200)
        semantic = np.concatenate([edge[None].astype(np.float32)/255,
            (labels[None]==np.arange(6)[:,None,None]).astype(np.float32)])
        ref = np.asarray(reference.convert('RGB'),np.float32).transpose(2,0,1)/255
        condition = torch.from_numpy(np.concatenate([semantic,ref])[None].copy())
        load_started=time.perf_counter()
        self.load()
        load_seconds=time.perf_counter()-load_started
        torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        try:
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                image=self.pipeline(self.config['prompt'],image=condition,negative_prompt=self.config['negative_prompt'],
                    height=512,width=512,num_inference_steps=self.config['inference_steps'],
                    guidance_scale=self.config['guidance_scale'],controlnet_conditioning_scale=self.config['controlnet_conditioning_scale'],
                    generator=torch.Generator(device='cpu').manual_seed(seed)).images[0]
            self.pipeline.maybe_free_model_hooks()
            profile={'seconds':time.perf_counter()-started,'load_seconds':load_seconds,
                'peak_torch_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
                'peak_torch_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,'device':torch.cuda.get_device_name(0)}
            if gpu_memory()['used_mib'] > 3500:
                raise RuntimeError('V3 exceeded the local 3.5 GiB GPU budget.')
            return image,profile
        finally:
            torch.cuda.empty_cache()
