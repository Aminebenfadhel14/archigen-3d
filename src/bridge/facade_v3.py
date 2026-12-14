"""Translate physical wall geometry to the optional Kaggle V3 process."""
import io
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from src.bridge.facade_bridge import FacadeBridge
from src.bridge.facade_finish import apply_material_finish
from src.data.facade_palette import EXPERIMENT_CMP_PALETTE, FACADE_STYLES
from src.models.facade_v3 import ROOT, BASE_FILES, WEIGHTS, model_directory, validate_model, base_cache_path

_lock=threading.Lock()
_cache_lock = threading.Lock()
_cache = OrderedDict()
_cache_limit = 16


def worker_python():
    configured=os.getenv('ARCHIGEN_DIFFUSION_PYTHON')
    if configured:return Path(configured)
    candidates=[ROOT/'.venv-facade-diffusion/Scripts/python.exe',ROOT/'.venv-facade-diffusion/bin/python']
    return next((p for p in candidates if p.is_file()),Path(sys.executable))


def model_status():
    try:
        validate_model(verify_weights=False)
        if not worker_python().is_file():raise RuntimeError('The V3 Python environment is missing.')
        if not all((base_cache_path()/name).is_file() for name in BASE_FILES):
            raise RuntimeError('The Stable Diffusion base is not installed. Run python scripts/setup_facade_v3.py --download-base.')
        probe=subprocess.run([str(worker_python()),'-c',
            "import importlib.util; assert all(importlib.util.find_spec(m) for m in ('torch','diffusers','transformers','accelerate','peft','safetensors','psutil')), 'Missing V3 dependencies'"],
            capture_output=True,text=True,timeout=15)
        if probe.returncode:
            raise RuntimeError('Install requirements-facade-v3.txt in the diffusion Python environment. See docs/facade-v3.md.')
        from src.models.facade_diffusion import gpu_memory
        if gpu_memory()['total_mib'] <= 0:raise RuntimeError('V3 needs a local NVIDIA CUDA GPU.')
        return {'id':'v3','label':'Kaggle V3','resolution':512,'available':True,'experimental':True,'selected_step':1000}
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as exc:
        return {'id':'v3','label':'Kaggle V3','resolution':512,'available':False,'experimental':True,'reason':str(exc)}


def labels_for_wall(bounds, openings, size=512):
    def box(uv):
        u0,v0,u1,v1=uv
        return (round(u0*size),round((1-v1)*size),round(u1*size)-1,round((1-v0)*size)-1)
    labels=Image.new('L',(size,size));draw=ImageDraw.Draw(labels)
    for panel in bounds.get('panel_uv_rects', [[bounds['u_min'],bounds['v_min'],bounds['u_max'],bounds['v_max']]]):
        draw.rectangle(box(panel),fill=1)
    for opening in openings:
        draw.rectangle(box(opening['uv_rect']),fill=2 if opening['type']=='window' else 3)
    return labels


def material_reference(style, labels):
    path=ROOT/'frontend/public/showcase/tex-1k/white_stucco/diff.jpg'
    reference=Image.open(path).convert('RGB').resize((512,512),Image.Resampling.LANCZOS) if path.is_file() else Image.new('RGB',(512,512),(220,216,205))
    if style in FACADE_STYLES:
        full=Image.new('RGB',(512,512),EXPERIMENT_CMP_PALETTE['facade'])
        reference=apply_material_finish(reference,full,{'u_min':0,'v_min':0,'u_max':1,'v_max':1,'wall_length_m':4,'wall_height_m':4},style)
    pixels=np.asarray(reference).copy();pixels[np.asarray(labels)==0]=127
    return Image.fromarray(pixels)


def _file_revision(path):
    try:
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    except FileNotFoundError:
        return None


def _cached_texture(key):
    with _cache_lock:
        cached = _cache.get(key)
        if cached is None:
            return None
        _cache.move_to_end(key)
        photo, profile = cached
        return photo, {**profile, 'cache_hit': True, 'worker_seconds': 0.0}


def _generate_texture(labels, reference, seed):
    directory = model_directory()
    base = base_cache_path()
    python = worker_python()
    files = [directory / name for name in ('model.json', 'controlnet/config.json', *WEIGHTS)]
    files.extend(base / name for name in BASE_FILES)
    files.append(python)
    digest = hashlib.sha256(labels.tobytes())
    digest.update(reference.tobytes())
    key = (seed, digest.digest(), tuple((path, _file_revision(path)) for path in files))

    cached = _cached_texture(key)
    if cached is not None:
        return cached
    with _lock:
        cached = _cached_texture(key)
        if cached is not None:
            return cached
        photo, profile = _run_worker(labels, reference, seed, directory, python)
        with _cache_lock:
            _cache[key] = (photo, profile)
            if len(_cache) > _cache_limit:
                _cache.popitem(last=False)
        return photo, {**profile, 'cache_hit': False}


def _run_worker(labels, reference, seed, directory, python):
    with tempfile.TemporaryDirectory(prefix='archigen-v3-') as temporary:
        job=Path(temporary);labels.save(job/'labels.png');reference.save(job/'reference.png')
        (job/'request.json').write_text(json.dumps({'model_directory':str(directory),'seed':seed}))
        env={**os.environ,'USE_TF':'0','USE_FLAX':'0','PYTHONUNBUFFERED':'1','HF_HUB_OFFLINE':'1'}
        started = time.perf_counter()
        try:
            process=subprocess.run([str(python),'-m','src.bridge.facade_v3_worker','--job',str(job)],
                cwd=ROOT,env=env,capture_output=True,text=True,timeout=360)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('V3 generation timed out. Free system memory and try again.') from exc
        if process.returncode:
            error=json.loads((job/'error.json').read_text())['error'] if (job/'error.json').is_file() else 'V3 worker could not start. Check the optional diffusion environment.'
            if 'local' in error.lower() and ('not found' in error.lower() or 'cached' in error.lower()):
                error='The pinned Stable Diffusion base is not cached. Run python scripts/setup_facade_v3.py --download-base.'
            raise RuntimeError(error)
        result=json.loads((job/'result.json').read_text())
        return (job/'result.png').read_bytes(), {**result['profile'], 'worker_seconds': time.perf_counter() - started}


def render_v3_facade(wall,num_floors=1,style=None,seed=42):
    started = time.perf_counter()
    validate_model(verify_weights=False)
    if style is not None and style not in FACADE_STYLES:raise ValueError('Unknown facade material.')
    bridge=FacadeBridge.__new__(FacadeBridge)
    bridge.inference_engine=SimpleNamespace(neural_style=True)
    sketch,bounds,frame,openings=bridge._build_facade_sketch(wall,num_floors=num_floors,is_front=True,target_size=512)
    labels=labels_for_wall(bounds,openings)
    reference=material_reference(style,labels)
    photo_bytes,profile=_generate_texture(labels,reference,seed)
    # Explicit user-selected finishes preserve existing studio material choices.
    def png(image):
        stream=io.BytesIO();image.save(stream,format='PNG');return stream.getvalue()
    if style is not None:
        with Image.open(io.BytesIO(photo_bytes)) as photo:
            photo_bytes=png(apply_material_finish(photo.convert('RGB'),sketch,bounds,style))
    sketch_bytes=png(sketch)
    profile['request_seconds']=time.perf_counter()-started
    return {'photo_bytes':photo_bytes,'sketch_bytes':sketch_bytes,'uv_bounds':bounds,'facade_frame':frame,
        'openings':openings,'wall_length_m':bounds['wall_length_m'],'wall_height_m':bounds['wall_height_m'],
        'model_info':{'model_id':'v3','model':'sd15_semantic10_material_lora_v3','label':'Kaggle V3','resolution':512,
            'selected_step':1000,'experimental':True,'style_conditioned':False,'supported_styles':[],
            'reference_conditioned':True,'finish':style,'profile':profile},'device':'CUDA / sequential CPU offload'}
