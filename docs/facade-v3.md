# Selectable facade models

In **AI Generative Studio → Facades → Facade model**, choose **Pix2Pix**
(original local 256-pixel generator, the default) or **Kaggle V3** (512-pixel
Stable Diffusion 1.5 + ten-channel ControlNet + LoRA). Select an exterior wall,
optionally choose a material finish, generate, then **Apply to selected wall**.
Repeat for other sides. Existing planar UVs and physical opening coordinates
are used by both models. Changing models never silently falls back to Pix2Pix.
The pending generation and latest preview survive navigation within the app;
they are not saved across browser reloads.

V3 uses the selected step-1000 checkpoint from the completed 1500-step Kaggle
version 3 run, not a smoke checkpoint. Its export metadata and expected weight
SHA-256 values are checked before inference. Pix2Pix and other production
weights are unchanged. V3 remains experimental: it can invent painted details,
and material consistency is imperfect. The four optional material choices are
procedural finishes over the output, not four learned architectural classes.
With no finish selected, the original neural output is preserved.

## Local installation

V3 requires NVIDIA CUDA and additional system RAM. CPU-only teammates can keep
using Pix2Pix. The optional diffusion dependencies are isolated from the API:

```powershell
python -m venv --system-site-packages .venv-facade-diffusion
& .venv-facade-diffusion/Scripts/python.exe -m pip install -r requirements-facade-v3.txt
```

Download `archigen-facade-material-v3-model-and-mlflow.zip` from the Output tab
of the team's private Kaggle notebook:
https://www.kaggle.com/code/khalilayeb/archigen-facade-material10-feedback-v3-train
Use the completed version 3 export. Model access requires the team's Kaggle
permissions; this is an optional artifact, not part of the production DVC profile.

```powershell
python scripts/setup_facade_v3.py --archive 'C:/path/to/archigen-facade-material-v3-model-and-mlflow.zip'
& .venv-facade-diffusion/Scripts/python.exe scripts/setup_facade_v3.py --download-base
python scripts/setup_facade_v3.py --check
```

The installer copies only the four inference assets to `models/saved/facade_v3`,
verifies checksums, and refuses conflicting installed assets. The SD1.5 base
downloads separately at revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.
Allow roughly 4 GB disk headroom for export extraction plus the base cache.
Heavy weights stay out of Git. Do not commit tokens or signed download URLs.
For Linux use `.venv-facade-diffusion/bin/python`.

Optional environment variables:

- `ARCHIGEN_DIFFUSION_PYTHON`: absolute path of an alternative diffusion Python.
- `ARCHIGEN_FACADE_V3_DIR`: installed export directory.
- `HF_HOME` / `HF_HUB_CACHE`: base-model cache location.
- `ARCHIGEN_PREWARM_FURNITURE=1`: restore eager furniture loading; by default
  furniture now loads on demand to reserve memory for V3.

The worker uses FP16 autocast, sequential CPU offload, VAE slicing/tiling and
a conservative GPU allocation cap below 3.5 GiB. It requires at least 4 GiB
available RAM **after** importing diffusion dependencies; close unused apps
before generating a new texture. A cache miss runs in a serialized child process
which exits after completion, releasing model memory. The API keeps up to 16
generated textures in memory and reuses the exact PNG for matching semantic
labels, material reference, seed and model files. The cache is cleared on backend
restart. Reusing a texture does not change the model, resolution or settings.
A missing model, insufficient memory
or timeout produces an actionable error and leaves the applied facade intact.
The main API remains responsive while the worker runs. No cloud inference or
ONNX conversion of the diffusion pipeline is needed.

## API

`GET /facade/models` reports availability and setup errors.
`POST /facade/generate` accepts `model: "pix2pix" | "v3"` (default Pix2Pix),
`seed` (default 42), and the existing wall, style and storey fields. Responses
include `model`, `model_info`, physical UV bounds, opening rectangles and both
PNG data URLs. V3 uses a local pinned cache with network access disabled during
generation. The `model_info.profile` fields report `cache_hit`, `request_seconds`,
and `worker_seconds`. `load_seconds` and `seconds` record how long the original
pipeline load and generation took. See `scripts/verify_facade_models.cjs` for the browser regression.

With the API on port 8000, Vite on port 3000 and both models installed, run
`node scripts/verify_facade_models.cjs`. The first run captures real local API
images; subsequent runs replay them for deterministic browser checks. Use
`--capture` to regenerate both outputs. Screenshots and the verification JSON
are written to `outputs/v3-project-integration`. The synthetic test floorplan
and simulated error responses are browser fixtures, not detection benchmarks.
