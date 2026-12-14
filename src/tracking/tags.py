"""Evidence-based, namespaced tags shared by historical and future runs."""
import ast
import subprocess
from pathlib import Path

PROJECT = 'ArchiGen-3D'
REPOSITORY = 'https://github.com/ayebkalil/archigen-3d'
ROOT = Path(__file__).resolve().parents[2]
PREFIX = 'archigen.'

BRANCHES = {
    'ArchiGen-Facade-SD15-ControlNet': 'codex/facade-controlnet-kaggle-mlflow',
    'ArchiGen-Facade-Semantic7-LoRA-V2': 'codex/facade-semantic-controlnet-v2',
    'ArchiGen-Facade-Material10-Semantic-Feedback-V3': 'codex/facade-material-controlnet-v3',
    'ArchiGen-Facade-V3-Semantic-Teacher': 'codex/facade-material-controlnet-v3',
    'ArchiGen-Facade-V3-Teacher-Recovery-Diagnostic': 'codex/facade-material-controlnet-v3',
    'ArchiGen-Facade-Semantic7-V2-Evaluation': 'codex/facade-semantic-controlnet-v2',
    'ArchiGen-Facade-SD15-ControlNet-Evaluation': 'codex/facade-controlnet-kaggle-mlflow',
    'ArchiGen-Facade-V2-Local-House-Test': 'codex/facade-semantic-controlnet-v2',
    'ArchiGen-Facade-Local-Wall-Test': 'codex/facade-controlnet-kaggle-mlflow',
}


def git_context(root=ROOT):
    def git(*args):
        result = subprocess.run(['git', *args], cwd=root, capture_output=True,
                                text=True, timeout=15, check=True)
        return result.stdout.strip()
    try:
        return {'git_commit': git('rev-parse', 'HEAD'),
                'git_branch': git('branch', '--show-current') or 'detached',
                'git_dirty': str(bool(git('status', '--porcelain'))).lower()}
    except (OSError, subprocess.SubprocessError):
        return {}


def run_tags(experiment, name='', params=None, tags=None):
    """Classify recorded evidence only. Never infer a historical SHA from HEAD."""
    params, tags = params or {}, tags or {}
    text = ' '.join([experiment, name, str(params.get('architecture', ''))]).lower()
    component = 'floorplan' if 'floorplan' in text else 'facade' if any(
        token in text for token in ('facade', 'pix2pix', 'controlnet')) else 'unclassified'
    task = 'semantic-segmentation' if component == 'floorplan' else 'image-to-image' if component == 'facade' else 'unspecified'
    family, architecture, version = 'unspecified', 'unspecified', 'unspecified'
    dataset = 'unspecified'
    if component == 'floorplan':
        family, architecture, dataset = 'unetpp', 'UNet++-ResNet34-dual-head', 'CubiCasa5K'
        version = 'lovasz-finetune' if 'lovasz' in text else 'cad-finetune' if 'finetune' in text else 'multitask'
        if 'fallback' in text:
            version = 'blend-alpha-0.3'
    elif component == 'facade':
        if 'teacher' in text:
            family, architecture, version, task = 'semantic-teacher', 'semantic-teacher', 'v3', 'semantic-segmentation'
        elif 'production vs' in text:
            family, architecture, version = 'comparison', 'Pix2Pix-vs-SD15', 'retained-init-v3'
        elif 'inference constraints' in text:
            family, architecture, version = 'stable-diffusion', 'SD15-ControlNet-LoRA', 'v2-compositing-ablation'
        elif 'material10' in text or 'material_lora_v3' in text:
            family, architecture, version = 'stable-diffusion', 'SD15-ControlNet10-LoRA', 'v3'
        elif 'semantic7' in text or 'v2-local-house' in text:
            family, architecture, version = 'stable-diffusion', 'SD15-ControlNet7-LoRA', 'v2'
        elif 'sd15' in text or 'local-wall-test' in text:
            family, architecture, version, dataset = 'stable-diffusion', 'SD15-ControlNet', 'v1', 'CMP'
        elif 'sdxl' in text or 'diffusion_control' in text:
            family, architecture, version = 'stable-diffusion', 'SDXL-Canny-ControlNet', 'sdxl-exploratory'
        elif 'film' in text or 'photorealism' in text:
            family, architecture, version, dataset = 'conditional-gan', 'Residual-FiLM-512', 'film-512', 'CMP'
        else:
            family, architecture, dataset = 'pix2pix', 'UNet-PatchGAN', 'CMP'
            if str(params.get('use_ema', '')).lower() == 'true' or 'ema' in text:
                version = 'perceptual-ema'
            elif params.get('lambda_perc') or params.get('lambda_lpips') or 'perceptual' in text:
                version = 'perceptual'
            elif params.get('upsample_mode') == 'nearest':
                version = 'enhanced'
            else:
                version = 'baseline'
    if params.get('architecture'):
        architecture = str(params['architecture'])
    counts = params.get('dataset_counts')
    if counts:
        try:
            counts = ast.literal_eval(counts) if isinstance(counts, str) else counts
            if isinstance(counts, dict) and counts:
                dataset = '+'.join(sorted(str(key) for key in counts))
        except (ValueError, SyntaxError):
            pass
    # Evaluation manifests name the two validation domains explicitly.
    if 'semantic7-v2-evaluation' in text:
        dataset = 'CMP+IRF'
    if 'cmp' in str(params.get('split', '')).lower():
        dataset = 'CMP'
    if tags.get('case') == 'single_bundled_house' or 'local-house-test' in text or 'local-wall-test' in text:
        dataset = 'bundled-house'

    mode = tags.get('mode', '')
    epochs = params.get('epochs')
    kind = 'training'
    if mode == 'smoke' or str(epochs) == '1':
        kind = 'smoke'
    elif 'diagnostic' in text:
        kind = 'diagnostic'
    elif tags.get('experiment_type') == 'inference_compositing_ablation':
        kind = 'inference-ablation'
    elif any(word in text for word in ('evaluation', 'local-house', 'local-wall', 'production vs', 'official_split', 'champion_ema')):
        kind = 'evaluation'
    role = tags.get('model_role', '')
    if 'sync_missing_models_to_mlflow' in tags.get('mlflow.source.name', ''):
        kind = 'artifact-evaluation'
    if role == 'fallback_router':
        kind = 'artifact-verification'
    lifecycle = 'production-reference' if role in ('champion_production', 'fallback_router') else 'experimental'
    if kind == 'smoke':
        lifecycle = 'smoke-only'
    environment = 'unspecified'
    if tags.get('kaggle_source_run_id') or tags.get('gpu') == 'Tesla T4':
        environment = 'kaggle'
    elif tags.get('mlflow.source.type') == 'LOCAL' or 'local rtx' in tags.get('mlflow.note.content', '').lower() or 'RTX 3050' in tags.get('device', ''):
        environment = 'local'
    result = {'project': PROJECT, 'repository': REPOSITORY, 'tags.schema_version': '1',
              'component': component, 'task': task, 'dataset': dataset,
              'model.family': family, 'model.architecture': architecture, 'model.version': version,
              'run.kind': kind, 'lifecycle': lifecycle,
              'source.environment': environment}
    if 'sync_missing_models_to_mlflow' in tags.get('mlflow.source.name', ''):
        result['evidence.type'] = 'historical-summary'
    branch = tags.get('mlflow.source.git.branch') or tags.get('git_branch') or tags.get('branch')
    if branch:
        result.update({'git.branch': branch, 'git.branch.evidence': 'recorded'})
    elif experiment in BRANCHES:
        result.update({'git.branch': BRANCHES[experiment], 'git.branch.evidence': 'experiment-mapping'})
    commit = tags.get('mlflow.source.git.commit') or tags.get('git_commit')
    if commit:
        result['git.commit'] = commit
    if 'git_dirty' in tags:
        result['git.dirty'] = str(tags['git_dirty']).lower()
    resolution = params.get('resolution') or params.get('image_size') or params.get('img_size')
    if resolution:
        result['image.resolution'] = str(resolution)
    if tags.get('selected_checkpoint_step'):
        result['model.selected_step'] = tags['selected_checkpoint_step']
    if tags.get('selected_checkpoint_weights_sha256') or params.get('sha256') or params.get('weights_sha256'):
        result['model.weights_sha256'] = tags.get('selected_checkpoint_weights_sha256') or params.get('sha256') or params['weights_sha256']
    if params.get('manifest_sha256'):
        result['dataset.manifest_sha256'] = params['manifest_sha256']
    return {PREFIX + key: str(value) for key, value in result.items()}


def experiment_tags(experiment, runs):
    profiles = [run_tags(experiment, r.info.run_name, r.data.params, r.data.tags) for r in runs]
    result = {PREFIX+'project': PROJECT, PREFIX+'repository': REPOSITORY, PREFIX+'tags.schema_version': '1'}
    for key in ('component', 'task', 'dataset', 'model.family', 'model.version', 'lifecycle'):
        values = sorted({p[PREFIX+key] for p in profiles})
        if values:
            result[PREFIX+key] = ','.join(values)
    branches = sorted({p[PREFIX+'git.branch'] for p in profiles if PREFIX+'git.branch' in p})
    if branches:
        result[PREFIX+'git.branches'] = ','.join(branches)
    return result


def tag_training_run(component, dataset, architecture, resolution, variant=None):
    """Call once just after start_run. Never changes parameters, metrics or status."""
    import mlflow
    from mlflow.tracking import MlflowClient
    active = mlflow.active_run()
    if active is None:
        raise RuntimeError('Start the MLflow run before applying training tags.')
    client = MlflowClient()
    experiment = client.get_experiment(active.info.experiment_id)
    context = {**active.data.tags, **git_context()}
    values = run_tags(experiment.name, active.info.run_name,
                      {'architecture': architecture, 'resolution': resolution}, context)
    values.update({PREFIX+'component': component, PREFIX+'dataset': dataset,
                   PREFIX+'run.kind': 'training', PREFIX+'lifecycle': 'experimental',
                   PREFIX+'tags.origin': 'training-hook'})
    if variant:
        values[PREFIX+'model.variant'] = variant
        values[PREFIX+'model.version'] = variant
    mlflow.set_tags(values)
    for key in ('project', 'repository', 'tags.schema_version', 'component', 'task'):
        client.set_experiment_tag(experiment.experiment_id, PREFIX+key, values[PREFIX+key])
