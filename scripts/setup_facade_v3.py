"""Install the selected Kaggle V3 export without changing production weights."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.facade_v3 import BASE_MODEL, BASE_REVISION, BASE_FILES, WEIGHTS, model_directory, validate_model

ASSETS = ('model.json', 'controlnet/config.json', *WEIGHTS)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def install_archive(archive, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Extract a fixed allowlist to generated paths, never archive-provided paths.
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory(
            prefix='facade-v3-', dir=destination.parent) as temporary:
        stage = Path(temporary)
        for name in ASSETS:
            matches = [item for item in source.infolist()
                       if item.filename.replace('\\', '/').endswith('/export/' + name)
                       or item.filename in (name, 'export/' + name)]
            if len(matches) != 1:
                raise ValueError('Archive needs exactly one selected export asset: ' + name)
            item = matches[0]
            if '..' in PurePosixPath(item.filename.replace('\\', '/')).parts:
                raise ValueError('Unsafe archive member.')
            if item.file_size > 800 * 1024**2:
                raise ValueError('Unexpectedly large V3 asset: ' + name)
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as incoming, target.open('wb') as outgoing:
                shutil.copyfileobj(incoming, outgoing)
        validate_model(stage)
        # Verify everything before modifying the destination. Never replace conflicts.
        for name in ASSETS:
            existing = destination / name
            if existing.exists() and digest(existing) != digest(stage / name):
                raise ValueError('Refusing to replace a different installed asset: ' + str(existing))
        for name in ASSETS:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                (stage / name).replace(target)
    validate_model(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Kaggle V3 model-and-MLflow ZIP')
    parser.add_argument('--download-base', action='store_true', help='Download pinned FP16 SD1.5 base (~2 GiB)')
    parser.add_argument('--check', action='store_true', help='Verify installed checkpoint, cache and worker')
    args = parser.parse_args()
    if not (args.archive or args.download_base or args.check):
        parser.error('Choose --archive, --download-base, or --check.')
    if args.archive:
        install_archive(args.archive, model_directory())
        print('Selected step-1000 V3 export installed and SHA-256 verified.')
    if args.download_base:
        from huggingface_hub import snapshot_download
        snapshot_download(BASE_MODEL, revision=BASE_REVISION, allow_patterns=list(BASE_FILES))
        print('Pinned FP16 base cached.')
    if args.check:
        validate_model()
        from src.bridge.facade_v3 import model_status
        status = model_status()
        print(status)
        if not status['available']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
