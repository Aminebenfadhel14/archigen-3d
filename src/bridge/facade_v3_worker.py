"""One inference per process, releasing diffusion RAM/VRAM on exit."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--job',required=True)
    args=parser.parse_args();root=Path(args.job)
    try:
        import numpy as np
        from PIL import Image
        from src.models.facade_v3 import FacadeV3Runtime
        job=json.loads((root/'request.json').read_text())
        runtime=FacadeV3Runtime(job['model_directory'])
        image,profile=runtime.generate(np.asarray(Image.open(root/'labels.png')),Image.open(root/'reference.png'),job['seed'])
        image.save(root/'result.png')
        (root/'result.json').write_text(json.dumps({'profile':profile,'selected_step':runtime.metadata['selected_step']}))
    except Exception as exc:
        (root/'error.json').write_text(json.dumps({'error':str(exc)}))
        raise


if __name__=='__main__':main()
