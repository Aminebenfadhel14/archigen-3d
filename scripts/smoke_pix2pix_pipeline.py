"""Exercise the real DVC graph with four CMP images in an isolated workspace."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefect", action="store_true", help="Run the smoke test through Prefect.")
    args = parser.parse_args()
    splits = {split: sorted((ROOT / "data/raw/facades" / split).glob("*.jpg"))[:count]
              for split, count in (("train", 2), ("val", 1), ("test", 1))}
    if [len(files) for files in splits.values()] != [2, 1, 1]:
        parser.error("Restore the CMP training, validation and test splits first.")

    workspace = Path(tempfile.mkdtemp(prefix="archigen-pix2pix-"))
    print(f"Isolated smoke workspace: {workspace}", flush=True)
    shutil.copytree(ROOT / "src", workspace / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "dvc.yaml", workspace / "dvc.yaml")
    for split, files in splits.items():
        target = workspace / "data/raw/facades" / split
        target.mkdir(parents=True)
        for file in files:
            shutil.copy2(file, target / file.name)

    config = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
    config["project"].update(experiment_name="pix2pix-dvc-smoke", run_name="isolated-one-epoch-smoke")
    config["training"].update(epochs=1, batch_size=2)
    for model in ("generator", "discriminator"):
        config["model"][model]["num_filters"] = 8
    (workspace / "configs").mkdir()
    (workspace / "configs/params.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    env = {**os.environ, "MLFLOW_TRACKING_URI": "sqlite:///smoke-mlflow.db", "DVC_NO_ANALYTICS": "1"}
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env.get("PATH", "")))
    subprocess.run([sys.executable, "-m", "dvc", "init", "--no-scm"], cwd=workspace, env=env, check=True)
    if args.prefect:
        command = [sys.executable, str(ROOT / "scripts/run_pix2pix_flow.py"), "--workspace", str(workspace)]
    else:
        command = [sys.executable, "-m", "dvc", "repro", "evaluate_and_export"]
    subprocess.run(command, cwd=workspace, env=env, check=True)
    report = workspace / "outputs/mlops/pix2pix/metrics.json"
    print(json.dumps(json.loads(report.read_text(encoding="utf-8")), indent=2))


if __name__ == "__main__":
    main()
