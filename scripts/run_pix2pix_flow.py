"""Run the facade candidate pipeline with observable Prefect task states."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from prefect import flow, get_run_logger, task


@task(task_run_name="{stage}")
def run_dvc_stage(workspace: Path, stage: str) -> None:
    logger = get_run_logger()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env.get("PATH", "")))
    command = [sys.executable, "-m", "dvc", "repro", "--single-item", stage]
    with subprocess.Popen(command, cwd=workspace, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as process:
        assert process.stdout is not None
        with process.stdout as lines:
            for line in lines:
                logger.info("%s", line.rstrip())
        return_code = process.wait()
    if return_code:
        raise RuntimeError(f"DVC stage {stage} failed with exit code {return_code}. See the task logs.")


@flow(name="ArchiGen Pix2Pix candidate")
def pix2pix_candidate(workspace: Path = Path(__file__).resolve().parents[1]) -> None:
    workspace = workspace.resolve()
    run_dvc_stage(workspace, "validate_data")
    run_dvc_stage(workspace, "train_model")
    run_dvc_stage(workspace, "evaluate_and_export")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cron", help="Serve a deployment on this cron schedule instead of running once.")
    args = parser.parse_args()
    if args.cron:
        pix2pix_candidate.serve(name="pix2pix-training", cron=args.cron,
                                parameters={"workspace": str(args.workspace.resolve())})
    else:
        pix2pix_candidate(args.workspace)
