# Experiment and GitHub tags

Metadata snapshot: **18 November 2026**. Tagging changes metadata only: no
training is rerun, no model is promoted, and no run is renamed or terminated.

## MLflow

The audit tagged **41 runs, 16 non-default experiments, 2 registered models and
4 model versions** across three existing SQLite stores:

| Store | Database | Runs | Experiments |
|---|---|---:|---:|
| Local training | `mlflow.db` in this checkout | 24 | 4 |
| Kaggle experiments and local facade evaluations | `outputs/facade-experiment-mlflow.db` in the `archigen-facade-kaggle` worktree | 16 | 11 |
| Downloaded V2 evaluation | `outputs/kaggle-v2-installed/evaluation/mlflow.db` in the `archigen-facade-semantic` worktree | 1 | 1 |

These are **separate tracking stores**, not a new central server. In the MLflow
UI, open a run's **Tags** section or add the tags as table columns. Experiment
tags summarize all model families/datasets found in that experiment; some old
experiments contain several model architectures.

| Tag | Examples / meaning |
|---|---|
| `archigen.project` | `ArchiGen-3D` |
| `archigen.component` | `facade`, `floorplan` |
| `archigen.dataset` | `CMP`, `CMP+IRF`, `CubiCasa5K`, `bundled-house`; `unspecified` when no supporting record exists |
| `archigen.model.family` | `pix2pix`, `stable-diffusion`, `conditional-gan`, `unetpp`, `semantic-teacher` |
| `archigen.model.version` | `baseline`, `perceptual-ema`, `film-512`, `v1`, `v2`, `v3` |
| `archigen.run.kind` | `training`, `smoke`, `evaluation`, `diagnostic`, `inference-ablation`, `artifact-evaluation`, `artifact-verification` |
| `archigen.lifecycle` | `experimental`, `smoke-only`, `production-reference` |
| `archigen.git.branch` / `archigen.git.commit` | Recorded source branch and training/source SHA, when available |
| `archigen.git.branch.evidence` | Whether the branch was recorded or mapped from the known experiment |
| `archigen.git.branch_snapshot_tag` | Link to the dated code snapshot of that branch; **not the training commit** |
| `archigen.model.selected_step` | `1000` for the selected, fully trained V3 checkpoint |
| `archigen.model.weights_sha256` | Recorded checkpoint fingerprint, when available |
| `archigen.tags.origin` | `historical-backfill` or `training-hook` |

`production-reference` identifies records already associated with the app's
production champion or fallback. It is not a new quality certification. V3
remains experimental. Smoke exports and the earlier retained step-zero V3
comparison remain distinct from the completed V3 training run. Existing review
tags, metrics, statuses and provenance are preserved, including historical runs
whose native status is still `RUNNING`.

Example run filter for the trained V3 generator:

```text
tags.`archigen.model.version` = 'v3' AND tags.`archigen.run.kind` = 'training'
```

Preview or reapply tags to a store:

```powershell
python scripts/tag_experiments.py --store 'local=mlflow.db'
python scripts/tag_experiments.py --store 'local=mlflow.db' --apply --snapshot-manifest docs/tracking/github-tags-2026-11-18.json
```

Repeat `--store 'LABEL=PATH.db'` for additional stores. Use the training environment
with MLflow installed. The script backs up SQLite before applying tags, verifies
that parameters, complete metric histories, run identity/statuses and registry
version stages/sources are unchanged, and writes a report to
`outputs/tracking-tags/mlflow-tags.json`. Running it again with the same manifest
is idempotent. A portable metadata catalog is saved alongside this document in
`docs/tracking/mlflow-tags-2026-11-18.json`; it does not contain the model weights,
artifacts or metric histories and does not replace a tracking server.

The four local training entry points now apply source/model/dataset tags when a
new run starts: Pix2Pix training, floorplan training, CAD fine-tuning and Lovasz
fine-tuning. They also record the current Git SHA, branch and dirty status.
Future Kaggle runs use their own notebook code; rerun the backfill after importing
their portable tracking events to apply this convention.

## GitHub

GitHub has no native branch-label feature. Instead, **26 annotated Git tags**
pin the audited remote branch heads:

```text
snapshot/2026-11-18/experiment/baseline-pix2pix-100ep
snapshot/2026-11-18/codex/facade-material-controlnet-v3
snapshot/2026-11-18/main
```

The additional project marker is `project/archigen-3d/2026-11-18`, pointing to
the committed `main` head `f41a494f709a50b1aae8f33b5d15676be5ff9be3`.
These are code snapshots, not semantic-version releases or trained checkpoints.
They exclude the uncommitted workspace changes. Older release/model-weight tags
were preserved. Every new tag's annotation records its source branch and SHA.

The repository also has 14 topics: `archigen-3d`, `computer-vision`,
`deep-learning`, `mlops`, `mlflow`, `dvc`, `pytorch`, `fastapi`, `threejs`,
`floorplan`, `facade-generation`, `stable-diffusion`, `controlnet`, and
`furniture-reconstruction`.

[View GitHub tags](https://github.com/ayebkalil/archigen-3d/tags).
The full branch-to-tag mapping is in `docs/tracking/github-tags-2026-11-18.json`.

To create another dated snapshot, first fetch commits, preview, then apply:

```powershell
git fetch origin
python scripts/tag_github.py --date YYYY-MM-DD
python scripts/tag_github.py --date YYYY-MM-DD --apply
```

The publisher uses the existing Git credential helper or `GH_TOKEN` /
`GITHUB_TOKEN`. It never prints or saves credentials. It preserves existing
repository topics, pushes only explicit annotated tags atomically, verifies their
remote targets, and refuses to overwrite any conflicting tag. If a branch moves
after a dated snapshot, use a new snapshot date; existing tags remain immutable.
