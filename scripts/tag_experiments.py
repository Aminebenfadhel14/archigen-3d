"""Backfill MLflow experiment/run tags without touching results or run statuses."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tracking.tags import experiment_tags, run_tags


def results_fingerprint(path):
    """Protect historical parameters, full metric histories, names and statuses."""
    with sqlite3.connect('file:' + Path(path).resolve().as_posix() + '?mode=ro', uri=True) as db:
        digest = hashlib.sha256()
        for query in ('SELECT * FROM params ORDER BY run_uuid,key',
                      'SELECT * FROM metrics ORDER BY run_uuid,key,step,timestamp,value',
                      'SELECT * FROM latest_metrics ORDER BY run_uuid,key',
                      'SELECT name,version,run_id,source,current_stage,status FROM model_versions ORDER BY name,version',
                      'SELECT run_uuid,name,status,start_time,end_time,artifact_uri,lifecycle_stage,experiment_id FROM runs ORDER BY run_uuid'):
            for row in db.execute(query):
                digest.update(json.dumps(row, default=str).encode())
        return digest.hexdigest()


def backup_store(path, folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    target = folder / (Path(path).stem + '-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.db')
    with sqlite3.connect(path) as source, sqlite3.connect(target) as destination:
        source.backup(destination)
    return target


def apply_store(label, path, *, apply=False, snapshot=None, backup_dir=None):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    before = results_fingerprint(path)
    if apply:
        backup_store(path, backup_dir or ROOT/'outputs/tracking-tags/backups'/label)
    from mlflow.tracking import MlflowClient
    from mlflow.entities import RunTag, ViewType
    client = MlflowClient(tracking_uri='sqlite:///' + path.as_posix())
    snapshot = snapshot or {}
    report = {'store': label, 'experiments': [], 'runs': [], 'registered_models': [], 'changed_tags': 0}
    experiments = []; token = None
    while True:
        page = client.search_experiments(view_type=ViewType.ALL, max_results=1000, page_token=token)
        experiments.extend(page); token = page.token
        if not token: break
    for experiment in experiments:
        runs = []; token = None
        while True:
            page = client.search_runs([experiment.experiment_id], run_view_type=ViewType.ALL,
                                      max_results=1000, page_token=token)
            runs.extend(page); token = page.token
            if not token: break
        if experiment.name == 'Default' and not runs:
            continue
        values = experiment_tags(experiment.name, runs)
        for key, value in values.items():
            if experiment.tags.get(key) != value:
                report['changed_tags'] += 1
                if apply: client.set_experiment_tag(experiment.experiment_id, key, value)
        report['experiments'].append({'id': experiment.experiment_id, 'name': experiment.name, 'tags': values})
        for run in runs:
            values = run_tags(experiment.name, run.info.run_name, run.data.params, run.data.tags)
            values['archigen.tags.origin'] = 'historical-backfill'
            branch = values.get('archigen.git.branch')
            entry = next((item for item in snapshot.get('branches', []) if item['branch'] == branch), None)
            if entry:
                values.update({'archigen.git.branch_snapshot_tag': entry['tag'],
                               'archigen.git.branch_snapshot_commit': entry['commit'],
                               'archigen.git.snapshot_scope': 'branch-head-not-training-commit'})
            changes = {key: value for key, value in values.items() if run.data.tags.get(key) != value}
            report['changed_tags'] += len(changes)
            if apply and changes:
                client.log_batch(run.info.run_id, tags=[RunTag(key, value) for key, value in changes.items()])
            if apply:
                actual = client.get_run(run.info.run_id).data.tags
                if any(actual.get(key) != value for key, value in values.items()):
                    raise RuntimeError('MLflow did not persist all planned tags: ' + run.info.run_id)
            report['runs'].append({'id': run.info.run_id, 'name': run.info.run_name,
                                   'experiment': experiment.name, 'status': run.info.status, 'tags': values})
    models = []; token = None
    while True:
        page = client.search_registered_models(max_results=1000, page_token=token)
        models.extend(page); token = page.token
        if not token: break
    for registered in models:
        values = {'archigen.project':'ArchiGen-3D', 'archigen.tags.schema_version':'1'}
        if 'pix2pix' in registered.name.lower():
            values.update({'archigen.component':'facade','archigen.model.family':'pix2pix','archigen.dataset':'CMP'})
        for key,value in values.items():
            if registered.tags.get(key) != value:
                report['changed_tags'] += 1
                if apply: client.set_registered_model_tag(registered.name,key,value)
        versions = []; token = None
        while True:
            page = client.search_model_versions(max_results=1000,page_token=token)
            versions.extend(v for v in page if v.name == registered.name); token = page.token
            if not token: break
        model_report = {'name':registered.name,'tags':values,'versions':[]}
        for version in versions:
            linked = next((r for r in report['runs'] if r['id'] == version.run_id),None)
            version_tags = {**values}
            if linked:
                version_tags.update({key:value for key,value in linked['tags'].items()
                                     if key.startswith(('archigen.model.','archigen.git.','archigen.lifecycle','archigen.component','archigen.dataset'))})
            for key,value in version_tags.items():
                if version.tags.get(key) != value:
                    report['changed_tags'] += 1
                    if apply: client.set_model_version_tag(registered.name,version.version,key,value)
            model_report['versions'].append({'version':version.version,'run_id':version.run_id,'tags':version_tags})
        report['registered_models'].append(model_report)
    after = results_fingerprint(path)
    if after != before:
        raise RuntimeError('Historical parameters, metrics or run identity changed. Inspect the saved backup.')
    report['results_unchanged'] = True
    report['applied'] = apply
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', action='append', help='LABEL=PATH.db; repeat for separate stores')
    parser.add_argument('--apply', action='store_true', help='Persist tags; otherwise preview only')
    parser.add_argument('--snapshot-manifest', type=Path)
    parser.add_argument('--report', type=Path, default=ROOT/'outputs/tracking-tags/mlflow-tags.json')
    args = parser.parse_args()
    stores = args.store or ['local=' + str(ROOT/'mlflow.db')]
    parsed = []
    for item in stores:
        label, separator, filename = item.partition('=')
        if not separator or not label or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for c in label):
            parser.error('Use a simple lowercase label and a database path: LABEL=PATH.db')
        path = Path(filename).resolve()
        if not path.is_file(): parser.error('Missing database: ' + str(path))
        if label in [value[0] for value in parsed] or path in [value[1] for value in parsed]:
            parser.error('Each store label and path must be unique.')
        parsed.append((label,path))
    snapshot = json.loads(args.snapshot_manifest.read_text()) if args.snapshot_manifest else {}
    reports = [apply_store(label,path,apply=args.apply,snapshot=snapshot) for label,path in parsed]
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps({'schema_version':1,'stores':reports},indent=2),encoding='utf-8')
    print(json.dumps({'applied':args.apply,'stores':len(reports),
        'experiments':sum(len(r['experiments']) for r in reports),
        'runs':sum(len(r['runs']) for r in reports),
        'registered_models':sum(len(r['registered_models']) for r in reports),
        'model_versions':sum(len(m['versions']) for r in reports for m in r['registered_models']),
        'changed_tags':sum(r['changed_tags'] for r in reports),'results_unchanged':True,'report':str(args.report)}))


if __name__ == '__main__': main()
