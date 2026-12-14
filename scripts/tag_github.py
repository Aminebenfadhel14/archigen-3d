"""Publish annotated branch snapshots and additive GitHub repository topics."""
import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = 'ayebkalil/archigen-3d'
TOPICS = ['archigen-3d', 'computer-vision', 'deep-learning', 'mlops', 'mlflow',
          'dvc', 'pytorch', 'fastapi', 'threejs', 'floorplan', 'facade-generation',
          'stable-diffusion', 'controlnet', 'furniture-reconstruction']


def git(*args, check=True, timeout=30, **kwargs):
    return subprocess.run(['git', *args], cwd=ROOT, text=True, capture_output=True,
                          check=check, timeout=timeout, **kwargs)


def api(path, *, data=None, token=None, method=None):
    headers={'Accept':'application/vnd.github+json','User-Agent':'ArchiGen-experiment-tags',
             'X-GitHub-Api-Version':'2022-11-28'}
    if token: headers['Authorization']='Bearer '+token
    request=urllib.request.Request('https://api.github.com/repos/'+REPO+'/'+path,
        data=json.dumps(data).encode() if data is not None else None,headers=headers,method=method)
    with urllib.request.urlopen(request,timeout=40) as response:
        return json.load(response)


def credentials():
    # Read the existing credential helper in memory. Never print or persist its token.
    if os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN'):
        return os.environ.get('GH_TOKEN') or os.environ['GITHUB_TOKEN']
    result=git('credential','fill',input='protocol=https\nhost=github.com\n\n',
               env={**os.environ,'GIT_TERMINAL_PROMPT':'0','GCM_INTERACTIVE':'never'},timeout=20)
    values=dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
    if not values.get('password'):raise RuntimeError('Authenticate Git locally before publishing tags.')
    return values['password']


def branch_heads(token=None):
    branches=[]; page=1
    while True:
        items=api(f'branches?per_page=100&page={page}',token=token)
        branches.extend(items)
        if len(items)<100:break
        page+=1
    return {item['name']:item['commit']['sha'] for item in branches}


def plan(day, heads):
    date.fromisoformat(day)
    if 'main' not in heads:raise ValueError('The project snapshot requires the main branch.')
    for sha in heads.values():
        if not re.fullmatch('[0-9a-f]{40}',sha):raise ValueError('Invalid branch commit SHA.')
    branches=[{'branch':name,'commit':sha,'tag':f'snapshot/{day}/{name}'} for name,sha in sorted(heads.items())]
    return {'schema_version':1,'repository':REPO,'snapshot_date':day,'branches':branches,
            'project':{'branch':'main','commit':heads['main'],'tag':f'project/archigen-3d/{day}'},
            'scope':'Committed branch heads only; excludes uncommitted work. Not a model promotion or a semantic-version release.'}


def remote_tags(token=None):
    refs=api('git/matching-refs/tags/',token=token)
    return {item['ref'].removeprefix('refs/tags/'):item['object'] for item in refs}


def resolved_commit(value,token=None):
    while value['type']=='tag':
        value=api('git/tags/'+value['sha'],token=token)['object']
    return value['sha'] if value['type']=='commit' else None


def publish(manifest,token):
    entries=[*manifest['branches'],manifest['project']]
    existing=remote_tags(token)
    # Preflight all conflicts and local objects before creating any references.
    for item in entries:
        name,sha=item['tag'],item['commit']
        if name in existing and (existing[name]['type']!='tag' or resolved_commit(existing[name],token)!=sha):
            raise ValueError('Refusing to move or replace an existing GitHub tag: '+name)
        local=git('rev-parse','--verify','refs/tags/'+name+'^{}',check=False)
        if local.returncode==0 and local.stdout.strip()!=sha:
            raise ValueError('Refusing to move an existing local tag: '+name)
        git('cat-file','-e',sha+'^{commit}')
    for item in entries:
        name,sha=item['tag'],item['commit']
        if git('show-ref','--verify','--quiet','refs/tags/'+name,check=False).returncode:
            message=(f"ArchiGen-3D snapshot: {item['branch']}\n\n"
                     f"Source branch: {item['branch']}\nCommit: {sha}\nSnapshot date: {manifest['snapshot_date']}\n\n"
                     'Committed code snapshot only. Excludes uncommitted changes.\n'
                     'This tag does not assert model quality or promote an experimental model.\n')
            with tempfile.TemporaryDirectory(prefix='archigen-tag-') as folder:
                body=Path(folder)/'annotation.txt';body.write_text(message,encoding='utf-8')
                git('tag','-a',name,sha,'-F',str(body))
    missing=[item for item in entries if item['tag'] not in existing]
    if missing:
        refs=[f"refs/tags/{item['tag']}:refs/tags/{item['tag']}" for item in missing]
        result=git('-c','http.lowSpeedLimit=1','-c','http.lowSpeedTime=30',
                   'push','--atomic','origin',*refs,timeout=180)
        print(f'Published {len(missing)} annotated tags.')
    actual=remote_tags(token)
    for item in entries:
        if item['tag'] not in actual or resolved_commit(actual[item['tag']],token)!=item['commit']:
            raise RuntimeError('Remote tag verification failed: '+item['tag'])
    previous=api('topics',token=token).get('names',[])
    combined=list(dict.fromkeys([*previous,*TOPICS]))
    if len(combined)>20:raise ValueError('Adding topics would exceed GitHub’s 20-topic limit; existing topics were preserved.')
    if set(previous)!=set(combined):api('topics',data={'names':combined},token=token,method='PUT')
    topics=api('topics',token=token)['names']
    if set(topics)!=set(combined):raise RuntimeError('Repository topics were not persisted.')
    manifest.update({'published':True,'topics':topics,'annotated_tags_verified':len(entries)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',required=True,help='Snapshot date YYYY-MM-DD')
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--report',type=Path,default=ROOT/'outputs/tracking-tags/github-tags.json')
    args=parser.parse_args()
    token=credentials() if args.apply else None
    manifest=plan(args.date,branch_heads(token))
    if args.apply:publish(manifest,token)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'applied':args.apply,'branches':len(manifest['branches']),
                      'project_tag':manifest['project']['tag'],'report':str(args.report)}))


if __name__=='__main__':main()
