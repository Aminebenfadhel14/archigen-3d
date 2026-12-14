import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.tracking.tags import run_tags, experiment_tags, tag_training_run
from scripts.tag_github import plan


def test_smoke_and_trained_v3_are_distinct_and_selected_checkpoint_is_preserved():
    params={'architecture':'sd15_semantic10_material_lora_v3','resolution':'512',
            'dataset_counts':"{'CMP': {'train': 400}, 'IRF': {'train': 825}}"}
    smoke=run_tags('ArchiGen-Facade-Material10-Semantic-Feedback-V3',params=params,tags={'mode':'smoke'})
    trained=run_tags('ArchiGen-Facade-Material10-Semantic-Feedback-V3',params=params,
        tags={'mode':'train','selected_checkpoint_step':'1000','git_commit':'a'*40})
    assert smoke['archigen.run.kind']=='smoke'
    assert smoke['archigen.lifecycle']=='smoke-only'
    assert trained['archigen.run.kind']=='training'
    assert trained['archigen.lifecycle']=='experimental'
    assert trained['archigen.model.selected_step']=='1000'
    assert trained['archigen.dataset']=='CMP+IRF'
    assert trained['archigen.git.commit']=='a'*40
    assert 'archigen.git.commit' not in smoke


def test_historical_branch_evidence_is_not_replaced_by_current_checkout():
    values=run_tags('floorplan-multitask-unetpp',params={'img_size':'512'},
        tags={'mlflow.source.git.branch':'feature/floorplan-segmentation-3d','mlflow.source.git.commit':'b'*40})
    assert values['archigen.git.branch']=='feature/floorplan-segmentation-3d'
    assert values['archigen.git.branch.evidence']=='recorded'
    assert values['archigen.git.commit']=='b'*40
    assert values['archigen.dataset']=='CubiCasa5K'


@pytest.mark.parametrize('experiment,name,params,family,version',[
    ('pix2pix-cmp-facades','baseline',{},'pix2pix','baseline'),
    ('pix2pix-cmp-facades','perceptual',{'use_ema':'True'},'pix2pix','perceptual-ema'),
    ('pix2pix-cmp-facades','facade_photorealism_film_512',{},'conditional-gan','film-512'),
    ('pix2pix-cmp-facades','facade_diffusion_control_sdxl_1024',{},'stable-diffusion','sdxl-exploratory'),
    ('ArchiGen Facade V3 Inference Constraints','ablation',{},'stable-diffusion','v2-compositing-ablation'),
    ('ArchiGen Facade Production vs V3 Retained Init','pilot',{},'comparison','retained-init-v3'),
])
def test_model_classification_does_not_promote_experiments(experiment,name,params,family,version):
    values=run_tags(experiment,name,params)
    assert values['archigen.model.family']==family
    assert values['archigen.model.version']==version
    assert values['archigen.lifecycle']=='experimental'


def test_experiment_with_multiple_models_has_aggregate_tags():
    runs=[SimpleNamespace(info=SimpleNamespace(run_name=name),data=SimpleNamespace(params={},tags={}))
          for name in ('baseline','facade_photorealism_film_512')]
    values=experiment_tags('pix2pix-cmp-facades',runs)
    assert values['archigen.model.family']=='conditional-gan,pix2pix'


def test_github_plan_pins_each_branch_and_project_to_committed_shas():
    result=plan('2026-11-18',{'main':'a'*40,'experiment/facade':'b'*40})
    assert result['project']['tag']=='project/archigen-3d/2026-11-18'
    assert result['project']['commit']=='a'*40
    assert result['branches'][0]['tag']=='snapshot/2026-11-18/experiment/facade'
    with pytest.raises(ValueError):plan('not-a-date',{'main':'a'*40})
    with pytest.raises(ValueError):plan('2026-11-18',{'main':'not-a-commit'})


def test_backfill_is_idempotent_and_does_not_change_results(tmp_path):
    pytest.importorskip('mlflow')
    from mlflow.tracking import MlflowClient
    from scripts.tag_experiments import apply_store,results_fingerprint
    database=tmp_path/'test.db'
    client=MlflowClient(tracking_uri='sqlite:///'+database.as_posix())
    experiment=client.create_experiment('pix2pix-cmp-facades',artifact_location=(tmp_path/'artifacts').as_uri())
    run=client.create_run(experiment,tags={'mlflow.runName':'historical-baseline','existing-team-tag':'preserve'})
    client.log_param(run.info.run_id,'epochs','100')
    client.log_metric(run.info.run_id,'val_l1',.35,step=100)
    client.set_terminated(run.info.run_id,'FINISHED')
    client.create_registered_model('ArchiGen-Pix2Pix')
    version=client.create_model_version('ArchiGen-Pix2Pix',(tmp_path/'artifacts').as_uri(),run_id=run.info.run_id)
    before=results_fingerprint(database)
    preview=apply_store('test',database)
    assert preview['changed_tags']>0
    assert 'archigen.project' not in client.get_run(run.info.run_id).data.tags
    report=apply_store('test',database,apply=True,backup_dir=tmp_path/'backups')
    assert report['results_unchanged']
    assert client.get_run(run.info.run_id).data.tags['existing-team-tag']=='preserve'
    assert client.get_run(run.info.run_id).info.status=='FINISHED'
    assert before==results_fingerprint(database)
    assert client.get_registered_model('ArchiGen-Pix2Pix').tags['archigen.project']=='ArchiGen-3D'
    assert client.get_model_version('ArchiGen-Pix2Pix',version.version).tags['archigen.model.version']=='baseline'
    assert list((tmp_path/'backups').glob('*.db'))
    assert apply_store('test',database,apply=True,backup_dir=tmp_path/'backups')['changed_tags']==0


def test_training_hook_adds_source_context_without_changing_metrics(tmp_path,monkeypatch):
    mlflow=pytest.importorskip('mlflow')
    import src.tracking.tags as tracking
    monkeypatch.setattr(tracking,'git_context',lambda:{'git_commit':'c'*40,'git_branch':'experiment/test','git_dirty':'true'})
    previous=mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri('sqlite:///'+(tmp_path/'future.db').as_posix())
        mlflow.set_experiment('pix2pix-cmp-facades')
        with mlflow.start_run(run_name='future-training') as run:
            tag_training_run('facade','CMP','UNet-PatchGAN',256,variant='perceptual-ema')
            mlflow.log_metric('val_l1',.25)
            result=mlflow.get_run(run.info.run_id)
            assert result.data.tags['archigen.git.dirty']=='true'
            assert result.data.tags['archigen.model.version']=='perceptual-ema'
            assert result.data.tags['archigen.lifecycle']=='experimental'
            assert result.data.metrics=={'val_l1':.25}
    finally:
        mlflow.set_tracking_uri(previous)
