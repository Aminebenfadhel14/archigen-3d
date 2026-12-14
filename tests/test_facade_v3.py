import hashlib
import io
import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image
import pytest

from src.models import facade_v3 as model
from src.bridge import facade_v3 as bridge

WALL = {'id':'east','is_exterior':True,'height_m':2.5,'geometry_fixed':True,
        'polygon_meters':[[0,0],[8,0],[8,.2],[0,.2]],
        'openings':[{'type':'door','position_along_wall_m':4,'width_m':1,'height_m':1.9,'sill_m':0},
                    {'type':'window','position_along_wall_m':2,'width_m':1.3,'height_m':1.1,'sill_m':.9}]}


def test_registered_elevation_uses_one_silhouette_and_real_openings_for_both_models():
    wall = {**WALL, 'height_m': 5.5, 'elevation_panels': [
        {'x': 0, 'y': 0, 'width': 8, 'height': 2.5},
        {'x': 2, 'y': 2.5, 'width': 5, 'height': 3},
    ], 'openings': [WALL['openings'][0],
                    {**WALL['openings'][1], 'position_along_wall_m': 5, 'sill_m': 3.6}]}
    for size, neural_style in ((256, False), (512, True)):
        renderer = bridge.FacadeBridge.__new__(bridge.FacadeBridge)
        renderer.inference_engine = SimpleNamespace(neural_style=neural_style)
        sketch, bounds, _, openings = renderer._build_facade_sketch(wall, target_size=size)
        labels = bridge.labels_for_wall(bounds, openings, size)
        assert len(bounds['panel_uv_rects']) == 2
        assert [opening['type'] for opening in openings] == ['door', 'window']
        assert openings[1]['sill_m'] == pytest.approx(3.6, abs=.04)

        def pixel(x, y):
            u = bounds['u_min'] + (bounds['u_max'] - bounds['u_min']) * x / 8
            v = bounds['v_min'] + (bounds['v_max'] - bounds['v_min']) * y / 5.5
            return (round(u * size), round((1 - v) * size))

        assert labels.getpixel(pixel(1, 3.5)) == 0
        assert labels.getpixel(pixel(1, 1.5)) == 1
        assert labels.getpixel(pixel(4, 1)) == 3
        assert labels.getpixel(pixel(5, 4)) == 2
        assert sketch.getpixel(pixel(1, 3.5)) == sketch.getpixel((0, 0))


@pytest.fixture
def export(tmp_path, monkeypatch):
    directory=tmp_path/'export'
    metadata=json.loads((model.ROOT/'models/saved/facade_v3/model.json').read_text())
    weights={}
    for index,name in enumerate(model.WEIGHTS):
        target=directory/name;target.parent.mkdir(parents=True,exist_ok=True)
        content=bytes([index])*2048;target.write_bytes(content)
        weights[name]=hashlib.sha256(content).hexdigest()
        metadata['lora_sha256' if name.startswith('lora/') else 'weights_sha256']=weights[name]
    (directory/'controlnet/config.json').write_text(json.dumps({'conditioning_channels':10}))
    (directory/'model.json').write_text(json.dumps(metadata))
    monkeypatch.setattr(model,'WEIGHTS',weights)
    return directory,metadata


def test_selected_export_integrity_and_corruption(export):
    directory,_=export
    assert model.validate_model(directory)['selected_step']==1000
    path=directory/'lora/facade_lora.safetensors'
    path.write_bytes(b'x'*2048)
    with pytest.raises(ValueError,match='checksum'):model.validate_model(directory)


@pytest.mark.parametrize('change',[{'selected_step':0},{'completed_optimizer_steps':0},
    {'architecture':'v2'},{'improved_selection_score':False},{'quality_status':'SMOKE_TEST'}])
def test_reject_smoke_or_unselected_checkpoint(export,change):
    directory,metadata=export;metadata.update(change)
    (directory/'model.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='selected, trained'):model.validate_model(directory)


def test_semantic_map_uses_bottom_origin_and_exact_openings():
    bounds={'u_min':.1,'u_max':.9,'v_min':.25,'v_max':.75}
    opening={'type':'door','uv_rect':[.4,.25,.5,.6]}
    labels=np.asarray(bridge.labels_for_wall(bounds,[opening]))
    assert labels.shape==(512,512)
    assert set(np.unique(labels))=={0,1,3}
    assert labels[round(.65*512),round(.45*512)]==3
    assert labels[round(.3*512),round(.45*512)]==1
    assert labels[0,0]==0
    blank=np.asarray(bridge.labels_for_wall(bounds,[]))
    assert set(np.unique(blank))=={0,1}, 'A blank wall must have no generated opening labels'
    reference=np.asarray(bridge.material_reference(None,Image.fromarray(labels)))
    assert np.all(reference[labels==0]==127)


def fake_worker(monkeypatch,tmp_path,fail=False):
    monkeypatch.setattr(bridge,'validate_model',lambda **kwargs:None)
    monkeypatch.setattr(bridge,'_cache',OrderedDict())
    def run(command,**kwargs):
        job=Path(command[-1]);request=json.loads((job/'request.json').read_text())
        assert command[1:3]==['-m','src.bridge.facade_v3_worker']
        assert kwargs['env']['HF_HUB_OFFLINE']=='1'
        assert request['seed']==17
        assert Image.open(job/'labels.png').size==(512,512)
        if fail:
            (job/'error.json').write_text(json.dumps({'error':'Insufficient GPU memory'}))
            return SimpleNamespace(returncode=1)
        Image.new('RGB',(512,512),(101,142,180)).save(job/'result.png')
        (job/'result.json').write_text(json.dumps({'profile':{'seconds':1}}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(bridge.subprocess,'run',run)


def test_worker_bridge_preserves_physical_uv_and_model_identity(monkeypatch,tmp_path):
    fake_worker(monkeypatch,tmp_path)
    result=bridge.render_v3_facade(WALL,style=None,seed=17)
    assert Image.open(io.BytesIO(result['photo_bytes'])).size==(512,512)
    assert result['uv_bounds']['wall_length_m']==8
    assert result['uv_bounds']['wall_height_m']==2.5
    assert len(result['openings'])==2
    assert result['model_info']['model_id']=='v3'
    assert result['model_info']['selected_step']==1000
    assert result['model_info']['style_conditioned'] is False
    assert result['model_info']['finish'] is None


def test_worker_failure_never_substitutes_pix2pix(monkeypatch,tmp_path):
    fake_worker(monkeypatch,tmp_path,fail=True)
    with pytest.raises(RuntimeError,match='Insufficient GPU'):bridge.render_v3_facade(WALL,seed=17)


def test_repeated_v3_inputs_reuse_exact_texture_and_invalidate_on_input_or_model_change(monkeypatch,tmp_path):
    fake_worker(monkeypatch,tmp_path)
    monkeypatch.setattr(bridge,'model_directory',lambda:tmp_path)
    metadata=tmp_path/'model.json'
    metadata.write_text('{}')
    calls=[]

    def generate(labels,reference,seed,directory,python):
        calls.append(seed)
        image=io.BytesIO()
        Image.new('RGB',(512,512),(101,142,seed)).save(image,format='PNG')
        return image.getvalue(),{'seconds':1,'worker_seconds':2}

    monkeypatch.setattr(bridge,'_run_worker',generate)
    first=bridge.render_v3_facade(WALL,seed=17)
    repeated=bridge.render_v3_facade({**WALL,'id':'same-elevation'},seed=17)
    assert calls==[17]
    assert first['photo_bytes']==repeated['photo_bytes']
    assert first['model_info']['profile']['cache_hit'] is False
    assert repeated['model_info']['profile']['cache_hit'] is True
    assert repeated['model_info']['profile']['worker_seconds']==0

    bridge.render_v3_facade(WALL,seed=18)
    bridge.render_v3_facade({**WALL,'openings':[]},seed=17)
    bridge.render_v3_facade(WALL,style='Traditional Brick',seed=17)
    metadata.write_text('{"revision":1}')
    bridge.render_v3_facade(WALL,seed=17)
    assert calls==[17,18,17,17,17]


def test_archive_installer_verifies_before_installing(export,tmp_path,monkeypatch):
    import scripts.setup_facade_v3 as setup
    source,_=export
    archive=tmp_path/'export.zip'
    with zipfile.ZipFile(archive,'w') as out:
        for path in source.rglob('*'):
            if path.is_file():out.write(path,'facade-material-v3/export/'+path.relative_to(source).as_posix())
        out.writestr('../../unexpected.txt','must not be extracted')
    destination=tmp_path/'installed'
    setup.install_archive(archive,destination)
    assert model.validate_model(destination)['selected_step']==1000
    assert not (tmp_path/'unexpected.txt').exists()
    setup.install_archive(archive,destination)  # Idempotent.
    (destination/'model.json').write_text('{}')
    with pytest.raises(ValueError,match='Refusing to replace'):setup.install_archive(archive,destination)


def test_api_dispatch_and_fail_closed(monkeypatch):
    from backend.app import main
    from fastapi.testclient import TestClient
    import app.floorplan_engine as floorplan
    client=TestClient(main.app)
    calls=[]
    def render(wall,num_floors,style,seed):
        calls.append((wall,num_floors,style,seed))
        return {'photo_bytes':b'png','sketch_bytes':b'layout','device':'CUDA worker',
                'uv_bounds':{},'facade_frame':{},'wall_length_m':8,'wall_height_m':2.5,
                'openings':[],'model_info':{'model_id':'v3','resolution':512}}
    monkeypatch.setattr(bridge,'render_v3_facade',render)
    def forbid_pipeline():raise AssertionError('V3 must not load the floorplan models')
    monkeypatch.setattr(floorplan.FloorplanPipeline,'get_instance',forbid_pipeline)
    result=client.post('/facade/generate',json={'wall':WALL,'model':'v3','style':None,'seed':17})
    assert result.status_code==200,result.text
    assert result.json()['model']=='v3'
    assert result.json()['model_info']['resolution']==512
    assert calls[0][2:] == (None,17)
    assert calls[0][0]['geometry_fixed'] is True
    def fail(*args):raise RuntimeError('V3 needs more free GPU memory')
    monkeypatch.setattr(bridge,'render_v3_facade',fail)
    result=client.post('/facade/generate',json={'wall':WALL,'model':'v3'})
    assert result.status_code==503 and 'GPU memory' in result.json()['detail']
    assert client.post('/facade/generate',json={'model':'unknown'}).status_code==422
    assert client.post('/facade/generate',json={'model':'v3','seed':-1}).status_code==422
    assert client.post('/facade/generate',json={'model':'v3','wall':{**WALL,'is_exterior':False}}).status_code==422
    assert client.post('/facade/generate',json={'model':'v3','wall_id':'missing','layout':{'walls':[WALL]}}).status_code==404


def test_default_api_retains_pix2pix(monkeypatch):
    from backend.app import main
    from fastapi.testclient import TestClient
    import app.floorplan_engine as floorplan
    def render(**kwargs):
        return {'photo_bytes':b'pix','sketch_bytes':b'layout','uv_bounds':{},'facade_frame':{},
                'wall_length_m':8,'wall_height_m':2.5,'openings':[],'model_info':{'resolution':256}}
    fake=SimpleNamespace(inference_engine=SimpleNamespace(neural_style=False),device_name='CPU',render_wall_facade=render)
    monkeypatch.setattr(floorplan.FloorplanPipeline,'get_instance',lambda:SimpleNamespace(bridge=fake))
    result=TestClient(main.app).post('/facade/generate',json={'wall':WALL})
    assert result.status_code==200,result.text
    assert result.json()['model']=='pix2pix'
    assert result.json()['model_info']['model_id']=='pix2pix'


def test_missing_optional_v3_does_not_disable_pix2pix(monkeypatch):
    from backend.app import main
    from fastapi.testclient import TestClient
    def missing(**kwargs):raise FileNotFoundError('Install V3 weights')
    monkeypatch.setattr(bridge,'validate_model',missing)
    result=TestClient(main.app).get('/facade/models')
    assert result.status_code==200
    pix,v3=result.json()['models']
    assert pix['available'] is True
    assert v3['available'] is False and 'Install V3' in v3['reason']


def test_default_startup_leaves_furniture_memory_for_diffusion(monkeypatch):
    from backend.app import main
    import app.floorplan_engine as floorplan
    from src.furniture.image_to_3d import ImageTo3DGenerator
    calls=[]
    class ImmediateThread:
        def __init__(self,target,daemon):self.target=target
        def start(self):self.target()
    monkeypatch.delenv('ARCHIGEN_PREWARM_FURNITURE',raising=False)
    monkeypatch.setattr(main.threading,'Thread',ImmediateThread)
    monkeypatch.setattr(floorplan.FloorplanPipeline,'get_instance',lambda:calls.append('floorplan'))
    monkeypatch.setattr(ImageTo3DGenerator,'get_instance',lambda:calls.append('furniture'))
    main.preload_models()
    assert calls==['floorplan']
