"""Synthetic CPU end-to-end optimization/resume test. No FFHQ, AE or FID claim.
The TensorBoard writer is stubbed so tests can assert its lifecycle directly.
The numerical train/optimizer/EMA/checkpoint/sampler paths are real, not stubbed.
"""
import json,random,sys,types
from pathlib import Path
from filelock import FileLock, Timeout
import numpy as np
import pytest
import torch
import src.training as training
from src.autoencoder import ae_identity
from src.config import load_config
from src.objectives import Objective
from src.training import train,validate
from src.inference import load_generator
from src.runtime import json_save,sha256
from src.data import CACHE_VERSION,CachedLatents,split_training

class NullWriter:
    def __init__(self,*a,**k):pass
    def add_scalar(self,*a,**k):pass
    def flush(self):pass
    def close(self):pass

@pytest.fixture
def synthetic_run_config(tmp_path):
    original_root=Path(__file__).resolve().parents[1]
    c=load_config(original_root/'configs/flow.yaml')
    c['device']='cpu';c['precision']='fp32'
    c['model'].update(dim=32,depth=2,heads=4)
    c['data'].update(cache_dir=str(tmp_path/'cache'),cache_flips=False,validation_count=2)
    c['training'].update(steps=4,micro_batch=2,accumulation=2,lr=.001,warmup_steps=0,
                         log_every=1,save_every=2,validate_every=2,validation_batches=1)
    root=Path(c['data']['cache_dir']);root.mkdir()
    # Sparse file: fixed real cache shape; only 10 synthetic rows are materialized.
    train_ids,val_ids=split_training(c['data']['validation_count'],c['data']['split_seed'])
    raw=np.lib.format.open_memmap(root/'raw.npy',mode='w+',shape=(60000,16,16,16),dtype='float16')
    raw[train_ids[:10]]=np.random.default_rng(777).normal(size=(10,16,16,16)).astype('float16');raw.flush();del raw
    stats={'mean':torch.linspace(1,2,16),'std':torch.ones(16)*2,
           'train_count':len(train_ids),'elements_per_channel':len(train_ids)*256}
    torch.save(stats,root/'stats.pt')
    json_save({'complete':True,'cache_version':CACHE_VERSION,'cache_flips':False,
               'shape':[60000,16,16,16],'storage_dtype':'float16',
               'latent_convention':'raw_posterior_mode','train_ids':train_ids.tolist(),
               'val_ids':val_ids.tolist(),'validation_count':2,
               'split_seed':c['data']['split_seed'],'ae_identity':ae_identity(c['ae']),
               'ffhq_training_sha256':'d'*64,
               'file_sha256':{name:sha256(root/name) for name in ('raw.npy','stats.pt')}},root/'manifest.json')
    return c

@pytest.mark.parametrize('interrupted_horizon',[3,4])
def test_real_training_resume_equivalence(tmp_path,monkeypatch,synthetic_run_config,interrupted_horizon):
    writer_options=[]
    def writer(*args,**options):
        writer_options.append(options)
        return NullWriter()

    monkeypatch.setitem(sys.modules,'torch.utils.tensorboard',types.SimpleNamespace(SummaryWriter=writer))
    c=synthetic_run_config
    root=Path(c['data']['cache_dir'])
    cache=CachedLatents(root)
    stats=cache.stats
    train_ids=cache.train_ids
    expected=(torch.from_numpy(np.load(root/'raw.npy',mmap_mode='r')[train_ids[0]].astype('float32'))-stats['mean'][:,None,None])/2
    assert torch.allclose(cache.batch([train_ids[0]])[0],expected)
    monkeypatch.chdir(tmp_path)
    c['run_name']='continuous';full=train(c)
    c['run_name']='resumed';c['training']['steps']=interrupted_horizon
    original_save=training.atomic_torch_save

    def stop_after_last(payload,path):
        original_save(payload,path)
        if path.name=='last.pt' and payload['step']==2:
            raise InterruptedError('interrupted after writing last.pt')

    with monkeypatch.context() as interrupted:
        interrupted.setattr(training,'atomic_torch_save',stop_after_last)
        with pytest.raises(InterruptedError,match='after writing last.pt'):
            train(c)
    last=Path('artifacts/dev/checkpoints/flow/resumed/last.pt')
    assert not last.with_name('final.pt').exists()
    last_hash=sha256(last)
    logdir=Path('artifacts/dev/logs/flow/resumed')
    assert not (logdir/'summary.json').exists()
    log=logdir/'train.jsonl'
    with log.open('a') as stream:stream.write('{"step":3,"loss":-100}\n{"step":4')
    c['training']['steps']=4
    for key in ('grad_clip','min_lr_ratio'):
        value=c['training'][key]
        c['training'][key]=value*2
        with pytest.raises(ValueError,match=key):
            train(c,last)
        c['training'][key]=value
    with pytest.raises(ValueError,match='configured training run directory'):
        train(c,full.with_name('last.pt'))
    resumed=train(c,last)
    a=torch.load(full,map_location='cpu',weights_only=False)
    b=torch.load(resumed,map_location='cpu',weights_only=False)
    assert a['step']==b['step']==4
    assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model'])
    a_last,b_last=[torch.load(p.with_name('last.pt'),map_location='cpu',weights_only=False)
                   for p in (full,resumed)]
    for key in ('model','ema','optimizer','scaler','data_rng'):
        torch.testing.assert_close(a_last[key],b_last[key],rtol=0,atol=0)
    a_rng,b_rng=a_last['rng'],b_last['rng']
    assert a_rng['python']==b_rng['python'] and a_rng['cuda'] is b_rng['cuda'] is None
    torch.testing.assert_close(a_rng['torch'],b_rng['torch'],rtol=0,atol=0)
    assert a_rng['numpy'][0]==b_rng['numpy'][0] and a_rng['numpy'][2:]==b_rng['numpy'][2:]
    np.testing.assert_array_equal(a_rng['numpy'][1],b_rng['numpy'][1])
    assert [json.loads(row)['step'] for row in log.read_text().splitlines()]==[1,2,3,4]
    assert writer_options[-1]['purge_step']==3
    record=json.loads((logdir/'run.json').read_text())
    assert len(record['segments'])==2 and record['run_id']==b_last['run_id']
    assert record['segments'][1]['resume_from_step']==2
    assert record['segments'][1]['resume_from_sha256']==last_hash
    assert all(s['environment']['device']=='cpu' for s in record['segments'])
    loaded,cfg,payload,norm,device,dtype=load_generator(resumed,'cpu')
    assert payload['train_count']==len(train_ids) and dtype is None
    assert payload['cache_fingerprint']==sha256(root/'manifest.json')
    assert payload['ae_identity']==ae_identity(c['ae'])
    writer_count=len(writer_options)
    final_hash=sha256(resumed)
    assert train(c,last)==resumed and sha256(resumed)==final_hash
    assert len(writer_options)==writer_count


@pytest.fixture
def completed_run(tmp_path,monkeypatch,synthetic_run_config):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules,'torch.utils.tensorboard',types.SimpleNamespace(SummaryWriter=NullWriter))
    cfg=synthetic_run_config
    cfg['run_name']='completed'
    cfg['training']['steps']=2
    final=train(cfg)
    logdir=Path('artifacts/dev/logs/flow/completed')
    return cfg,final,logdir


@pytest.mark.parametrize('legacy_summary',[False,True])
def test_completed_run_replay_preserves_every_artifact_and_rng(completed_run,monkeypatch,legacy_summary):
    cfg,final,logdir=completed_run
    last=final.with_name('last.pt')
    summary=logdir/'summary.json'
    record=json.loads(summary.read_text())
    assert record['last_checkpoint_sha256']==sha256(last)
    assert record['final_checkpoint_sha256']==sha256(final)
    if legacy_summary:
        record.pop('last_checkpoint_sha256')
        record.pop('final_checkpoint_sha256')
        json_save(record,summary)

    manifest=logdir/'generation.manifest.json'
    json_save({'checkpoint_sha256':sha256(final)},manifest)
    paths=[last,final,summary,logdir/'run.json',logdir/'train.jsonl',manifest]
    evidence={path:(sha256(path),path.stat().st_mtime_ns) for path in paths}

    def unexpected(*args,**kwargs):
        pytest.fail('completed resume reached training initialization or tried to modify artifacts')

    monkeypatch.setitem(sys.modules,'torch.utils.tensorboard',types.SimpleNamespace(SummaryWriter=unexpected))
    for name in ('get_device','seed_all','build_model','_rewind_training_log','atomic_torch_save','atomic_json_save'):
        monkeypatch.setattr(training,name,unexpected)
    python_rng=random.getstate()
    numpy_rng=np.random.get_state()
    torch_rng=torch.get_rng_state()

    assert train(cfg,last)==final
    assert {path:(sha256(path),path.stat().st_mtime_ns) for path in paths}==evidence
    assert random.getstate()==python_rng
    current_numpy=np.random.get_state()
    assert current_numpy[0]==numpy_rng[0] and current_numpy[2:]==numpy_rng[2:]
    np.testing.assert_array_equal(current_numpy[1],numpy_rng[1])
    assert torch.equal(torch.get_rng_state(),torch_rng)

    cfg['training']['steps']+=1
    with pytest.raises(ValueError,match='published final checkpoint.*new run_name'):
        train(cfg,last)
    assert {path:(sha256(path),path.stat().st_mtime_ns) for path in paths}==evidence


def test_inconsistent_completion_fails_closed(completed_run,monkeypatch):
    cfg,final,logdir=completed_run
    last=final.with_name('last.pt')
    summary=logdir/'summary.json'
    record=logdir/'run.json'
    files=(last,final,summary,record,logdir/'train.jsonl')
    original={path:path.read_bytes() for path in files}

    def unexpected(*args,**kwargs):
        pytest.fail('inconsistent completion reached training initialization')

    monkeypatch.setattr(training,'get_device',unexpected)

    def expect_and_preserve():
        before={path:path.read_bytes() for path in files if path.exists()}
        with pytest.raises(ValueError,match='Inconsistent run completion'):
            train(cfg,last)
        assert {path:path.read_bytes() for path in files if path.exists()}==before

    for path in (last,final,summary,record):
        path.unlink()
        expect_and_preserve()
        path.write_bytes(original[path])

    final.unlink()
    summary.unlink()
    cfg['training']['steps']+=1
    expect_and_preserve()
    cfg['training']['steps']-=1
    final.write_bytes(original[final])
    summary.write_bytes(original[summary])

    summary_payload=json.loads(summary.read_text())
    json_save({**summary_payload,'step':1},summary)
    expect_and_preserve()
    json_save({**summary_payload,'last_checkpoint_sha256':'0'*64},summary)
    expect_and_preserve()

    incompatible=torch.load(final,map_location='cpu',weights_only=True)
    first=next(iter(incompatible['model']))
    incompatible['model'][first]=incompatible['model'][first]+1
    torch.save(incompatible,final)
    json_save({**summary_payload,'final_checkpoint_sha256':sha256(final)},summary)
    expect_and_preserve()


@pytest.mark.parametrize('orphan',['final','summary'])
def test_fresh_run_does_not_overwrite_orphaned_publication(completed_run,orphan):
    cfg,final,logdir=completed_run
    summary=logdir/'summary.json'
    protected=final if orphan=='final' else summary
    before=protected.read_bytes()
    for path in (final.with_name('last.pt'),final,summary,logdir/'run.json',logdir/'train.jsonl'):
        if path!=protected:
            path.unlink()
    with pytest.raises(FileExistsError,match='different run_name'):
        train(cfg)
    assert protected.read_bytes()==before


def test_completed_run_replay_verifies_current_cache(completed_run):
    cfg,final,_=completed_run
    manifest=Path(cfg['data']['cache_dir'])/'manifest.json'
    meta=json.loads(manifest.read_text())
    meta['ffhq_training_sha256']='e'*64
    json_save(meta,manifest)
    with pytest.raises(ValueError,match='Verified cache or frozen AE changed'):
        train(cfg,final.with_name('last.pt'))


def test_completed_run_replay_takes_existing_training_lock(completed_run):
    cfg,final,_=completed_run
    with FileLock(final.parent/'.train.lock',timeout=0):
        with pytest.raises(Timeout):
            train(cfg,final.with_name('last.pt'))

def test_cache_rejects_same_path_latent_mutation(synthetic_run_config):
    root=Path(synthetic_run_config['data']['cache_dir'])
    raw=np.load(root/'raw.npy',mmap_mode='r+')
    raw[0,0,0,0]=10
    raw.flush()
    with pytest.raises(ValueError,match=r'raw\.npy'):
        CachedLatents(root)

def test_checkpoint_and_cache_require_verified_format(tmp_path,synthetic_run_config):
    root=Path(synthetic_run_config['data']['cache_dir'])
    manifest_path=root/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest.pop('cache_version')
    json_save(manifest,manifest_path)
    with pytest.raises(ValueError,match='cache'):
        CachedLatents(root)
    old=tmp_path/'final.pt'
    torch.save({'config':synthetic_run_config},old)
    with pytest.raises(ValueError,match='checkpoint provenance'):
        load_generator(old,'cpu')

def test_vae_validation_compares_checkpoints_with_final_beta():
    cfg=load_config(Path(__file__).resolve().parents[1]/'configs/dev_vae.yaml')
    device=torch.device('cpu')
    objective=Objective(cfg,device)
    x=torch.zeros(1,16,16,16)
    cache=types.SimpleNamespace(val_ids=[0],batch=lambda ids:x)

    class Posterior(torch.nn.Module):
        def __init__(self,error,mean):
            super().__init__()
            self.error=error
            self.mean=mean

        def forward(self,batch):
            mu=batch.new_full((len(batch),32,4,4),self.mean)
            return batch+self.error,mu,torch.zeros_like(mu)

    early=Posterior(.10,2.)
    late=Posterior(.12,0.)
    assert float(objective(early,x,1000)[0])==pytest.approx(.0125)
    assert float(objective(late,x,5000)[0])==pytest.approx(.0144)
    assert validate(early,cache,objective,cfg,device,None)==pytest.approx(.0225)
    assert validate(late,cache,objective,cfg,device,None)==pytest.approx(.0144)
