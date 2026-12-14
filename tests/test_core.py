from copy import deepcopy
import gc,json,math,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from PIL import Image
from scripts import diagnostics
from src.autoencoder import ae_identity
from src.config import load_config,build_model,CAPS
from src.data import CACHE_VERSION,LatentNormalizer,split_training
from src.inference import load_generator
from src.models.vae import vae_loss
from src.models.flow import FlowTransformer
from src.objectives import DiffusionSchedule,Objective,min_snr_weight,flow_times
from src.sampling import (generate_latents,expected_nfe,initial_noise,ddim_indices,validate_sampling,
                          validate_seed_range,seed_ranges_overlap,flow_time_grid)
from src.evaluation import image_set_manifest_path,validate_image_set
from src.runtime import EMA,json_save,sha256

ROOT=Path(__file__).resolve().parents[1]

def config(name):return load_config(ROOT/f'configs/{name}.yaml')

@pytest.mark.parametrize('name',['vae','diffusion','flow'])
def test_full_default_model_forward_backward_update(name):
    cfg=config(name);m=build_model(cfg).train();n=sum(p.numel() for p in m.parameters())
    assert n<=CAPS[name]
    opt=torch.optim.SGD(m.parameters(),lr=.001)
    obj=Objective(cfg,'cpu');x=torch.randn(2,16,16,16)
    # Two steps: zero-initialized output/gates intentionally block some initial gradients.
    first=next(p for key,p in m.named_parameters() if key.endswith('output.2.weight') or key.endswith('out.weight'))
    old=first.detach().clone()
    for step in [1,2]:
        opt.zero_grad(set_to_none=True);loss,logs=obj(m,x,step)
        assert torch.isfinite(loss)
        loss.backward()
        grads=[p.grad for p in m.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    assert not torch.equal(old,first)
    del m,opt,obj,loss,grads;gc.collect()

def test_normalize_invert():
    mean=torch.arange(16).float();std=torch.linspace(.5,2,16)
    norm=LatentNormalizer({'mean':mean,'std':std})
    h=torch.randn(4,16,16,16)
    assert torch.allclose(norm.denormalize(norm.normalize(h)),h,atol=2e-6)

@pytest.mark.parametrize('beta',[.02,.05,.1])
def test_vae_loss_reduction_matches_handout(beta):
    x=torch.randn(2,16,16,16);r=torch.randn_like(x)
    mu=torch.randn(2,32,4,4);lv=torch.randn_like(mu)*.2
    actual,_=vae_loss(x,r,mu,lv,beta)
    rec=(x-r).square().flatten(1).sum(1)
    kl=-.5*(1+lv-mu.square()-lv.exp()).flatten(1).sum(1)
    expected=(rec+beta*kl).mean()/4096
    assert torch.allclose(actual,expected)

def test_diffusion_schedule_and_weight():
    s=DiffusionSchedule(config('diffusion')['diffusion'])
    assert (s.alpha_bar[1:]<s.alpha_bar[:-1]).all()
    assert 0<s.alpha_bar[-1]<1e-6
    t=torch.tensor([0,500,999]);w=min_snr_weight(s.alpha_bar,t,5)
    assert (w>0).all() and (w<=1).all()
    assert torch.equal(min_snr_weight(s.alpha_bar,t,None),torch.ones(3))
    assert ddim_indices(1000,50,'leading','cpu').tolist()==list(range(980,-1,-20))

def test_flow_initialization_and_independent_blocks():
    m=FlowTransformer(dim=32,depth=3,heads=4)
    assert not torch.equal(m.blocks[0].attn.qkv.weight,m.blocks[1].attn.qkv.weight)
    for b in m.blocks:assert torch.count_nonzero(b.mod[-1].weight)==0
    x=torch.randn(2,16,16,16)
    assert torch.equal(m(x,torch.rand(2)),torch.zeros_like(x))
    assert m.position.shape==(1,64,32)
    assert not m.position.requires_grad

@pytest.mark.parametrize('patch_size', [1, 2, 4])
def test_flow_patch_layout_preserves_channels_rows_and_columns(patch_size):
    width = 16 * patch_size**2
    model = FlowTransformer(dim=width, depth=1, heads=4, patch_size=patch_size)
    model.norm = torch.nn.Identity()
    with torch.no_grad():
        model.position.zero_()
        model.embed.weight.flatten(1).copy_(torch.eye(width))
        model.out.weight.copy_(torch.eye(width))
    x = torch.arange(4096, dtype=torch.float32).reshape(1, 16, 16, 16)
    assert torch.equal(model(x, torch.tensor([.3])), x)

@pytest.mark.parametrize(('name', 'option', 'value'), [
    ('vae', 'z_channels', 0), ('vae', 'blocks', 0), ('diffusion', 'blocks', 0),
    ('flow', 'depth', 0), ('flow', 'patch_size', 0), ('flow', 'patch_size', 3),
])
def test_model_rejects_degenerate_architecture(name, option, value):
    cfg = config(name)
    cfg['model'][option] = value
    with pytest.raises(ValueError, match=option):
        build_model(cfg)

@pytest.mark.parametrize('kind',['uniform','logit_normal'])
def test_time_sampling_range(kind):
    opts={'time_distribution':kind,'logit_mean':0.,'logit_std':1.}
    t=flow_times(1000,'cpu',opts)
    assert ((t>=0)&(t<=1)).all()

def test_flow_training_path_and_velocity_target(monkeypatch):
    x = torch.tensor([2., 8.]).view(2, 1, 1, 1).expand(2, 16, 16, 16)
    noise = torch.tensor([10., -4.]).view(2, 1, 1, 1).expand_as(x)
    times = torch.tensor([.25, .75])
    monkeypatch.setattr('src.objectives.flow_times', lambda *_: times)
    monkeypatch.setattr(torch, 'randn_like', lambda _: noise)

    def velocity(xt, t):
        assert torch.equal(t, times)
        assert torch.equal(xt, torch.tensor([4., -1.]).view(2, 1, 1, 1).expand_as(x))
        return torch.tensor([8., -12.]).view(2, 1, 1, 1).expand_as(x)

    loss, _ = Objective(config('flow'), 'cpu')(velocity, x, 1)
    assert loss.item() == 0

@pytest.mark.parametrize('solver,steps,nfe',[('euler',50,50),('heun',25,50)])
def test_flow_direction_endpoints_and_nfe(solver,steps,nfe):
    cfg=config('flow');cfg['sampling'].update(sampler=solver,steps=steps)
    class Constant:
        def __init__(self):self.calls=0;self.times=[]
        def __call__(self,x,t):self.calls+=1;self.times.append(float(t[0]));return torch.ones_like(x)*2
    m=Constant();noise=torch.randn(2,16,16,16)
    out,used=generate_latents(m,noise,cfg)
    assert torch.allclose(out,noise-2,atol=2e-5)
    assert used==m.calls==nfe and m.times[0]==1.
    if solver=='heun':assert m.times[-1]==0.

def test_ddim_oracle_and_call_budget():
    cfg=config('diffusion');s=DiffusionSchedule(cfg['diffusion']);target=torch.randn(2,16,16,16)
    initial=torch.randn_like(target);start=980
    x=s.noisy(target,initial,torch.full((2,),start,dtype=torch.long))
    class Oracle:
        def __init__(self):self.calls=0
        def __call__(self,x,t):
            self.calls+=1;a=s.alpha_bar[t][:,None,None,None]
            return (x-a.sqrt()*target)/(1-a).sqrt()
    m=Oracle();result,nfe=generate_latents(m,x,cfg)
    assert nfe==50==m.calls
    assert torch.allclose(result,target,atol=1e-5)

@pytest.mark.parametrize(('spacing', 'expected'), [
    ('power_ddim_085', [
        980, 963, 946, 929, 912, 894, 877, 860, 842, 825, 807, 790, 772, 754, 736, 718, 700,
        682, 664, 646, 627, 609, 590, 572, 553, 534, 515, 496, 477, 458, 438, 418, 399, 378,
        358, 338, 317, 296, 275, 254, 232, 210, 187, 164, 141, 116, 91, 65, 36, 0]),
    ('power_ddim_115', [
        980, 957, 934, 911, 889, 866, 843, 821, 798, 776, 754, 732, 709, 687, 666, 644, 622,
        600, 579, 557, 536, 515, 494, 473, 452, 431, 411, 390, 370, 350, 330, 310, 290, 271,
        251, 232, 213, 194, 176, 158, 140, 122, 105, 88, 71, 55, 39, 25, 11, 0]),
])
def test_power_ddim_uses_registered_indices_and_recovers_oracle(spacing, expected):
    cfg = config('diffusion')
    cfg['sampling']['spacing'] = spacing
    schedule = DiffusionSchedule(cfg['diffusion'])
    target = torch.randn(2, 16, 16, 16)
    times = []

    def oracle(x, t):
        times.append(int(t[0]))
        a = schedule.alpha_bar[t][:, None, None, None]
        return (x - a.sqrt() * target) / (1 - a).sqrt()

    start = schedule.noisy(target, torch.randn_like(target), torch.full((2,), 980))
    result, nfe = generate_latents(oracle, start, cfg)
    assert times == expected and nfe == 50
    assert torch.allclose(result, target, atol=1e-5)

@pytest.mark.parametrize(('spacing', 'exponent'), [('power_heun_150', 1.5), ('power_heun_250', 2.5)])
def test_power_heun_uses_registered_nodes_for_fifty_calls(spacing, exponent):
    cfg = config('flow')
    cfg['sampling']['spacing'] = spacing
    grid = flow_time_grid(25, spacing, 'cpu')
    assert grid.dtype == torch.float32 and (grid[1:] < grid[:-1]).all()
    assert grid[0] == 1 and grid[-1] == 0
    assert grid.tolist() == pytest.approx([1 - (i / 25) ** exponent for i in range(26)], abs=6e-8)
    times = []

    def velocity(x, t):
        times.append(t[0].item())
        return torch.full_like(x, 2)

    noise = torch.randn(2, 16, 16, 16)
    result, nfe = generate_latents(velocity, noise, cfg)
    assert nfe == 50 and times == [t.item() for pair in zip(grid[:-1], grid[1:]) for t in pair]
    assert torch.allclose(result, noise - 2, atol=2e-5)

@pytest.mark.parametrize(('family', 'sampler', 'steps', 'spacing', 'timesteps'), [
    ('diffusion', 'ddim', 49, 'power_ddim_085', 1000),
    ('diffusion', 'ddim', 50, 'power_ddim_085', 999),
    ('diffusion', 'ddim', 50, 'power_ddim_115', 2000),
    ('diffusion', 'dpmpp2m', 50, 'power_ddim_115', 1000),
    ('diffusion', 'ddim', 50, 'power_heun_150', 1000),
    ('flow', 'heun', 24, 'power_heun_150', None),
    ('flow', 'euler', 25, 'power_heun_250', None),
    ('flow', 'heun', 25, 'power_ddim_085', None),
    ('flow', 'heun', 25, 'power_heun_200', None),
    ('vae', 'vae', 1, 'power_heun_150', None),
])
def test_mismatched_power_grid_is_rejected_before_forward(family, sampler, steps, spacing, timesteps):
    cfg = config(family)
    cfg['sampling'].update(sampler=sampler, steps=steps, spacing=spacing)
    if timesteps is not None:
        cfg['diffusion']['timesteps'] = timesteps
    calls = []

    def model(*args):
        calls.append(args)
        return torch.zeros(1, 16, 16, 16)

    model.decode = model
    with pytest.raises(ValueError, match=f'{spacing} spacing requires|Unknown flow spacing'):
        validate_sampling(cfg)
    with pytest.raises(ValueError, match=f'{spacing} spacing requires|Unknown flow spacing'):
        generate_latents(model, torch.ones(1, 16, 16, 16), cfg)
    assert calls == []

@pytest.mark.parametrize(('family', 'spacing'), [('diffusion', 'power_heun_150'), ('flow', 'power_ddim_085')])
def test_power_grid_cannot_select_the_solver_of_another_model(family, spacing):
    sampler, steps = ('heun', 25) if family == 'diffusion' else ('ddim', 50)
    with pytest.raises(ValueError, match='Unknown (diffusion sampler|flow solver)'):
        expected_nfe({'model': {'name': family},
                      'sampling': {'sampler': sampler, 'steps': steps, 'spacing': spacing}})

@pytest.mark.parametrize(('sampler', 'timesteps', 'steps', 'spacing', 'error'), [
    ('ddim', 8, 25, 'leading', 'More inference than training timesteps'),
    ('ddim', 1000, 25, 'trailing', 'spacing must be leading or linspace'),
    ('ddim', 0, 25, 'leading', 'timesteps must be a positive integer'),
    ('dpmpp2m', 50, 50, 'linspace', 'DPM\\+\\+ timestep grid'),
])
def test_invalid_diffusion_grid_is_rejected_before_forward(sampler, timesteps, steps, spacing, error):
    if sampler == 'dpmpp2m':
        pytest.importorskip('diffusers')
    cfg = config('diffusion')
    cfg['sampling'].update(sampler=sampler, steps=steps, spacing=spacing)
    cfg['diffusion']['timesteps'] = timesteps

    def model(*_):
        pytest.fail('invalid grid reached the model')

    with pytest.raises(ValueError, match=error):
        validate_sampling(cfg)
    with pytest.raises(ValueError, match=error):
        generate_latents(model, torch.ones(1, 16, 16, 16), cfg)

@pytest.mark.parametrize('steps', [25, 50])
def test_dpmpp_executes_each_validated_timestep_once(steps):
    pytest.importorskip('diffusers')
    cfg = config('diffusion')
    cfg['sampling'].update(sampler='dpmpp2m', steps=steps)
    times = []

    def model(x, t):
        times.append(int(t[0]))
        assert torch.isfinite(x).all()
        return torch.zeros_like(x)

    result, actual = generate_latents(model, torch.ones(1, 16, 16, 16), cfg)
    assert validate_sampling(cfg) == actual == len(times) == steps
    assert times == sorted(set(times), reverse=True)
    assert torch.isfinite(result).all()

def test_generator_rejects_invalid_ddim_override_before_loading_model(tmp_path):
    cfg = config('diffusion')
    cfg['diffusion']['timesteps'] = 40
    cfg['sampling']['steps'] = 25
    checkpoint = tmp_path / 'final.pt'
    torch.save({'config': cfg, 'cache_version': CACHE_VERSION, 'ae_identity': ae_identity(cfg['ae'])}, checkpoint)
    with pytest.raises(ValueError, match='More inference than training timesteps'):
        load_generator(checkpoint, 'cpu', sampling_overrides={'steps': 50})

def test_nfe_budget_can_use_generation_metadata_without_diffusion_config():
    cfg = {'model': {'name': 'diffusion'}, 'sampling': {'sampler': 'dpmpp2m', 'steps': 25}}
    assert expected_nfe(cfg) == 25

@pytest.mark.parametrize('name,sampler,steps',[('diffusion','ddim',51),('flow','heun',26),('vae','vae',2)])
def test_excess_budget_rejected(name,sampler,steps):
    c=config(name);c['sampling'].update(sampler=sampler,steps=steps)
    with pytest.raises(ValueError):expected_nfe(c)

def test_noise_is_batch_size_independent():
    c=config('flow');m=object()
    together=initial_noise(m,c,[0,1,2],123,'cpu')
    separately=torch.cat([initial_noise(m,c,[i],123,'cpu') for i in [0,1,2]])
    assert torch.equal(together,separately)

def test_generation_seed_ranges_include_cpu_aliases():
    assert not seed_ranges_overlap(314159,10000,271828,20)
    assert seed_ranges_overlap(100,10000,101,20)
    assert seed_ranges_overlap(2**32-5,50,0,20)
    cfg=config('flow')
    assert torch.equal(initial_noise(object(),cfg,[0],123,'cpu'),
                       initial_noise(object(),cfg,[0],123+2**32,'cpu'))
    assert seed_ranges_overlap(123,1,123+2**32,1)
    with pytest.raises(ValueError,match='generator range'):
        validate_seed_range(2**64-1,2)

def test_ema_and_split():
    m=torch.nn.Linear(2,2,bias=False);ema=EMA(m,.9,False);old=ema.model.weight.clone()
    with torch.no_grad():m.weight.add_(1)
    ema.update(m,1);assert torch.allclose(ema.model.weight,old+.1)
    train,val=split_training(2000,123)
    assert len(train)==58000 and len(val)==2000
    assert len(set(train)&set(val))==0 and max(train)<60000 and max(val)<60000

def test_unknown_config_option_rejected():
    with pytest.raises(KeyError):load_config(ROOT/'configs/flow.yaml',['training.typo=12'])

def test_changed_images_detected(tmp_path):
    root=tmp_path/'images';root.mkdir()
    f=root/'00000.png';Image.new('RGB',(128,128)).save(f)
    json_save({'complete':True,'count':1,'image_sha256':{f.name:sha256(f)}},root.with_suffix('.manifest.json'))
    validate_image_set(root,1)
    Image.new('RGB',(128,128),(255,0,0)).save(f)
    with pytest.raises(ValueError):validate_image_set(root,1)

def test_final_diagnostics_link_and_preserve_grids(tmp_path,monkeypatch):
    cfg=config('vae')
    device=torch.device('cpu')
    norm=LatentNormalizer({'mean':torch.zeros(16),'std':torch.ones(16)})
    model=SimpleNamespace(z_shape=(16,16,16),decode=lambda z:z)
    payload={'run_id':'test-run','checkpoint_sha256':'a'*64,'ae_identity':ae_identity(cfg['ae']),
             'cache_fingerprint':'b'*64}
    cache=SimpleNamespace(fingerprint=payload['cache_fingerprint'],normalizer=norm,
                          meta={'ae_identity':payload['ae_identity'],'ffhq_training_sha256':'c'*64},
                          train_ids=np.arange(8),batch=lambda ids:torch.zeros(len(ids),16,16,16))
    ae=SimpleNamespace(decode=lambda h:torch.zeros(len(h),3,128,128),
                       encode=lambda x:torch.zeros(len(x),16,16,16))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys,'argv',['diagnostics','--checkpoint','final.pt'])
    monkeypatch.setattr(diagnostics,'load_generator',lambda *a,**kwargs:(model,cfg,payload,norm,device,None))
    monkeypatch.setattr(diagnostics,'CachedLatents',lambda *a:cache)
    monkeypatch.setattr(diagnostics,'FrozenFluxAE',lambda *a,**kwargs:ae)
    monkeypatch.setattr(diagnostics,'ffhq_training_sha256',lambda files:'c'*64)
    qdir=Path('submissions/qualitative/vae')
    with pytest.raises(ValueError,match='qualitative image set'):
        diagnostics.main()
    qdir.mkdir(parents=True)
    for idx in range(20):
        Image.new('RGB',(128,128),(idx,0,0)).save(qdir/f'{idx:05d}.png')
    monkeypatch.setattr(diagnostics,'discover_ffhq',lambda root:dict(enumerate(sorted(qdir.glob('*.png')))))
    manifest=image_set_manifest_path(qdir)
    json_save({'complete':True,'count':20,'purpose':'qualitative','model':'vae',
               'run_id':payload['run_id'],'checkpoint_sha256':payload['checkpoint_sha256'],
               'sampling':cfg['sampling'],'actual_nfe':1,
               'image_sha256':{file.name:sha256(file) for file in qdir.glob('*.png')}},manifest)
    diagnostics.main()
    out=Path('submissions/diagnostics/vae')/cfg['run_name']
    record=json.loads((out/'diagnostics.json').read_text())
    assert record['qualitative_manifest_sha256']==sha256(manifest)
    assert record['run_id']==payload['run_id'] and record['nfe']==1
    sizes={'interpolation_8x10.png':(1280,1024),'nearest_train_8_pairs.png':(256,1024),
           'qualitative_20.png':(640,512)}
    for name,size in sizes.items():
        assert record['diagnostic_artifact_sha256'][name]==sha256(out/name)
        with Image.open(out/name) as image:assert image.size==size
    with pytest.raises(FileExistsError,match='Diagnostics already exist'):
        diagnostics.main()
