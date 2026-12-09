try:from . import _bootstrap
except ImportError:import _bootstrap
import argparse,json,re,time
from pathlib import Path
import torch
from tqdm import tqdm
from src.autoencoder import FrozenFluxAE
from src.evaluation import image_set_manifest_path
from src.inference import load_generator,to_image
from src.runtime import amp_context,json_save,sha256,environment
from src.sampling import generate_latents,initial_noise,expected_nfe,validate_seed_range

DEFAULT_COUNTS = {'fid': 10000, 'qualitative': 20, 'dev': 2000}
REPLAY_SAMPLING_FIELDS = {'sampler', 'steps', 'spacing', 'batch_size', 'weights'}


def _read_generation_manifest(path):
    with Path(path).open(encoding='utf-8') as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or manifest.get('complete') is not True:
        raise ValueError('Replay requires a complete generation manifest')
    if (manifest.get('purpose') not in ('fid', 'qualitative', 'dev')
            or manifest.get('model') not in ('vae', 'diffusion', 'flow')):
        raise ValueError('Invalid generation manifest purpose or model')
    digest = manifest.get('checkpoint_sha256')
    if not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
        raise ValueError('Generation manifest requires a checkpoint SHA-256')
    validate_seed_range(manifest.get('seed'), manifest.get('count'))
    sampling = manifest.get('sampling')
    if not isinstance(sampling, dict) or not REPLAY_SAMPLING_FIELDS.issubset(sampling):
        raise ValueError('Generation manifest is missing sampling settings')
    budget = expected_nfe({'model': {'name': manifest['model']}, 'sampling': sampling})
    if any(type(manifest.get(key)) is not int or manifest[key] != budget for key in ('expected_nfe', 'actual_nfe')):
        raise ValueError('Generation manifest NFE does not match its sampling settings')
    return manifest


@torch.no_grad()
def main(argv=None):
    p=argparse.ArgumentParser(description='Generate and record TriFace images from standard Gaussian noise.')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--generation-manifest',help='Replay settings and seeds from a completed generation manifest')
    p.add_argument('--purpose',choices=tuple(DEFAULT_COUNTS),help='Image-set purpose (default: fid)')
    p.add_argument('--out',help='Override the output directory for this image set')
    p.add_argument('--count',type=int);p.add_argument('--seed',type=int)
    p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int)
    p.add_argument('--ae-local-path',help='Path to the same fixed FLUX files on this machine')
    p.add_argument('--sampler',choices=['vae','ddim','dpmpp2m','euler','heun']);p.add_argument('--steps',type=int)
    p.add_argument('--spacing',choices=['leading','linspace','quadratic_noise'])
    a=p.parse_args(argv)
    replay = _read_generation_manifest(a.generation_manifest) if a.generation_manifest is not None else None
    if replay is not None:
        for key in ('purpose', 'count', 'seed'):
            explicit = getattr(a, key)
            if explicit is not None and explicit != replay[key]:
                raise ValueError(f'Explicit {key} conflicts with the generation manifest')
            setattr(a, key, replay[key])
    purpose = a.purpose or 'fid'
    expected_count = DEFAULT_COUNTS[purpose]
    count = a.count if a.count is not None else expected_count
    if purpose in ('fid', 'qualitative') and count != expected_count:
        raise ValueError(f'{purpose} requires exactly {expected_count} images')
    if count <= 0:
        raise ValueError('count must be positive')
    overrides={k:v for k,v in {'sampler':a.sampler,'steps':a.steps,'batch_size':a.batch_size,'spacing':a.spacing}.items()
               if v is not None}
    model, cfg, payload, norm, device, dtype = load_generator(
        a.checkpoint, a.device, overrides, a.ae_local_path, generation_manifest=replay,
    )
    name=cfg['model']['name'];s=cfg['sampling']
    batch_size=s['batch_size']
    if type(batch_size) is not int or batch_size<=0:raise ValueError('batch-size must be a positive integer')
    if purpose in ('fid','qualitative') and (cfg['data']['validation_count'] or payload['train_count']!=60000):
        raise ValueError('Final output requires a full-60k-trained checkpoint; use --purpose dev')
    seed=a.seed if a.seed is not None else s['qualitative_seed'] if purpose=='qualitative' else s['seed']
    validate_seed_range(seed,count)
    default_out=Path('artifacts/dev/samples' if purpose=='dev' else f'submissions/{purpose}')/name
    out=Path(a.out or default_out).resolve()
    if out.exists() and any(p.name!='.gitkeep' for p in out.iterdir()):
        raise FileExistsError(f'Use an empty output directory for generation: {out}')
    manifest=image_set_manifest_path(out)
    if manifest.exists():raise FileExistsError(f'A generation manifest already exists: {manifest}')
    meta={'complete':False,'purpose':purpose,'model':name,'count':count,'seed':seed,
          'checkpoint':str(Path(a.checkpoint).resolve()),'checkpoint_sha256':payload['checkpoint_sha256'],
          'sampling':s,'expected_nfe':expected_nfe(cfg),'train_count':payload['train_count'],
          'cache_fingerprint':payload['cache_fingerprint'],'ae_identity':payload['ae_identity'],
          'run_id':payload['run_id'],'checkpoint_step':payload['step'],
          'environment':environment(device),'precision_used':str(dtype or torch.float32),
          'output':str(out),'image_sha256':{}}
    ae=FrozenFluxAE(cfg,device,expected_identity=payload['ae_identity'])
    out.mkdir(parents=True,exist_ok=True)
    with manifest.open('x',encoding='utf-8') as stream:
        json.dump(meta,stream,indent=2,ensure_ascii=False,default=str)
    if device.type=='cuda':torch.cuda.synchronize(device)
    started=time.monotonic()
    for start in tqdm(range(0,count,batch_size),desc=f'{name}: {purpose}'):
        ids=list(range(start,min(start+batch_size,count)))
        noise=initial_noise(model,cfg,ids,seed,device)
        with amp_context(device,dtype):latent,nfe=generate_latents(model,noise,cfg)
        if nfe!=meta['expected_nfe']:raise RuntimeError('Sampler produced an unexpected number of model calls')
        # AE and inversion of channel stats stay in FP32, outside generator autocast.
        images=ae.decode(norm.denormalize(latent))
        for idx,im in zip(ids,images):
            target=out/f'{idx:05d}.png'
            with target.open('xb') as stream:to_image(im).save(stream,format='PNG')
            meta['image_sha256'][target.name]=sha256(target)
        meta['actual_nfe']=nfe
    if device.type=='cuda':torch.cuda.synchronize(device)
    meta['generation_seconds']=time.monotonic()-started
    if len(meta['image_sha256'])!=count:raise RuntimeError('Generated image count differs from requested count')
    meta['complete']=True
    completed_manifest=manifest.with_name(f'{manifest.name}.tmp')
    json_save(meta,completed_manifest);completed_manifest.replace(manifest)
    if out==default_out.resolve():
        metrics=Path('artifacts/dev/metrics' if purpose=='dev' else 'submissions/metrics')
        json_save(meta,metrics/f'{name}_{purpose}_{cfg["run_name"]}_generation.json')
    print('Generated without filtering. Manifest:',manifest)
if __name__=='__main__':main()
