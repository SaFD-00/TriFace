"""Required 8x10 interpolation and 8 nearest-training-image pairs.
NN distance is explicitly shared-AE normalized-latent L2, not a proof of novelty.
"""
try:from . import _bootstrap
except ImportError:import _bootstrap
import argparse,math,tempfile
from pathlib import Path
from filelock import FileLock
import numpy as np
import torch
from PIL import Image
from src.autoencoder import FrozenFluxAE
from src.data import CachedLatents,discover_ffhq,ffhq_training_sha256
from src.evaluation import image_set_manifest_path,validate_image_set
from src.inference import load_generator,to_image,image_grid
from src.runtime import amp_context,json_save,sha256
from src.sampling import expected_nfe,initial_noise,generate_latents

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description='Create TriFace interpolation, nearest-neighbor, and qualitative grids.')
    p.add_argument('--checkpoint',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--data-root',help='Override image path if the checkpoint moved machines')
    p.add_argument('--cache-dir',help='Override unchanged cache path if checkpoint moved machines')
    p.add_argument('--ae-local-path',help='Path to the same fixed FLUX files on this machine')
    p.add_argument('--qualitative-dir',help='Path to a separately generated qualitative set')
    p.add_argument('--out',type=Path,help='Fresh directory for the diagnostic figures and receipt')
    a=p.parse_args()
    model,cfg,payload,norm,device,dtype=load_generator(a.checkpoint,a.device,ae_local_path=a.ae_local_path)
    name=cfg['model']['name'];is_dev=cfg['data']['validation_count']>0
    out=a.out or Path('artifacts/dev/diagnostics' if is_dev else 'submissions/diagnostics')/name/cfg['run_name']
    if out.exists():raise FileExistsError(f'Diagnostics already exist: {out}')
    checkpoint_hash=payload['checkpoint_sha256']
    qfiles=[];qualitative_hash=None
    qdir=Path(a.qualitative_dir or f'submissions/qualitative/{name}')
    if a.qualitative_dir or not is_dev:
        if not qdir.is_dir():
            raise ValueError('Generate the separate qualitative image set before final diagnostics')
        qfiles,qualitative=validate_image_set(qdir,20)
        if qualitative is None or qualitative['purpose']!='qualitative' or qualitative['model']!=name:
            raise ValueError('The qualitative grid requires the recorded 20-image set for this model')
        if (qualitative['checkpoint_sha256']!=checkpoint_hash
                or qualitative.get('run_id')!=payload['run_id']):
            raise ValueError('The qualitative set uses a different checkpoint')
        sampling=qualitative['sampling']
        if sampling['weights']!=cfg['sampling']['weights']:
            raise ValueError('The qualitative set uses a different checkpoint weight selection')
        cfg['sampling']=sampling
        if expected_nfe(cfg)!=qualitative['actual_nfe']:
            raise ValueError('The qualitative set records inconsistent sampling metadata')
        qualitative_hash=sha256(image_set_manifest_path(qdir))
    root=a.data_root or cfg['data']['root'];cache_dir=a.cache_dir or cfg['data']['cache_dir']
    cache=CachedLatents(cache_dir,device)
    if (cache.fingerprint!=payload['cache_fingerprint']
            or cache.meta['ae_identity']!=payload['ae_identity']):
        raise ValueError('Wrong verified cache for checkpoint')
    if not torch.equal(norm.mean,cache.normalizer.mean) or not torch.equal(norm.std,cache.normalizer.std):
        raise ValueError('Cache normalization statistics differ from checkpoint')
    files=discover_ffhq(root)
    if ffhq_training_sha256(files)!=cache.meta['ffhq_training_sha256']:
        raise ValueError('FFHQ training images differ from the images used to create the cache')
    ae=FrozenFluxAE(cfg,device,expected_identity=payload['ae_identity'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(out.with_name(f'.{out.name}.lock'),timeout=0):
        if out.exists():raise FileExistsError(f'Diagnostics already exist: {out}')
        with tempfile.TemporaryDirectory(prefix='.diagnostics-',dir=out.parent) as temporary:
            stage=Path(temporary)/'results'
            result=_write_grids(stage,model,cfg,device,dtype,norm,ae,cache,files,qfiles)
            if qfiles:
                validate_image_set(qdir,20)
                if sha256(image_set_manifest_path(qdir))!=qualitative_hash:
                    raise ValueError('The qualitative image set changed during diagnostics')
            result.update(checkpoint_sha256=checkpoint_hash,qualitative_manifest_sha256=qualitative_hash,
                          run_id=payload['run_id'],sampler=cfg['sampling'],cache_fingerprint=cache.fingerprint)
            json_save(result,stage/'diagnostics.json')
            stage.rename(out)
    print('Diagnostics:',out)

def _write_grids(out,model,cfg,device,dtype,norm,ae,cache,files,qfiles):
    endpoints=initial_noise(model,cfg,range(16),20270101,device)
    images=[]
    # cos/sin coefficients preserve the standard-Gaussian marginal at each position.
    # This is NOT unit-sphere SLERP. Ordinary LERP would reduce intermediate variance.
    angles=torch.linspace(0,math.pi/2,10,device=device)
    for row in range(8):
        shape=(10,)+(1,)*(endpoints.ndim-1)
        noise=angles.cos().view(shape)*endpoints[2*row]+angles.sin().view(shape)*endpoints[2*row+1]
        with amp_context(device,dtype):latent,nfe=generate_latents(model,noise,cfg)
        decoded=ae.decode(norm.denormalize(latent));images.extend([to_image(im) for im in decoded])
    image_grid(images,8,10,out/'interpolation_8x10.png')
    noise=initial_noise(model,cfg,range(8),20270119,device)
    with amp_context(device,dtype):latent,nfe=generate_latents(model,noise,cfg)
    decoded=ae.decode(norm.denormalize(latent));panels=[]
    gen_images=[to_image(im) for im in decoded]
    # Compare the SAVED 8-bit image after re-encoding, not only the pre-decode proposal.
    tensors=[torch.from_numpy(np.array(im).astype(np.float32)/127.5-1).permute(2,0,1) for im in gen_images]
    query=norm.normalize(ae.encode(torch.stack(tensors).to(device))).flatten(1)
    best=torch.full((8,),float('inf'),device=device);best_ids=torch.zeros(8,dtype=torch.long,device=device)
    for start in range(0,len(cache.train_ids),512):
        ids=cache.train_ids[start:start+512]
        candidates=cache.batch(ids).flatten(1)
        dist=torch.cdist(query,candidates).square()
        values,j=dist.min(1);mask=values<best
        best[mask]=values[mask];best_ids[mask]=torch.as_tensor(ids,device=device)[j[mask]]
    if not torch.isfinite(best).all():raise FloatingPointError('No finite nearest-neighbor result')
    for im,idx in zip(gen_images,best_ids.tolist()):
        with Image.open(files[idx]) as neighbor:pair=neighbor.convert('RGB').copy()
        panels.extend([im,pair])
    image_grid(panels,8,2,out/'nearest_train_8_pairs.png')
    names=['interpolation_8x10.png','nearest_train_8_pairs.png']
    if qfiles:
        q=[]
        for f in qfiles:
            with Image.open(f) as im:q.append(im.convert('RGB').copy())
        image_grid(q,4,5,out/'qualitative_20.png')
        names.append('qualitative_20.png')
    return {
        'interpolation':'cos(pi*l/2)*a + sin(pi*l/2)*b; 8 independent Gaussian pairs, 10 positions',
        'interpolation_seed':20270101,'nearest_sample_seed':20270119,'nfe':nfe,
        'nearest_metric':'squared L2 of channel-normalized raw FLUX posterior-mode features of generated RGB image',
        'search_train_count':len(cache.train_ids),'nearest_ids':best_ids.tolist(),'distances':best.tolist(),
        'diagnostic_artifact_sha256':{name:sha256(out/name) for name in names},
    }
if __name__=='__main__':main()
