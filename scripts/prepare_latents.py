"""Encode ONLY IDs 00000..59999. Train-only mean/std; optional true RGB flips."""
try:from . import _bootstrap
except ImportError:import _bootstrap
import argparse,os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.config import load_config,validate_config
from src.data import CACHE_VERSION,TrainImages,ffhq_training_sha256,file_sha256,split_training
from src.autoencoder import FrozenFluxAE
from src.runtime import get_device,json_save,seed_all,environment

@torch.no_grad()
def prepare(cfg):
    validate_config(cfg,'cache')
    device=get_device(cfg['device']);root=Path(cfg['data']['cache_dir'])
    seed_all(cfg['seed'],device)
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'.prepare.lock'
    with lock.open('x') as stream:stream.write(f'{os.getpid()}\n')
    try:
        _prepare_locked(cfg,device,root)
    finally:
        lock.unlink()

def _prepare_locked(cfg,device,root):
    if any((root/name).exists() for name in ('manifest.json','manifest.json.tmp','raw.npy','flipped.npy','stats.pt')):
        raise FileExistsError(f'{root}: use a new cache_dir or explicitly remove a failed cache')
    data=TrainImages(cfg['data']['root'])
    training_digest=ffhq_training_sha256(data.files)
    train,val=split_training(cfg['data']['validation_count'],cfg['data']['split_seed'])
    selected=np.zeros(60000,dtype=bool);selected[train]=True
    raw=np.lib.format.open_memmap(root/'raw.npy',mode='w+',dtype='float16',shape=(60000,16,16,16))
    flipped=np.lib.format.open_memmap(root/'flipped.npy',mode='w+',dtype='float16',shape=raw.shape) if cfg['data']['cache_flips'] else None
    loader=DataLoader(data,batch_size=cfg['data']['encode_batch'],shuffle=False,
                      num_workers=cfg['data']['workers'],pin_memory=device.type=='cuda')
    ae=FrozenFluxAE(cfg,device)
    sums=torch.zeros(16,dtype=torch.float64);sq=torch.zeros_like(sums);count=0
    for images,ids in tqdm(loader,desc='Cache raw FLUX latents; train split only'):
        images=images.to(device);h=ae.encode(images).float().cpu()
        if not torch.isfinite(h).all():raise FloatingPointError('Non-finite AE output')
        indices=ids.numpy();h16=h.numpy().astype(np.float16)
        if not np.isfinite(h16).all():raise FloatingPointError('AE output overflows float16 cache')
        raw[indices]=h16
        h_fit=h[selected[indices]].double()
        sums+=h_fit.sum((0,2,3));sq+=h_fit.square().sum((0,2,3));count+=len(h_fit)*256
        if flipped is not None:
            hf=ae.encode(images.flip(-1)).float().cpu()
            if not torch.isfinite(hf).all():raise FloatingPointError('Non-finite flipped AE output')
            hf16=hf.numpy().astype(np.float16)
            if not np.isfinite(hf16).all():raise FloatingPointError('Flipped AE output overflows float16 cache')
            flipped[indices]=hf16
    raw.flush()
    if flipped is not None:flipped.flush()
    mean=sums/count;std=(sq/count-mean.square()).clamp_min(1e-8).sqrt()
    stats={'mean':mean.float(),'std':std.float(),'train_count':len(train),'elements_per_channel':count}
    torch.save(stats,root/'stats.pt')
    if ffhq_training_sha256(data.files)!=training_digest:
        raise RuntimeError('FFHQ training images changed while the cache was prepared')
    files=['raw.npy','stats.pt']+(['flipped.npy'] if flipped is not None else [])
    meta={'cache_version':CACHE_VERSION,'complete':True,'shape':list(raw.shape),'storage_dtype':'float16','latent_convention':'raw_posterior_mode',
          'cache_flips':flipped is not None,'statistics_source':'original, unflipped model-fitting IDs only',
          'train_ids':train.tolist(),'val_ids':val.tolist(),'split_seed':cfg['data']['split_seed'],
          'validation_count':cfg['data']['validation_count'],'ae':cfg['ae'],
          'ae_identity':ae.identity,'ffhq_training_sha256':training_digest,
          'file_sha256':{name:file_sha256(root/name) for name in files},
          'environment':environment(device)}
    json_save(meta,root/'manifest.json.tmp')
    (root/'manifest.json.tmp').replace(root/'manifest.json')
    print('Created',root)

def main():
    p=argparse.ArgumentParser(description='Cache frozen FLUX latents from the TriFace training split.')
    p.add_argument('--config',default='configs/base.yaml');p.add_argument('--set',action='append',default=[])
    a=p.parse_args();cfg=load_config(a.config,a.set);prepare(cfg)
if __name__=='__main__':main()
