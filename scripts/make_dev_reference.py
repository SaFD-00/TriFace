"""Build an INTERNAL reference from held-out IDs inside 00000..59999 only.
Never replaces the course's official 60000..69999 final-reference statistics.
"""
try:from . import _bootstrap
except ImportError:import _bootstrap
import argparse,os,shutil,tempfile
from pathlib import Path
import numpy as np
from src.autoencoder import ae_identity
from src.config import load_config
from src.data import CachedLatents,discover_ffhq,ffhq_training_sha256,file_sha256,split_training
from src.runtime import get_device,json_save

def main():
    p=argparse.ArgumentParser(description='Compute TriFace development FID statistics from held-out training IDs.')
    p.add_argument('--config',required=True);p.add_argument('--set',action='append',default=[])
    a=p.parse_args();cfg=load_config(a.config,a.set,stage='cache');root=Path(cfg['data']['cache_dir'])
    if cfg['data']['validation_count'] < 2:
        raise ValueError('Development FID requires at least two held-out training images')
    lock=root/'.reference.lock'
    with lock.open('x') as stream:stream.write(f'{os.getpid()}\n')
    try:
        _make_reference(cfg,root)
    finally:
        lock.unlink()

def _make_reference(cfg,root):
    cache=CachedLatents(root);meta=cache.meta;ids=meta['val_ids']
    if meta['ae_identity']!=ae_identity(cfg['ae']):
        raise ValueError('Cache AE identity differs from the configured pinned AE')
    expected_train,expected_val=split_training(cfg['data']['validation_count'],cfg['data']['split_seed'])
    if (len(expected_val)<2 or ids!=expected_val.tolist()
            or meta.get('train_ids')!=expected_train.tolist()):
        raise ValueError('A complete cache with the configured internal validation split is required')
    targets=['validation_rgb','validation_clean_fid.npz','validation_reference.json']
    if any((root/name).exists() for name in targets):
        raise FileExistsError('Development reference output already exists; use a separate cache or explicitly remove the previous reference')
    files=discover_ffhq(cfg['data']['root'])
    if ffhq_training_sha256(files)!=meta['ffhq_training_sha256']:
        raise ValueError('FFHQ training images do not match the cache')
    temporary=Path(tempfile.mkdtemp(prefix='.reference-',dir=root))
    try:
        out=temporary/'validation_rgb';out.mkdir()
        for idx in ids:shutil.copy2(files[idx],out/f'{idx:05d}.png')
        if ffhq_training_sha256(files)!=meta['ffhq_training_sha256']:
            raise RuntimeError('FFHQ training images changed while the reference was prepared')
        from cleanfid import fid,features
        device=get_device(cfg['device']);extractor=features.build_feature_extractor('clean',device=device,use_dataparallel=False)
        f=fid.get_files_features([str(out/f'{idx:05d}.png') for idx in ids],model=extractor,device=device,mode='clean',batch_size=32,num_workers=cfg['data']['workers'])
        if len(f)!=len(ids) or not np.isfinite(f).all():raise ValueError('Invalid development reference features')
        stats=temporary/'validation_clean_fid.npz'
        np.savez(stats,mu=f.mean(0),sigma=np.cov(f,rowvar=False))
        if file_sha256(root/'manifest.json')!=cache.fingerprint:
            raise RuntimeError('Cache manifest changed while the reference was prepared')
        json_save({'kind':'internal_validation_only','ids':ids,'count':len(ids),'not_course_reference':True,
                   'cache_fingerprint':cache.fingerprint,'ffhq_training_sha256':meta['ffhq_training_sha256'],
                   'reference_stats_sha256':file_sha256(stats)},temporary/'validation_reference.json')
        for name in targets:(temporary/name).rename(root/name)
    finally:
        shutil.rmtree(temporary)
    print(root/'validation_clean_fid.npz')
if __name__=='__main__':main()
