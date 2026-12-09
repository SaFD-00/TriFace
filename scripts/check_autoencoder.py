try:from . import _bootstrap
except ImportError:import _bootstrap
import argparse
from pathlib import Path
import torch
from src.config import load_config
from src.data import discover_ffhq,load_rgb
from src.autoencoder import FrozenFluxAE
from src.inference import to_image,image_grid
from src.runtime import get_device,json_save

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description='Check the frozen FLUX autoencoder on TriFace training images.')
    p.add_argument('--config',default='configs/base.yaml');p.add_argument('--set',action='append',default=[])
    a=p.parse_args();c=load_config(a.config,a.set,stage='cache');device=get_device(c['device'])
    files=discover_ffhq(c['data']['root']);images=torch.stack([load_rgb(files[i]) for i in range(8)]).to(device)
    ae=FrozenFluxAE(c,device);h=ae.encode(images);recon=ae.decode(h)
    if not torch.isfinite(h).all() or not torch.isfinite(recon).all():raise FloatingPointError('Non-finite AE roundtrip')
    panels=[]
    for x,r in zip(images,recon):panels.extend([to_image(x),to_image(r)])
    out=Path('artifacts/ae_check')
    image_grid(panels,8,2,out/'autoencoder_roundtrip.png')
    json_save({'shape':list(h.shape),'pixel_mse':float((recon-images).square().mean()),'source':c['ae'],
               'note':'Frozen autoencoder roundtrip on training IDs 00000–00007.'},
              out/'autoencoder_check.json')
    print('Inspect the roundtrip grid before caching and training:',out/'autoencoder_roundtrip.png')
if __name__=='__main__':main()
