from copy import deepcopy
from pathlib import Path
from PIL import Image
import torch
from .autoencoder import ae_identity
from .config import build_model,validate_config
from .data import CACHE_VERSION, LatentNormalizer
from .runtime import get_device,precision_dtype,stream_sha256
from .sampling import effective_sampling

def load_generator(
    checkpoint, device_name='cuda', sampling_overrides=None, ae_local_path=None, *, generation_manifest=None,
):
    # Trust only your own checkpoint files.
    with Path(checkpoint).open('rb') as stream:
        checkpoint_hash = stream_sha256(stream)
        if generation_manifest is not None and checkpoint_hash != generation_manifest['checkpoint_sha256']:
            raise ValueError('Checkpoint SHA-256 differs from the generation manifest')
        stream.seek(0)
        payload=torch.load(stream,map_location='cpu',weights_only=False)
    payload['checkpoint_sha256'] = checkpoint_hash
    cfg=deepcopy(payload['config']);cfg['device']=device_name
    if generation_manifest is not None and cfg['model']['name'] != generation_manifest['model']:
        raise ValueError('Checkpoint model differs from the generation manifest')
    if payload.get('cache_version')!=CACHE_VERSION:
        raise ValueError('Unsupported checkpoint provenance; prepare a verified cache and train a new model')
    if payload.get('ae_identity')!=ae_identity(cfg['ae']):
        raise ValueError('Checkpoint frozen AE identity differs from its configuration')
    if ae_local_path is not None:cfg['ae']['local_path']=ae_local_path
    if generation_manifest is None:
        cfg['sampling'] = effective_sampling(cfg, sampling_overrides)
    else:
        recorded = generation_manifest['sampling']
        for key, value in (sampling_overrides or {}).items():
            if recorded.get(key) != value:
                flag = key.replace('_', '-')
                raise ValueError(f'Explicit --{flag} conflicts with the generation manifest')
        cfg['sampling'].update(recorded)
        if effective_sampling(cfg) != cfg['sampling']:
            raise ValueError('Generation manifest spacing differs from the selected sampler')
    validate_config(cfg,'sample')
    device=get_device(device_name);dtype=precision_dtype(device,cfg['precision'])
    selection=cfg['sampling']['weights']
    if 'selected_weights' in payload:
        if selection!=payload['selected_weights']:raise ValueError('Inference checkpoint contains only its recorded weight selection')
        state=payload['model']
    elif selection=='ema':state=payload['ema']
    elif selection=='raw':state=payload['model']
    else:raise ValueError('weights must be ema or raw')
    model=build_model(cfg)
    model.load_state_dict(state,strict=True);model.to(device).eval().requires_grad_(False)
    normalizer=LatentNormalizer(payload['normalizer'],device)
    return model,cfg,payload,normalizer,device,dtype

def to_image(image):
    if image.shape!=(3,128,128):raise ValueError(f'Image shape {image.shape}')
    if not torch.isfinite(image).all():raise FloatingPointError('Non-finite image; no filtering allowed')
    # Necessary fixed conversion to 8-bit RGB, NOT a quality-enhancement post-process.
    a=((image.float().clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(1,2,0).cpu().numpy()
    return Image.fromarray(a)

def image_grid(images,rows,cols,path):
    if len(images)!=rows*cols:raise ValueError('Grid image count mismatch')
    canvas=Image.new('RGB',(cols*128,rows*128))
    for i,im in enumerate(images):canvas.paste(im,((i%cols)*128,(i//cols)*128))
    Path(path).parent.mkdir(parents=True,exist_ok=True);canvas.save(path)
