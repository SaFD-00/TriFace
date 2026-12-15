"""Single-GPU training with exact effective-batch control and resumable RNG state."""
import json, math, time, uuid
from os.path import lexists
from pathlib import Path
from pickle import UnpicklingError
from filelock import FileLock
import torch
from .config import build_model, validate_config
from .autoencoder import ae_identity
from .data import CACHE_VERSION, CachedLatents
from .objectives import Objective
from .runtime import (EMA,amp_context,atomic_json_save,atomic_torch_save,environment,get_device,
                      precision_dtype,restore_rng,rng_state,seed_all,seed_torch,sha256,source_revision,stream_sha256)

_RESUME_TRAINING_KEYS=('lr','betas','weight_decay','warmup_steps','lr_schedule','min_lr_ratio',
                       'micro_batch','accumulation','grad_clip','ema_decay','ema_warmup',
                       'validate_every','validation_batches')
_COMPLETION_ERROR = ('Inconsistent run completion: retain the existing artifacts and explicitly repair '
                     'from a trusted last.pt or use a new run_name')

def lr_at(update, options):
    warm = options['warmup_steps']
    if warm and update <= warm:
        return options['lr'] * update / warm
    sched = options['lr_schedule']
    if sched == 'constant':
        return options['lr']
    if sched == 'wsd':
        # Warmup-Stable-Decay: constant until final 20% of training, then cosine decay to min_lr_ratio.
        steps = options['steps']
        decay_start = max(warm, int(steps * 0.8))
        if update <= decay_start:
            return options['lr']
        p = min(1.0, max(0.0, (update - decay_start) / max(1, steps - decay_start)))
        ratio = options['min_lr_ratio'] + (1.0 - options['min_lr_ratio']) * (1.0 + math.cos(math.pi * p)) / 2.0
        return options['lr'] * ratio
    if sched != 'cosine':
        raise ValueError('Invalid LR schedule')
    p = min(1.0, max(0.0, (update - warm) / max(1, options['steps'] - warm)))
    ratio = options['min_lr_ratio'] + (1.0 - options['min_lr_ratio']) * (1.0 + math.cos(math.pi * p)) / 2.0
    return options['lr'] * ratio

@torch.no_grad()
def validate(model,cache,objective,cfg,device,dtype):
    if len(cache.val_ids)==0:return None
    was_training=model.training;model.eval();losses=[]
    # Repeat exactly the same posterior/noise/t draws at each validation checkpoint.
    devices=[device.index] if device.type=='cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            seed_torch(918273,device)
            batch=cfg['training']['micro_batch']
            for k in range(cfg['training']['validation_batches']):
                ids=cache.val_ids[k*batch:(k+1)*batch]
                if len(ids)==0:break
                x=cache.batch(ids)
                with amp_context(device,dtype):loss,_=objective(model,x)
                losses.append((float(loss),len(ids)))
    finally:
        model.train(was_training)
    return sum(l*n for l,n in losses)/sum(n for _,n in losses)

def _resume_state(resume,cfg):
    # Trust only your own resumable checkpoints, which contain Python RNG state.
    with Path(resume).open('rb') as stream:
        saved=torch.load(stream,map_location='cpu',weights_only=False)
        stream.seek(0)
        digest=stream_sha256(stream)
    if 'optimizer' not in saved:raise ValueError('This is inference-only; resume with last.pt')
    if saved.get('cache_version')!=CACHE_VERSION or not saved.get('run_id'):
        raise ValueError('Unsupported checkpoint provenance; prepare a verified cache and train a new model')
    previous=saved['config']
    for key in ('run_name','seed','model','vae','diffusion','flow','precision'):
        if previous.get(key)!=cfg.get(key):raise ValueError(f'Resume mismatch: {key}')
    for key in _RESUME_TRAINING_KEYS:
        if previous['training'][key]!=cfg['training'][key]:raise ValueError(f'Resume mismatch: training.{key}')
    step = saved['step']
    saved_horizon = previous['training']['steps']
    if type(step) is not int or type(saved_horizon) is not int or not 0 < step <= saved_horizon:
        raise ValueError('Invalid last.pt training step or saved horizon')
    return saved, digest

def _training_cache(cfg,device):
    data = cfg['data']
    cache = CachedLatents(data['cache_dir'],device)
    if cache.meta['validation_count']!=data['validation_count']:raise ValueError('Cache validation split differs; rebuild separate dev/final cache')
    if cache.meta['cache_flips']!=data['cache_flips']:raise ValueError('Cache augmentation differs')
    identity=ae_identity(cfg['ae'])
    if cache.meta['ae_identity']!=identity:raise ValueError('Frozen AE identity differs from cache')
    if cache.meta['split_seed']!=data['split_seed']:raise ValueError('Cache split seed mismatch')
    provenance={'cache_version':CACHE_VERSION,'cache_fingerprint':cache.fingerprint,
                'ae_identity':identity,'ffhq_training_sha256':cache.meta['ffhq_training_sha256']}
    return cache, provenance

def _verify_resume_cache(saved,cache,provenance):
    if any(saved.get(key)!=value for key,value in provenance.items()):
        raise ValueError('Verified cache or frozen AE changed since checkpoint')
    if any(not torch.equal(saved['normalizer'][key],cache.stats[key]) for key in ('mean','std')):
        raise ValueError('Cache normalization statistics changed since checkpoint')
    if saved.get('train_count') != len(cache.train_ids):
        raise ValueError('Cache training count changed since checkpoint')

def _verified_final(cfg,saved,last_digest,final_path,summary_path,run_record):
    saved_horizon = saved['config']['training']['steps']
    if saved['step'] != saved_horizon or not all(path.is_file() for path in (final_path,summary_path,run_record)):
        raise ValueError(_COMPLETION_ERROR)
    if cfg['training']['steps'] != saved_horizon:
        raise ValueError('The published final checkpoint fixes the training horizon; use a new run_name or an explicit migration')

    try:
        summary = json.loads(summary_path.read_text())
        record = json.loads(run_record.read_text())
        with final_path.open('rb') as stream:
            final = torch.load(stream,map_location='cpu',weights_only=True)
            stream.seek(0)
            final_digest = stream_sha256(stream)
    except (OSError,ValueError,RuntimeError,EOFError,UnpicklingError) as exc:
        raise ValueError(_COMPLETION_ERROR) from exc
    if any(not isinstance(item,dict) for item in (summary,record,final)):
        raise ValueError(_COMPLETION_ERROR)

    provenance_keys = ('run_id','parameters','cache_version','cache_fingerprint','ae_identity',
                       'ffhq_training_sha256','segments')
    provenance = {key:saved[key] for key in provenance_keys}
    expected_record = {**provenance,'config':json.loads(json.dumps(saved['config'],default=str))}
    expected_final = {**provenance,'config':saved['config'],'step':saved['step'],
                      'train_count':saved['train_count'],'selected_weights':'ema'}
    expected_summary = {'status':'training_finished','model':cfg['model']['name'],'step':saved['step'],
                        'run_id':saved['run_id'],'parameters':saved['parameters']}
    if ('optimizer' in final or any(
        actual.get(key) != value
        for actual,expected in ((record,expected_record),(final,expected_final),(summary,expected_summary))
        for key,value in expected.items()
    )):
        raise ValueError(_COMPLETION_ERROR)
    digests = {'last_checkpoint_sha256':last_digest,'final_checkpoint_sha256':final_digest}
    if any(key in summary for key in digests) and any(summary.get(key)!=value for key,value in digests.items()):
        raise ValueError(_COMPLETION_ERROR)
    # Older summaries lack digests. Compare tensors to establish the same checkpoint lineage.
    for key, expected in (('model',saved['ema']),('normalizer',{k:saved['normalizer'][k] for k in ('mean','std')})):
        actual = final.get(key)
        if (not isinstance(actual,dict) or (key=='model' and actual.keys()!=expected.keys())
                or any(not isinstance(actual.get(name),torch.Tensor) or actual[name].dtype!=value.dtype
                       or not torch.equal(actual[name],value) for name,value in expected.items())):
            raise ValueError(_COMPLETION_ERROR)

    requested_device = torch.device(cfg['device'])
    recorded_device = torch.device(saved['segments'][-1]['environment']['device'])
    if (requested_device.type != recorded_device.type
            or (requested_device.index is not None and requested_device.index != recorded_device.index)):
        raise ValueError('Resume mismatch: device')
    cache, current_provenance = _training_cache(cfg,'cpu')
    _verify_resume_cache(saved,cache,current_provenance)
    return final_path

def _rewind_training_log(path,step):
    if not path.exists():return
    lines=path.read_text().splitlines(keepends=True)
    kept=[]
    for line in lines:
        try:
            row=json.loads(line)
        except json.JSONDecodeError:
            if not line.endswith('\n'):break  # A process can stop during its last write.
            raise
        if row['step']<=step:kept.append(line.rstrip('\n')+'\n')
    temp=path.with_suffix('.jsonl.tmp')
    temp.write_text(''.join(kept))
    temp.replace(path)

def train(cfg,resume=None,*,timing=None):
    validate_config(cfg,stage='train')
    if timing is not None and resume is not None:
        raise ValueError('Benchmark timing requires a fresh training run')
    run_name=cfg['run_name']
    name=cfg['model']['name']
    run_root=Path('artifacts/dev' if cfg['data']['validation_count'] else 'submissions')
    ckdir=run_root/'checkpoints'/name/run_name
    logdir=run_root/'logs'/name/run_name
    if resume is not None and (Path(resume).name!='last.pt' or Path(resume).resolve()!=(ckdir/'last.pt').resolve()):
        raise ValueError('Resume requires last.pt from the configured training run directory')
    ckdir.mkdir(parents=True,exist_ok=True)
    with FileLock(ckdir/'.train.lock',timeout=0):
        return _train(cfg,resume,ckdir,logdir,timing)

def _train(cfg,resume,ckdir,logdir,timing):
    optcfg=cfg['training'];name=cfg['model']['name']
    last_path=ckdir/'last.pt';final_path=ckdir/'final.pt'
    run_record=logdir/'run.json';summary_path=logdir/'summary.json'
    log_path=logdir/'train.jsonl'
    if resume is None:
        if any(lexists(path) for path in (last_path,final_path,run_record,summary_path,log_path,logdir/'tensorboard')):
            raise FileExistsError('Existing run: use --resume or a different run_name')
    else:
        if not last_path.is_file() and (lexists(final_path) or lexists(summary_path)):
            raise ValueError(_COMPLETION_ERROR)
        saved, last_digest = _resume_state(resume,cfg)
        saved_horizon = saved['config']['training']['steps']
        if lexists(final_path) or lexists(summary_path) or saved['step'] == saved_horizon:
            return _verified_final(cfg,saved,last_digest,final_path,summary_path,run_record)
        if optcfg['lr_schedule'] in ('cosine', 'wsd') and saved_horizon != optcfg['steps']:
            raise ValueError('Changing cosine/wsd horizon on resume changes the LR history; use the original horizon')
        if optcfg['steps']<=saved['step']:
            raise ValueError('Interrupted resume requires a training horizon after the checkpoint step')

    device=get_device(cfg['device']);dtype=precision_dtype(device,cfg['precision'])
    cache_start=time.monotonic()
    cache,provenance=_training_cache(cfg,device)
    if timing is not None:
        timing.cache_seconds=time.monotonic()-cache_start
    segment={'environment':environment(device),**source_revision(),'precision_used':str(dtype or torch.float32),
             'configured_steps':optcfg['steps'],'resume_from_step':None,'resume_from_sha256':None}
    if resume is not None:
        _verify_resume_cache(saved,cache,provenance)
        previous_segment=saved['segments'][-1]
        if segment['precision_used']!=previous_segment['precision_used']:
            raise ValueError('Resume mismatch: resolved precision')
        for key in ('device','gpu_capability'):
            if previous_segment['environment'][key]!=segment['environment'][key]:
                raise ValueError(f'Resume mismatch: {key}')
        segment.update(resume_from_step=saved['step'],resume_from_sha256=last_digest)
    seed_all(cfg['seed'],device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
        if optcfg.get('cudnn_benchmark', False):
            torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    model=build_model(cfg).to(device).train();nparams=sum(p.numel() for p in model.parameters())
    objective=Objective(cfg,device)
    adam_kwargs={'lr':optcfg['lr'],'betas':tuple(optcfg['betas']),'weight_decay':optcfg['weight_decay']}
    if device.type=='cuda':
        adam_kwargs['fused']=True
    optimizer=torch.optim.AdamW(model.parameters(),**adam_kwargs)
    scaler=torch.amp.GradScaler('cuda',enabled=(device.type=='cuda' and dtype==torch.float16))
    ema=EMA(model,optcfg['ema_decay'],optcfg['ema_warmup'])
    data_rng=torch.Generator(device='cpu').manual_seed(cfg['seed']+19)
    step=0;previous_seconds=0.;previous_peak=0;skipped=0;best_val=float('inf');best_step=None
    run_id=uuid.uuid4().hex
    segments=[]
    if resume is not None:
        model.load_state_dict(saved['model']);ema.model.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
        data_rng.set_state(saved['data_rng']);restore_rng(saved['rng'],device)
        step=saved['step'];previous_seconds=saved['elapsed_seconds'];previous_peak=saved['peak_gpu_bytes'] or 0
        best_val=saved['best_val'];best_step=saved['best_step'];skipped=saved['skipped_fp16_updates'];run_id=saved['run_id']
        segments=saved['segments']
        if run_record.is_file():
            record=json.loads(run_record.read_text())
            if record.get('run_id')!=run_id or record['segments'][:len(segments)]!=segments:
                raise ValueError('Training log belongs to a different checkpoint or run')
            segments=record['segments']
        _rewind_training_log(log_path,step)
        del saved
    segments=[*segments,segment]
    logdir.mkdir(parents=True,exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter
    atomic_json_save({'config':cfg,'environment':segment['environment'],'parameters':nparams,
               'effective_batch':optcfg['micro_batch']*optcfg['accumulation'],
               **provenance,'run_id':run_id,'segments':segments,'precision_used':segment['precision_used']},run_record)
    writer=SummaryWriter(str(logdir/'tensorboard'),purge_step=step+1 if resume is not None else None)
    train_model = torch.compile(model) if (device.type=='cuda' and optcfg.get('compile', False)) else model
    start=time.monotonic()
    def payload(inference=False):
        peak=max(previous_peak,torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None
        shared={'config':cfg,'step':step,'parameters':nparams,'normalizer':cache.stats,
                **provenance,'train_count':len(cache.train_ids),
                'elapsed_seconds':previous_seconds+time.monotonic()-start,
                'peak_gpu_bytes':peak,'best_val':best_val,'best_step':best_step,
                'skipped_fp16_updates':skipped,'environment':segment['environment'],'run_id':run_id,'segments':segments}
        if inference:
            shared.update(model=ema.model.state_dict(),selected_weights='ema')
        else:
            shared.update(model=model.state_dict(),ema=ema.model.state_dict(),
                          optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                          data_rng=data_rng.get_state(),rng=rng_state(device))
        return shared
    def save_checkpoint(state,path):
        started=time.monotonic()
        atomic_torch_save(state,path)
        if timing is not None:
            timing.checkpoint_seconds+=time.monotonic()-started
            timing.checkpoint_bytes+=path.stat().st_size
    try:
        best_path=ckdir/'best_validation_objective.pt'
        if resume is not None and best_step==step:
            # last.pt is written first. Restore the paired best file after an interrupted save.
            best=torch.load(best_path,map_location='cpu',weights_only=True) if best_path.is_file() else {}
            if best.get('step')!=best_step or best.get('run_id')!=run_id:
                atomic_torch_save(payload(True),best_path)
        while step<optcfg['steps']:
            lr=lr_at(step+1,optcfg)
            for group in optimizer.param_groups:group['lr']=lr
            optimizer.zero_grad(set_to_none=True);logs={}
            for _ in range(optcfg['accumulation']):
                x=cache.random_batch(optcfg['micro_batch'],data_rng)
                with amp_context(device,dtype):loss,parts=objective(train_model,x,step+1)
                if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite loss at update {step+1}')
                scaler.scale(loss/optcfg['accumulation']).backward()
                for key,value in {'loss':loss.detach(),**parts}.items():
                    logs[key]=logs.get(key,0.)+float(value)/optcfg['accumulation']
            scaler.unscale_(optimizer)
            grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),optcfg['grad_clip'],error_if_nonfinite=not scaler.is_enabled())
            old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
            if scaler.get_scale()<old_scale:
                skipped+=1
                if skipped>100:raise FloatingPointError('Repeated FP16 overflows; use BF16/FP32 or investigate')
                continue  # EMA/schedule count only successful optimizer updates.
            step+=1;ema.update(model,step)
            if timing is not None:
                timing.update(step,skipped,device)
            logs.update(step=step,lr=lr,gradient_norm=float(grad_norm),skipped_fp16_updates=skipped,
                        elapsed_seconds=previous_seconds+time.monotonic()-start)
            if step%optcfg['log_every']==0 or step==1:
                for key,value in logs.items():writer.add_scalar(key,value,step)
                with log_path.open('a') as f:
                    f.write(json.dumps(logs)+'\n')
                print(f'{name} update={step}/{optcfg["steps"]} loss={logs["loss"]:.6f} lr={lr:.3g}',flush=True)
            improved=False
            if step%optcfg['validate_every']==0 and len(cache.val_ids):
                val=validate(ema.model,cache,objective,cfg,device,dtype)
                writer.add_scalar('validation/objective',val,step)
                if val<best_val:
                    best_val=val;best_step=step;improved=True
            periodic=step%optcfg['save_every']==0 or step==optcfg['steps']
            if periodic or improved:
                writer.flush()
                save_checkpoint(payload(),last_path)
                if improved:save_checkpoint(payload(True),best_path)
                # Keep inference snapshots for controlled checkpoint comparisons, without optimizer bloat.
                if periodic and (step%optcfg['keep_every']==0 or step==optcfg['steps']):
                    save_checkpoint(payload(True),ckdir/f'step_{step:07d}_ema.pt')
        save_checkpoint(payload(True),final_path)
        atomic_json_save({'status':'training_finished','model':name,'run_id':run_id,'parameters':nparams,'step':step,
                   'last_checkpoint_sha256':sha256(last_path),'final_checkpoint_sha256':sha256(final_path),
                   'elapsed_seconds':previous_seconds+time.monotonic()-start,'fid':None,
                   'note':'FID must be measured separately; no score is estimated.'},summary_path)
    finally:writer.close()
    return final_path
