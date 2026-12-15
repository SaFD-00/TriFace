"""Load TriFace presets and validate the resolved settings before allocating a model."""
from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path
import re

import yaml


CAPS = {'vae': 50_000_000, 'diffusion': 80_000_000, 'flow': 50_000_000}
_REGISTRY = Path(__file__).resolve().parents[1] / 'configs/knobs.yaml'
_STAGES = {'cache', 'train', 'sample', 'dev_plan', 'final_preflight'}


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if type(key) is not str:
                raise ValueError('YAML mapping keys must be strings')
            if key in keys:
                raise ValueError(f'Duplicate YAML key: {key} at {key_node.start_mark}')
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _parse_yaml(text):
    try:
        return yaml.load(text, Loader=_UniqueLoader)
    except yaml.YAMLError as error:
        raise ValueError(f'Invalid YAML: {error}') from error


def read_yaml(path):
    path = Path(path)
    document = _parse_yaml(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict):
        raise ValueError(f'{path} must contain a YAML mapping')
    return document


@lru_cache(maxsize=1)
def _default_registry():
    return load_registry(_REGISTRY)


def load_registry(path=_REGISTRY):
    document = read_yaml(path)
    if document.get('schema_version') != 1 or not isinstance(document.get('fields'), dict):
        raise ValueError('Unsupported knob registry schema')
    return document['fields']


def merge(a, b):
    out = deepcopy(a)
    for key, value in b.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _value_valid(value, kind):
    if kind == 'real':
        if type(value) not in (int, float):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:
            return False
    if kind == 'path':
        return type(value) is str and bool(value.strip()) and '\0' not in value
    if kind == 'component':
        return (type(value) is str and bool(value.strip()) and value not in ('.', '..')
                and not any(char in value for char in ('/', '\\', '\0')))
    if kind == 'device':
        return type(value) is str and re.fullmatch(r'cpu|cuda(?::[0-9]+)?', value) is not None
    return type(value) is {'int': int, 'bool': bool, 'str': str}[kind]


def _validate_value(path, value, rule):
    if value is None and rule.get('nullable'):
        return
    kind = rule['type']
    if kind.endswith('_list'):
        if type(value) is not list or ('length' in rule and len(value) != rule['length']):
            raise ValueError(f'{path} requires a {kind} of the configured length')
        values = value
        kind = kind.removesuffix('_list')
    else:
        values = (value,)
    for item in values:
        if not _value_valid(item, kind):
            raise ValueError(f'{path} requires {kind}, got {item!r}')
        if ('choices' in rule and item not in rule['choices']
                or 'min' in rule and item < rule['min']
                or 'max' in rule and item > rule['max']
                or 'gt' in rule and item <= rule['gt']
                or 'lt' in rule and item >= rule['lt']):
            raise ValueError(f'{path} is outside its allowed domain: {item!r}')


def _validate_fields(cfg, registry):
    if not isinstance(cfg, dict):
        raise ValueError('Configuration must be a mapping')
    sections = {path.split('.')[0] for path in registry if '.' in path}
    resolved = {}
    for key, value in cfg.items():
        if type(key) is not str or '.' in key:
            raise ValueError(f'Use nested configuration mappings, got {key!r}')
        if key in sections:
            if not isinstance(value, dict):
                raise ValueError(f'{key} must be a mapping')
            resolved.update({f'{key}.{subkey}': item for subkey, item in value.items()})
        else:
            resolved[key] = value
    family = resolved.get('model.name')
    for path, value in resolved.items():
        rule = registry.get(path)
        if rule is None:
            raise ValueError(f'Unknown configuration field: {path}')
        if family and 'models' in rule and family not in rule['models']:
            raise ValueError(f'{path} does not apply to {family}')
        _validate_value(path, value, rule)
    return resolved


def _load_inherited(path, ancestors, root):
    path = path.resolve()
    if root is not None and not path.is_relative_to(root):
        raise ValueError(f'Configuration is outside {root}: {path}')
    if path in ancestors:
        raise ValueError(f'Configuration extends cycle: {path}')
    config = read_yaml(path)
    parents = config.pop('extends', [])
    if isinstance(parents, str):
        parents = [parents]
    if type(parents) is not list or any(not _value_valid(parent, 'path') for parent in parents):
        raise ValueError(f'Invalid extends in {path}')
    _validate_fields(config, _default_registry())
    inherited = {}
    for parent in parents:
        inherited = merge(inherited, _load_inherited(path.parent / parent, (*ancestors, path), root))
    return merge(inherited, config)


def apply_overrides(cfg, overrides):
    """Apply typed dotted keys and reject changes to inactive controls."""
    result = deepcopy(cfg)
    for path, value in overrides.items():
        section, dot, key = path.partition('.')
        target = result.get(section) if dot else result
        key = key if dot else section
        if not isinstance(target, dict) or key not in target:
            raise KeyError(f'Unknown option: {path}')
        target[key] = deepcopy(value)
    _validate_fields(result, _default_registry())
    if {'flow.logit_mean', 'flow.logit_std'} & overrides.keys() and result['flow']['time_distribution'] != 'logit_normal':
        raise ValueError('Inactive flow logit parameters require flow.time_distribution=logit_normal')
    if 'diffusion.cosine_s' in overrides and result['diffusion']['schedule'] not in ('cosine', 'shifted_cosine'):
        raise ValueError('Inactive diffusion.cosine_s requires a cosine schedule')
    if 'diffusion.logsnr_shift' in overrides and result['diffusion']['schedule'] != 'shifted_cosine':
        raise ValueError('Inactive diffusion.logsnr_shift requires a shifted_cosine schedule')
    if 'sampling.spacing' in overrides:
        from .sampling import supports_explicit_spacing

        sampling = result['sampling']
        if not supports_explicit_spacing(sampling['sampler'], sampling['spacing']):
            raise ValueError('Explicit sampling.spacing is incompatible with the selected sampler')
    elif overrides.get('sampling.sampler') == 'euler':
        from .sampling import effective_sampling, supports_explicit_spacing

        if supports_explicit_spacing('heun', cfg['sampling'].get('spacing')):
            result['sampling']['spacing'] = effective_sampling(cfg, {'sampler': 'euler'})['spacing']
    return result


def load_config(path, overrides=(), stage=None, *, root=None):
    root = Path(root).resolve() if root is not None else None
    cfg = _load_inherited(Path(path), (), root)
    typed = {}
    for assignment in overrides:
        key, separator, value = assignment.partition('=')
        if not separator or key in typed:
            raise ValueError('Use one section.key=value override per field')
        typed[key] = _parse_yaml(value)
    cfg = apply_overrides(cfg, typed)
    if stage is not None:
        validate_config(cfg, stage)
    return cfg


def _validate_architecture(cfg):
    model = cfg['model']
    name, heads = model['name'], model['heads']
    if name == 'flow':
        if model['dim'] % 4 or model['dim'] % heads:
            raise ValueError('model.dim must be divisible by 4 and model.heads')
        if 16 % model['patch_size']:
            raise ValueError('model.patch_size must divide 16')
        if model.get('arch', 'dit') == 'lightning_dit' and (model['dim'] // heads) % 4:
            raise ValueError('lightning_dit requires head_dim (dim // heads) divisible by 4')
        return

    if name == 'vae':
        arch = model.get('arch', 'spatial')
        if arch == 'spatial':
            channels = model['channels']
            if len(channels) != 3:
                raise ValueError('VAE model.channels must contain three levels')
            if channels[-1] % heads:
                raise ValueError('model.heads must divide each attention width')
            return
        if arch == 'global_style':
            enc = model.get('enc_channels') or [128, 224, 320]
            dec = model.get('dec_channels') or [512, 384, 256]
            if len(enc) != 3 or len(dec) != 3:
                raise ValueError('global_style VAE requires 3 encoder and 3 decoder levels')
            if any(w % heads for w in (*enc[1:], *dec)):
                raise ValueError('model.heads must divide each attention width')
            return
        if arch == 'global_transformer':
            enc = model.get('enc_channels') or [128, 192, 256]
            dec_dim = model.get('dec_dim', 512)
            if len(enc) != 3:
                raise ValueError('global_transformer VAE requires 3 encoder levels')
            if any(w % heads for w in enc[1:]) or dec_dim % heads or (dec_dim // heads) % 4:
                raise ValueError('global_transformer VAE requires heads to divide widths and head_dim divisible by 4')
            return
        raise ValueError(f'Unknown VAE arch: {arch}')

    channels = model['channels']
    if name == 'diffusion' and not 2 <= len(channels) <= 5:
        raise ValueError('Diffusion model.channels must contain two to five levels')
    active = [channels[-1]]
    if name == 'diffusion':
        resolutions = {16 // 2**index: width for index, width in enumerate(channels)}
        attention = model['attention_resolutions']
        if not set(attention).issubset(resolutions) or len(set(attention)) != len(attention):
            raise ValueError('model.attention_resolutions must be unique reachable resolutions')
        active.extend(resolutions[resolution] for resolution in attention)
        if len(channels) == 5 and any(width == math.gcd(width, 32) for width in channels[-2:]):
            raise ValueError('Singleton 1×1 GroupNorm needs more than one channel per group')
    if any(width % heads for width in active):
        raise ValueError('model.heads must divide each attention width')


def validate_config(cfg, stage, registry=None):
    """Validate the active stage and return CPU parameter/NFE audit metadata."""
    from .autoencoder import ae_identity
    from .sampling import seed_ranges_overlap, validate_sampling, validate_seed_range

    if stage not in _STAGES:
        raise ValueError(f'Unknown validation stage: {stage}')
    rules = _default_registry() if registry is None else registry
    fields = _validate_fields(cfg, rules)
    family = fields.get('model.name')
    sections = {'device', 'data', 'ae', 'seed'}
    if stage != 'cache':
        sections.update({'run_name', 'precision', 'model', 'sampling', family})
    if stage in {'train', 'dev_plan', 'final_preflight'}:
        sections.add('training')
    for path, rule in rules.items():
        if path.split('.')[0] in sections and ('models' not in rule or family in rule['models']):
            if path not in fields and not rule.get('optional'):
                raise ValueError(f'Missing configuration field: {path}')
    ae_identity(cfg['ae'])
    if stage == 'cache':
        return {}

    data, sampling = cfg['data'], cfg['sampling']
    if stage == 'dev_plan' and (data['validation_count'] != 2000 or data['split_seed'] != 271828):
        raise ValueError('dev_plan requires a 2000-image internal split with split_seed=271828')
    if stage == 'final_preflight' and data['validation_count'] != 0:
        raise ValueError('final_preflight requires a full-60k split (validation_count=0)')
    if stage == 'dev_plan' and sampling['weights'] != 'ema':
        raise ValueError('dev_plan requires EMA weights')
    if stage == 'final_preflight' and seed_ranges_overlap(sampling['seed'], 10000, sampling['qualitative_seed'], 20):
        raise ValueError('FID and qualitative seed ranges overlap')
    validate_seed_range(sampling['seed'], 1)
    validate_seed_range(sampling['qualitative_seed'], 1)
    if family == 'vae' and cfg['vae']['beta_start'] > cfg['vae']['beta']:
        raise ValueError('vae.beta_start must not exceed vae.beta')
    if 'training' in sections:
        training = cfg['training']
        if training['warmup_steps'] > training['steps']:
            raise ValueError('training.warmup_steps exceeds training.steps')
        if family == 'vae' and cfg['vae']['kl_warmup_steps'] > training['steps']:
            raise ValueError('vae.kl_warmup_steps exceeds training.steps')
        if stage == 'dev_plan' and training['keep_every'] % training['save_every']:
            raise ValueError('training.keep_every must be a multiple of training.save_every')
    _validate_architecture(cfg)
    return {'parameters': audit_model(cfg), 'nfe': validate_sampling(cfg)}


def _make_model(cfg):
    from .models.diffusion import UNet
    from .models.flow import FlowTransformer
    from .models.vae import LatentVAE

    name = cfg['model']['name']
    options = {key: value for key, value in cfg['model'].items() if key != 'name'}
    return {'vae': LatentVAE, 'diffusion': UNet, 'flow': FlowTransformer}[name](**options)


def _check_cap(model, name):
    count = sum(parameter.numel() for parameter in model.parameters())
    if count > CAPS[name]:
        raise ValueError(f'{name}: {count:,} parameters exceeds {CAPS[name]:,}')
    return count


def audit_model(cfg):
    import torch

    # Meta construction counts the actual architecture without materializing weights.
    with torch.device('meta'):
        model = _make_model(cfg)
    return _check_cap(model, cfg['model']['name'])


def build_model(cfg):
    model = _make_model(cfg)
    _check_cap(model, cfg['model']['name'])
    return model
