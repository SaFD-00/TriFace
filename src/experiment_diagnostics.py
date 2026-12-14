"""Deterministic, dev-only model diagnostics on held-out cached latents."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from .autoencoder import ae_identity
from .config import build_model, validate_config
from .data import CACHE_VERSION, CachedLatents
from .runtime import environment, get_device, sha256


DIAGNOSTIC_SEED = 20261201
DEFAULT_COUNT = 512
DEFAULT_CHUNK_SIZE = 32
TIME_BIN_COUNT = 10
SNR_LOG10_EDGES = (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0)
ACTIVE_UNIT_THRESHOLD = 0.01


def _validate_seed_count(seed, count, chunk_size):
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Diagnostic seed must be an integer in [0, 2^32-1]")
    if type(count) is not int or count < 1:
        raise ValueError("Diagnostic count must be a positive integer")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Diagnostic chunk size must be a positive integer")


def select_validation_ids(cache, seed=DIAGNOSTIC_SEED, count=DEFAULT_COUNT):
    """Select a reproducible held-out subset without using global RNG state."""
    _validate_seed_count(seed, count, 1)
    validation_ids = np.asarray(cache.val_ids)
    if (validation_ids.ndim != 1 or not np.issubdtype(validation_ids.dtype, np.integer)
            or len(validation_ids) == 0 or np.any((validation_ids < 0) | (validation_ids >= 60_000))):
        raise ValueError("Diagnostics require valid held-out training IDs 00000..59999")
    if len(np.unique(validation_ids)) != len(validation_ids):
        raise ValueError("Validation IDs must be unique")
    if count > len(validation_ids):
        raise ValueError(f"Requested {count} diagnostic IDs from a {len(validation_ids)}-ID validation split")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(len(validation_ids), generator=generator)[:count].numpy()
    return validation_ids[order].astype(np.int64, copy=True)


def noise_for_ids(ids, seed=DIAGNOSTIC_SEED, device="cpu"):
    """Create one standard-normal latent per ID, independent of batch/chunk order."""
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Diagnostic seed must be an integer in [0, 2^32-1]")
    ids = np.asarray(ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Noise IDs must be a one-dimensional integer sequence")
    if np.any((ids < 0) | (ids >= 60_000)):
        raise ValueError("Noise IDs must be training-population IDs 00000..59999")
    samples = []
    for index in ids.tolist():
        generator = torch.Generator(device="cpu").manual_seed(seed + int(index))
        samples.append(torch.randn((16, 16, 16), generator=generator, dtype=torch.float32))
    if not samples:
        return torch.empty((0, 16, 16, 16), dtype=torch.float32, device=device)
    return torch.stack(samples).to(device=device)


def _chunks(values, chunk_size):
    for start in range(0, len(values), chunk_size):
        yield values[start:start + chunk_size]


def _model_device(model, cache):
    parameter = next(model.parameters(), None)
    if parameter is not None:
        return parameter.device
    return torch.device(getattr(cache, "device", "cpu"))


@contextmanager
def _evaluation_context(model, device):
    """Use eval/no-grad and restore module modes and the selected device RNG."""
    modes = [(module, module.training) for module in model.modules()]
    cuda_devices = []
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        cuda_devices = [index]
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            model.eval()
            yield
    finally:
        for module, training in modes:
            module.training = training


def _finite_tensor(value, label):
    if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
        raise FloatingPointError(f"{label} must be a finite tensor")


def _hash_json(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mean(value):
    return float(value.mean().item()) if value.numel() else None


def _bins(indices, errors, count, make_record):
    result = []
    for index in range(count):
        selected = errors[indices == index]
        result.append(make_record(index, int(selected.numel()), _mean(selected)))
    return result


def _time_bins(timesteps, errors, total_timesteps):
    indices = torch.div(timesteps * TIME_BIN_COUNT, total_timesteps, rounding_mode="floor")
    indices = indices.clamp(max=TIME_BIN_COUNT - 1)

    def record(index, count, mean):
        lower = index / TIME_BIN_COUNT
        upper = (index + 1) / TIME_BIN_COUNT
        start = math.ceil(index * total_timesteps / TIME_BIN_COUNT)
        stop = math.ceil((index + 1) * total_timesteps / TIME_BIN_COUNT)
        return {"index": index, "t_normalized": [lower, upper], "timestep_range": [start, stop],
                "count": count, "mean_unweighted_epsilon_mse": mean}

    return _bins(indices, errors, TIME_BIN_COUNT, record)


def _snr_bins(log10_snr, errors):
    edges = torch.tensor(SNR_LOG10_EDGES, dtype=log10_snr.dtype, device=log10_snr.device)
    indices = torch.bucketize(log10_snr, edges, right=True)
    boundaries = (None, *SNR_LOG10_EDGES, None)

    def record(index, count, mean):
        lower, upper = boundaries[index], boundaries[index + 1]
        label = f"[{lower:g},{upper:g})" if lower is not None and upper is not None else (
            f"(-inf,{upper:g})" if lower is None else f"[{lower:g},+inf)"
        )
        return {"index": index, "log10_snr_range": [lower, upper], "label": label,
                "count": count, "mean_unweighted_epsilon_mse": mean}

    return _bins(indices, errors, len(SNR_LOG10_EDGES) + 1, record)


def _diffusion_timesteps(ids, seed, total_timesteps, device):
    # Evenly spread the fixed held-out IDs across all discrete training times;
    # the seed rotates the assignment while keeping it common across trials.
    count = len(ids)
    rank = (torch.arange(count, dtype=torch.long) + seed % max(1, count)) % max(1, count)
    values = torch.div(rank * total_timesteps, max(1, count), rounding_mode="floor")
    return values.clamp(max=total_timesteps - 1).to(device=device)


def _diagnose_vae(model, cfg, cache, ids, chunk_size, device):
    means, logvars = [], []
    for chunk in _chunks(ids, chunk_size):
        x = cache.batch(chunk).to(device=device, dtype=torch.float32)
        mu, logvar = model.encode(x)
        mu, logvar = mu.float(), logvar.float()
        _finite_tensor(mu, "VAE posterior mean")
        _finite_tensor(logvar, "VAE posterior log variance")
        if mu.shape != logvar.shape or mu.shape[0] != len(chunk):
            raise ValueError("VAE posterior tensors must have matching [batch, ...] shapes")
        means.append(mu.detach().cpu())
        logvars.append(logvar.detach().cpu())

    mu = torch.cat(means, dim=0)
    logvar = torch.cat(logvars, dim=0)
    posterior_variance = logvar.exp().mean(dim=0)
    mean_variance = mu.var(dim=0, unbiased=False)
    aggregate_variance = posterior_variance + mean_variance
    kl_per_dimension = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).mean(dim=0)
    active = mean_variance > ACTIVE_UNIT_THRESHOLD
    flatten = lambda tensor: tensor.reshape(-1).tolist()
    return {
        "kind": "vae_posterior_profile",
        "examples": len(ids),
        "latent_shape_per_example": list(mu.shape[1:]),
        "posterior_mean_per_dimension": flatten(mu.mean(dim=0)),
        "posterior_variance_per_dimension": flatten(posterior_variance),
        "mu_variance_across_examples_per_dimension": flatten(mean_variance),
        "aggregate_variance_per_dimension": flatten(aggregate_variance),
        "kl_per_dimension": flatten(kl_per_dimension),
        "active_unit_threshold": ACTIVE_UNIT_THRESHOLD,
        "active_units": int(active.sum().item()),
        "total_units": int(active.numel()),
    }


def _diagnose_diffusion(model, cfg, cache, ids, seed, chunk_size, device):
    from .objectives import DiffusionSchedule

    schedule = DiffusionSchedule(cfg["diffusion"], device=device)
    total_timesteps = len(schedule.alpha_bar)
    timesteps = _diffusion_timesteps(ids, seed, total_timesteps, device)
    errors = []
    for start, chunk in enumerate(_chunks(ids, chunk_size)):
        first = start * chunk_size
        stop = first + len(chunk)
        x = cache.batch(chunk).to(device=device, dtype=torch.float32)
        noise = noise_for_ids(chunk, seed, device=device)
        t = timesteps[first:stop]
        xt = schedule.noisy(x, noise, t)
        prediction = model(xt, t)
        if prediction.shape != noise.shape:
            raise ValueError("Diffusion epsilon prediction shape differs from its noise target")
        _finite_tensor(prediction, "Diffusion epsilon prediction")
        errors.append((prediction.float() - noise).square().flatten(1).mean(1).detach().cpu())

    errors = torch.cat(errors)
    times_cpu = timesteps.detach().cpu()
    alpha = schedule.alpha_bar[timesteps].float()
    snr = alpha / (1 - alpha).clamp_min(torch.finfo(alpha.dtype).tiny)
    log10_snr = torch.log10(snr).detach().cpu()
    return {
        "kind": "diffusion_unweighted_epsilon_profile",
        "examples": len(ids),
        "unweighted": True,
        "overall_mean_unweighted_epsilon_mse": _mean(errors),
        "time_bin_count": TIME_BIN_COUNT,
        "time_bins": _time_bins(times_cpu, errors, total_timesteps),
        "snr_log10_edges": list(SNR_LOG10_EDGES),
        "snr_bins": _snr_bins(log10_snr, errors),
        "timestep_sha256": _hash_json(times_cpu.tolist()),
    }


def _flow_time_points():
    points = [{"label": "endpoint_t0", "kind": "endpoint", "t": 0.0}]
    for index in range(TIME_BIN_COUNT):
        lower, upper = index / TIME_BIN_COUNT, (index + 1) / TIME_BIN_COUNT
        points.append({"label": f"bin_{index:02d}_center", "kind": "bin_center",
                      "index": index, "interval": [lower, upper], "t": (lower + upper) / 2})
    points.append({"label": "endpoint_t1", "kind": "endpoint", "t": 1.0})
    return points


def _diagnose_flow(model, cache, ids, seed, chunk_size, device):
    points = []
    for point in _flow_time_points():
        errors = []
        t_value = point["t"]
        for chunk in _chunks(ids, chunk_size):
            x = cache.batch(chunk).to(device=device, dtype=torch.float32)
            noise = noise_for_ids(chunk, seed, device=device)
            t = torch.full((len(chunk),), t_value, dtype=torch.float32, device=device)
            xt = (1 - t[:, None, None, None]) * x + t[:, None, None, None] * noise
            target = noise - x
            prediction = model(xt, t)
            if prediction.shape != target.shape:
                raise ValueError("Flow velocity prediction shape differs from its target")
            _finite_tensor(prediction, "Flow velocity prediction")
            errors.append((prediction.float() - target).square().flatten(1).mean(1).detach().cpu())
        points.append({**point, "count": len(ids), "mean_unweighted_velocity_mse": _mean(torch.cat(errors))})
    return {
        "kind": "flow_unweighted_velocity_profile",
        "examples_per_t": len(ids),
        "unweighted": True,
        "time_bin_count": TIME_BIN_COUNT,
        "points": points,
    }


def diagnose_model(model, cfg, cache, *, seed=DIAGNOSTIC_SEED, count=DEFAULT_COUNT,
                   chunk_size=DEFAULT_CHUNK_SIZE, ids=None):
    """Profile a model on fixed held-out normalized latents without training state changes."""
    _validate_seed_count(seed, count, chunk_size)
    selected_ids = select_validation_ids(cache, seed, count) if ids is None else np.asarray(ids, dtype=np.int64)
    if (selected_ids.ndim != 1 or len(selected_ids) != count
            or len(np.unique(selected_ids)) != count
            or not np.isin(selected_ids, np.asarray(cache.val_ids)).all()):
        raise ValueError("Diagnostic IDs must be a unique subset of the cache validation IDs")
    if np.any((selected_ids < 0) | (selected_ids >= 60_000)):
        raise ValueError("Diagnostic IDs must be in the training population")

    family = cfg["model"]["name"]
    device = _model_device(model, cache)
    with _evaluation_context(model, device):
        if family == "vae":
            metrics = _diagnose_vae(model, cfg, cache, selected_ids, chunk_size, device)
        elif family == "diffusion":
            metrics = _diagnose_diffusion(model, cfg, cache, selected_ids, seed, chunk_size, device)
        elif family == "flow":
            metrics = _diagnose_flow(model, cache, selected_ids, seed, chunk_size, device)
        else:
            raise ValueError(f"Unknown model family for diagnostics: {family}")
    return {
        "seed": seed,
        "count": count,
        "chunk_size": chunk_size,
        "validation_ids": selected_ids.tolist(),
        "validation_ids_sha256": _hash_json(selected_ids.tolist()),
        "noise_seed_rule": "CPU Generator(seed + FFHQ ID), one standard-normal [16,16,16] tensor per ID",
        "metrics": metrics,
    }


def _verify_checkpoint_and_cache(payload, cache, cfg, checkpoint):
    if payload.get("cache_version") != CACHE_VERSION:
        raise ValueError("Unsupported checkpoint cache version")
    if payload.get("cache_fingerprint") != cache.fingerprint:
        raise ValueError("Development cache fingerprint differs from checkpoint")
    identity = ae_identity(cfg["ae"])
    if payload.get("ae_identity") != identity or cache.meta.get("ae_identity") != identity:
        raise ValueError("Pinned FLUX AE identity differs from checkpoint or cache")
    if payload.get("ffhq_training_sha256") != cache.meta.get("ffhq_training_sha256"):
        raise ValueError("FFHQ training image fingerprint differs from checkpoint and cache")
    if (cfg["data"]["validation_count"] != cache.meta.get("validation_count")
            or cfg["data"]["split_seed"] != cache.meta.get("split_seed")
            or cache.meta.get("validation_count") != 2000
            or len(cache.val_ids) != 2000
            or len(cache.train_ids) != 58_000):
        raise ValueError("Diagnostics require the verified 58k/2k internal development split")
    if payload.get("train_count") != len(cache.train_ids):
        raise ValueError("Checkpoint training count differs from the verified cache")
    saved_normalizer = payload.get("normalizer")
    if not isinstance(saved_normalizer, dict):
        raise ValueError("Checkpoint has no saved latent normalizer")
    for key in ("mean", "std"):
        if key not in saved_normalizer or key not in cache.stats:
            raise ValueError("Checkpoint and cache must record mean and std")
        saved = torch.as_tensor(saved_normalizer[key], dtype=torch.float32, device="cpu")
        current = torch.as_tensor(cache.stats[key], dtype=torch.float32, device="cpu")
        if not torch.equal(saved, current):
            raise ValueError(f"Checkpoint normalization {key} differs from the verified cache")
    if not isinstance(payload.get("run_id"), str) or not payload["run_id"]:
        raise ValueError("Checkpoint has no run identity")
    if type(payload.get("step")) is not int or payload["step"] < 1:
        raise ValueError("Checkpoint has an invalid training step")
    if Path(checkpoint).is_symlink() or not Path(checkpoint).is_file():
        raise ValueError("Checkpoint must be a regular file")


def _load_ema_state(payload, cfg):
    if cfg["sampling"].get("weights") != "ema":
        raise ValueError("Experiment diagnostics require sampling.weights=ema")
    selected = payload.get("selected_weights")
    if selected is not None:
        if selected != "ema":
            raise ValueError("Checkpoint records a non-EMA inference profile")
        state = payload.get("model")
        source = "inference_checkpoint_selected_ema"
    else:
        state = payload.get("ema")
        source = "training_checkpoint_ema_state"
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint does not contain a verified EMA state")
    return state, source


def _resolve_dev_output(path, root, model_name, run_name, checkpoint_sha256):
    root = Path(root).resolve()
    artifacts_root = root / "artifacts"
    dev_path = artifacts_root / "dev"
    if artifacts_root.is_symlink() or dev_path.is_symlink():
        raise ValueError("Diagnostic output cannot use an artifacts/dev symlink")
    dev_root = dev_path.resolve()
    if not dev_root.is_relative_to(root):
        raise ValueError("Resolved artifacts/dev directory escapes the repository")
    if path is None:
        output = dev_root / "diagnostics" / model_name / run_name / f"{checkpoint_sha256}.json"
    else:
        output = Path(path)
        if not output.is_absolute():
            output = root / output
    resolved = output.resolve()
    if not resolved.is_relative_to(dev_root):
        raise ValueError(f"Diagnostic output must remain under {dev_root}")
    if output.is_symlink() or resolved.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic output: {resolved}")
    return resolved


def _write_unique_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def diagnose_checkpoint(checkpoint, *, cache_dir=None, device=None, seed=DIAGNOSTIC_SEED,
                        count=DEFAULT_COUNT, chunk_size=DEFAULT_CHUNK_SIZE, out=None,
                        root=None):
    """Verify a completed dev checkpoint/cache, profile EMA weights, and publish one JSON file."""
    _validate_seed_count(seed, count, chunk_size)
    checkpoint = Path(checkpoint)
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint must be a regular file: {checkpoint}")
    checkpoint = checkpoint.resolve()
    with checkpoint.open("rb") as stream:
        payload = torch.load(stream, map_location="cpu", weights_only=False)
        digest = hashlib.sha256()
        stream.seek(0)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        checkpoint_sha256 = digest.hexdigest()
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("Checkpoint must contain a resolved config and model provenance")
    cfg = payload["config"]
    validate_config(cfg, "dev_plan")
    model_name = cfg["model"]["name"]
    run_name = cfg["run_name"]
    config_sha256 = _hash_json(cfg)
    output_path = _resolve_dev_output(out, root or Path.cwd(), model_name, run_name, checkpoint_sha256)
    device_name = device or cfg["device"]
    requested_device = torch.device(device_name)
    physical_environment = None
    if requested_device.type == "cuda":
        if requested_device.index not in (None, 0):
            raise ValueError("Experiment diagnostics require the single visible GPU (cuda:0)")
        from .experiments import experiment_environment

        physical_environment = experiment_environment()
        device_name = "cuda:0"
    selected_device = get_device(device_name)
    cfg = {**cfg, "device": str(selected_device)}

    cache_path = cache_dir if cache_dir is not None else cfg["data"]["cache_dir"]
    cache = CachedLatents(cache_path, selected_device)
    _verify_checkpoint_and_cache(payload, cache, cfg, checkpoint)
    ema_state, weight_source = _load_ema_state(payload, cfg)

    # Model constructors initialize parameters, so preserve the caller's RNG around loading.
    cuda_devices = [selected_device.index] if selected_device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        model = build_model(cfg)
        model.load_state_dict(ema_state, strict=True)
    model.to(selected_device).eval()
    audit = validate_config(cfg, "dev_plan")
    if payload.get("parameters") != audit["parameters"]:
        raise ValueError("Checkpoint parameter count differs from the validated architecture")

    profile = diagnose_model(model, cfg, cache, seed=seed, count=count,
                             chunk_size=chunk_size)
    cache_manifest_path = Path(cache_path) / "manifest.json"
    cache_manifest_sha256 = sha256(cache_manifest_path)
    record = {
        "schema_version": 1,
        "status": "complete",
        "purpose": "dev_model_diagnostics",
        "model": model_name,
        "run_name": run_name,
        "run_id": payload["run_id"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_step": payload["step"],
        "parameters": audit["parameters"],
        "evaluation_device": str(selected_device),
        "weights": {
            "selected": "ema",
            "config_sampling_weights": cfg["sampling"]["weights"],
            "payload_source": weight_source,
        },
        "config_sha256": config_sha256,
        "cache_path": str(Path(cache_path).resolve()),
        "cache_fingerprint": cache.fingerprint,
        "cache_manifest_sha256": cache_manifest_sha256,
        "ffhq_training_sha256": cache.meta["ffhq_training_sha256"],
        "ae_identity": cache.meta["ae_identity"],
        "train_count": len(cache.train_ids),
        "validation_count": len(cache.val_ids),
        "environment": environment(selected_device),
        "physical_environment": physical_environment,
        "profile": profile,
    }
    _write_unique_json(output_path, record)
    return record, output_path
