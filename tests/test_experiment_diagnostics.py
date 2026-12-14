import hashlib
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.autoencoder import ae_identity
from src.config import audit_model, load_config
from src.data import CACHE_VERSION
from src.experiment_diagnostics import (
    DIAGNOSTIC_SEED,
    SNR_LOG10_EDGES,
    _snr_bins,
    _time_bins,
    diagnose_checkpoint,
    diagnose_model,
    noise_for_ids,
    select_validation_ids,
)


ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return load_config(ROOT / f"configs/{name}.yaml")


class ArrayCache:
    def __init__(self, values):
        self.val_ids = np.asarray(sorted(values), dtype=np.int64)
        self.device = torch.device("cpu")
        self.values = {int(index): float(value) for index, value in values.items()}

    def batch(self, ids):
        values = [self.values[int(index)] for index in ids]
        return torch.tensor(values, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 16, 16, 16).clone()


class PosteriorVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def encode(self, x):
        value = x[:, 0, 0, 0] * self.scale
        mu = torch.stack((value, torch.zeros_like(value)), dim=1).view(-1, 2, 1, 1)
        return mu, torch.zeros_like(mu)


class ZeroPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x, time):
        return torch.zeros_like(x) + self.offset * 0


def _rng_snapshot():
    numpy_state = np.random.get_state()
    return torch.get_rng_state().clone(), random.getstate(), (
        numpy_state[0], numpy_state[1].copy(), numpy_state[2], numpy_state[3], numpy_state[4]
    )


def _assert_rng_snapshot(snapshot):
    torch_state, python_state, numpy_state = snapshot
    current_numpy = np.random.get_state()
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    assert current_numpy[0] == numpy_state[0]
    assert np.array_equal(current_numpy[1], numpy_state[1])
    assert current_numpy[2:] == numpy_state[2:]


def test_validation_ids_and_noise_are_fixed_per_seed_and_image_id():
    cache = SimpleNamespace(val_ids=np.asarray([20, 5, 17, 9, 2], dtype=np.int64))
    snapshot = _rng_snapshot()
    ids = select_validation_ids(cache, seed=71, count=4)
    assert np.array_equal(ids, select_validation_ids(cache, seed=71, count=4))
    assert set(ids.tolist()) <= set(cache.val_ids.tolist())
    assert not np.array_equal(ids, select_validation_ids(cache, seed=72, count=4))

    noise = noise_for_ids(ids, seed=71)
    assert torch.equal(noise, noise_for_ids(ids, seed=71))
    assert not torch.equal(noise, noise_for_ids(ids, seed=72))
    reordered = noise_for_ids(ids[::-1].copy(), seed=71)
    assert torch.equal(noise, reordered.flip(0))
    _assert_rng_snapshot(snapshot)


def test_vae_diagnostic_reports_posterior_moments_kl_and_active_units():
    cache = ArrayCache({10: -1.0, 11: 0.0, 12: 1.0})
    model = PosteriorVAE().train()
    before_state = {key: value.clone() for key, value in model.state_dict().items()}
    snapshot = _rng_snapshot()

    report = diagnose_model(model, {"model": {"name": "vae"}}, cache,
                            seed=3, count=3, chunk_size=2, ids=[10, 11, 12])

    metrics = report["metrics"]
    assert metrics["kind"] == "vae_posterior_profile"
    assert metrics["latent_shape_per_example"] == [2, 1, 1]
    assert metrics["posterior_mean_per_dimension"] == pytest.approx([0.0, 0.0])
    assert metrics["posterior_variance_per_dimension"] == pytest.approx([1.0, 1.0])
    assert metrics["mu_variance_across_examples_per_dimension"] == pytest.approx([2 / 3, 0.0])
    assert metrics["aggregate_variance_per_dimension"] == pytest.approx([5 / 3, 1.0])
    assert metrics["kl_per_dimension"] == pytest.approx([1 / 3, 0.0])
    assert metrics["active_unit_threshold"] == 0.01
    assert metrics["active_units"] == 1
    assert metrics["total_units"] == 2
    assert report["validation_ids"] == [10, 11, 12]
    assert model.training
    assert all(torch.equal(before_state[key], value) for key, value in model.state_dict().items())
    _assert_rng_snapshot(snapshot)


def test_diffusion_reports_unweighted_time_and_snr_bins_with_exact_counts():
    cache = ArrayCache({index: 0.0 for index in range(40)})
    cfg = {"model": {"name": "diffusion"},
           "diffusion": {"timesteps": 1000, "schedule": "linear", "cosine_s": 0.008}}
    model = ZeroPredictor().train()
    before_state = {key: value.clone() for key, value in model.state_dict().items()}
    snapshot = _rng_snapshot()

    report = diagnose_model(model, cfg, cache, seed=19, count=40, chunk_size=7)
    metrics = report["metrics"]
    assert metrics["kind"] == "diffusion_unweighted_epsilon_profile"
    assert metrics["unweighted"] is True
    assert metrics["examples"] == 40
    assert len(metrics["time_bins"]) == 10
    assert sum(item["count"] for item in metrics["time_bins"]) == 40
    assert all(item["count"] == 4 for item in metrics["time_bins"])
    assert metrics["time_bins"][0]["timestep_range"] == [0, 100]
    assert metrics["time_bins"][-1]["timestep_range"] == [900, 1000]
    assert metrics["snr_log10_edges"] == list(SNR_LOG10_EDGES)
    assert sum(item["count"] for item in metrics["snr_bins"]) == 40
    assert all(item["mean_unweighted_epsilon_mse"] is None or
               item["mean_unweighted_epsilon_mse"] >= 0 for item in metrics["snr_bins"])
    assert len(metrics["timestep_sha256"]) == 64
    assert model.training
    assert all(torch.equal(before_state[key], value) for key, value in model.state_dict().items())
    _assert_rng_snapshot(snapshot)


def test_fixed_time_and_snr_bin_membership_uses_documented_boundaries():
    timesteps = torch.tensor([0, 99, 100, 999])
    errors = torch.tensor([1.0, 2.0, 3.0, 4.0])
    bins = _time_bins(timesteps, errors, total_timesteps=1000)
    assert [item["count"] for item in bins] == [2, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    assert bins[0]["mean_unweighted_epsilon_mse"] == pytest.approx(1.5)
    assert bins[1]["mean_unweighted_epsilon_mse"] == pytest.approx(3.0)

    log10_snr = torch.tensor([-7.0, -6.0, -5.0, 0.0, 7.0])
    snr_errors = torch.arange(1, 6, dtype=torch.float32)
    snr_bins = _snr_bins(log10_snr, snr_errors)
    assert [item["count"] for item in snr_bins] == [1, 2, 0, 0, 1, 0, 0, 1]
    assert snr_bins[0]["label"] == "(-inf,-6)"
    assert snr_bins[1]["label"] == "[-6,-4)"
    assert snr_bins[-1]["label"] == "[6,+inf)"


def test_flow_profiles_fixed_uniform_bin_centers_and_separate_endpoints():
    cache = ArrayCache({0: -0.5, 1: 0.25, 2: 1.0})
    model = ZeroPredictor().train()
    snapshot = _rng_snapshot()
    report = diagnose_model(model, {"model": {"name": "flow"}}, cache,
                            seed=44, count=3, chunk_size=2)
    metrics = report["metrics"]
    points = metrics["points"]
    assert metrics["kind"] == "flow_unweighted_velocity_profile"
    assert metrics["unweighted"] is True
    assert metrics["examples_per_t"] == 3
    assert len(points) == 12
    assert points[0] == {"label": "endpoint_t0", "kind": "endpoint", "t": 0.0,
                         "count": 3, "mean_unweighted_velocity_mse": points[0]["mean_unweighted_velocity_mse"]}
    assert points[-1]["label"] == "endpoint_t1"
    assert [point["t"] for point in points[1:-1]] == pytest.approx([i / 10 + 0.05 for i in range(10)])
    assert all(point["count"] == 3 for point in points)
    # The straight-path velocity target does not depend on t.
    means = [point["mean_unweighted_velocity_mse"] for point in points]
    assert means == pytest.approx([means[0]] * len(means))
    assert model.training
    _assert_rng_snapshot(snapshot)


def test_diagnostic_metrics_are_chunk_invariant_and_deterministic():
    values = {index: (index - 3) / 10 for index in range(6)}
    cache = ArrayCache(values)
    cfg = {"model": {"name": "flow"}}
    model = ZeroPredictor().eval()
    first = diagnose_model(model, cfg, cache, seed=88, count=6, chunk_size=1)
    second = diagnose_model(model, cfg, cache, seed=88, count=6, chunk_size=4)
    assert first["validation_ids"] == second["validation_ids"]
    assert first["validation_ids_sha256"] == second["validation_ids_sha256"]
    for left, right in zip(first["metrics"]["points"], second["metrics"]["points"]):
        assert left["mean_unweighted_velocity_mse"] == pytest.approx(right["mean_unweighted_velocity_mse"])


def _verified_checkpoint_fixture(tmp_path, monkeypatch, *, corrupt=None):
    from src import experiment_diagnostics as diagnostics

    cfg = config("dev_vae")
    identity = ae_identity(cfg["ae"])
    manifest = tmp_path / "cache" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"synthetic_fixture":true}', encoding="utf-8")
    fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
    stats = {"mean": torch.zeros(16), "std": torch.ones(16),
             "train_count": 58_000, "elements_per_channel": 58_000 * 256}
    cache = SimpleNamespace(
        fingerprint=fingerprint,
        meta={"validation_count": 2000, "split_seed": 271828,
              "ae_identity": identity, "ffhq_training_sha256": "b" * 64},
        train_ids=range(58_000),
        val_ids=np.arange(2000, dtype=np.int64),
        stats=stats,
        device=torch.device("cpu"),
        batch=lambda ids: torch.zeros(len(ids), 16, 16, 16),
    )
    model = PosteriorVAE()
    payload = {
        "cache_version": CACHE_VERSION,
        "config": cfg,
        "cache_fingerprint": fingerprint,
        "ae_identity": identity,
        "ffhq_training_sha256": "b" * 64,
        "normalizer": {"mean": stats["mean"], "std": stats["std"]},
        "train_count": 58_000,
        "run_id": "synthetic-dev-run",
        "step": 10,
        "parameters": audit_model(cfg),
        "selected_weights": "ema",
        "model": model.state_dict(),
    }
    if corrupt == "cache_fingerprint":
        payload["cache_fingerprint"] = "c" * 64
    elif corrupt == "raw_weights":
        payload["selected_weights"] = "raw"
    elif corrupt == "normalizer":
        payload["normalizer"]["std"] = torch.full((16,), 2.0)
    checkpoint = tmp_path / f"{corrupt or 'valid'}.pt"
    torch.save(payload, checkpoint)
    monkeypatch.setattr(diagnostics, "CachedLatents", lambda *_: cache)
    monkeypatch.setattr(diagnostics, "build_model", lambda *_: PosteriorVAE())
    return checkpoint, tmp_path, manifest.parent


def test_checkpoint_diagnostics_verify_dev_ema_and_cache_provenance(tmp_path, monkeypatch):
    checkpoint, root, cache_dir = _verified_checkpoint_fixture(tmp_path, monkeypatch)
    record, output = diagnose_checkpoint(checkpoint, cache_dir=cache_dir, device="cpu", seed=5, count=3,
                                        chunk_size=2, root=root)
    assert output.is_file()
    assert output.is_relative_to(root / "artifacts" / "dev")
    assert record["purpose"] == "dev_model_diagnostics"
    assert record["weights"] == {
        "selected": "ema",
        "config_sampling_weights": "ema",
        "payload_source": "inference_checkpoint_selected_ema",
    }
    assert record["cache_fingerprint"] == record["cache_manifest_sha256"]
    assert record["train_count"] == 58_000
    assert record["validation_count"] == 2000
    assert record["profile"]["count"] == 3
    with pytest.raises(FileExistsError):
        diagnose_checkpoint(checkpoint, cache_dir=cache_dir, device="cpu", seed=5, count=3,
                            chunk_size=2, root=root)


@pytest.mark.parametrize("corrupt", ["cache_fingerprint", "raw_weights", "normalizer"])
def test_checkpoint_diagnostics_reject_wrong_provenance_or_weight_profile(tmp_path, monkeypatch, corrupt):
    checkpoint, root, cache_dir = _verified_checkpoint_fixture(tmp_path, monkeypatch, corrupt=corrupt)
    with pytest.raises(ValueError):
        diagnose_checkpoint(checkpoint, cache_dir=cache_dir, device="cpu", seed=5, count=3,
                            chunk_size=2, root=root, out="artifacts/dev/rejected.json")


def test_diagnostic_cli_path_rejects_nonzero_gpu(tmp_path, monkeypatch):
    checkpoint, root, cache_dir = _verified_checkpoint_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="single visible GPU"):
        diagnose_checkpoint(checkpoint, cache_dir=cache_dir, device="cuda:1", seed=5, count=3,
                            chunk_size=2, root=root, out="artifacts/dev/rejected.json")


def test_cuda_diagnostic_checks_physical_gpu_mask_before_device_or_cache(monkeypatch, tmp_path):
    from src import experiment_diagnostics as diagnostics
    from src import experiments

    checkpoint, root, cache_dir = _verified_checkpoint_fixture(tmp_path, monkeypatch)

    def reject_mask():
        raise ValueError("physical GPU mask mismatch")

    monkeypatch.setattr(experiments, "experiment_environment", reject_mask)
    monkeypatch.setattr(diagnostics, "get_device", lambda *_: pytest.fail("device initialized before mask check"))
    monkeypatch.setattr(diagnostics, "CachedLatents", lambda *_: pytest.fail("cache loaded before mask check"))
    with pytest.raises(ValueError, match="mask mismatch"):
        diagnose_checkpoint(checkpoint, cache_dir=cache_dir, device="cuda:0", seed=5, count=3,
                            chunk_size=2, root=root, out="artifacts/dev/rejected.json")


def test_diagnostic_output_cannot_escape_dev_or_replace_another_receipt(tmp_path):
    root = tmp_path.resolve()
    out = root / "artifacts" / "dev" / "profile.json"
    out.parent.mkdir(parents=True)
    out.write_text("{}", encoding="utf-8")
    from src.experiment_diagnostics import _resolve_dev_output

    with pytest.raises(ValueError, match="under"):
        _resolve_dev_output(root / "submissions" / "profile.json", root, "vae", "run", "a" * 64)
    with pytest.raises(FileExistsError, match="overwrite"):
        _resolve_dev_output(out, root, "vae", "run", "a" * 64)


def test_diagnostic_output_rejects_artifacts_dev_symlink_escape(tmp_path):
    from src.experiment_diagnostics import _resolve_dev_output

    root = tmp_path.resolve()
    artifacts = root / "artifacts"
    artifacts.mkdir()
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (artifacts / "dev").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        _resolve_dev_output(None, root, "vae", "run", "a" * 64)
