from copy import deepcopy
from pathlib import Path

import pytest

from src.config import audit_model, build_model, load_config, validate_config
from src.sampling import ddim_indices, expected_nfe, validate_sampling


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def test_historical_spatial_8_vae_preserves_shape_and_call_budget():
    import torch

    cfg = load_config(CONFIGS / 'experiments/historical/spatial8_vae.yaml', stage='final_preflight')
    assert validate_config(cfg, 'final_preflight') == {'parameters': 46_901_840, 'nfe': 1}
    with torch.device('meta'):
        model = build_model(cfg)
        reconstruction, mu, logvar = model(torch.empty(2, 16, 16, 16))
    assert reconstruction.shape == (2, 16, 16, 16)
    assert mu.shape == logvar.shape == (2, 32, 8, 8)


def test_canonical_submission_presets_respect_caps_and_call_budgets():
    expected = {
        'vae': {'parameters': 45_495_688, 'nfe': 1},
        'diffusion': {'parameters': 77_555_252, 'nfe': 50},
        'flow': {'parameters': 48_845_016, 'nfe': 50},
    }
    for family, want in expected.items():
        cfg = load_config(CONFIGS / f'submission/{family}.yaml', stage='final_preflight')
        assert validate_config(cfg, 'final_preflight') == want


def config(name, *, stage=None, overrides=()):
    return load_config(CONFIGS / name, overrides=overrides, stage=stage)


def set_path(cfg, path, value):
    section, key = path.split(".", 1)
    cfg[section][key] = value
    return cfg


def test_cache_base_and_existing_presets_keep_their_resolved_defaults():
    base = config("base.yaml", stage="cache")
    assert validate_config(base, "cache") == {}
    assert base["data"]["validation_count"] == 0
    assert base["data"]["split_seed"] == 271828

    expected = {
        "vae": (46_901_840, 1),
        "diffusion": (64_110_416, 50),
        "flow": (48_248_384, 50),
    }
    for name, (parameters, nfe) in expected.items():
        cfg = config(f"{name}.yaml", stage="train")
        audit = validate_config(cfg, "train")
        assert audit == {"parameters": parameters, "nfe": nfe}
        assert audit_model(cfg) == parameters
        assert expected_nfe(cfg) == validate_sampling(cfg) == nfe
        assert cfg["ae"]["model_id"] == "diffusers/FLUX.1-vae"
        assert cfg["ae"]["revision"] == "c7628b9ba6c70ff093547d67f5ea12f52ed8ae10"
        assert cfg["ae"]["posterior"] == "mode"

    dev = config("dev_vae.yaml", stage="dev_plan")
    assert dev["training"]["steps"] == 20_000
    assert dev["training"]["keep_every"] == 25_000
    assert dev["sampling"]["spacing"] == "leading"
    assert dev["sampling"]["seed"] == 314159
    assert dev["sampling"]["qualitative_seed"] == 271828


def test_stage_guards_allow_manual_dev_but_pin_plan_and_final_splits():
    # Manual CLI training can use a small internal validation split.
    manual = config("dev_flow.yaml", stage="train")
    manual["data"]["validation_count"] = 8
    validate_config(manual, "train")

    dev = config("dev_vae.yaml")
    validate_config(dev, "dev_plan")
    for field, bad_value in (("data.validation_count", 1999), ("data.split_seed", 17)):
        candidate = set_path(deepcopy(dev), field, bad_value)
        with pytest.raises(ValueError):
            validate_config(candidate, "dev_plan")

    final = config("vae.yaml", stage="final_preflight")
    assert final["data"]["validation_count"] == 0
    overlapping = set_path(deepcopy(final), "sampling.qualitative_seed", 314159)
    with pytest.raises(ValueError, match="overlap"):
        validate_config(overlapping, "final_preflight")
    wrong_split = set_path(deepcopy(final), "data.validation_count", 2000)
    with pytest.raises(ValueError, match="full-60k"):
        validate_config(wrong_split, "final_preflight")


def test_unique_strict_yaml_unknown_overrides_and_extends_cycles(tmp_path):
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text("seed: 1\nseed: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_config(duplicate)

    unknown = tmp_path / "unknown.yaml"
    unknown.write_text("extends: base.yaml\ntraining:\n  typo: 1\n", encoding="utf-8")
    (tmp_path / "base.yaml").write_text((CONFIGS / "base.yaml").read_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration field"):
        load_config(unknown)

    with pytest.raises(KeyError, match="Unknown option"):
        config("vae.yaml", overrides=["training.typo=1"])

    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    first.write_text("extends: second.yaml\n", encoding="utf-8")
    second.write_text("extends: first.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_config(first)


def test_inactive_inherited_flow_controls_are_allowed_but_cli_changes_are_rejected():
    uniform = config("ablations/flow_uniform.yaml", stage="train")
    assert uniform["flow"]["time_distribution"] == "uniform"
    assert uniform["flow"]["logit_mean"] == 0.0
    assert uniform["flow"]["logit_std"] == 1.0

    with pytest.raises(ValueError, match="Inactive flow logit"):
        config("ablations/flow_uniform.yaml", overrides=["flow.logit_std=1.5"])


@pytest.mark.parametrize("gamma", [None, 5.0])
def test_diffusion_gamma_nullable_and_positive_values_pass(gamma):
    cfg = config("diffusion.yaml")
    cfg["diffusion"]["min_snr_gamma"] = gamma
    validate_config(cfg, "train")


@pytest.mark.parametrize("gamma", [0, -1, float("nan"), float("inf"), True])
def test_diffusion_gamma_rejects_nonpositive_nonfinite_and_bool(gamma):
    cfg = set_path(config("diffusion.yaml"), "diffusion.min_snr_gamma", gamma)
    with pytest.raises(ValueError):
        validate_config(cfg, "train")


@pytest.mark.parametrize("std", [0, -1, float("nan"), float("inf"), True])
def test_flow_logit_std_rejects_nonpositive_nonfinite_and_bool(std):
    cfg = set_path(config("flow.yaml"), "flow.logit_std", std)
    with pytest.raises(ValueError):
        validate_config(cfg, "train")


@pytest.mark.parametrize("lr", [float("nan"), float("inf"), True, 0, -0.1])
def test_training_real_fields_reject_nonfinite_bool_and_out_of_range(lr):
    cfg = set_path(config("flow.yaml"), "training.lr", lr)
    with pytest.raises(ValueError):
        validate_config(cfg, "train")


def test_diffusion_sampling_grids_validate_before_any_model_or_gpu_work():
    cfg = config("diffusion.yaml", stage="sample")
    for steps in (25, 50):
        candidate = deepcopy(cfg)
        candidate["sampling"]["steps"] = steps
        assert validate_sampling(candidate) == steps
        assert ddim_indices(1000, steps, "leading", "cpu").numel() == steps

    one_step = deepcopy(cfg)
    one_step["sampling"]["steps"] = 1
    with pytest.raises(ValueError):
        validate_config(one_step, "sample")

    too_many = deepcopy(cfg)
    too_many["sampling"]["steps"] = 51
    with pytest.raises(ValueError):
        validate_config(too_many, "sample")

    too_few_train_steps = deepcopy(cfg)
    too_few_train_steps["diffusion"]["timesteps"] = 24
    too_few_train_steps["sampling"]["steps"] = 25
    with pytest.raises(ValueError, match="inference than training timesteps"):
        validate_config(too_few_train_steps, "sample")


@pytest.mark.parametrize("steps", [25, 50])
def test_dpmpp_uses_the_pinned_scheduler_grid_on_cpu(steps):
    pytest.importorskip("diffusers")
    cfg = config("diffusion.yaml")
    cfg["sampling"].update(sampler="dpmpp2m", steps=steps, spacing="linspace")
    assert validate_sampling(cfg) == steps


def test_heun_over_budget_is_rejected_before_gpu_work():
    cfg = config("flow.yaml", stage="sample")
    cfg["sampling"].update(sampler="heun", steps=26)
    with pytest.raises(ValueError, match="NFE"):
        validate_config(cfg, "sample")


@pytest.mark.parametrize(
    "name,updates",
    [
        ("vae", {"channels": [128, 256]}),
        ("vae", {"heads": 7}),
        ("diffusion", {"channels": [128, 256, 390], "attention_resolutions": [4], "heads": 16}),
        ("flow", {"patch_size": 3}),
    ],
)
def test_invalid_model_shapes_heads_and_patch_are_rejected(name, updates):
    cfg = config(f"{name}.yaml")
    cfg["model"].update(updates)
    with pytest.raises(ValueError):
        validate_config(cfg, "train")


def test_singleton_groupnorm_unet_and_parameter_cap_are_rejected_on_meta():
    diffusion = config("diffusion.yaml")
    diffusion["model"].update(channels=[128, 256, 384, 512, 16], attention_resolutions=[1])
    with pytest.raises(ValueError, match="Singleton"):
        validate_config(diffusion, "train")

    flow = config("flow.yaml")
    flow["model"]["depth"] = 30
    with pytest.raises(ValueError, match="exceeds"):
        audit_model(flow)


@pytest.mark.parametrize(
    "path,value",
    [
        ("ae.model_id", "some/other-vae"),
        ("ae.revision", "deadbeef"),
        ("ae.posterior", "sample"),
    ],
)
def test_fixed_autoencoder_identity_is_rejected_if_changed(path, value):
    cfg = set_path(config("vae.yaml"), path, value)
    with pytest.raises(ValueError):
        validate_config(cfg, "final_preflight")
