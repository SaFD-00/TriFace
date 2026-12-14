import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter

from scripts import build_submission
from src.autoencoder import ae_identity
from src.evaluation import (
    FINAL_FID_STATUS,
    FINAL_REFERENCE,
    final_reference_record_sha256,
    image_set_manifest_path,
    validate_image_set,
)
from src.report_evidence import (
    PAIRED_EVIDENCE_PATH,
    PAIRED_EVIDENCE_PREFIX,
    REPORT_EVIDENCE_PREFIX,
    report_evidence_fingerprint,
)
from src.runtime import json_save, sha256, stream_sha256

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = "synthetic-final"
RUN_ID = "0123456789abcdef0123456789abcdef"
CACHE_FINGERPRINT = "a" * 64
EVALUATOR_SHA256 = "c" * 64
REFERENCE_STATS_SHA256 = "d" * 64
AE_IDENTITY = ae_identity({
    "model_id": "diffusers/FLUX.1-vae",
    "revision": "c7628b9ba6c70ff093547d67f5ea12f52ed8ae10",
})


def _synthetic_fid_receipt(model, fid_digest, checkpoint_digest,
                           evaluator_sha=EVALUATOR_SHA256, stats_sha=REFERENCE_STATS_SHA256):
    reference = {
        **FINAL_REFERENCE,
        "reference_images_sha256": "e" * 64,
        "reference_stats_sha256": stats_sha,
        "clean_fid_version": "0.1.35",
    }
    return {
        "status": FINAL_FID_STATUS,
        "purpose": "fid",
        "model": model,
        "generated_count": 10_000,
        "fid": 123.456,  # Synthetic fixture value; this is not an evaluation result.
        "mode": FINAL_REFERENCE["mode"],
        "feature_network": FINAL_REFERENCE["feature_network"],
        "evaluator_sha256": evaluator_sha,
        "reference_stats_sha256": stats_sha,
        "reference": reference,
        "reference_record_sha256": final_reference_record_sha256(reference),
        "environment": {"versions": {"clean-fid": "0.1.35"}},
        "generation_manifest_sha256": fid_digest,
        "checkpoint_sha256": checkpoint_digest,
    }


def _write_pdf(path, page_count=4, keywords=None, subject=None):
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)
    if keywords is not None:
        writer.add_metadata({"/Keywords": keywords})
    if subject is not None:
        writer.add_metadata({"/Subject": subject})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        writer.write(stream)
    return path


def _sampling(model):
    if model == "vae":
        sampler, steps, spacing = "vae", 1, "leading"
    elif model == "diffusion":
        sampler, steps, spacing = "ddim", 50, "leading"
    else:
        sampler, steps, spacing = "heun", 25, "leading"
    return {
        "sampler": sampler,
        "steps": steps,
        "spacing": spacing,
        "weights": "ema",
        "batch_size": 16,
        "seed": 314159,
        "qualitative_seed": 271828,
    }


def _write_training_evidence(root, model, run_name, checkpoint_step, model_manifest,
                             qualitative_manifest, qualitative_manifest_digest,
                             run_id=RUN_ID, cache_fingerprint=CACHE_FINGERPRINT):
    root = Path(root)
    logdir = root / "submissions/logs" / model / run_name
    logdir.mkdir(parents=True, exist_ok=True)
    json_save({
        "config": {
            "run_name": run_name,
            "model": {"name": model},
            "data": {"validation_count": 0},
        },
        "run_id": run_id,
        "segments": [{
            "environment": {"device": "cpu", "gpu_capability": None},
            "git_commit": "synthetic-fixture",
            "git_dirty": True,
            "precision_used": "torch.float32",
            "configured_steps": checkpoint_step,
            "resume_from_step": None,
            "resume_from_sha256": None,
        }],
        "cache_fingerprint": cache_fingerprint,
        "ae_identity": AE_IDENTITY,
    }, logdir / "run.json")
    (logdir / "train.jsonl").write_text(
        '{"step": 1, "loss": 1.25}\n'
        f'{json.dumps({"step": checkpoint_step, "loss": 0.75})}\n',
        encoding="utf-8",
    )
    json_save({
        "run_id": run_id,
        "model": model,
        "status": "training_finished",
        "step": checkpoint_step,
    }, logdir / "summary.json")
    event_dir = logdir / "tensorboard"
    event_dir.mkdir()
    (event_dir / "events.out.tfevents.synthetic").write_bytes(b"synthetic TensorBoard event record")

    metrics = root / "submissions/metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    json_save(model_manifest, metrics / f"{model}_fid_{run_name}_generation.json")
    json_save(qualitative_manifest, metrics / f"{model}_qualitative_{run_name}_generation.json")

    diagnostic_dir = root / "submissions/diagnostics" / model / run_name
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_sizes = {
        "interpolation_8x10.png": (1280, 1024),
        "nearest_train_8_pairs.png": (256, 1024),
        "qualitative_20.png": (640, 512),
    }
    artifact_hashes = {}
    for name, size in diagnostic_sizes.items():
        image_path = diagnostic_dir / name
        Image.new("RGB", size, color=(17, 29, 41)).save(image_path, format="PNG")
        artifact_hashes[name] = sha256(image_path)
    json_save({
        "checkpoint_sha256": model_manifest["checkpoint_sha256"],
        "qualitative_manifest_sha256": qualitative_manifest_digest,
        "run_id": run_id,
        "cache_fingerprint": cache_fingerprint,
        "nfe": model_manifest["actual_nfe"],
        "sampler": qualitative_manifest["sampling"],
        "diagnostic_artifact_sha256": artifact_hashes,
    }, diagnostic_dir / "diagnostics.json")


def _write_evidence_fixture(root, model="vae", seed=314159, qual_seed=271828):
    """Write small synthetic receipts/logs for focused final-evidence tests."""
    root = Path(root)
    run_name = RUN_NAME
    checkpoint = root / "submissions/checkpoints" / model / run_name / "final.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(f"synthetic checkpoint for {model}".encode())
    checkpoint_digest = sha256(checkpoint)
    sampling = _sampling(model)
    expected_nfe = build_submission.expected_nfe({"model": {"name": model}, "sampling": sampling})

    manifests = {}
    for purpose, count, image_seed in (
        ("fid", 10_000, seed),
        ("qualitative", 20, qual_seed),
    ):
        output = root / "submissions" / purpose / model
        output.mkdir(parents=True, exist_ok=True)
        manifest = {
            "complete": True,
            "purpose": purpose,
            "model": model,
            "count": count,
            "seed": image_seed,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_digest,
            "sampling": sampling,
            "expected_nfe": expected_nfe,
            "actual_nfe": expected_nfe,
            "train_count": 60_000,
            "run_id": RUN_ID,
            "checkpoint_step": 2,
            "cache_fingerprint": CACHE_FINGERPRINT,
            "ae_identity": AE_IDENTITY,
            "image_sha256": {},
        }
        path = image_set_manifest_path(output)
        json_save(manifest, path)
        manifests[purpose] = (manifest, path, sha256(path))

    fid_manifest, fid_path, fid_digest = manifests["fid"]
    qualitative_manifest, qualitative_path, qualitative_digest = manifests["qualitative"]
    _write_training_evidence(
        root, model, run_name, 2, fid_manifest, qualitative_manifest, qualitative_digest,
        RUN_ID, CACHE_FINGERPRINT,
    )
    receipt_path = root / "submissions/metrics" / f"{model}_fid.json"
    json_save(_synthetic_fid_receipt(model, fid_digest, checkpoint_digest), receipt_path)
    result = {
        "model": model,
        "run_name": run_name,
        "checkpoint": checkpoint,
        "fid_files": [],
        "qualitative_files": [],
        "fid_manifest_path": fid_path,
        "qualitative_manifest_path": qualitative_path,
        "fid_manifest": fid_manifest,
        "qualitative_manifest": qualitative_manifest,
        "fid_manifest_sha256": fid_digest,
        "qualitative_manifest_sha256": qualitative_digest,
    }
    return result


def _copy_source_tree(root):
    root = Path(root)
    for relative in build_submission.SOURCE_ALLOWLIST:
        source = ROOT / relative
        assert source.is_file(), f"update the explicit source allowlist for {relative}"
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _hardlink_image_set(folder, count, template, purpose, model, seed, checkpoint,
                        sampling, expected_nfe, run_id, cache_fingerprint):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    image_hash = sha256(template)
    image_hashes = {}
    for index in range(count):
        name = f"{index:05d}.png"
        os.link(template, folder / name)
        image_hashes[name] = image_hash
    manifest = {
        "complete": True,
        "purpose": purpose,
        "model": model,
        "count": count,
        "seed": seed,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "sampling": sampling,
        "expected_nfe": expected_nfe,
        "actual_nfe": expected_nfe,
        "train_count": 60_000,
        "run_id": run_id,
        "checkpoint_step": 2,
        "cache_fingerprint": cache_fingerprint,
        "ae_identity": AE_IDENTITY,
        "environment": {"python": "synthetic fixture"},
        "output": str(folder.resolve()),
        "image_sha256": image_hashes,
    }
    manifest_path = image_set_manifest_path(folder)
    json_save(manifest, manifest_path)
    return manifest, manifest_path, sha256(manifest_path)


def _make_final_project(root):
    """Create a fully synthetic project tree for one production packaging pass."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    _copy_source_tree(root)
    report = _write_pdf(root / "submissions/report.pdf", 4)
    template = root / ".synthetic-image.png"
    Image.new("RGB", (128, 128), color=(23, 53, 89)).save(template, format="PNG")
    evaluator_sha = EVALUATOR_SHA256
    stats_sha = REFERENCE_STATS_SHA256
    outputs = []

    for index, model in enumerate(build_submission.MODELS):
        run_name = RUN_NAME
        run_id = f"{index + 1:032x}"
        cache_fingerprint = f"{index + 11:064x}"
        sampling = _sampling(model)
        expected_nfe = build_submission.expected_nfe({"model": {"name": model}, "sampling": sampling})
        checkpoint = root / "submissions/checkpoints" / model / run_name / "final.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"synthetic checkpoint {model}".encode())
        fid_manifest, fid_manifest_path, fid_manifest_digest = _hardlink_image_set(
            root / "submissions/fid" / model, 10_000, template, "fid", model, 314159,
            checkpoint, sampling, expected_nfe, run_id, cache_fingerprint,
        )
        qualitative_manifest, qualitative_manifest_path, qualitative_manifest_digest = _hardlink_image_set(
            root / "submissions/qualitative" / model, 20, template, "qualitative", model, 271828,
            checkpoint, sampling, expected_nfe, run_id, cache_fingerprint,
        )
        _write_training_evidence(
            root, model, run_name, 2, fid_manifest, qualitative_manifest, qualitative_manifest_digest,
            run_id, cache_fingerprint,
        )
        receipt = _synthetic_fid_receipt(
            model, fid_manifest_digest, sha256(checkpoint),
            evaluator_sha=evaluator_sha, stats_sha=stats_sha,
        )
        json_save(receipt, root / "submissions/metrics" / f"{model}_fid.json")
        outputs.append({
            "model": model,
            "run_name": run_name,
            "checkpoint": checkpoint,
            "fid_files": sorted((root / "submissions/fid" / model).glob("*.png")),
            "qualitative_files": sorted((root / "submissions/qualitative" / model).glob("*.png")),
            "fid_manifest_path": fid_manifest_path,
            "qualitative_manifest_path": qualitative_manifest_path,
            "fid_manifest": fid_manifest,
            "qualitative_manifest": qualitative_manifest,
            "fid_manifest_sha256": fid_manifest_digest,
            "qualitative_manifest_sha256": qualitative_manifest_digest,
        })
    return root, report, outputs, template


def _assert_zip_member_hashes(archive, expected):
    with zipfile.ZipFile(archive) as bundle:
        for member, expected_digest in expected.items():
            with bundle.open(member) as stream:
                assert stream_sha256(stream) == expected_digest


def _submission_evidence_digests(root, outputs):
    digests = {}
    for output in outputs:
        _, model_digests, _ = build_submission.run_evidence_items(root, output)
        digests.update(model_digests)
        model = output["model"]
        digests[f"manifests/{model}_fid.json"] = output["fid_manifest_sha256"]
        digests[f"manifests/{model}_qualitative.json"] = output["qualitative_manifest_sha256"]
    return digests


def test_code_archive_lists_every_tracked_runtime_file():
    tracked = subprocess.run(['git', 'ls-files', 'configs', 'scripts', 'src', 'tests'], cwd=ROOT,
                             capture_output=True, text=True)
    if tracked.returncode:
        pytest.skip('requires a Git checkout')
    assert set(tracked.stdout.split()) <= set(build_submission.SOURCE_ALLOWLIST)


def test_code_archive_uses_explicit_allowlist(tmp_path):
    for relative in build_submission.SOURCE_ALLOWLIST:
        source = ROOT / relative
        assert source.is_file(), f"update the explicit source allowlist for {relative}"
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    handout = tmp_path / ".claude/references/project_final.pdf"
    handout.parent.mkdir(parents=True)
    handout.write_bytes(b"private handout")
    unrelated = tmp_path / "docs/private_notes.md"
    unrelated.write_text("unrelated file")
    unrelated_code = tmp_path / "src/local_experiment.py"
    unrelated_code.write_text("print('not part of the source allowlist')")
    internal_instructions = tmp_path / "AGENTS.md"
    internal_instructions.write_text("internal checkout instructions")

    archive_path = tmp_path / "code.zip"
    build_submission.zip_files(archive_path, build_submission.source_archive_items(tmp_path))
    with zipfile.ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        assert members == set(build_submission.SOURCE_ALLOWLIST)
        assert ".claude/references/project_final.pdf" not in members
        assert "AGENTS.md" not in members
        assert "docs/private_notes.md" not in members
        assert "src/local_experiment.py" not in members


def test_build_archives_packages_exact_synthetic_final_sets_and_receipts(tmp_path):
    root, report, outputs, template = _make_final_project(tmp_path / "repo")
    # Exercise the production archive orchestration with real counts and metadata,
    # while avoiding model, AE, evaluator, or quality claims.
    paths = build_submission.build_archives("2026123456", report, root)

    assert set(paths) == {"code", "samples", "submit", "checkpoints", "fid"}
    expected_fid = {}
    expected_samples = {}
    expected_checkpoints = {}
    for output in outputs:
        model = output["model"]
        expected_fid.update((f"{model}/{name}", digest) for name, digest in
                            output["fid_manifest"]["image_sha256"].items())
        expected_samples.update((f"{model}/{name}", digest) for name, digest in
                                output["qualitative_manifest"]["image_sha256"].items())
        expected_checkpoints[f"{model}/final.pt"] = sha256(output["checkpoint"])
    _assert_zip_member_hashes(paths["fid"], expected_fid)
    _assert_zip_member_hashes(paths["checkpoints"], expected_checkpoints)
    _assert_zip_member_hashes(paths["samples"], expected_samples)

    with zipfile.ZipFile(paths["fid"]) as archive:
        assert len(archive.namelist()) == 30_000
    with zipfile.ZipFile(paths["samples"]) as archive:
        assert len(archive.namelist()) == 60
    with zipfile.ZipFile(paths["code"]) as archive:
        names = set(archive.namelist())
        assert ".claude/references/project_final.pdf" not in names
        for output in outputs:
            model = output["model"]
            run_name = output["run_name"]
            required = {
                f"submissions/logs/{model}/{run_name}/run.json",
                f"submissions/logs/{model}/{run_name}/train.jsonl",
                f"submissions/logs/{model}/{run_name}/summary.json",
                f"submissions/metrics/{model}_fid.json",
                f"submissions/diagnostics/{model}/{run_name}/diagnostics.json",
                f"submissions/diagnostics/{model}/{run_name}/interpolation_8x10.png",
                f"submissions/diagnostics/{model}/{run_name}/nearest_train_8_pairs.png",
                f"submissions/diagnostics/{model}/{run_name}/qualitative_20.png",
            }
            assert required <= names
            for name in required:
                assert archive.read(name) == (root / name).read_bytes()
    with zipfile.ZipFile(paths["submit"]) as archive:
        assert archive.namelist() == [
            "2026123456-project2-code.zip",
            "2026123456-project2-report.pdf",
            "2026123456-project2-samples.zip",
        ]
        assert archive.read("2026123456-project2-report.pdf") == report.read_bytes()
        assert archive.read("2026123456-project2-code.zip") == paths["code"].read_bytes()
        assert archive.read("2026123456-project2-samples.zip") == paths["samples"].read_bytes()
    assert template.is_file()


def test_build_archives_separates_source_evidence_and_fresh_package_roots(tmp_path):
    evidence_root, _, outputs, _ = _make_final_project(tmp_path / "evidence")
    source_root = tmp_path / "source"
    _copy_source_tree(source_root)
    (source_root / "README.md").write_text("current source root marker", encoding="utf-8")
    report_fingerprint = report_evidence_fingerprint(
        _submission_evidence_digests(evidence_root, outputs)
    )
    report = _write_pdf(
        evidence_root / "submissions/report-bound.pdf",
        keywords=REPORT_EVIDENCE_PREFIX + report_fingerprint,
    )
    package_dir = tmp_path / "fresh-packages"
    evidence_before = {
        evidence_root / "submissions/metrics/vae_fid.json": sha256(
            evidence_root / "submissions/metrics/vae_fid.json"
        ),
        evidence_root / "submissions/fid/vae.manifest.json": sha256(
            evidence_root / "submissions/fid/vae.manifest.json"
        ),
        outputs[0]["checkpoint"]: sha256(outputs[0]["checkpoint"]),
    }

    paths = build_submission.build_archives(
        "2026123456", report, source_root,
        evidence_root=evidence_root, package_dir=package_dir,
    )

    assert set(paths) == {"code", "samples", "submit", "checkpoints", "fid"}
    assert all(path.parent == package_dir for path in paths.values())
    with zipfile.ZipFile(paths["code"]) as archive:
        assert archive.read("README.md") == b"current source root marker"
        assert archive.read("submissions/metrics/vae_fid.json") == (
            evidence_root / "submissions/metrics/vae_fid.json"
        ).read_bytes()
        assert archive.read("manifests/vae_fid.json") == (
            evidence_root / "submissions/fid/vae.manifest.json"
        ).read_bytes()
    assert {path: sha256(path) for path in evidence_before} == evidence_before
    with zipfile.ZipFile(paths["submit"]) as archive:
        assert archive.read("2026123456-project2-report.pdf") == report.read_bytes()


def test_report_evidence_fingerprint_mismatch_fails_before_package_output(tmp_path):
    evidence_root, _, outputs, _ = _make_final_project(tmp_path / "evidence")
    source_root = tmp_path / "source"
    _copy_source_tree(source_root)
    report = _write_pdf(
        tmp_path / "mismatched-report.pdf",
        keywords=REPORT_EVIDENCE_PREFIX + "0" * 64,
    )
    package_dir = tmp_path / "must-not-be-created"

    with pytest.raises(ValueError, match="Report evidence fingerprint"):
        build_submission.build_archives(
            "2026123456", report, source_root,
            evidence_root=evidence_root, package_dir=package_dir,
        )

    assert not package_dir.exists()


def test_report_development_evidence_matches_the_archived_bytes(tmp_path):
    development = tmp_path / PAIRED_EVIDENCE_PATH
    development.parent.mkdir(parents=True)
    development.write_text("[]")
    digest = sha256(development)
    report = _write_pdf(tmp_path / "report.pdf", subject=PAIRED_EVIDENCE_PREFIX + digest)
    assert build_submission._validate_report_evidence(report, {}, tmp_path) == {PAIRED_EVIDENCE_PATH: digest}

    development.write_text("[{}]")
    with pytest.raises(ValueError, match="Report development evidence"):
        build_submission._validate_report_evidence(report, {}, tmp_path)


def test_package_output_must_not_be_inside_separate_evidence_root(tmp_path):
    source_root = tmp_path / "source"
    evidence_root = tmp_path / "evidence"
    source_root.mkdir()
    evidence_root.mkdir()
    report = _write_pdf(tmp_path / "manual-report.pdf")
    package_dir = evidence_root / "fresh-packages"

    with pytest.raises(ValueError, match="outside the immutable evidence root"):
        build_submission.build_archives(
            "2026123456", report, source_root,
            evidence_root=evidence_root, package_dir=package_dir,
        )

    assert not package_dir.exists()


def test_builder_cli_passes_optional_evidence_and_package_roots(tmp_path, monkeypatch):
    evidence_root = tmp_path / "evidence"
    package_dir = tmp_path / "packages"
    captured = {}

    def fake_build(student_id, report, root=build_submission.ROOT, *,
                   evidence_root=None, package_dir=None):
        captured.update(
            student_id=student_id, report=report, root=root,
            evidence_root=evidence_root, package_dir=package_dir,
        )
        return {"submit": package_dir / "student-submit.zip"}

    monkeypatch.setattr(build_submission, "build_archives", fake_build)
    monkeypatch.setattr(sys, "argv", [
        "build_submission.py", "--student-id", "2026123456",
        "--report", str(tmp_path / "report.pdf"),
        "--evidence-root", str(evidence_root),
        "--package-dir", str(package_dir),
    ])

    build_submission.main()

    assert captured == {
        "student_id": "2026123456",
        "report": str(tmp_path / "report.pdf"),
        "root": build_submission.ROOT,
        "evidence_root": evidence_root,
        "package_dir": package_dir,
    }


def test_selected_inference_checkpoint_is_archived_as_final_pt(tmp_path):
    checkpoint = tmp_path / "submissions/checkpoints/flow/selected/step_0002500_ema.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic selected inference checkpoint")
    manifest = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)}

    selected, run_name = build_submission._final_checkpoint(tmp_path, "flow", manifest)

    assert selected == checkpoint
    assert run_name == "selected"


def test_sampling_match_ignores_batch_size_and_seed_presets():
    first = {"sampler": "heun", "steps": 25, "weights": "ema", "spacing": "leading",
             "batch_size": 16, "seed": 314159, "qualitative_seed": 271828}
    second = {**first, "batch_size": 4, "seed": 999, "qualitative_seed": 888}
    assert build_submission.same_sampling_settings(first, second)
    assert not build_submission.same_sampling_settings(first, {**second, "steps": 24})


def _collect_with_sampling(root, monkeypatch, model, sampling, qualitative=None):
    result = _write_evidence_fixture(root, model=model)
    monkeypatch.setattr(build_submission, "MODELS", (model,))

    def load_images(folder, count):
        purpose = Path(folder).parent.name
        manifest = dict(result[f"{purpose}_manifest"])
        manifest["sampling"] = {**manifest["sampling"], **sampling,
                                **(qualitative or {} if purpose == "qualitative" else {})}
        return [], manifest, result[f"{purpose}_manifest_sha256"]

    monkeypatch.setattr(build_submission, "_load_final_images", load_images)
    return build_submission.collect_model_outputs(root)


@pytest.mark.parametrize(("model", "sampling"), [
    ("diffusion", {"spacing": "power_ddim_085"}),
    ("diffusion", {"spacing": "power_ddim_115"}),
    ("diffusion", {"sampler": "dpmpp2m", "spacing": "linspace"}),
    ("flow", {"spacing": "power_heun_150"}),
    ("flow", {"spacing": "power_heun_250"}),
])
def test_collect_outputs_accepts_matching_time_grids(tmp_path, monkeypatch, model, sampling):
    output, = _collect_with_sampling(tmp_path, monkeypatch, model, sampling)
    assert output["fid_manifest"]["sampling"]["spacing"] == sampling["spacing"]


@pytest.mark.parametrize(("model", "sampling"), [
    ("diffusion", {"sampler": "dpmpp2m", "spacing": "power_ddim_085"}),
    ("diffusion", {"sampler": "dpmpp2m", "spacing": "leading"}),
    ("diffusion", {"spacing": "power_heun_150"}),
    ("diffusion", {"spacing": "power_ddim_085", "steps": 49}),
    ("flow", {"spacing": "power_ddim_085"}),
    ("flow", {"spacing": "power_heun_200"}),
])
def test_collect_outputs_rejects_incompatible_time_grids(tmp_path, monkeypatch, model, sampling):
    with pytest.raises(ValueError, match="spacing"):
        _collect_with_sampling(tmp_path, monkeypatch, model, sampling)


def test_collect_outputs_requires_one_grid_for_fid_and_qualitative_sets(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="spacing differ"):
        _collect_with_sampling(tmp_path, monkeypatch, "flow", {"spacing": "power_heun_150"},
                               qualitative={"spacing": "power_heun_250"})


def test_final_evidence_requires_final_receipt_and_exact_fid_manifest(tmp_path):
    result = _write_evidence_fixture(tmp_path)
    receipt_path = tmp_path / "submissions/metrics/vae_fid.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["generation_manifest_sha256"] = "f" * 64
    json_save(receipt, receipt_path)
    with pytest.raises(ValueError, match="final FID receipt"):
        build_submission.run_evidence_items(tmp_path, result)


@pytest.mark.parametrize("relative", [
    "submissions/metrics/vae_fid.json",
    "submissions/logs/vae/synthetic-final/run.json",
    "submissions/logs/vae/synthetic-final/train.jsonl",
    "submissions/logs/vae/synthetic-final/summary.json",
    "submissions/logs/vae/synthetic-final/tensorboard/events.out.tfevents.synthetic",
    "submissions/diagnostics/vae/synthetic-final/diagnostics.json",
    "submissions/diagnostics/vae/synthetic-final/interpolation_8x10.png",
])
def test_final_evidence_rejects_missing_receipts_logs_or_diagnostics(tmp_path, relative):
    result = _write_evidence_fixture(tmp_path)
    (tmp_path / relative).unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        build_submission.run_evidence_items(tmp_path, result)


def test_diagnostic_hash_mismatch_is_rejected(tmp_path):
    result = _write_evidence_fixture(tmp_path)
    artifact = tmp_path / "submissions/diagnostics/vae/synthetic-final/nearest_train_8_pairs.png"
    Image.new("RGB", (256, 1024), color=(90, 80, 70)).save(artifact, format="PNG")
    with pytest.raises(ValueError, match="diagnostic image changed"):
        build_submission.run_evidence_items(tmp_path, result)


def test_generation_metric_copies_are_optional_but_exact_when_present(tmp_path):
    result = _write_evidence_fixture(tmp_path)
    metrics = tmp_path / "submissions/metrics"
    (metrics / "vae_fid_synthetic-final_generation.json").unlink()
    (metrics / "vae_qualitative_synthetic-final_generation.json").unlink()
    items, digests, identity = build_submission.run_evidence_items(tmp_path, result)
    assert isinstance(items, list) and digests and identity == (EVALUATOR_SHA256, REFERENCE_STATS_SHA256)


def test_package_rejects_overlapping_fid_and_qualitative_seed_ranges(tmp_path, monkeypatch):
    outputs = []
    for model in build_submission.MODELS:
        result = _write_evidence_fixture(tmp_path, model=model, seed=1000, qual_seed=1001)
        outputs.append(result)
    fake_png = tmp_path / "image.png"
    Image.new("RGB", (128, 128)).save(fake_png)

    def fake_load_final_images(folder, count):
        folder = Path(folder)
        model = folder.name
        purpose = folder.parent.name
        result = next(item for item in outputs if item["model"] == model)
        manifest = result["fid_manifest"] if purpose == "fid" else result["qualitative_manifest"]
        digest = result["fid_manifest_sha256"] if purpose == "fid" else result["qualitative_manifest_sha256"]
        assert count == manifest["count"]
        return [fake_png], manifest, digest

    monkeypatch.setattr(build_submission, "_load_final_images", fake_load_final_images)
    with pytest.raises(ValueError, match="seed ranges overlap"):
        build_submission.collect_model_outputs(tmp_path)


def test_report_must_be_parseable_and_four_to_eight_pages(tmp_path):
    valid = _write_pdf(tmp_path / "valid.pdf", 4)
    assert build_submission._validate_report(valid, tmp_path) == valid.resolve()
    for page_count in (3, 9):
        report = _write_pdf(tmp_path / f"report-{page_count}.pdf", page_count)
        with pytest.raises(ValueError, match="4–8 pages"):
            build_submission._validate_report(report, tmp_path)
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.7 not a parseable document")
    with pytest.raises(ValueError, match="parseable PDF"):
        build_submission._validate_report(corrupt, tmp_path)


def test_report_cannot_be_the_handout_or_a_copy(tmp_path):
    handout = _write_pdf(tmp_path / ".claude/references/project_final.pdf", 4)
    copied_report = tmp_path / "report.pdf"
    shutil.copy2(handout, copied_report)
    with pytest.raises(ValueError, match="authoritative handout"):
        build_submission._validate_report(copied_report, tmp_path)


def test_zip_files_does_not_remove_existing_destination(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("source")
    destination = tmp_path / "already-there.zip"
    destination.write_bytes(b"existing bytes")
    with pytest.raises(FileExistsError):
        build_submission.zip_files(destination, [(source, "source.txt")])
    assert destination.read_bytes() == b"existing bytes"


def test_archive_promotion_refuses_to_overwrite_any_existing_destination(tmp_path):
    first_stage = tmp_path / "first.staged"
    second_stage = tmp_path / "second.staged"
    first_stage.write_text("new first")
    second_stage.write_text("new second")
    first_destination = tmp_path / "first.zip"
    second_destination = tmp_path / "second.zip"
    second_destination.write_text("keep existing")

    with pytest.raises(FileExistsError):
        build_submission._promote_no_overwrite([
            (first_stage, first_destination),
            (second_stage, second_destination),
        ])
    assert not first_destination.exists()
    assert second_destination.read_text() == "keep existing"


def test_dotted_image_folder_uses_adjacent_manifest_and_requires_rgb8(tmp_path):
    folder = tmp_path / "samples.v1"
    folder.mkdir()
    image_path = folder / "00000.png"
    Image.new("RGB", (128, 128)).save(image_path)
    manifest_path = image_set_manifest_path(folder)
    assert manifest_path == tmp_path / "samples.v1.manifest.json"
    json_save({
        "complete": True,
        "count": 1,
        "image_sha256": {image_path.name: sha256(image_path)},
    }, manifest_path)

    files, manifest = validate_image_set(folder, 1)
    assert files == [image_path]
    assert manifest["count"] == 1

    # Reject by the IHDR before Pillow decodes pixel data. A 16-bit source must
    # not pass merely because a decoder happens to expose it as mode RGB.
    png = bytearray(image_path.read_bytes())
    png[24] = 16
    image_path.write_bytes(png)
    with pytest.raises(ValueError, match="8-bit RGB PNG"):
        validate_image_set(folder, 1, verify_hashes=False)


def test_image_set_rejects_unrelated_entries(tmp_path):
    folder = tmp_path / "fid"
    folder.mkdir()
    Image.new("RGB", (128, 128)).save(folder / "00000.png")
    (folder / "notes.txt").write_text("not part of the image set")
    with pytest.raises(ValueError, match="unexpected image-set entries"):
        validate_image_set(folder)
