"""Validate and create the course archives without packaging unrelated files."""
try:
    from . import _bootstrap
except ImportError:
    import _bootstrap

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image

from src.autoencoder import ae_identity
from src.evaluation import (
    FINAL_FID_STATUS,
    FINAL_REFERENCE,
    final_reference_record_sha256,
    image_set_manifest_path,
    validate_final_reference,
    validate_image_set,
)
from src.runtime import sha256, stream_sha256
from src.sampling import expected_nfe, seed_ranges_overlap, supports_explicit_spacing, validate_seed_range
from src.report_evidence import (
    PAIRED_EVIDENCE_PATH,
    PAIRED_EVIDENCE_PREFIX,
    REPORT_EVIDENCE_PREFIX,
    report_evidence_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("vae", "diffusion", "flow")

# Course source files are deliberately enumerated. New repository files enter
# the student archive only after an explicit review and addition here.
SOURCE_ALLOWLIST = (
    ".gitignore",
    "README.md",
    "REFERENCES.md",
    "pyproject.toml",
    "requirements.txt",
    "configs/ablations/diffusion_dpmpp25.yaml",
    "configs/ablations/diffusion_dpmpp50.yaml",
    "configs/ablations/diffusion_dropout010.yaml",
    "configs/ablations/diffusion_plain_mse.yaml",
    "configs/ablations/flow_euler50.yaml",
    "configs/ablations/flow_uniform.yaml",
    "configs/ablations/vae_beta002.yaml",
    "configs/ablations/vae_beta010.yaml",
    "configs/ablations/vae_z16.yaml",
    "configs/base.yaml",
    "configs/dev_diffusion.yaml",
    "configs/dev_flow.yaml",
    "configs/dev_vae.yaml",
    "configs/diffusion.yaml",
    "configs/experiments/core.yaml",
    "configs/experiments/historical/spatial8_diffusion.yaml",
    "configs/experiments/historical/spatial8_flow.yaml",
    "configs/experiments/historical/spatial8_vae.yaml",
    "configs/experiments/historical/tri_diffusion.yaml",
    "configs/experiments/historical/tri_flow.yaml",
    "configs/experiments/historical/tri_vae.yaml",
    "configs/experiments/samplers.yaml",
    "configs/experiments/tri_diffusion.yaml",
    "configs/experiments/tri_flow.yaml",
    "configs/experiments/tri_vae.yaml",
    "configs/experiments/tri_vae8_base.yaml",
    "configs/flow.yaml",
    "configs/knobs.yaml",
    "configs/submission/diffusion.yaml",
    "configs/submission/flow.yaml",
    "configs/submission/vae.yaml",
    "configs/vae.yaml",
    "docs/DATA_PREPARATION.md",
    "docs/EXPERIMENT_PLAN.md",
    "docs/IMPLEMENTATION.md",
    "docs/RESEARCH_NOTES.md",
    "docs/VALIDATION.md",
    "docs/validation/cli_checks.json",
    "docs/validation/config_audit.json",
    "docs/validation/development_comparisons.json",
    "docs/validation/environment.json",
    PAIRED_EVIDENCE_PATH,
    "docs/validation/pytest.txt",
    "scripts/__init__.py",
    "scripts/_bootstrap.py",
    "scripts/audit_config.py",
    "scripts/benchmark.py",
    "scripts/build_report.py",
    "scripts/build_submission.py",
    "scripts/check_autoencoder.py",
    "scripts/diagnose_experiment.py",
    "scripts/diagnostics.py",
    "scripts/evaluate_fid.py",
    "scripts/experiment.py",
    "scripts/make_dev_reference.py",
    "scripts/make_fid_reference.py",
    "scripts/prepare_latents.py",
    "scripts/sample.py",
    "scripts/train.py",
    "scripts/train_diffusion.py",
    "scripts/train_flow.py",
    "scripts/train_vae.py",
    "src/__init__.py",
    "src/autoencoder.py",
    "src/config.py",
    "src/data.py",
    "src/evaluation.py",
    "src/experiment_analysis.py",
    "src/experiment_diagnostics.py",
    "src/experiment_queue.py",
    "src/experiment_runner.py",
    "src/experiments.py",
    "src/inference.py",
    "src/models/__init__.py",
    "src/models/common.py",
    "src/models/diffusion.py",
    "src/models/flow.py",
    "src/models/vae.py",
    "src/objectives.py",
    "src/report_evidence.py",
    "src/runtime.py",
    "src/sampling.py",
    "src/training.py",
    "tests/conftest.py",
    "tests/test_architectures_and_solvers.py",
    "tests/test_autoencoder.py",
    "tests/test_core.py",
    "tests/test_experiment_analysis.py",
    "tests/test_experiment_diagnostics.py",
    "tests/test_experiment_plan.py",
    "tests/test_experiment_runner.py",
    "tests/test_fid.py",
    "tests/test_knobs.py",
    "tests/test_report.py",
    "tests/test_sample_spacing.py",
    "tests/test_submission.py",
    "tests/test_training_resume.py",
    "submissions/README.md",
)

_DIAGNOSTIC_SIZES = {
    "interpolation_8x10.png": (1280, 1024),
    "nearest_train_8_pairs.png": (256, 1024),
    "qualitative_20.png": (640, 512),
}


def zip_files(destination, items, expected_sha256=None):
    """Write the requested members and verify archive bytes match their inputs."""
    expected_sha256 = expected_sha256 or {}
    seen = set()
    prepared = []
    for file, archive_name in items:
        name = PurePosixPath(archive_name)
        if name.is_absolute() or ".." in name.parts or "\\" in archive_name:
            raise ValueError(f"Unsafe archive path: {archive_name}")
        if archive_name in seen:
            raise ValueError(f"Duplicate archive path: {archive_name}")
        seen.add(archive_name)
        file = Path(file)
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Archive input must be a regular file: {file}")
        digest = sha256(file)
        locked_digest = expected_sha256.get(archive_name)
        if locked_digest is not None and digest != locked_digest:
            raise ValueError(f"Archive input changed after evidence validation: {file}")
        prepared.append((file, archive_name, digest))
    if set(expected_sha256) - seen:
        raise ValueError("Expected archive hash has no matching member")

    destination = Path(destination)
    created_identity = None
    try:
        # Open exclusively before taking cleanup ownership. If another process
        # already created this path, the failure must never unlink its archive.
        with destination.open("x+b") as output:
            stat = os.fstat(output.fileno())
            created_identity = (stat.st_dev, stat.st_ino)
            with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
                for file, archive_name, _ in prepared:
                    archive.write(file, archive_name)
            output.flush()
            with zipfile.ZipFile(output, "r") as archive:
                for _, archive_name, digest in prepared:
                    with archive.open(archive_name) as member:
                        copied_digest = stream_sha256(member)
                    if copied_digest != digest:
                        raise IOError(f"Archive member differs from its validated input: {archive_name}")
    except BaseException:
        if created_identity is not None:
            try:
                stat = destination.lstat()
            except FileNotFoundError:
                pass
            else:
                if (stat.st_dev, stat.st_ino) == created_identity:
                    destination.unlink(missing_ok=True)
        raise


def source_archive_items(root):
    root = Path(root)
    missing = [rel for rel in SOURCE_ALLOWLIST
               if not (root / rel).is_file() or (root / rel).is_symlink()]
    if missing:
        raise FileNotFoundError("Missing allowlisted source files: " + ", ".join(missing))
    return [(root / rel, rel) for rel in SOURCE_ALLOWLIST]


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _require_file(path, description):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Required {description} is missing or not a regular file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Required {description} is empty: {path}")
    return path


def _read_json(path, description):
    path = _require_file(path, description)
    try:
        contents = path.read_bytes()
        record = json.loads(contents)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {description}: {path}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"{description} must contain a JSON object: {path}")
    return record, hashlib.sha256(contents).hexdigest()


def _validate_fid_receipt(path, model, manifest, manifest_digest):
    receipt, digest = _read_json(path, f"{model} final FID receipt")
    score = receipt.get("fid")
    if (receipt.get("status") != FINAL_FID_STATUS
            or receipt.get("purpose") != "fid"
            or receipt.get("model") != model
            or type(receipt.get("generated_count")) is not int
            or receipt["generated_count"] != 10000
            or type(score) not in (int, float)
            or not math.isfinite(score)
            or not _is_digest(receipt.get("evaluator_sha256"))
            or not _is_digest(receipt.get("reference_stats_sha256"))
            or receipt.get("generation_manifest_sha256") != manifest_digest
            or receipt.get("checkpoint_sha256") != manifest.get("checkpoint_sha256")):
        raise ValueError(f"{model}: missing or invalid final FID receipt bound to this FID set")
    reference = receipt.get("reference")
    validate_final_reference(reference, receipt["reference_stats_sha256"])
    runtime = receipt.get("environment")
    versions = runtime.get("versions") if isinstance(runtime, dict) else None
    if (receipt.get("reference_record_sha256") != final_reference_record_sha256(reference)
            or receipt.get("mode") != FINAL_REFERENCE["mode"]
            or receipt.get("feature_network") != FINAL_REFERENCE["feature_network"]
            or not isinstance(versions, dict)
            or versions.get("clean-fid") != reference["clean_fid_version"]):
        raise ValueError(f"{model}: invalid clean-fid receipt for the FFHQ test reference")
    return receipt, digest


def _validate_training_logs(root, model, run_name, fid_manifest, checkpoint):
    logdir = Path(root) / "submissions" / "logs" / model / run_name
    run_path = _require_file(logdir / "run.json", f"{model} training run record")
    train_path = _require_file(logdir / "train.jsonl", f"{model} training log")
    summary_path = _require_file(logdir / "summary.json", f"{model} completed training summary")
    run, run_digest = _read_json(run_path, f"{model} training run record")
    summary, summary_digest = _read_json(summary_path, f"{model} completed training summary")

    run_id = fid_manifest.get("run_id")
    cache_fingerprint = fid_manifest.get("cache_fingerprint")
    ae_identity = fid_manifest.get("ae_identity")
    config = run.get("config")
    if (not isinstance(run_id, str) or not run_id
            or run.get("run_id") != run_id
            or not _is_digest(cache_fingerprint)
            or run.get("cache_fingerprint") != cache_fingerprint
            or run.get("ae_identity") != ae_identity
            or not isinstance(ae_identity, dict)
            or not isinstance(config, dict)
            or config.get("run_name") != run_name
            or config.get("model", {}).get("name") != model
            or config.get("data", {}).get("validation_count") != 0
            or not isinstance(run.get("segments"), list)
            or not run["segments"]
            or any(not isinstance(segment, dict) for segment in run["segments"])):
        raise ValueError(f"{model}: run log does not match the selected full-60k checkpoint")

    summary_step = summary.get("step")
    checkpoint_step = fid_manifest.get("checkpoint_step")
    if (summary.get("run_id") != run_id or summary.get("model") != model
            or summary.get("status") != "training_finished"
            or type(summary_step) is not int or summary_step < 1
            or type(checkpoint_step) is not int or checkpoint_step < 1
            or checkpoint_step > summary_step):
        raise ValueError(f"{model}: completed training summary does not match selected generation")
    if checkpoint.name == "final.pt" and checkpoint_step != summary_step:
        raise ValueError(f"{model}: final checkpoint step differs from completed training summary")
    step_match = re.fullmatch(r"step_(\d{7})_ema\.pt", checkpoint.name)
    if step_match and int(step_match.group(1)) != checkpoint_step:
        raise ValueError(f"{model}: selected checkpoint filename and step differ")

    rows = []
    try:
        contents = train_path.read_bytes()
        for line_number, line in enumerate(contents.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (not isinstance(row, dict) or type(row.get("step")) is not int
                    or type(row.get("loss")) not in (int, float) or not math.isfinite(row["loss"])):
                raise ValueError(f"{model}: invalid training log row {line_number}")
            rows.append(row)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{model}: invalid training log: {train_path}") from exc
    if not rows or any(row["step"] < 1 or row["step"] > summary_step for row in rows):
        raise ValueError(f"{model}: training log is empty or extends past the completed update count")
    steps = [row["step"] for row in rows]
    if steps != sorted(set(steps)):
        raise ValueError(f"{model}: training log update steps are not strictly increasing")

    event_dir = logdir / "tensorboard"
    if event_dir.is_symlink() or not event_dir.is_dir():
        raise FileNotFoundError(f"{model}: TensorBoard event directory is missing: {event_dir}")
    event_paths = []
    for event in sorted(event_dir.iterdir()):
        if not event.name.startswith("events.out.tfevents."):
            continue
        event_paths.append(_require_file(event, f"{model} TensorBoard event record"))
    if not event_paths:
        raise FileNotFoundError(f"{model}: no TensorBoard event records in {event_dir}")
    log_digests = {run_path: run_digest, train_path: hashlib.sha256(contents).hexdigest(),
                   summary_path: summary_digest}
    log_digests.update((event, sha256(event)) for event in event_paths)
    return log_digests


def _validate_diagnostics(root, model, run_name, fid_manifest, qualitative_manifest,
                          qualitative_manifest_digest):
    diagnostic_dir = Path(root) / "submissions" / "diagnostics" / model / run_name
    diagnostic_path = _require_file(diagnostic_dir / "diagnostics.json", f"{model} diagnostics record")
    record, record_digest = _read_json(diagnostic_path, f"{model} diagnostics record")
    expected_nfe_for = expected_nfe({
        "model": {"name": model}, "sampling": qualitative_manifest["sampling"],
    })
    artifacts = record.get("diagnostic_artifact_sha256")
    if (record.get("checkpoint_sha256") != fid_manifest.get("checkpoint_sha256")
            or record.get("qualitative_manifest_sha256") != qualitative_manifest_digest
            or record.get("run_id") != fid_manifest.get("run_id")
            or record.get("cache_fingerprint") != fid_manifest.get("cache_fingerprint")
            or type(record.get("nfe")) is not int or record["nfe"] != expected_nfe_for
            or record.get("sampler") != qualitative_manifest.get("sampling")
            or not isinstance(artifacts, dict)
            or set(artifacts) != set(_DIAGNOSTIC_SIZES)):
        raise ValueError(f"{model}: diagnostics are missing or linked to different run outputs")
    diagnostic_digests = {diagnostic_path: record_digest}
    for name, size in _DIAGNOSTIC_SIZES.items():
        path = _require_file(diagnostic_dir / name, f"{model} diagnostic image {name}")
        if not _is_digest(artifacts.get(name)) or sha256(path) != artifacts[name]:
            raise ValueError(f"{model}: diagnostic image changed after generation: {path}")
        try:
            with Image.open(path) as image:
                if image.format != "PNG" or image.mode != "RGB" or image.size != size:
                    raise ValueError(f"{model}: diagnostic image must be an RGB PNG of size {size}: {path}")
                image.load()
        except OSError as exc:
            raise ValueError(f"{model}: invalid diagnostic image: {path}") from exc
        diagnostic_digests[path] = artifacts[name]
    return diagnostic_digests


def run_evidence_items(root, result):
    """Require and validate all evidence before adding it to a final archive."""
    root = Path(root)
    model, run_name = result["model"], result["run_name"]
    fid_manifest = result["fid_manifest"]
    qualitative_manifest = result["qualitative_manifest"]
    fid_manifest_digest = result["fid_manifest_sha256"]
    qualitative_manifest_digest = result["qualitative_manifest_sha256"]
    checkpoint = result["checkpoint"]

    receipt_path = _require_file(
        root / "submissions" / "metrics" / f"{model}_fid.json", f"{model} final FID receipt",
    )
    receipt, receipt_digest = _validate_fid_receipt(receipt_path, model, fid_manifest, fid_manifest_digest)
    digests = _validate_training_logs(
        root, model, run_name, fid_manifest, checkpoint,
    )
    digests.update(_validate_diagnostics(
        root, model, run_name, fid_manifest, qualitative_manifest, qualitative_manifest_digest,
    ))
    digests[receipt_path] = receipt_digest

    metrics = Path("submissions") / "metrics"
    for purpose, manifest in (("fid", fid_manifest), ("qualitative", qualitative_manifest)):
        path = root / metrics / f"{model}_{purpose}_{run_name}_generation.json"
        if path.exists() or path.is_symlink():
            record, digest = _read_json(path, f"{model} {purpose} generation record")
            if record != manifest:
                raise ValueError(f"{model}: {purpose} generation record differs from its image manifest")
            digests[path] = digest

    items = [(path, path.relative_to(root).as_posix()) for path in digests]
    evaluation_identity = (receipt["evaluator_sha256"], receipt["reference_stats_sha256"])
    return items, {name: digests[path] for path, name in items}, evaluation_identity


def _final_checkpoint(root, model, manifest):
    checkpoint = Path(manifest["checkpoint"]).resolve()
    submissions = (Path(root) / "submissions").resolve()
    try:
        parts = checkpoint.relative_to(submissions).parts
    except ValueError as exc:
        raise ValueError(f"{model}: checkpoint is outside submissions/: {checkpoint}") from exc
    selected_name = parts[-1] if parts else ""
    if (len(parts) != 4 or parts[:2] != ("checkpoints", model)
            or not (selected_name == "final.pt" or selected_name == "best_validation_objective.pt"
                    or re.fullmatch(r"step_\d{7}_ema\.pt", selected_name))):
        raise ValueError(f"{model}: checkpoint must be a selected inference .pt under its submissions run")
    if not checkpoint.is_file() or sha256(checkpoint) != manifest.get("checkpoint_sha256"):
        raise ValueError(f"Exact checkpoint missing or changed: {checkpoint}")
    return checkpoint, parts[2]


def _load_final_images(folder, count):
    manifest_path = _require_file(image_set_manifest_path(folder), "generation manifest")
    digest = sha256(manifest_path)
    files, manifest = validate_image_set(folder, count)
    if manifest is None or sha256(manifest_path) != digest:
        raise ValueError(f"Generation manifest changed while validating {folder}")
    if any(file.name != f"{idx:05d}.png" for idx, file in enumerate(files)):
        raise ValueError(f"{folder}: filenames must match the manifest's per-image seed indices")
    return files, manifest, digest


def collect_model_outputs(root):
    root = Path(root)
    outputs = []
    for model in MODELS:
        fid_dir = root / "submissions" / "fid" / model
        qualitative_dir = root / "submissions" / "qualitative" / model
        fid_files, fid_manifest, fid_digest = _load_final_images(fid_dir, 10000)
        qualitative_files, qualitative_manifest, qualitative_digest = _load_final_images(qualitative_dir, 20)
        for purpose, manifest, count in (
            ("fid", fid_manifest, 10000),
            ("qualitative", qualitative_manifest, 20),
        ):
            if manifest.get("purpose") != purpose or manifest.get("model") != model:
                raise ValueError(f"{model}: wrong {purpose} image set manifest")
            if manifest.get("count") != count or manifest.get("train_count") != 60000:
                raise ValueError(f"{model}: final generation must use 60k training and {count} images")
            validate_seed_range(manifest.get("seed"), count)
            identity = manifest.get("ae_identity")
            if (not isinstance(identity, dict) or identity != ae_identity(identity)
                    or not _is_digest(manifest.get("checkpoint_sha256"))):
                raise ValueError(f"{model}: invalid frozen AE or checkpoint identity")
            sampling = manifest.get("sampling")
            if not isinstance(sampling, dict) or sampling.get("weights") not in ("ema", "raw"):
                raise ValueError(f"{model}: missing sampling settings")
            if model == "diffusion" and not supports_explicit_spacing(
                    sampling.get("sampler"), sampling.get("spacing")):
                raise ValueError(f"{model}: invalid diffusion timestep spacing in manifest")
            expected = expected_nfe({"model": {"name": model}, "sampling": sampling})
            if (type(manifest.get("expected_nfe")) is not int or type(manifest.get("actual_nfe")) is not int
                    or manifest.get("expected_nfe") != expected
                    or manifest.get("actual_nfe") != expected or expected > 50):
                raise ValueError(f"{model}: sampling NFE does not match the configured budget")

        fid_sampling = fid_manifest["sampling"]
        qualitative_sampling = qualitative_manifest["sampling"]
        if not same_sampling_settings(fid_sampling, qualitative_sampling):
            raise ValueError(f"{model}: qualitative and FID sampler/steps/weights/spacing differ")
        if seed_ranges_overlap(fid_manifest["seed"], 10000, qualitative_manifest["seed"], 20):
            raise ValueError(f"{model}: qualitative and FID seed ranges overlap")
        provenance_keys = ("checkpoint_sha256", "checkpoint_step", "run_id", "cache_fingerprint", "ae_identity")
        if any(fid_manifest.get(key) != qualitative_manifest.get(key) for key in provenance_keys):
            raise ValueError(f"{model}: qualitative and FID checkpoint or run provenance differs")
        checkpoint, run_name = _final_checkpoint(root, model, fid_manifest)
        outputs.append({
            "model": model,
            "run_name": run_name,
            "checkpoint": checkpoint,
            "fid_files": fid_files,
            "qualitative_files": qualitative_files,
            "fid_manifest_path": image_set_manifest_path(fid_dir),
            "qualitative_manifest_path": image_set_manifest_path(qualitative_dir),
            "fid_manifest": fid_manifest,
            "qualitative_manifest": qualitative_manifest,
            "fid_manifest_sha256": fid_digest,
            "qualitative_manifest_sha256": qualitative_digest,
        })
    return outputs


def same_sampling_settings(first, second):
    return all(first.get(key) == second.get(key)
               for key in ("sampler", "steps", "weights", "spacing"))


def icampus_archive_items(student_id, code_zip, report, samples_zip):
    return [
        (code_zip, f"{student_id}-project2-code.zip"),
        (report, f"{student_id}-project2-report.pdf"),
        (samples_zip, f"{student_id}-project2-samples.zip"),
    ]


def _promote_no_overwrite(staged_and_final):
    """Atomically link staged archives into place without replacing existing files."""
    destinations = [destination for _, destination in staged_and_final]
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing package(s): " + ", ".join(existing))
    promoted = []
    try:
        for staged, destination in staged_and_final:
            os.link(staged, destination)
            promoted.append((staged, destination))
    except BaseException:
        for staged, path in promoted:
            try:
                if os.path.samestat(staged.stat(), path.lstat()):
                    path.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
        raise


def _validate_report(report, root):
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    report = Path(report).resolve()
    if report.name == "project_final.pdf":
        raise ValueError("The authoritative handout is not a submission report")
    handout = Path(root) / ".claude" / "references" / "project_final.pdf"
    if handout.is_file() and report.is_file() and sha256(handout) == sha256(report):
        raise ValueError("The authoritative handout PDF cannot be submitted as the report")
    report = _require_file(report, "completed PDF report")
    try:
        with report.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError("Supply an actual completed PDF report")
            stream.seek(0)
            reader = PdfReader(stream, strict=True)
            if reader.is_encrypted:
                raise ValueError("Supply a readable PDF report without encryption")
            page_count = len(reader.pages)
    except (OSError, PyPdfError, KeyError) as exc:
        raise ValueError("Supply a parseable PDF report") from exc
    if not 4 <= page_count <= 8:
        raise ValueError(f"The PDF report must have 4–8 pages; found {page_count}")
    return report


def _validate_report_evidence(report, evidence_digests, source_root):
    """Reject a generated report whose bound evidence differs from this package."""
    from pypdf import PdfReader

    with Path(report).open("rb") as stream:
        metadata = PdfReader(stream, strict=True).metadata
    keywords = metadata.get("/Keywords") if metadata is not None else None
    if isinstance(keywords, str) and keywords.startswith(REPORT_EVIDENCE_PREFIX):
        report_fingerprint = keywords[len(REPORT_EVIDENCE_PREFIX):]
        package_fingerprint = report_evidence_fingerprint(evidence_digests)
        if report_fingerprint != package_fingerprint:
            raise ValueError("Report evidence fingerprint does not match selected submission evidence")
    subject = metadata.get("/Subject") if metadata is not None else None
    if isinstance(subject, str) and subject.startswith(PAIRED_EVIDENCE_PREFIX):
        digest = subject.removeprefix(PAIRED_EVIDENCE_PREFIX)
        if not _is_digest(digest) or sha256(Path(source_root) / PAIRED_EVIDENCE_PATH) != digest:
            raise ValueError("Report development evidence differs from the source archive")
        return {PAIRED_EVIDENCE_PATH: digest}
    return {}


def build_archives(student_id, report, root=ROOT, *, evidence_root=None, package_dir=None):
    if not isinstance(student_id, str) or not student_id.isascii() or not student_id.isdecimal():
        raise ValueError("Use a numeric ASCII student ID")
    source_root = Path(root).resolve()
    evidence_root = Path(evidence_root).resolve() if evidence_root is not None else source_root
    destination = Path(package_dir).resolve() if package_dir is not None else source_root / "submissions" / "packages"
    if evidence_root != source_root and destination.is_relative_to(evidence_root):
        raise ValueError("Package output directory must be outside the immutable evidence root")
    report_digest = sha256(_require_file(report, "completed PDF report"))
    report = _validate_report(report, source_root)
    models = collect_model_outputs(evidence_root)
    source = source_archive_items(source_root)

    names = {
        "code": f"{student_id}-project2-code.zip",
        "samples": f"{student_id}-project2-samples.zip",
        "submit": f"{student_id}-project2-submit.zip",
        "checkpoints": f"{student_id}-project2-ckpt.zip",
        "fid": f"{student_id}-project2-fid.zip",
    }
    final_paths = {key: destination / name for key, name in names.items()}
    existing = [str(path) for path in final_paths.values() if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing package(s): " + ", ".join(existing))

    code_items = list(source)
    sample_items = []
    checkpoint_items = []
    fid_items = []
    code_digests = {}
    sample_digests = {}
    checkpoint_digests = {}
    fid_digests = {}
    evaluator_identity = None
    for result in models:
        model = result["model"]
        fid_manifest = result["fid_manifest_path"]
        qualitative_manifest = result["qualitative_manifest_path"]
        fid_meta_name = f"manifests/{model}_fid.json"
        qualitative_meta_name = f"manifests/{model}_qualitative.json"
        evidence_items, evidence_digests, identity = run_evidence_items(evidence_root, result)
        if evaluator_identity is not None and evaluator_identity != identity:
            raise ValueError("All models must use the same evaluator and reference statistics")
        evaluator_identity = identity
        code_items.extend(evidence_items)
        code_digests.update(evidence_digests)
        code_items.extend(((fid_manifest, fid_meta_name), (qualitative_manifest, qualitative_meta_name)))
        code_digests[fid_meta_name] = result["fid_manifest_sha256"]
        code_digests[qualitative_meta_name] = result["qualitative_manifest_sha256"]
        sample_items.extend((f, f"{model}/{f.name}") for f in result["qualitative_files"])
        sample_digests.update((f"{model}/{name}", digest) for name, digest in
                              result["qualitative_manifest"]["image_sha256"].items())
        fid_items.extend((f, f"{model}/{f.name}") for f in result["fid_files"])
        fid_digests.update((f"{model}/{name}", digest) for name, digest in
                           result["fid_manifest"]["image_sha256"].items())
        checkpoint_items.append((result["checkpoint"], f"{model}/final.pt"))
        checkpoint_digests[f"{model}/final.pt"] = result["fid_manifest"]["checkpoint_sha256"]

    code_digests.update(_validate_report_evidence(report, code_digests, source_root))

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".package-stage-", dir=destination) as stage_dir:
        stage = Path(stage_dir)
        staged = {key: stage / name for key, name in names.items()}
        zip_files(staged["code"], code_items, code_digests)
        zip_files(staged["samples"], sample_items, sample_digests)
        zip_files(staged["submit"], icampus_archive_items(student_id, staged["code"], report, staged["samples"]),
                  {f"{student_id}-project2-report.pdf": report_digest})
        zip_files(staged["checkpoints"], checkpoint_items, checkpoint_digests)
        zip_files(staged["fid"], fid_items, fid_digests)
        _promote_no_overwrite([(staged[key], final_paths[key]) for key in names])
    return final_paths


def main():
    parser = argparse.ArgumentParser(description="Build the TriFace course submission archives.")
    parser.add_argument("--student-id", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument(
        "--evidence-root", type=Path,
        help="Root containing immutable submissions/checkpoints, images, logs, receipts, and diagnostics",
    )
    parser.add_argument(
        "--package-dir", type=Path,
        help="Fresh output directory for the five archives (defaults to ROOT/submissions/packages)",
    )
    args = parser.parse_args()
    student_id = args.student_id
    paths = build_archives(
        student_id, args.report, evidence_root=args.evidence_root, package_dir=args.package_dir,
    )
    print("Created iCampus and Google Drive ZIPs in", paths["submit"].parent)
    print("Package checklist:", ROOT / "submissions" / "README.md")
    print("Verify the report, FID receipts, and Drive access; add the Drive folder link to the iCampus comment.")


if __name__ == "__main__":
    main()
