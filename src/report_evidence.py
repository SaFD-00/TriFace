"""Shared fingerprint for the evidence used to render and package a report."""

import hashlib
import json


REPORT_EVIDENCE_PREFIX = "triface-evidence-sha256:"
PAIRED_EVIDENCE_PREFIX = "triface-paired-development-sha256:"
PAIRED_EVIDENCE_PATH = "docs/validation/paired_development.json"


def report_evidence_fingerprint(digests: dict[str, str]) -> str:
    """Hash archive member names and their verified SHA-256 digests."""
    contents = json.dumps(digests, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(contents.encode("utf-8")).hexdigest()
