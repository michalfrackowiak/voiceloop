"""Typed, environment-backed settings for the P4-04 teacher triage signal."""

from __future__ import annotations

import re

from pydantic import Field, field_validator

from voiceloop_common import BaseSettings, settings_config

# Committed synthetic v1 golden stand-in hash (P1-06). Verified read-only only.
EXPECTED_GOLDEN_CONTENT_HASH = "662cdaf43ee2d5fde03faf5e69fde196114d4f312406d94c00bf53714d03da8e"
RUN_LABEL = "SYNTHETIC/FIXTURE STAND-IN - NOT A PRODUCTION PRECISION CLAIM"
SIGNAL_NAME = "teacher_transcript_disagreement"
ARTIFACT_TYPE = "voiceloop.teacher.triage.report"
ARTIFACT_SCHEMA_VERSION = "internal-1.0.0"
HASH_ALGORITHM = "sha256"

# Slug-like model identifiers: start with an alphanumeric and then use
# slug-safe characters (dots, underscores, colons, slashes, plus/minus).
_TEACHER_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/+-]*$")


class TeacherSettings(BaseSettings):
    """Configuration for the offline teacher rehearsal.

    Every field reads an environment variable prefixed with ``VOICELOOP_TEACHER_``.
    Inputs (fixtures and the sealed golden stand-in) are read-only; ``output_path``
    is the only path this package writes. Defaults contain no real model names,
    thresholds from a tuned model, or secrets.

    ``operating_point`` is a **pre-declared** queue operating point for
    :func:`evaluate_precision`. Until it is set, evaluation fails closed; no
    depth is selected as an operating point after inspecting labels.
    """

    model_config = settings_config("VOICELOOP_TEACHER_")

    fixtures_path: str = "tests/fixtures/turns.jsonl"
    golden_artifact_dir: str = "services/datasets/golden/artifacts"
    golden_version: str = "golden.v1"
    expected_golden_content_hash: str = EXPECTED_GOLDEN_CONTENT_HASH
    output_path: str = "reports/triage/teacher/report.json"

    teacher_model_id: str = "fake://teacher/fixture-standin-v1"
    queue_size: int = Field(default=10, ge=1)
    operating_point: int | None = Field(default=None, ge=1)
    signal_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    low_confidence_ceiling: float = Field(default=0.60, ge=0.0, le=1.0)
    no_speech_prob_ceiling: float = Field(default=0.50, ge=0.0, le=1.0)
    hash_algorithm: str = HASH_ALGORITHM

    @field_validator("teacher_model_id")
    @classmethod
    def _validate_teacher_model_id(cls, value: str) -> str:
        """Require a non-blank slug-like teacher model identifier."""
        if _TEACHER_MODEL_ID_RE.match(value) is None:
            raise ValueError("teacher_model_id must be a non-blank slug-like string")
        return value

    @field_validator("fixtures_path", "output_path")
    @classmethod
    def _validate_non_blank_path(cls, value: str) -> str:
        """Require non-blank path strings."""
        if not value.strip():
            raise ValueError("path must be non-blank")
        return value
