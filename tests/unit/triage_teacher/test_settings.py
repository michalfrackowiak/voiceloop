"""Typed settings and env-prefix tests for P4-04."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.triage.teacher.settings import (
    EXPECTED_GOLDEN_CONTENT_HASH,
    RUN_LABEL,
    SIGNAL_NAME,
    TeacherSettings,
)


def test_settings_use_teacher_env_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only VOICELOOP_TEACHER_-prefixed variables configure this package."""
    monkeypatch.setenv("VOICELOOP_TEACHER_QUEUE_SIZE", "4")
    monkeypatch.setenv("VOICELOOP_TEACHER_TEACHER_MODEL_ID", "fake://teacher/test")
    config = TeacherSettings()
    assert config.queue_size == 4
    assert config.teacher_model_id == "fake://teacher/test"
    assert config.fixtures_path == "tests/fixtures/turns.jsonl"


def test_settings_validate_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid numeric settings fail closed with a pydantic validation error."""
    monkeypatch.setenv("VOICELOOP_TEACHER_QUEUE_SIZE", "0")
    with pytest.raises(ValidationError):
        TeacherSettings()


def test_settings_require_non_blank_teacher_model_id() -> None:
    """Blank or whitespace-only model IDs and paths are rejected."""
    for bad in ("", "   ", "a b", "model\nname"):
        with pytest.raises(ValidationError):
            TeacherSettings(teacher_model_id=bad)
    config = TeacherSettings(teacher_model_id="fake-teacher_1/v2")
    assert config.teacher_model_id == "fake-teacher_1/v2"


def test_settings_require_non_blank_paths() -> None:
    """Blank fixtures/output paths are rejected; non-blank ones pass."""
    for bad in ("", "   ", "\t"):
        with pytest.raises(ValidationError):
            TeacherSettings(fixtures_path=bad)
        with pytest.raises(ValidationError):
            TeacherSettings(output_path=bad)
    config = TeacherSettings(fixtures_path="a/b/c.jsonl", output_path="d/e/report.json")
    assert config.fixtures_path == "a/b/c.jsonl"
    assert config.output_path == "d/e/report.json"


def test_settings_operating_point_bounds() -> None:
    """Operating points are positive ints and default to None."""
    assert TeacherSettings().operating_point is None
    with pytest.raises(ValidationError):
        TeacherSettings(operating_point=0)
    with pytest.raises(ValidationError):
        TeacherSettings(operating_point=-1)
    assert TeacherSettings(operating_point=7).operating_point == 7


def test_constants_are_explicit_standin_markers() -> None:
    """Constants make the fake-only nature and sealed hash auditable."""
    assert SIGNAL_NAME == "teacher_transcript_disagreement"
    assert "SYNTHETIC/FIXTURE STAND-IN" in RUN_LABEL
    assert len(EXPECTED_GOLDEN_CONTENT_HASH) == 64
