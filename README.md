# VoiceLoop

**Human-in-the-loop continuous improvement for voice agents.**

VoiceLoop captures real call turns, identifies failures, routes them to human review, turns corrections into versioned training data, retrains STT/parser models, and gates every release before it reaches live traffic.

[![Status](https://img.shields.io/badge/status-reference_implementation-orange)](./docs/PROGRESS.md)
[![Tests](https://img.shields.io/badge/tests-1462_passed-brightgreen)](#live-verification)
[![Lint & Types](https://img.shields.io/badge/ruff%20%2B%20mypy-clean-brightgreen)](#live-verification)
[![Scope](https://img.shields.io/badge/scope-synthetic--fixture_provisional-blue)](./docs/PROGRESS.md)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)](./pyproject.toml)
[![License](https://img.shields.io/badge/license-TBD-lightgrey)](#license)

> **Important:** VoiceLoop is implemented as an end-to-end reference system with deterministic fake seams and committed synthetic fixtures. It is **not production-ready**. Real telephony/audio pipelines, production model backends, live review tooling, human-label operations, registry integration, and legal/compliance sign-off are still required. See [`docs/PROGRESS.md`](./docs/PROGRESS.md).

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Core Principles](#core-principles)
- [Technology Stack](#technology-stack)
- [Quick Start](#quick-start)
- [User Guide](#user-guide)
  - [1. Prepare Your Environment](#1-prepare-your-environment)
  - [2. Start Local Infrastructure](#2-start-local-infrastructure)
  - [3. Run the Ingest API](#3-run-the-ingest-api)
  - [4. Send Turn Events](#4-send-turn-events)
  - [5. Attach Call Outcomes](#5-attach-call-outcomes)
  - [6. Integrate the Python SDK](#6-integrate-the-python-sdk)
  - [7. Triage Failures](#7-triage-failures)
  - [8. Review and Label](#8-review-and-label)
  - [9. Build Training Datasets](#9-build-training-datasets)
  - [10. Train Candidate Models](#10-train-candidate-models)
  - [11. Evaluate and Gate](#11-evaluate-and-gate)
  - [12. Release, Shadow, Canary, and Rollback](#12-release-shadow-canary-and-rollback)
  - [13. Monitor Operations](#13-monitor-operations)
  - [14. Govern Data and Handle Deletions](#14-govern-data-and-handle-deletions)
- [Live Verification](#live-verification)
- [API Quick Reference](#api-quick-reference)
- [API Quick Reference](#api-quick-reference)
- [Configuration](#configuration)
- [Repository Layout](#repository-layout)
- [Development Workflow](#development-workflow)
- [Documentation Map](#documentation-map)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Overview

VoiceLoop is built around a simple premise: **model training is only as good as the capture, review, and release controls around it**.

The system closes the loop:

**capture → triage → human review → dataset → train → evaluate → gated release → monitor**

### What VoiceLoop Optimizes For

| Question | VoiceLoop answer |
|---|---|
| What should be captured? | Full turn events: audio reference, STT hypothesis/confidences, parser I/O, dialogue context, model versions, and later outcomes. |
| Which failures should humans review? | Explainable triage signals, deduplication, daily caps, and a 3–5% unbiased random slice. |
| When can a model ship? | Only after passing artifact-level evaluation gates, with shadow/canary controls and one-step rollback. |

### At a Glance

| Area | Current state | Notes |
|---|---|---|
| End-to-end loop | Implemented (reference) | Deterministic fake seams + synthetic fixtures |
| Ingest / SDK | Implemented | Fail-open, async, idempotent ingest patterns |
| Triage / Review | Implemented | Scoring, queueing, review adapter, UI prototype |
| Datasets / Training / Eval | Implemented | Manifests, exporters, trainer/eval interfaces, gate logic |
| Release / Rollback | Implemented (rehearsal) | Alias sync, shadow, canary, rollback seams |
| Production readiness | **Not ready** | Human labels, real backends, live ops, legal sign-off pending |

---

## System Architecture

### High-Level Flow

```mermaid
flowchart LR
    VA[Voice Agent] -->|turn events| ING[Ingest + Storage]
    ING --> TRI[Triage]
    TRI -->|review queue| REV[Human Review]
    REV --> DS[Dataset Builder]
    DS --> TRN[Training Plane]
    TRN --> EVAL[Eval Gate]
    EVAL -->|pass| REL[Shadow / Canary / Release]
    REL -->|@champion alias| VA
    EVAL -->|fail| HOLD[No Promotion]
    REV --> GS[Golden / Regression Sets]
    GS --> EVAL
```

### Design Diagram

The repository includes the original architecture sketch:

<p align="center">
  <img src="./voice_agent_improvement_loop_architecture.svg" alt="VoiceLoop architecture diagram" width="960" />
</p>

<p align="center"><em>Design-time architecture sketch showing capture, review, training, evaluation, and release loops around an existing voice agent.</em></p>

### Component Map

| Stage | Primary responsibility | Key paths |
|---|---|---|
| **Capture** | Accept turn events, preserve audio metadata, store outcomes | `sdk/`, `services/ingest/`, `schemas/turn_event.schema.json` |
| **Triage** | Score failures, cluster duplicates, sample queue | `services/triage/` |
| **Review** | Collect transcript/slot corrections and routing labels | `services/review_adapter/`, `ui/` |
| **Datasets** | Build versioned, hashed, leak-safe datasets | `services/datasets/`, `schemas/dataset_manifest.schema.json` |
| **Training** | Run trainer plugins and adaptation ladder fixes | `services/trainers/` |
| **Evaluation** | Compute metrics, CIs, slice checks, promotion decisions | `services/evalgate/`, `schemas/report.schema.json` |
| **Release** | Sync aliases, shadow/canary, rollback | `services/release/` |
| **Governance** | Consent, PII, redaction, retention, lineage, deletion | `services/ingest/consent/`, `services/datasets/redaction/`, `docs/runbooks/` |

---

## Core Principles

These invariants are defined in [`context.md`](./context.md). Any change that violates them should be treated as a bug.

1. **Never in the call path.** VoiceLoop integrations are async, fail-open, and non-blocking.
2. **A human listens to audio.** Automated judges may assist triage, not replace human labels for training/golden data.
3. **Evaluate the deployed artifact.** Gates run against the artifact that would actually serve.
4. **Promote on end-to-end booking-field accuracy from audio.** WER alone is insufficient.
5. **Golden set is sealed.** No training/tuning on golden data; changes are audited.
6. **Keep an unbiased random slice.** 3–5% of turns bypass failure filtering.
7. **Split by call, never by utterance.** Prevent leakage across train/eval splits.
8. **Consent and PII first.** Non-consented or card-containing data is excluded.
9. **Lineage everywhere.** Every example/model is traceable to source calls and build inputs.
10. **Rollback is one step.** Promotion and rollback are alias flips.
11. **Cheapest fix first.** Prefer vocab/rules and parser fixes before expensive STT retraining.

---

## Technology Stack

| Layer | Technology | Role |
|---|---|---|
| Language | **Python 3.11+** | All services, SDK, and tooling |
| API framework | **FastAPI** + **Uvicorn** | Ingest HTTP service with OpenAPI schema |
| Data validation | **Pydantic v2** / `pydantic-settings` | Typed models and per-component settings |
| Contract enforcement | **jsonschema** | Turn-event, booking, dataset-manifest, and report contracts |
| Configuration | **PyYAML**, typed settings (`VOICELOOP_*` prefixes) | Environment-driven component config |
| HTTP client | **httpx** | SDK transport, connector, and probe clients |
| Observability | **structlog** | Structured, timestamped service logs |
| Metadata store | **PostgreSQL 16** (Docker; in-memory fake in tests) | Turns, outcomes, receipts, lineage |
| Object storage | **MinIO** (S3-compatible; in-memory fake in tests) | Call audio and model artifacts |
| Experiment tracking | **MLflow 2.18** | Runs, artifacts, `@champion` / `@challenger` aliases |
| Review UI | Vanilla **HTML/CSS/JS** (deterministic build) | Offline review prototype, no network access |
| Dashboards | Static HTML/Markdown renderer | Offline operational snapshots with provenance labels |
| Quality tooling | **pytest** (+Hypothesis), **ruff**, **mypy**, **pre-commit** | Tests, lint, format, static types |
| Packaging | **hatchling** (pyproject) | Editable install, wheel builds |

Design choices worth noting:

- **Fake seams over live dependencies.** Postgres, S3, MLflow, and model backends are replaced by deterministic in-memory fakes so the full loop runs anywhere, offline, with reproducible results.
- **Schema-first contracts.** Every cross-service payload is pinned by a JSON Schema under [`schemas/`](./schemas/); ingest validates against the contract before persistence.
- **No hidden network.** The UI and dashboards are static builds; nothing phones home.

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **Docker** (for local Postgres, MinIO, MLflow)
- **PowerShell** commands below target Windows; equivalent `python -m ...` commands work on Bash.

### 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

### 2. Configure

```powershell
Copy-Item .env.example .env
```

Review `.env` before use. Defaults are for local development only.

### 3. Start Infrastructure

```powershell
docker compose up -d
docker compose ps
```

| Service | Default address | Purpose |
|---|---|---|
| Postgres | `localhost:5432` | Metadata, events, outcomes, lineage |
| MinIO API | `localhost:9000` | S3-compatible object storage |
| MinIO Console | `localhost:9001` | Object storage admin UI |
| MLflow | `localhost:5000` | Experiment tracking / model registry |

### 4. Run Ingest API

```powershell
.\.venv\Scripts\python.exe -m uvicorn services.ingest.app:app --reload --port 8000
```

### 5. Verify

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy .
```

---

## User Guide

This guide walks through the VoiceLoop workflow from local setup to release governance. Where the current repository provides a reference/fake seam rather than a production integration, it is labeled clearly.

### 1. Prepare Your Environment

Create your local env file and inspect defaults:

```powershell
Copy-Item .env.example .env
Get-Content .env
```

Key variables (see [Configuration](#configuration)):

- `VOICELOOP_PG_DSN` / `POSTGRES_*` — metadata storage
- `MINIO_*` / `MINIO_BUCKET` — object storage
- `MLFLOW_*` — tracking/registry
- `VOICELOOP_INGEST_*` — ingest service settings

**Best practice:** keep secrets out of git; use environment-specific secret management outside local dev.

### 2. Start Local Infrastructure

```powershell
docker compose up -d
```

Check health/status:

```powershell
docker compose ps
```

Stop services:

```powershell
docker compose down
```

Use `docker compose down -v` only when you intentionally want to delete local volumes.

### 3. Run the Ingest API

Start the API locally:

```powershell
.\.venv\Scripts\python.exe -m uvicorn services.ingest.app:app --reload --port 8000
```

Health check:

```bash
curl http://localhost:8000/healthz
```

The ingest service validates events against [`schemas/turn_event.schema.json`](./schemas/turn_event.schema.json) and is designed to be fail-open for callers.

### 4. Send Turn Events

Send a turn event as soon as the agent has STT/parser output for a user utterance.

```bash
curl -X POST http://localhost:8000/v1/turns \
  -H "Content-Type: application/json" \
  -d '{
    "event_id": "3f2504e0-4f89-41d3-9a0c-0305e82c3301",
    "call_id": "call-0001",
    "turn_index": 0,
    "consent": {"recording": true, "training": true},
    "audio": {
      "uri": "s3://voiceloop-artifacts/calls/call-0001/turn-0.wav",
      "sample_rate_hz": 8000,
      "channels": 1
    },
    "stt": {
      "text": "I need a room for two nights",
      "words": [{"w": "two", "start_ms": 900, "end_ms": 1100, "conf": 0.62}]
    },
    "parser": {
      "input_text": "I need a room for two nights",
      "output": {"nights": 2},
      "schema_valid": true
    }
  }'
```

**What to capture:**

- Original audio as received by STT (preserve sample rate, e.g. 8 kHz telephony)
- STT hypothesis and word confidences/decoder stats
- Parser input/output and schema validity
- Dialogue context (expected slot, timezone, reference date)
- Model/version identifiers
- Consent flags

### 5. Attach Call Outcomes

Outcomes are merged later by `call_id`. They provide high-value supervision (e.g., parser output vs. final booking record).

```bash
curl -X PATCH http://localhost:8000/v1/calls/call-0001/outcome \
  -H "Content-Type: application/json" \
  -d '{
    "status": "edited_by_staff",
    "final_record": {
      "check_in": "2026-12-10",
      "check_out": "2026-12-12",
      "guests": 2,
      "room_type": "double",
      "guest_name": "Alex Example"
    },
    "updated_at": "2026-12-01T10:00:00Z"
  }'
```

### 6. Integrate the Python SDK

Use the SDK to log turns without risking live-call latency or exceptions.

```python
from sdk import InMemoryTransport, SdkClient, SdkSettings, log_turn

client = SdkClient(settings=SdkSettings(), transport=InMemoryTransport())

status = log_turn(
    {
        "event_id": "3f2504e0-4f89-41d3-9a0c-0305e82c3301",
        "call_id": "call-0001",
        "turn_index": 0,
        "audio": {"uri": "s3://bucket/call-0001/turn-0.wav", "sample_rate_hz": 8000},
        "stt": {"text": "Book a room for two nights"},
    },
    client=client,
)

# Diagnostic only. Do not branch call-path behavior on this value.
print(status)
```

Preserve native audio format:

```python
from sdk import capture_wav

audio = capture_wav("./call.wav", uri="s3://bucket/call.wav")
payload_audio = audio.event_audio()  # keeps original sample rate/channels
```

See [`sdk/README.md`](./sdk/README.md) for retries, circuit breaker, queue behavior, and Pipecat integration.

### 7. Triage Failures

Triage prioritizes turns that are likely to improve the system.

**Signals used by the reference implementation:**

- Low STT word confidence / decoder anomalies
- Schema-invalid or low-probability parser output
- Repair behavior (corrections, re-asks, transfers)
- Parser output vs. final booking record mismatch (high weight)
- Optional teacher-model disagreement (experimental/harness-gated)

**Queue controls:**

- 3–5% unbiased random sample retained
- Near-duplicate clustering
- Daily queue cap
- Per-turn score explanations

### 8. Review and Label

Review is a two-stage human workflow:

1. **Transcript correction** — listen to audio, correct hypothesis, inspect confidence cues/diff.
2. **Slot correction** — validate structured booking fields against schema/business rules.

**Routing labels:**

| Label | Meaning |
|---|---|
| `stt_wrong` | Speech recognition caused the error |
| `parser_wrong` | Transcript was usable; parser/slot extraction failed |
| `both_fine` | No actionable model error |
| `unusable_audio` | Audio cannot be reliably labeled |

#### Review UI Prototype

The repo includes a deterministic, offline review UI prototype for workflow exploration.

<p align="center">
  <img src="./docs/images/review-ui.jpg" alt="VoiceLoop review UI prototype" width="960" />
</p>

<p align="center"><em>Synthetic fixture stand-in only — not human usability evidence and not a production review tool.</em></p>

The screenshots below were captured from a live browser session driving the built prototype end-to-end (queue item selection, waveform playback, transcript correction, slot editing):

<p align="center">
  <img src="./docs/images/review-ui-live-waveform.png" alt="Review UI — fixture queue and synthetic waveform with low-confidence spans highlighted" width="960" />
</p>
<p align="center"><em>Fixture queue and synthetic waveform player. Red bars mark low-confidence token spans from fixture metadata — the reviewer's cue for where to re-listen.</em></p>

<p align="center">
  <img src="./docs/images/review-ui-live-correction.png" alt="Review UI — Stage 1 transcript correction and Stage 2 schema-generated slot form" width="960" />
</p>
<p align="center"><em>Two-stage review: Stage 1 corrects the transcript token hypothesis; Stage 2 validates structured booking fields against the booking schema.</em></p>

Run the prototype locally:

```powershell
.\.venv\Scripts\python.exe -m services.review_adapter.metrics.cli --output ui\data\p2_04_metrics_input.json
.\.venv\Scripts\python.exe -m ui.cli --verify-hashes
.\.venv\Scripts\python.exe -m ui.cli --go-no-go --metrics ui\data\p2_04_metrics_input.json --output ui\data\go_no_go_report.json
.\.venv\Scripts\python.exe -m ui.cli --build
```

Open `ui/index.html` in a browser.

### 9. Build Training Datasets

Reviewed items can produce up to three training examples:

1. `audio → corrected transcript` (STT)
2. `corrected transcript → slots` (clean parser)
3. `noisy hypothesis → slots` (robust parser)

**Dataset safeguards:**

- Split by `call_id`, never by utterance
- Exclude golden and regression leakage
- Mix replay data to reduce forgetting
- Drop non-consented and card/PII-sensitive rows
- Emit content-hashed manifests and filter counts
- Export NeMo JSONL, Hugging Face, and SFT JSONL formats

Key paths: `services/datasets/`, `schemas/dataset_manifest.schema.json`.

### 10. Train Candidate Models

VoiceLoop uses an adaptation ladder: apply the cheapest safe fix first.

| Tier | Fix | Typical use | Risk |
|---:|---|---|---|
| 1 | Vocab/rules/normalization | Misheard names, formatting, aliases | Low |
| 2 | Parser retrain (LoRA/slot-filler) | Structured extraction errors | Low–Medium |
| 3 | STT fine-tune with replay | Repeated acoustic/STT failure classes | Medium |
| 4 | Base-model swap | Better upstream model available | Medium–High |

**Current implementation note:** trainer paths in this repo are reference/fake-seam implementations for deterministic validation. Real GPU/runtime/model training integration is still required.

### 11. Evaluate and Gate

Evaluation lives in `services/evalgate/`. A candidate is promotable only when it passes artifact-level checks.

**Primary metrics:**

- **End-to-end booking-field accuracy from audio** (primary)
- WER
- Entity-level error (names, dates, numbers)
- Parser slot F1
- Schema-valid rate

**Gate expectations:**

- Margin over champion on primary metric
- No critical-slice regressions
- Bootstrap confidence intervals / statistical caution on small sets
- Evaluate the converted/deployable artifact
- STT promotion requires fresh shadow evidence

Reports conform to [`schemas/report.schema.json`](./schemas/report.schema.json).

### 12. Release, Shadow, Canary, and Rollback

Release controls are under `services/release/`.

| Mechanism | Purpose |
|---|---|
| **Alias sync** | Poll `@champion`, verify/download artifact, atomically swap |
| **Shadow mode** | Run candidate on live traffic silently; no user impact |
| **Canary** | Route small traffic share; monitor outcome metrics |
| **Rollback** | One-step alias flip / exact-version revert |

> Current release flows are deterministic rehearsal seams. Do not interpret them as live-production promotion evidence.

### 13. Monitor Operations

Generate a static local dashboard from fixture/snapshot data:

```powershell
.\.venv\Scripts\python.exe -m infra.dashboards.cli --output .artifacts\dashboards\local.html
```

Markdown output:

```powershell
.\.venv\Scripts\python.exe -m infra.dashboards.cli --output .artifacts\dashboards\local.md --format markdown
```

<p align="center">
  <img src="./docs/images/dashboard-live.png" alt="VoiceLoop local dashboard — live browser session" width="960" />
</p>

<p align="center"><em>Local dashboard artifact rendered from synthetic/example data with explicit provenance and staleness labels.</em></p>

Dashboard properties:

- Offline and deterministic for given inputs
- Explicit provenance/timestamps/synthetic-stale flags
- No promotion/rollback controls
- Unknown values are shown as unknown (never fabricated)

See [`infra/dashboards/README.md`](./infra/dashboards/README.md).

### 14. Govern Data and Handle Deletions

Governance is a first-class part of the loop.

| Control | Implementation area | Status |
|---|---|---|
| Consent gating | `services/ingest/consent/`, dataset filters | Implemented/reference |
| PII/card screening | dataset filters, redaction seams | Implemented/reference |
| Redaction/pseudonymization | `services/datasets/redaction/` | Fake-seam/reference |
| Retention | retention job seams | Engineering placeholder |
| Lineage | dataset lineage / deletion reporting | Implemented/reference |
| Deletion workflow | tombstone/flag/audit, impacted model report | Reference; no physical deletion claim |
| Access roles | reviewer / ML engineer / admin | Reference/fake seams |

Operational runbooks live in [`docs/runbooks/`](./docs/runbooks/). They are executable rehearsals; human follow-through acceptance remains open.

---

## Live Verification

The following end-to-end verification was executed against this repository on **2026-12-02** (Windows, Python 3.14, no external services — all in-memory fakes):

### Quality Gates — all passing

| Gate | Result |
|---|---|
| `pytest` (unit + integration) | ✅ **1462 passed**, 1 skipped, 0 failed (~3.5 min) |
| `ruff check` + `ruff format --check` | ✅ All 627 files clean |
| `mypy` (strict-ish config) | ✅ No issues in 521 source files |

### Live Ingest API (real HTTP, running server)

| Scenario | Expected | Observed |
|---|---|---|
| `GET /healthz` | Liveness + queue counters | `200` `{status: ok, queued: 0, ...}` |
| `POST /v1/turns` (valid event) | Queued receipt | `200` `{status: queued, audio_state: pending}` |
| Duplicate `POST /v1/turns` (same `event_id`) | Idempotent hit, no duplicate write | `X-VoiceLoop-Idempotent: hit` header returned |
| Malformed `POST /v1/turns` (missing required fields) | Contract rejection | `422` with `{code: validation_error, message, details}` |
| `POST /v1/audio/uploads` | Presigned/fake upload URL | `200` upload id + 900 s expiry + `PUT` target |
| `PATCH /v1/calls/{id}/outcome` | Outcome merged at call level | `200`; visible in subsequent call fetch |
| `GET /v1/calls/{id}` | All turns + merged outcome | 2 turns, `outcome.status: edited_by_staff`, final record fields intact |
| `POST /v1/otel/spans` (span missing audio URI) | Rejected with actionable reason | `422` `"missing or empty audio URI"` |
| `POST /v1/otel/spans` (complete span attributes) | Span mapped to turn event | `200` queued |

### SDK and Pipeline CLIs (real invocation)

| Component | Command | Result |
|---|---|---|
| Python SDK | `log_turn(...)` via `SdkClient` + `InMemoryTransport` | `status: accepted` |
| Review metrics | `python -m services.review_adapter.metrics.cli` | Synthetic P2-04 metrics emitted (72 items; routing-label distribution recorded) |
| Go/no-go gate | `python -m ui.cli --go-no-go` | Deterministic `no_go_fail_closed` decision with explicit reasons — no silent pass |
| Review UI build | `python -m ui.cli --verify-hashes && --build` | Hashes verified; `ui/index.html` built |
| Dashboard | `python -m infra.dashboards.cli --output .artifacts/dashboards/local.html` | Static dashboard rendered with provenance/staleness labels |
| Shadow comparison | `python -m services.release.shadow.cli` | Candidate vs champion deltas computed; `promotion_decision: not_evaluated` |
| Redaction / governance | `python -m services.datasets.redaction.cli redact` | 36 turns processed, 1 consent-denied turn dropped, 0 PII spans remaining, compliance status `OPEN` |

### Live UI session (browser-driven)

The built review UI and dashboard were opened in a real browser and exercised by driving the controls: queue item selection, waveform playback with speed/loop controls, Stage 1 transcript correction, Stage 2 slot edits, and go/no-go panel inspection. Screenshots captured during that session are embedded in sections [8](#8-review-and-label) and [13](#13-monitor-operations) above.

> **What this proves — and what it does not.** The verification confirms the reference loop works end-to-end with deterministic seams and that quality gates hold. It does **not** claim production readiness: no real Postgres/S3/GPU, no real human labels, no live traffic. See [Known Limitations](#known-limitations).

---

## API Quick Reference

### Ingest Service

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/turns` | Ingest turn event (idempotent by `event_id`) |
| `GET` | `/v1/turns/{event_id}` | Fetch turn + receipt |
| `GET` | `/v1/calls/{call_id}` | Fetch call, turns, merged outcome |
| `PATCH` | `/v1/calls/{call_id}/outcome` | Merge late-arriving outcome |
| `POST` | `/v1/audio/uploads` | Create presigned/local-fake audio upload |
| `PUT` | `/v1/audio/objects/{key}` | Local fake upload path (dev/fake store) |
| `POST` | `/v1/otel/spans` | OpenTelemetry span ingest |
| `GET` | `/healthz` | Liveness/queue counters |

### Common Local Commands

```powershell
# Start ingest API
.\.venv\Scripts\python.exe -m uvicorn services.ingest.app:app --reload --port 8000

# Build local dashboard
.\.venv\Scripts\python.exe -m infra.dashboards.cli --output .artifacts\dashboards\local.html

# Build review UI prototype
.\.venv\Scripts\python.exe -m ui.cli --verify-hashes
.\.venv\Scripts\python.exe -m ui.cli --build

# Check runbook structure
.\.venv\Scripts\python.exe docs\runbooks\check_walkthroughs.py
```

---

## Configuration

### Root `.env` Variables

| Variable | Default (dev) | Purpose |
|---|---|---|
| `VOICELOOP_ENV` | `dev` | Environment name |
| `POSTGRES_DB` | `voiceloop` | Postgres database |
| `POSTGRES_USER` | `voiceloop` | Postgres user |
| `POSTGRES_PASSWORD` | `dev-only-change-me` | Local dev password |
| `POSTGRES_PORT` | `5432` | Postgres port |
| `VOICELOOP_PG_DSN` | `postgresql+psycopg2://...` | SQLAlchemy/Postgres DSN |
| `MINIO_ROOT_USER` | `voiceloop_dev` | MinIO user |
| `MINIO_ROOT_PASSWORD` | `dev-only-change-me` | MinIO password |
| `MINIO_PORT` | `9000` | MinIO API port |
| `MINIO_CONSOLE_PORT` | `9001` | MinIO console port |
| `MINIO_BUCKET` | `voiceloop-artifacts` | Artifact/audio bucket |
| `MLFLOW_PORT` | `5000` | MLflow port |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow tracking URI |

### Component-Specific Settings

Components use typed settings with `VOICELOOP_<COMPONENT>_*` prefixes. Refer to component READMEs for exact keys:

- [`services/ingest/README.md`](./services/ingest/README.md)
- [`sdk/README.md`](./sdk/README.md)
- [`infra/dashboards/README.md`](./infra/dashboards/README.md)
- [`ui/README.md`](./ui/README.md)
- Service-level READMEs under [`services/`](./services/)

---

## Repository Layout

```text
.
├── docs/                    # Progress, contracts, compliance, runbooks, handoffs
├── infra/                   # Docker/pipelines/dashboards
├── schemas/                 # JSON Schemas and contract artifacts
├── sdk/                     # Python SDK, Pipecat integration, connectors
├── services/
│   ├── datasets/            # Golden sets, manifests, exports, redaction, augmentation
│   ├── evalgate/            # Metrics, gate logic, artifact tests, benchmarks
│   ├── ingest/              # FastAPI ingest, consent, fail-open behavior
│   ├── projects/            # Project scoping seams
│   ├── release/             # Alias sync, shadow, canary
│   ├── review_adapter/      # Review adapter and review metrics
│   ├── trainers/            # Trainer core, parser, whisper, nemo, vocab
│   └── triage/              # Scoring, queueing, teacher signal
├── tests/                   # Unit/integration tests and synthetic fixtures
├── ui/                      # Deterministic review UI prototype
├── voiceloop_common/        # Shared utilities/settings
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

---

## Development Workflow

### Quality Gates

Run before opening/merging changes:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy .
```

### Working Conventions

- Read [`context.md`](./context.md) before making changes; it defines invariants and contracts.
- Keep cross-service contracts in [`schemas/`](./schemas/) and document changes in [`docs/CHANGELOG.md`](./docs/CHANGELOG.md).
- Do not commit real guest audio, transcripts, or secrets.
- Prefer small, task-scoped PRs with tests.
- Use Conventional Commits.

### Useful Entry Points

```powershell
# Ingest
.\.venv\Scripts\python.exe -m uvicorn services.ingest.app:app --reload --port 8000

# Dashboards
.\.venv\Scripts\python.exe -m infra.dashboards.cli --output .artifacts\dashboards\local.html

# Review UI prototype
.\.venv\Scripts\python.exe -m ui.cli --build

# Runbook check
.\.venv\Scripts\python.exe docs\runbooks\check_walkthroughs.py
```

---

## Documentation Map

| Document | Purpose |
|---|---|
| [`context.md`](./context.md) | Source of truth for invariants, contracts, and agent working agreement |
| [`roadmap.md`](./roadmap.md) | Phased implementation plan, task IDs, acceptance criteria |
| [`docs/PROGRESS.md`](./docs/PROGRESS.md) | Lead-reviewed progress and checkpoint status |
| [`docs/contracts.md`](./docs/contracts.md) | Interface contracts and schema expectations |
| [`docs/compliance.md`](./docs/compliance.md) | Compliance checklist (OPEN; no legal conclusions) |
| [`docs/runbooks/README.md`](./docs/runbooks/README.md) | Operations runbooks (synthetic rehearsals; human follow-through OPEN) |
| [`docs/baseline.md`](./docs/baseline.md) | Baseline measurement notes (synthetic stand-in where noted) |

---

## Known Limitations

- **Not production-ready.** Many components use deterministic fake seams for safe development and testing.
- **No real human review evidence in-repo.** Review UI and metrics flows are prototype/reference unless backed by real studies.
- **No real model/runtime/GPU validation claimed by default.** Trainer/eval/release integrations require production backends.
- **Synthetic fixtures are not production baselines.** Golden/baseline artifacts must be replaced with audited human-reviewed data before production use.
- **Compliance is open.** AI Act/GDPR/retention/legal decisions require counsel review.
- **Runbook acceptance is open.** Independent human follow-through is required before treating runbooks as operationally validated.

---

## License

TBD. Confirm licensing with the repository owner before external distribution.