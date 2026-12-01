# VoiceLoop

A human-in-the-loop improvement system for voice agents. VoiceLoop captures real call turns, finds the ones the agent got wrong, routes them to human reviewers, turns corrections into training data, retrains STT and parser models, and only releases a new model after it passes an evaluation gate.

> **Status:** active reference implementation in a **provisional, synthetic-fixture scope**.  
> The core loop is implemented end to end with deterministic fake seams and committed synthetic fixtures. It is **not production-ready**: real audio/telephony, real model backends, real review tooling, live registries, human-label workflows, and legal/compliance sign-off remain open. See [`docs/PROGRESS.md`](./docs/PROGRESS.md) and [`roadmap.md`](./roadmap.md).

---

## Contents

- [Why VoiceLoop](#why-voiceloop)
- [Architecture](#architecture)
- [Core Principles](#core-principles)
- [Quick Start](#quick-start)
- [User Guide](#user-guide)
  - [1. Configure the environment](#1-configure-the-environment)
  - [2. Start local infrastructure](#2-start-local-infrastructure)
  - [3. Ingest call turns](#3-ingest-call-turns)
  - [4. Attach outcomes](#4-attach-outcomes)
  - [5. Integrate with the Python SDK](#5-integrate-with-the-python-sdk)
  - [6. Triage and review queue](#6-triage-and-review-queue)
  - [7. Review workflow](#7-review-workflow)
  - [8. Build datasets](#8-build-datasets)
  - [9. Train models](#9-train-models)
  - [10. Evaluate and gate releases](#10-evaluate-and-gate-releases)
  - [11. Release, shadow, and rollback](#11-release-shadow-and-rollback)
  - [12. Monitor with dashboards](#12-monitor-with-dashboards)
  - [13. Governance and deletion requests](#13-governance-and-deletion-requests)
- [Configuration Reference](#configuration-reference)
- [Project Layout](#project-layout)
- [Development](#development)
- [Runbooks and Operations Docs](#runbooks-and-operations-docs)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Why VoiceLoop

Training is the easy part. What decides whether the loop actually improves a voice agent is:

1. **What you capture** from each call turn.
2. **Which failures reach a human** reviewer.
3. **The gate** a new model must pass before it touches a live call.

VoiceLoop is designed around those three decisions. It treats the voice agent as an external system and adds a fail-open improvement loop around it.

```mermaid
flowchart LR
    A[Voice Agent] -->|turn events| B[Ingest + Storage]
    B --> C[Triage]
    C -->|review queue| D[Human Review]
    D --> E[Dataset Builder]
    E --> F[Training Plane]
    F --> G[Eval Gate]
    G -->|pass| H[Shadow / Canary / Release]
    H -->|@champion| A
    G -->|fail| I[No promotion]
    D --> J[Golden / Regression Sets]
    J --> G
```

## Architecture

The repository includes the original architecture sketch used during design:

<p align="center">
  <img src="./voice_agent_improvement_loop_architecture.svg" alt="VoiceLoop architecture diagram" width="920" />
</p>

### End-to-end flow

| Stage | Responsibility | Main paths |
|---|---|---|
| Capture | Receive turn events, audio references, STT/parser metadata, outcomes | `sdk/`, `services/ingest/` |
| Triage | Score failures, sample, cluster duplicates, cap queue | `services/triage/` |
| Review | Present transcript/slot correction workflow; capture routing labels | `services/review_adapter/`, `ui/` |
| Datasets | Build versioned, hashed datasets with consent/PII filters and split rules | `services/datasets/` |
| Training | Run trainer plugins for parser/STT/vocab experiments | `services/trainers/` |
| Evaluation | Compute metrics, CIs, slice checks, artifact/gate decisions | `services/evalgate/` |
| Release | Sync aliases, shadow/canary checks, rollback | `services/release/` |
| Governance | Consent, PII, redaction, retention, lineage, deletion workflow | `services/ingest/consent/`, `services/datasets/redaction/`, `docs/runbooks/` |

## Core Principles

These invariants are defined in [`context.md`](./context.md) and are treated as non-negotiable:

- **Never in the call path.** Integrations are async/fail-open; VoiceLoop must not break live calls.
- **A human listens to audio.** Automated judges can assist triage, but training/golden labels require human review.
- **Evaluate the deployed artifact.** Gates target the artifact that would actually serve.
- **Promote on end-to-end booking-field accuracy from audio.** WER alone is not sufficient.
- **Golden set is sealed.** No training/tuning on golden data; changes are audited.
- **Keep an unbiased random slice.** 3–5% of turns bypass failure filtering.
- **Split by call, never by utterance.** Prevent speaker/call leakage.
- **Consent and PII first.** Non-consented or card-containing data is excluded.
- **Lineage everywhere.** Examples trace to calls; models trace to datasets/code/artifacts.
- **Rollback is one step.** Promotion/rollback is an alias flip.
- **Cheapest fix first.** Prefer vocab/rules and parser fixes before expensive STT retraining.

## Quick Start

### Prerequisites

- Python 3.11+
- Docker (for local Postgres/MinIO/MLflow stack)
- PowerShell examples below use Windows paths; Bash equivalents work with the same Python module commands.

### 1. Create a virtual environment and install dependencies

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

### 2. Configure local environment

```powershell
Copy-Item .env.example .env
```

Review `.env` before starting services. The defaults are development-only values.

### 3. Start infrastructure

```powershell
docker compose up -d
```

The local stack includes:

| Service | Default URL / Port | Purpose |
|---|---|---|
| Postgres | `localhost:5432` | Metadata, events, outcomes, lineage |
| MinIO | `localhost:9000` (API), `localhost:9001` (console) | S3-compatible object storage for audio/artifacts |
| MLflow | `localhost:5000` | Experiment tracking and model registry |

### 4. Run the ingest API

```powershell
.\.venv\Scripts\python.exe -m uvicorn services.ingest.app:app --reload --port 8000
```

### 5. Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy .
```

## User Guide

This guide describes the intended workflow and the currently implemented reference seams. Where a component is a synthetic/fake stand-in, it is called out explicitly.

### 1. Configure the environment

Start from `.env.example`. Key settings:

```dotenv
VOICELOOP_ENV=dev
POSTGRES_DB=voiceloop
POSTGRES_USER=voiceloop
POSTGRES_PASSWORD=dev-only-change-me
VOICELOOP_PG_DSN=postgresql+psycopg2://voiceloop:dev-only-change-me@postgres:5432/voiceloop
MINIO_ROOT_USER=voiceloop_dev
MINIO_ROOT_PASSWORD=dev-only-change-me
MINIO_BUCKET=voiceloop-artifacts
MLFLOW_TRACKING_URI=http://localhost:5000
```

Use typed settings objects/environment variables; do not commit secrets.

### 2. Start local infrastructure

```powershell
docker compose up -d
docker compose ps
```

To stop:

```powershell
docker compose down
```

Add `-v` only when you intentionally want to remove local volumes.

### 3. Ingest call turns

The ingest service validates turn events against `schemas/turn_event.schema.json`.

**Endpoint:** `POST /v1/turns`

Minimal example:

```bash
curl -X POST http://localhost:8000/v1/turns \
  -H "Content-Type: application/json" \
  -d '{
    "event_id": "3f2504e0-4f89-41d3-9a0c-0305e82c3301",
    "call_id": "call-0001",
    "turn_index": 0,
    "consent": {"recording": true, "training": true},
    "audio": {"uri": "s3://voiceloop-artifacts/calls/call-0001/turn-0.wav", "sample_rate_hz": 8000},
    "stt": {"text": "I need a room for two nights"},
    "parser": {"input_text": "I need a room for two nights", "output": {"guests": 2}, "schema_valid": true}
  }'
```

Useful ingest endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/turns` | Ingest a turn event (idempotent on `event_id`) |
| `GET` | `/v1/turns/{event_id}` | Fetch stored turn and receipt |
| `GET` | `/v1/calls/{call_id}` | Fetch call, turns, and merged outcome |
| `PATCH` | `/v1/calls/{call_id}/outcome` | Merge late-arriving call outcome |
| `POST` | `/v1/audio/uploads` | Request presigned/local fake upload |
| `POST` | `/v1/otel/spans` | Ingest OpenTelemetry span payloads |
| `GET` | `/healthz` | Health and queue counters |

**Fail-open behavior:** handlers validate, enqueue, and return quickly. Storage failures are surfaced through receipts/metrics, not by breaking callers.

### 4. Attach outcomes

Outcomes arrive later and are merged by `call_id`. They are important because booking-record mismatch is a high-value triage signal.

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

### 5. Integrate with the Python SDK

The SDK is designed to be safe in the call path: no validation/network exceptions should reach the caller.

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
print(status)  # diagnostic; do not branch live-call behavior on it
```

Audio helpers preserve native sample rate (important for 8 kHz telephony):

```python
from sdk import capture_wav

audio = capture_wav("./call.wav", uri="s3://bucket/call.wav")
event_audio = audio.event_audio()
```

See [`sdk/README.md`](./sdk/README.md) for transport, circuit breaker, queue, and Pipecat integration details.

### 6. Triage and review queue

Triage combines cheap, explainable signals:

- low word confidence / decoder stats
- schema-invalid or low-probability parse
- repair behavior ("no, I said...", re-asks, transfer)
- parser vs. final booking-record mismatch (highest weight)
- optional teacher-model disagreement (experimental/harness-gated in P4-04)

Operational rules:

- keep a 3–5% random unbiased slice
- cluster near-duplicates
- cap daily queue size
- store per-turn score explanations

### 7. Review workflow

The review workflow has two stages:

1. **Transcript correction** — listen to audio, edit hypothesis, see diff/confidence cues.
2. **Slot correction** — fill/verify booking-schema slots, with validators.

Routing labels:

- `stt_wrong`
- `parser_wrong`
- `both_fine`
- `unusable_audio`

#### Review UI prototype (synthetic stand-in)

The repository includes a deterministic, offline review UI prototype in [`ui/`](./ui/). It is **not** human-usability evidence and has no production audio/network behavior.

<p align="center">
  <img src="./docs/images/review-ui.jpg" alt="VoiceLoop review UI prototype screenshot" width="920" />
</p>

Run locally:

```powershell
.\.venv\Scripts\python.exe -m services.review_adapter.metrics.cli --output ui\data\p2_04_metrics_input.json
.\.venv\Scripts\python.exe -m ui.cli --verify-hashes
.\.venv\Scripts\python.exe -m ui.cli --go-no-go --metrics ui\data\p2_04_metrics_input.json --output ui\data\go_no_go_report.json
.\.venv\Scripts\python.exe -m ui.cli --build
```

Then open `ui/index.html`.

### 8. Build datasets

Dataset building turns reviewed items into training examples:

1. `audio -> corrected transcript` (STT)
2. `corrected transcript -> slots` (clean parser)
3. `noisy hypothesis -> slots` (robust parser)

Dataset rules:

- split by `call_id`, never by utterance
- exclude golden and regression leakage
- keep replay data for stability
- drop non-consented rows and card/PII-sensitive rows
- emit content-hashed manifests and filter counts
- export NeMo JSONL / Hugging Face / SFT JSONL

Relevant areas: `services/datasets/`, `schemas/dataset_manifest.schema.json`.

### 9. Train models

Training is implemented behind plugin interfaces and deterministic fake seams in this reference repo.

| Trainer area | Purpose | Status note |
|---|---|---|
| `services/trainers/vocab/` | Phrase boosts, alias tables, post-ASR normalization | Cheapest first-line fixes |
| `services/trainers/parser/` | Parser LoRA / slot-filler training seams | Synthetic/fixture stand-in |
| `services/trainers/whisper/` | Whisper fine-tune/conversion seams | Fake-only; real GPU/runtime pending |
| `services/trainers/nemo/` | NeMo/Parakeet training seams | Fake-only; real backend pending |

The adaptation ladder:

| Tier | Fix | Typical trigger |
|---:|---|---|
| 1 | Vocab/rules/normalization | Any clear vocab/normalization failure |
| 2 | Parser retrain | Few hundred verified examples |
| 3 | STT fine-tune with replay | Low thousands of utterances or repeated failure class |
| 4 | Base-model swap | Better model appears; re-benchmark on own data |

### 10. Evaluate and gate releases

Evaluation is handled by `services/evalgate/`.

Key metrics:

- WER
- entity-level error (names, dates, numbers)
- parser slot F1
- schema-valid rate
- **end-to-end booking-field accuracy from audio** (primary promotion metric)

Gate rules (engineering defaults; sign-off required before production use):

- margin over champion on primary metric
- no critical-slice regressions
- confidence intervals / bootstrap-aware comparisons
- evaluate converted/deployable artifact
- STT promotion requires fresh shadow evidence

Reports conform to `schemas/report.schema.json` and include provenance/slice details.

### 11. Release, shadow, and rollback

Release components live under `services/release/`.

- **Alias sync**: poll MLflow `@champion`, download/verify artifact, atomic swap.
- **Shadow mode**: mirror live turn audio to candidate without affecting calls.
- **Canary**: bounded traffic split with automatic rollback on regression.
- **Rollback**: one-step alias flip / exact-version revert.

> These are deterministic fake-seam rehearsals in the current repo state. No live traffic promotion decision is claimed.

### 12. Monitor with dashboards

Generate a static local dashboard from fixture/snapshot data:

```powershell
.\.venv\Scripts\python.exe -m infra.dashboards.cli --output .artifacts\dashboards\local.html
```

Or Markdown:

```powershell
.\.venv\Scripts\python.exe -m infra.dashboards.cli --output .artifacts\dashboards\local.md --format markdown
```

<p align="center">
  <img src="./docs/images/dashboard.jpg" alt="VoiceLoop local dashboard screenshot" width="920" />
</p>

Dashboard characteristics:

- offline/static, deterministic for given inputs
- explicit provenance, timestamps, synthetic/stale labels
- no promotion/rollback controls
- unknown values rendered as unknown, never fabricated

See [`infra/dashboards/README.md`](./infra/dashboards/README.md).

### 13. Governance and deletion requests

Governance controls are built into the design and partially implemented as fake-seam/reference flows:

- **Consent gates**: recording/training eligibility checks.
- **PII screening**: transcript/card detection; redaction/pseudonymization seams.
- **Retention**: raw-audio retention job seam (engineering placeholder).
- **Lineage**: training example ↔ call ↔ affected models.
- **Deletion workflow**: tombstone/flag/audit; no physical-deletion claim.
- **Access control**: reviewer / ML engineer / admin capability matrix.

Operational runbooks are in [`docs/runbooks/`](./docs/runbooks/). They are executable rehearsals, but human follow-through acceptance is still open.

## Configuration Reference

### Root environment variables (`.env.example`)

| Variable | Default | Description |
|---|---|---|
| `VOICELOOP_ENV` | `dev` | Environment name |
| `POSTGRES_DB` | `voiceloop` | Postgres database |
| `POSTGRES_USER` | `voiceloop` | Postgres user |
| `POSTGRES_PASSWORD` | `dev-only-change-me` | Dev-only password |
| `POSTGRES_PORT` | `5432` | Postgres port |
| `VOICELOOP_PG_DSN` | `postgresql+psycopg2://...` | SQLAlchemy/Postgres DSN |
| `MINIO_ROOT_USER` | `voiceloop_dev` | MinIO root user |
| `MINIO_ROOT_PASSWORD` | `dev-only-change-me` | MinIO dev password |
| `MINIO_PORT` | `9000` | MinIO API port |
| `MINIO_CONSOLE_PORT` | `9001` | MinIO console port |
| `MINIO_BUCKET` | `voiceloop-artifacts` | Artifact/audio bucket |
| `MLFLOW_PORT` | `5000` | MLflow port |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow tracking URI |

### Component settings

Components use `VOICELOOP_<COMPONENT>_*` prefixes through typed settings. Check each component README for exact keys:

- `services/ingest/README.md`
- `sdk/README.md`
- `infra/dashboards/README.md`
- `services/*/README.md`

## Project Layout

```text
.
├── docs/                    # Progress, contracts, compliance, runbooks, handoffs
├── infra/                   # Compose/pipelines/dashboards
├── schemas/                 # JSON Schemas and contract artifacts
├── sdk/                     # Python SDK, Pipecat observer, connectors
├── services/
│   ├── datasets/            # Golden sets, manifests, exports, redaction, augmentation
│   ├── evalgate/            # Metrics, gate, artifact tests, benchmarks
│   ├── ingest/              # FastAPI ingest, consent, fail-open seams
│   ├── projects/            # Project scoping seams
│   ├── release/             # Sync, shadow, canary
│   ├── review_adapter/      # Review adapter and metrics
│   ├── trainers/            # Trainer core, parser, whisper, nemo, vocab
│   └── triage/              # Scoring, queue, teacher signal
├── tests/                   # Unit/integration tests and fixtures
├── ui/                      # Deterministic review UI prototype
├── voiceloop_common/        # Shared settings/utilities
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

## Development

### Quality gates

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy .
```

### Useful local commands

```powershell
# Ingest API
.\.venv\Scripts\python.exe -m uvicorn services.ingest.app:app --reload --port 8000

# Dashboards
.\.venv\Scripts\python.exe -m infra.dashboards.cli --output .artifacts\dashboards\local.html

# Review UI prototype
.\.venv\Scripts\python.exe -m ui.cli --verify-hashes
.\.venv\Scripts\python.exe -m ui.cli --build

# Runbook static checker
.\.venv\Scripts\python.exe docs\runbooks\check_walkthroughs.py
```

### Contribution conventions

- Read [`context.md`](./context.md) before making changes.
- Keep cross-service contracts in `schemas/` and update docs on contract changes.
- Do not commit real guest audio/transcripts or secrets.
- Prefer small, task-scoped changes with tests.
- Use Conventional Commits.

## Runbooks and Operations Docs

- [`docs/PROGRESS.md`](./docs/PROGRESS.md) — lead-reviewed status and checkpoint notes.
- [`roadmap.md`](./roadmap.md) — phased task plan and acceptance criteria.
- [`context.md`](./context.md) — invariants, contracts, and working agreement.
- [`docs/runbooks/README.md`](./docs/runbooks/README.md) — operations runbooks (synthetic rehearsal; human follow-through OPEN).
- [`docs/compliance.md`](./docs/compliance.md) — compliance checklist (OPEN; no final legal conclusions).

## Known Limitations

- **Not production-ready.** Many components are deterministic fake seams for safe iteration.
- **No real human review evidence** is included in this repo state.
- **No real model/runtime/GPU validation** is claimed by default.
- **Golden/baseline artifacts** in fixtures are synthetic stand-ins unless explicitly replaced by audited human-reviewed data.
- **Compliance is open.** AI Act/GDPR/counsel review items are tracked, not concluded.
- **Runbook acceptance is open.** Independent human follow-through is required.

## License

TBD. See repository owner for current licensing intent.
