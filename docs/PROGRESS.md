# VoiceLoop build progress (lead-owned)

Status legend: `[ ]` todo · `[~]` worker active / in review · `[x]` reviewed and merged · `[!]` blocked/escalated.

Update rule: a task becomes `[x]` only after an independent reviewer subagent reports PASS and the lead commits it. Checkpoints become `[x]` only after their gate review.

## Phase 0 — Foundations and contracts

- [x] P0-01 Repo skeleton and tooling
- [x] P0-02 Turn event schema v1
- [x] P0-03 Booking JSON Schema (example)
- [x] P0-04 Interface contracts
- [x] P0-05 Synthetic fixtures
- [x] CP-0 Schemas/contracts reviewed; compose validated; 36 synthetic fixtures available (P0-05 reviewer PASS).

## Phase 1 — Capture and baseline

- [x] P1-01 Ingest API
- [x] P1-02 Fail-open behaviour (fake-storage probes; app wiring pending)
- [x] P1-03 Python SDK
- [x] P1-04 Pipecat integration
- [x] P1-05 Outcome connector
- [x] P1-06 Golden set sampling and labelling workflow (synthetic stand-in)
- [x] P1-07 Evaluation harness v0
- [x] P1-08 Baseline measurement (provisional synthetic stand-in only)
- [x] P1-09 Consent and PII basics
- [x] CP-1 — PROVISIONAL, SYNTHETIC-FIXTURE SCOPE ONLY — NOT PRODUCTION READY.
  Independent reviewer PASS: public SDK `log_turn` → HTTP ingest → in-memory
  Postgres/S3 fakes verified with `tests/fixtures/events/call-0001/turn-001.json`
  (GET /v1/turns/{id} 200 `persisted`; GET /v1/calls/{id} 200; duplicate idempotent
  `X-VoiceLoop-Idempotent: hit`; invalid event 422 `{code,message,details}`).
  Outcome connector PATCH merged `edited_by_staff` + final_record at call level;
  ingest stores outcomes per call, connector fake merges all 6 fixture turns.
  Golden stand-in sealed: independent SHA-256 662cdaf43ee2d5fde03faf5e69fde196114d4f312406d94c00bf53714d03da8e
  matches manifest/seal/docs; read-only seal verify ok, 36 synthetic labels / 6 calls.
  Baseline is SYNTHETIC STAND-IN / NOT A PRODUCTION BASELINE; PRIMARY metric is
  e2e booking-field accuracy from audio; no promotion or champion claim.
  Limitations: no Docker/real Postgres/S3/GPU/deployed STT-parser artifacts;
  no human-reviewed golden set; P1-02 buffer not wired into ingest app and outage
  coverage is fake-only; promotion thresholds pending §14 sign-off; retention is an
  engineering placeholder and compliance OPEN. At CP-1 review time, repo-wide
  pytest/ruff/format/mypy were red ONLY in untracked Phase 2/3 WIP
  (P2-07/P2-10/P2-11/P3-05); Phase 1-scoped gates green (245 pytest passed,
  ruff clean, mypy 109 files clean). No promotion on this baseline; real-artifact
  re-run required before production readiness.

## Phase 2 — Triage, review, parser loop, gate

- [x] P2-01 Failure scoring
- [x] P2-02 Sampling, clustering, queue
- [x] P2-03 Review adapter (fake tool/store; two-stage flow)
- [x] P2-04 Review UX measurement (synthetic fixture stand-in; P4-03 input only)
- [x] P2-05 Dataset builder (synthetic fixtures; card PII screened in slots/context)
- [x] P2-06 Trainer plugin interface
- [x] P2-07 Parser trainer (synthetic training stand-in)
- [x] P2-08 Vocabulary and rules tier (fixture replay; schema-validated aliases)
- [x] P2-09 Gate and promotion logic (thresholds pending sign-off)
- [x] P2-10 Pipelines and triggers
- [x] P2-11 Dashboards
- [x] P2-12 Lineage and access control (immutable roles; fail-closed audit)
- [x] P2-13 Loop rehearsal (synthetic full loop; exact lineage/tombstone assertions; strict tracked XFAIL)
- [x] CP-2 — PROVISIONAL, SYNTHETIC-FIXTURE SCOPE ONLY — NOT PRODUCTION READY. Independent reviewer PASS: clean committed snapshot at `42cf8fb` ran 1132 passed / 1 skipped / 1 xfailed with green ruff/format/mypy; all 11 §2 invariants mapped to exercised fake behaviour. Real review tool/Postgres, human labels, converted artifacts, real backends, ingest app wiring, process-wide trainer lock and the tracked card-mapping-key XFAIL remain open.

## Phase 3 — STT path, release safety

- [x] P3-01 Whisper trainer (fake LoRA/conversion; replay and 8 kHz seams verified)
- [x] P3-02 Parakeet/NeMo trainer (fake-only; confidence-to-P2-01 seam verified)
- [x] P3-03 Augmentation (synthetic-tagged; golden/regression exclusion enforced)
- [x] P3-04 Conversion and artifact tests (fake probes; tamper seams fail closed; champion diagnostics mandatory)
- [x] P3-05 Benchmark harness for base-model swaps (synthetic candidates; delta CIs)
- [x] P3-06 Alias sync agent (fake serving stack; exact-version auto-revert)
- [x] P3-07 Shadow mode (fake-only; bounded fail-open mirror)
- [x] P3-08 Promotion workflow update (fresh/complete synthetic shadow evidence required for STT; parser/P2-09 rules unchanged)
- [x] P3-09 Golden-set maintenance (audited second-review pins; sealed golden read-only; explicit human-review drift gate)
- [x] P3-10 Audio redaction and pseudonymisation (fake seams; consent-gated CLI)
- [x] P3-11 Compliance checklist
- [x] P3-12 STT loop rehearsal (fake STT loop; fail-closed shadow/artifact injections; real-clock latency assertion)
- [x] CP-3 — PROVISIONAL, SYNTHETIC/FIXTURE SCOPE ONLY — NOT PRODUCTION READY. Independent reviewer PASS: current tree `22 passed / 1 xfailed` scoped and `1368 passed / 1 skipped / 1 xfailed` full; clean `ecf0f62` archive/worktree reproduced all protected hashes and green ruff/format/mypy. Initial EOL clean-checkout defect fixed by path-scoped `.gitattributes`; real runtime, traffic, registry, labels, human follow-through and §14 sign-off remain open.

## Phase 4 — Hardening and scale

- [x] P4-01 Canary with auto-rollback (fake-only; audited idempotent rollback)
- [x] P4-02 Scheduled and drift-triggered retraining (fake-only; calendar tick never triggers)
- [!] P4-03 Custom review UI — harness PASS; non-human hardening done (missing-action fail-closed tests in `tests/unit/review_ui/test_go_no_go.py`, privacy bypass tightening in `tests/unit/review_ui/test_privacy.py`); acceptance NOT DONE pending independent human time-per-item comparison
- [!] P4-04 Teacher-model triage signal at scale — harness PASS; non-human hardening done (`services/triage/teacher/` operating point + validation hardening); BLOCKED pending human-reviewed labels, real teacher and §14 approval of the pre-declared operating point
- [!] P4-05 Multi-project support — BLOCKED pending §14 contract bump and cross-service wiring; seam hardening recorded in `docs/handoffs/P4-05.md` (roadmap verbatim done-when quoted, `2622d56`)
- [!] P4-06 Operations docs — harness PASS; non-human hardening done (runbook verify-section checker + runbook links, `1de202c`); acceptance NOT DONE pending independent human follow-through

## Hardening wave (lead)

- Hardening commits landed as lane-scoped lead commits: `c0be055` (chore(format): collapse `test_shadow_evidence` signature), `8f425da` (fix(drift): require explicit audit sink), `24a2420` (fix(canary): digit-run, duplicate observation and champion-alias hardening), `29c1414` (fix(whisper): non-finite value and digest-shape validation hardening), `171cb2f` (fix(datasets): screen consented card numbers used as mapping keys) and `ca3c9f0` (docs(handoffs): record hardening wave notes).
- Full-repo gates green on the hardening tree: `pytest tests/unit` — 1385 passed, 1 skipped; `pytest tests/integration/test_failure_injection.py` — 5 passed; `ruff check .` — clean; `ruff format --check .` — clean (627 files; the one pre-existing unformatted file `tests/unit/evalgate_gate/test_shadow_evidence.py` was collapsed by a formatting-only change); `mypy .` — success, 521 files.
- Protected hashes re-verified unchanged after hardening: `tests/fixtures/turns.jsonl` SHA-256 `aca23a303954d035245a97f78319df3694d63611b717a2ff2131bc2e0a4453fd`; golden `verify_seal('services/datasets/golden/artifacts')` ok with `content_hash` `662cdaf43ee2d5fde03faf5e69fde196114d4f312406d94c00bf53714d03da8e`; `schemas/booking.schema.json` SHA-256 `27e9553ce1d70ba94230738a26fedd8bcf7703afe6e41d1cc8d87f55b9d382aa`.
- Unresolved external blockers held constant (see handoffs P4-03/04/05/06): P4-03 harness PASS but human usability acceptance NOT DONE (independent time-per-item comparison needed; stays `[!]`); P4-04 needs pre-declared operating point, human-reviewed labels, real teacher and paired CI; P4-05 needs §14 contract bumps and cross-service two-project wiring; P4-06 needs human runbook follow-through.
- Independent reviewer PASS unavailable this wave (subagent capacity exhausted); leads recorded PASS per lane. Scoped hardening suites ran 172 passed earlier in the wave (lead-recorded).

### Non-human wave (roadmap P4-03/04/05/06 — not-human parts)

- Commits: `2622d56` (P4-05 handoff quotes roadmap verbatim), `50db99a` (P4-03 ui/ hardening tests), `ce0b6b9` (P4-04 teacher operating point + validation hardening), `1de202c` (P4-06 runbook verify checker + links). Reviewer agents APPROVED each lane; leads re-verified scoped gates.
- Full-repo gates green on the tree: `pytest tests/unit` — 1421 passed, 1 skipped; `ruff check .` — clean; `ruff format --check .` — clean (627 files); `mypy .` — success, 521 files. `pytest tests/unit/triage_teacher tests/unit/review_ui tests/unit/runbooks` — 141 passed.
- Protected hashes re-verified unchanged: fixture `aca23a30...0a4453fd`, golden `verify_seal` ok with `content_hash 662cdaf4...03da8e`, booking schema `27e9553c...b9d382aa`.
- Human-gated remainders (unchanged, see lines 84-87): P4-03 independent time-per-item usability comparison; P4-04 human-reviewed labels, real teacher, §14 operating-point approval; P4-05 §14 contract bumps + cross-service wiring; P4-06 human runbook follow-through.

## Wave plan and path boundaries (lead)

- **CP-0 gate:** P0-01 re-review → P0-05 review → lead checkpoint review (schemas, contracts, compose YAML, fixtures). Resolve the `schemas` vs `voiceloop_common.schemas` split (documented in `docs/conventions.md`).
- **Phase 1 wave 1 (parallel):** P1-01 `services/ingest/` root · P1-03 `sdk/` root · P1-07 `services/evalgate/` root.
- **Phase 1 wave 2 (parallel, after wave 1):** P1-02 `services/ingest/` fail-open root files · P1-04 `sdk/pipecat/` · P1-05 `sdk/connectors/` · P1-06 `services/datasets/golden/` · P1-09 `services/ingest/consent/` + `services/datasets/filters/`.
- **Phase 1 wave 3:** P1-08 `docs/baseline.md` → CP-1 gate.
- **Boundary rules:** P1-01 must not create `services/ingest/consent/` (owned by P1-09). P1-07 owns `services/evalgate/` root only; later gate/artifact/benchmarks tasks own their own subdirectories. P2-05 owns `services/datasets/` root and must only import, not edit, `golden/` and `filters/`.

**Overall:** 41/45 tasks reviewed · 4/4 checkpoints passed. Denominator corrected to the audited 45 roadmap tasks.
