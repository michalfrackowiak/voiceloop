# Lead-owned worker briefs for Phase 1 (pre-drafted)

These are briefs for the worker subagents to be spawned after CP-0. They are planning notes, not contracts; the roadmap and `context.md` remain authoritative.

## Common preamble for every Phase 1 worker

Work at `C:\r\model-training-api`. Read fully first: `context.md` (§2 invariants, §4 architecture, §5 event schema, §9 eval rules, §13 conventions, §14 agreement), `roadmap.md` (your task), `docs/conventions.md`, `docs/contracts.md`, `docs/schemas.md`. Use `.\.venv\Scripts\python.exe -m pytest|ruff|mypy`. Do not install deps, do not git commit, do not edit files outside your listed paths. Keep heavy deps optional with in-memory fakes. Use `voiceloop_common` (`BaseSettings`, `settings_config`, `configure_logging`, `errors.*`, `utcnow`, `new_id`, `validate(instance, schema_name)`). Write `docs/handoffs/<task-id>.md` and a service `README.md` with run/test/contract notes. Tests green + ruff + mypy clean before reporting done.

## Wave 1

### P1-01 Ingest API — backend — paths `services/ingest/`
Deps P0-01, P0-02. Subtasks: POST /v1/turns validating `turn_event.schema.json` via `voiceloop_common.validate(event, "turn_event")` and idempotent on event_id; audio upload path to object store (presigned or multipart) with an in-memory fake selected by settings; OTel-compatible endpoint mapping spans/attributes into turn events; PATCH /v1/calls/{call_id}/outcome merging late outcomes by call_id; Postgres migrations for calls/turns/outcomes/model versions (SQL files + a fake repository implementation, real driver optional). Do NOT create `services/ingest/consent/` — P1-09 owns it. Done when fixture events ingest end to end, invalid events return structured `{code,message,details}` errors, and a load test shows storage failure does not block callers. Use FastAPI TestClient (httpx installed) for tests, including fixtures from `tests/fixtures/`.

### P1-03 Python SDK — sdk — paths `sdk/` root only
Deps P0-02. Subtasks: `log_turn(...)` async non-blocking send with local retry queue; timeouts, circuit breaker, drop-on-failure that never raises into the call path; audio capture helper preserving original sample rate. Done when tests prove an unreachable server adds no more than a few ms to the caller and raises no exceptions. Do NOT create `sdk/pipecat/` or `sdk/connectors/` — P1-04/P1-05 own them. Provide in-memory transport fakes and deterministic timing assertions.

### P1-07 Evaluation harness v0 — ml-eval — paths `services/evalgate/` root only
Deps P0-04. Subtasks: WER and entity-level error (names/dates/numbers); parser slot F1 and schema-valid rate; end-to-end booking-field accuracy from audio (primary); paired bootstrap CIs and slice metrics; `report.json` writer conforming to `schemas/eval_report.schema.json` 1.0.0. Done when the harness runs on synthetic fixtures and produces a valid report, with unit tests for each metric against hand-computed cases. Do NOT create `services/evalgate/gate/`, `artifact/`, or `benchmarks/` — later tasks own those subdirs. Keep entity extraction deterministic and configurable; never claim WER alone promotes.

## Wave 2

### P1-02 Fail-open behavior — backend — `services/ingest/` root only
Deps P1-01. Bounded in-memory/disk buffer when storage is down; health/backpressure metrics; tests kill Postgres/S3 fakes mid-stream, ingest accepts and later flushes or sheds with a defined signal, never blocking beyond a configured timeout.

### P1-04 Pipecat integration — sdk — `sdk/pipecat/`
Deps P1-03. Observer capturing per-turn user audio + STT/parser results; conversation ID propagation to OTel traces; example app. Pipecat is optional — provide a protocol-based shim and a fake conversation driver. Done when the example bot produces correct turn events into a local ingest fake.

### P1-05 Outcome connector — sdk — `sdk/connectors/`
Deps P1-01. Generic webhook/poller interface; mapping booking status → `outcome.status` and `final_record`. Done when a mock booking system updates outcomes for fixture calls.

### P1-06 Golden set — data — `services/datasets/golden/`
Deps P1-01. Random sampler 300–500 utterances stratified by call, not failure; export/import + second-reviewer flow; seal/hash + access audit log. Golden set is sealed (§2 invariant 5): no training, no tuning, changes only via audited second review. Use synthetic fixtures as the source pool. Done when versioned/hashed/immutable with second-review coverage recorded.

### P1-09 Consent and PII basics — governance — `services/ingest/consent/` + `services/datasets/filters/`
Deps P0-02, P1-01. Enforce consent flags on dataset eligibility; transcript PII detection incl. card numbers (always dropped); retention policy config for raw audio; tests proving non-consented and card-containing rows are excluded. Do not edit other ingest or datasets paths.

## Wave 3

### P1-08 Baseline measurement — ml-eval — `docs/baseline.md`
Deps P1-06, P1-07. Run harness on deployed STT + parser artifacts (fakes standing in for real artifacts), record baseline with CIs and slice breakdown; commit baseline report as champion reference. No promotion-threshold changes (escalation item).

## Known post-worker integration follow-ups (lead)

- **P1-02 → P1-01:** the fail-open worker is isolated in `services/ingest/failopen/` to avoid colliding with the concurrent ingest worker. After both pass review, the lead must wire its `BoundedBuffer`/metrics into the ingest POST handler and health endpoint, then add an integration test that storage failure does not block callers.
- **P1-04 → P1-03:** the Pipecat observer uses a narrow `TurnSink` protocol with a lazy `sdk.log_turn` adapter. After both pass review, the lead must confirm the real SDK API matches the adapter and switch the default sink from in-memory to the SDK.
- **P1-05 → P1-01:** the outcome connector emits `PATCH /v1/calls/{call_id}/outcome` payloads; verify the ingest endpoint accepts them after both land.

## Vocabulary and rules notes (from P2-08 re-review, CP-2)

- P2-08 metrics were generated from synthetic fixture replay only. Real CTranslate2/ONNX hotword, initial-prompt and `condition_on_previous_text` behaviour, including empty/truncated outputs on converted models, must be validated in P3-04 against the deployed artifact.
- Room aliases remain limited to phrases observed in fixtures. Any real review-data alias additions require audit; no automatic learning from the sealed golden set is implemented.
- WER improvement from rules is fixture evidence only and never promotion justification (§2 invariant 4).

## Review metrics notes (from P2-04 review, CP-2)

- P2-04 reports are SYNTHETIC/FIXTURE STAND-IN only: scripted reviewers, injected clocks and sealed synthetic golden candidates. No human UX evidence, custom-UI decision, promotion claim or production-readiness claim.
- Provenance booleans in `services/review_adapter/metrics/report.py` are hardcoded for the default sealed-source CLI path. If injected sources are exposed to untrusted callers, derive those flags from source protocols or omit them to avoid overclaiming.
- `ID_PATTERN` permits all-digit IDs. If injected review sources are ever untrusted, reject 13–19 digit runs in `event_id`/`call_id`/`reviewer_id` before serialization.

## Audio redaction notes (from P3-10 re-review, CP-3)

- Consent filtering is enforced in the P3-10 CLI before redaction. Library consumers that call text/audio APIs directly must apply P1-09 consent filtering themselves; that is a lead integration seam.
- Padding (50 ms), retention (30 days) and salt remain engineering placeholders; `docs/compliance.md` stays OPEN — counsel review required.
- P1-09 still misses names with no cue and spelled-out phone numbers. The narrower cued-title case is now covered by shared expansion/fail-closed handling; reviewed `known_names` remain necessary for the residual gap.
- No real audio decoding, object store or deletion is involved; production readiness requires a real-artifact rehearsal.

## Review adapter notes (from P2-03 review, CP-2)

- Real Label Studio/Argilla compose service and Postgres `ReviewStore` are documentation-only seams. The lead must wire both before any production claim / CP-3; the fake-tool passing result is not human review.
- `Stage2Answer.warnings` are copied verbatim from the tool today. Sanitise/allowlist warning codes when a real adapter is added so tool-supplied text cannot carry PII into the result store.
- OpenAPI 1.0.0 has `additionalProperties: false`; warnings and original item ID remain internal. Exposing them over HTTP requires a lead-owned contract bump plus a `docs/CHANGELOG.md` entry.

## Shadow mode notes (from P3-07 review, CP-3)

- `AuditSink.record()` is synchronous on the call path; at integration wiring use a bounded async/drop-on-full writer and add a wall-clock latency assertion. The current proof uses an injected frozen clock only.
- Shadow reports carry point deltas but no paired-bootstrap CIs. P3-08 must add CIs or consume benchmark CIs before any promotion judgment.
- `_reject_banned_keys()` blocks exact key names only. If the public report builder is ever exposed to untrusted payloads, replace it with a nested allowlist plus value-level PII scan.
- P3-12 must add a real `SystemClock` integration latency test; fake-clock evidence is not wall-clock proof.
- P3-04 PASS (re-review). Optional hardening before real runtime wiring: also assert `extension["decoding"]["sha256"]` equals the recomputed decoding hash in `services/evalgate/artifact/report.py:193-195`; only the top-level `decoding_settings_sha256` is currently cross-checked.
- P3-08 PASS (fake-only). Before wiring any real `ShadowEvidenceSource`, reject future-dated reports in `services/evalgate/gate/shadow.py:452-458` (small clock-skew tolerance) and add cross-field count bounds at `:502-513` (`calls_scored <= turns_observed`, `results_* <= turns_observed`, `successful_results <= results_candidate + results_champion`) with regression tests.
- Concurrent-lane full-suite failures observed during P3-08 review (`golden_maintenance::test_duplicate_pair_bundle_is_rejected_before_any_version_write`, `review_ui::test_incomplete_click_measurement_fails_closed`) passed in isolation and are not P3-08 regressions.

## Benchmark and release-sync notes (from P3-05/P3-06 reviews, CP-3)

- P3-05 reports are SYNTHETIC/FIXTURE STAND-IN only. Both candidates' embedded reports validate against `eval_report.schema.json`; comparison CIs are candidate A−B deltas, not absolute intervals, and no promotion/champion decision is made. Real Whisper/Parakeet/Qwen3-ASR adapters are seams only. The sealed golden stand-in and fixture hashes were verified unchanged.
- P3-06 consumes gate aliases read-only and never flips aliases or changes thresholds. Failed releases are not auto-retried; retries belong in the caller's scheduler with a bounded budget, not inside `tick()`. For real serving adapters, harden rollback by comparing post-rollback state against `SwapPlan.before` and downgrading `reverted` to `rollback_failed` on mismatch.
- Gate-side write-ahead audit from P2-09 remains a lead follow-up; P3-06 only logs its own structured `release_sync.tick` events.

## STT rehearsal notes (from P3-12 review)

- Rehearsal PASS (fake-only): exact-artifact probe, evaluation, fresh synthetic shadow evidence, STT promotion, serving sync and rollback are exercised; all injected failures refuse before promotion. No live traffic, registry, GPU or promotion claim.
- Non-blocking doc fixes: `docs/handoffs/P3-12.md` needs explicit roadmap-template headings and must not say P3-04 is in flight (it landed). Before real wiring, feed the P3-04 probe/gate decision into the promotion input or bind the probed artifact SHA to the exact converted URI.

## Golden maintenance notes (from P3-09 re-review)

- Re-review PASS: per-candidate second-review coverage, trusted reviewer pins, allowlisted non-reviewer actors and the `required_before_any_golden_or_threshold_change` drift gate are enforced and probed independently. Sealed golden files and fixture hashes are unchanged.
- Low hardening before real identity wiring: check `seal.second_reviewer_id` against the configured pin in `services/datasets/golden/maintenance/versioning.py:441-465` and add a tamper test; qualify the stale full-ruff statement in `docs/handoffs/P3-09.md:30`.

## Lead notes — P2-13 / P3-01 / P4-01 / P4-02 / P4-06

- `P2-13` PASS is limited to synthetic fixtures and fake adapters. CP-2 gate review is still required; the card-number-as-mapping-key XFAIL remains an open P2-05/P1-09 defect.
- `P3-01` PASS is fake-only. Low-severity hardening remains: reject non-finite `alpha`/`max_scaling` in `validate_conservative_lora()` and set `allow_nan=False` in `canonical_json` before real trainer wiring.
- `P4-01` PASS is a deterministic fake rehearsal. Non-blocking follow-ups: dedupe `calls_observed`/`calls_canary`/`calls_scored` by `call_id` (or rename to observation counts), validate `alias == CHAMPION_ALIAS`, and use `search` rather than `fullmatch` for injected digit-run IDs.
- `P4-02` PASS uses injected detector windows and a recording pipeline. Before real wiring, require an explicit `AuditSink` for manual overrides and maintain the detector's sensitive-text allowlist.
- `P4-06` harness/docs quality PASS but roadmap acceptance is NOT DONE: each runbook must be followed by someone who did not write it. Keep it excluded from the completed count and CP-3 claims.

## §14 escalation — P4-05 multi-project support (BLOCKED)

- Lead mapping found no existing project/tenant field in any cross-service contract. `turn_event`, `dataset_manifest`, `trainer_contract`, `eval_report` and `review_adapter` all use `additionalProperties: false` and pin `1.0.0`; adding `project_id` requires at least a minor version bump and §14 approval before any worker edits schemas.
- Full satisfaction also requires wiring project identity through ingest storage keys/Postgres primary keys, SDK envelopes, review IDs, dataset IDs, gate aliases/audit, lineage/auth audit events, release artifacts, pipelines and per-project booking/eval schemas. These cross active lanes; no safe full-implementation boundary exists yet.
- The current lane is only an isolated `services/projects/` fake namespace/registry seam. It must be committed as a blocked work product and excluded from the completed count; roadmap done-when (“two projects run side by side with no data crossing”) remains OPEN.
- `booking.schema.json` already supports a per-project external schema via `VOICELOOP_BOOKING_SCHEMA`, but its hard-coded error messages require a per-project validator seam for genuinely different schemas.
- Harness review PASS (53 scoped tests; full suite green in that lane). Non-blocking hardening before any real use: catch Pydantic `ValidationError` in `services/projects/settings.py:36-70` so rejected values are not echoed; sanitize/omit caller-supplied `field` in `services/projects/ids.py:28-53`; and quote the roadmap's verbatim done-when in `docs/handoffs/P4-05.md:25` before listing the extended cross-service requirements.

## Full-gate flake and commit-completeness notes

- One full-suite run failed only
  `tests/unit/ingest/test_failopen.py::test_storage_outage_does_not_block_or_raise_into_callers`
  with p95 `0.112s` against a `0.1s` bound. Neighbouring full runs were green;
  treat as a load-sensitive P1-02 performance assertion, not a P3-09 defect.
  Re-run under quiet CI before CP-3 and do not relax the bound without evidence.
- A separate load-full run failed only
  `tests/unit/sdk/test_client.py::test_retry_queue_flushes_when_transport_recovers`
  (`wait_until_idle(timeout_seconds=2.0)` returned false after injected failure).
  Neighbouring full runs were green; treat as a P1-03 timing flake, not a P4-01
  canary defect. Do not relax the timeout without a quiet-CI reproduction.
- Lead integration fix: the original P2-05 commit included `builder.py` and
  `README.md` but omitted several root modules it imports (`__init__.py`,
  `examples.py`, `exporters.py`, `manifest.py`, `regression.py`, `replay.py`,
  `settings.py`, `splits.py`). They are being committed in a follow-up so a
  clean checkout is importable; scoped gates are green.

## Augmentation notes (from P3-03 review)

- Fake-only for this task. Real TTS/audio backends require §2 human approval and a full adversarial PII re-review.
- **Blocking before real backend wiring:** `_iter_strings()` in
  `services/datasets/augment/manifest.py` skips configured digest keys and all
  non-string values, so an injected backend can smuggle PII through a digest
  key or integer value. Screen the full canonical JSON (keys plus scalars),
  exempt only 64-hex digest fields, and add injected-backend regression tests.
- README should say “cued person names” rather than unqualified names; CLI
  byte-identical reproducibility needs an injected clock/`created_at` seam.

## NeMo trainer notes (from P3-02 review)

- Fake-only reference implementation is content-addressed and deterministic; real
  `CheckpointSource`, `NeMoFinetuneBackend`, `ArtifactStore` and confidence adapters
  remain injection seams. No real fine-tune, GPU, network or promotion claim.
- Word confidences are schema-shaped and reach P2-01 through public seams only;
  P2-01 was not edited. Before real wiring, align the fake derivation model with
  `stt.model_id`, scope the “no plaintext” docs statement to artifacts/checkpoints
  (schema-required events carry text/audio URI), and revisit token-span allocation
  when token count exceeds duration.

## §14 escalation — P4-04 teacher signal (BLOCKED)

- Harness rework PASS: no improvement-claim keys; per-depth `n`, TP counts, Wilson 95% CIs, overlap flags and confidence notes; CLI and docs state `P4-04 is NOT DONE`.
- Roadmap acceptance remains NOT DONE. Unmet criterion: “signal improves precision of the review queue against reviewed labels.”
- Required before completion: a pre-declared operating point, an adequately sized human-reviewed label set injected through `ReviewedLabelSource`, and a real teacher through `TeacherTranscriber`, with a paired CI showing improved overall queue precision. Fixture annotations and post-hoc depth selection are not acceptable.
- No promotion, alias flip, gate decision or production-readiness claim is unblocked by this harness.

## Lineage and access-control notes (from P2-12 re-review, CP-2)

- All manifest/trainer/tombstone/audit/identity adapters are labelled fakes. Production wiring must supply real adapters with cross-sink transaction/write-ahead semantics; deletion is tombstone/flag/audit only, not physical deletion or unlearning.
- P2-13 must inject the exact example index (`P205ExampleIdResolver`) because manifest 1.0.0 has `source_call_ids` but no per-example IDs; without it lineage fails closed by design.
- Dataset builds must pass `tombstones.excluded_call_ids()` into the builder before hashing and call `guard_manifest()` afterward.
- A production identity provider must verify credentials and construct `Principal`; no role-assignment endpoint exists, and tenant scoping is P4-05 scope.
- `tests/integration/test_failure_injection.py::test_card_number_as_mapping_key_is_still_leaked` is XFAIL: a tracked P2-05/P1-09 integration defect, not a P2-12 issue. Do not treat it as resolved.
- The immutable role matrix is module-local; use `capabilities_for()` only. Raw capability/resource/purpose inputs produce fixed-code DENY audits and structured errors.

## Dataset builder notes (from P2-05 re-review, CP-2)

- P2-13 failure injection must include a malformed slot object with a card number as a mapping key; `_iter_json_strings` screens string values, and `additionalProperties: false` prevents conforming review results from expressing that case.
- Exporters are labelled plain JSON/JSONL stand-ins. With optional dependencies, P2-13 must verify real `NeMo`, `datasets.load_dataset("json", ...)` and TRL loading.
- The sealed synthetic golden stand-in excludes all six fixture calls; CP-2 must wire real review-adapter output and a human-reviewed golden set before any production claim.
- Task wording says `generated_at`; schema 1.0.0 requires `created_at`. The builder follows the schema; no code change needed.

## Pipeline integration notes (from P2-10 review, CP-2)

- Production adapters are unwired: the lead must inject P2-05 dataset builder, P2-06 trainer and P1-07 evaluator as `PipelineSteps`; non-`--dry-run` CLI exits 2 by design.
- "Verified since last run" currently comes from synthetic fixture IDs in `--state`; a real verified-example source must be supplied by the caller.
- Drift is a boolean flag/env input; the real detector is P4-02. Chain stops at the eval report path: no promotion, alias flip or threshold change.
- Full-repo ruff/mypy findings in other agents' paths must be green before CP-2 merge.

## Triage queue notes (from P2-02 review, lead follow-ups)

- On small pools the realised random-slice share can sit outside 3–5% (36 → 2.78%); the behaviour is deterministic and documented, but `QueueStats.to_dict()` should expose requested/actual share and band deviation so orchestration can escalate a production drift.
- `random_slice_target=0` is accepted via env and disables the slice; leaving it unset is safe. Make the public bound `ge=1` or warn on zero to prevent an operator typo suppressing §2 #6.
- `QueueItem` records `cluster_id`/`cluster_size` but not collapsed member IDs; add `cluster_members` for auditable dedup/lineage.

## Baseline and governance escalation (from CP-1 review, §14)

- P1-08 baseline is a SYNTHETIC STAND-IN only. Re-run the harness on real converted/quantised STT + parser artifacts with production decoding settings before making any CP-1 production claim or replacing the champion reference.
- P1-09 retention is an engineering placeholder, not a legal or compliance decision. `docs/compliance.md` stays `OPEN — counsel review required`; no numeric retention decision has been made.
- Transcript screening remains `stt.text`-only. Reviewed/corrected transcripts and audio redaction are P3-10 scope; P2-05 must screen slots/context as well (review finding under rework).

## Failure scoring notes (from P2-01 review, lead follow-ups)

- Clean turns (26/36) truthfully carry `signals: []`; do not fabricate signals to satisfy a literal reading of "each score shows which signals fired" — that would destroy the failure/clean separation required by §2 #6.
- Env overrides can currently make a non-mismatch weight exceed `final_record_mismatch` (`services/triage/scoring/settings.py:30-37`); defaults satisfy the highest-weight rule. Add a validator if the invariant must hold under all configs.

## Promotion gate escalation (from P2-09 review, §14)

- New engineering defaults: `min_e2e_margin=0.01`, `min_ci_level=0.95`, CI tolerance `0.0` (`services/evalgate/gate/settings.py:4-6`). These are NOT approved production thresholds; §14 requires human sign-off before any real promotion uses them.
- `other_languages` has zero turns in the synthetic fixtures, so the gate correctly fails closed on real fixture reports. A real multilingual slice with evidence is required before STT promotion work (P3-04/P3-08).
- Reviewer trust boundary: CI deltas are treated as authoritative by design; P3-04 must emit internally consistent absolute metrics and deltas. Hard-crash alias/audit atomicity is deferred to P3-06's MLflow backend (write-ahead audit recommended).

## Fail-open integration notes (from P1-02 review, lead follow-ups)

- `BoundedBuffer.enqueue()` is not yet wired into the validated ingest POST path; `flush()` is not called from a background/shutdown hook; `health().to_dict()` is not merged into `/healthz`. App wiring is required at CP-1.
- Decide whether to replace or compose with P1-01's `services/ingest/queue.py` — both are additive today.
- Flush is at-least-once: a timed-out sink write can complete later while the event is requeued. The `StorageSink` must stay idempotent on `event_id` (P1-01 already promises this).
- Outage coverage uses fakes/gates, not real Postgres/S3 kills. CP-1 must include a real-service failure injection rehearsal before claiming the done-when literally.

## Trainer core notes (from P2-06 review, lead follow-ups)

- Default job lock is per-`TrainerRunner` instance, not per-interpreter (`services/trainers/core/lock.py:52-57`, `runner.py:52`). Two runners can train concurrently today. Fix to a shared module-level lock, correct the "per-interpreter" wording, and add a two-runner contention test. Must be closed at the P2-10 integration checkpoint before process-wide locking is claimed.
- Missing `lineage` in a plugin result yields a bare `KeyError` (`runner.py:90`) instead of the documented `ValidationError`; schema makes lineage optional. Fix with `result.get("lineage")` and an explicit validation error plus test.

## Outcome connector notes (from P1-05 review, lead follow-ups)

- Poller source outage is logged but not counted (`sdk/connectors/poller.py:43-47`); `SyncReport.failed` stays 0 for a total source outage. Fail-open holds, but observability is misleading. Fix by propagating a failure signal so `failed` increments.
- Mapping failures increment `failed` (`sdk/connectors/connector.py:145-146`) while README/handoff call them "skipped". Align wording or counters.
- `sdk/connectors/mapping.py:172-178` validates `final_record` twice: once via `validate_booking()` (honours `VOICELOOP_BOOKING_SCHEMA`) and once against the bundled schema unconditionally. A project-specific valid record can be rejected. Fix by relying on `validate_booking()` alone and adding an env-override test.

## Evaluation harness notes (from P1-07 review, lead follow-ups)

- `confidence_intervals.*` bound **challenger − champion deltas**, not absolute metric values. The schema is satisfied but the example looks absolute. Lead must state this in `docs/contracts.md` / schema description before P2-09 builds the gate; gate code must not read CIs as absolute intervals. If absolute intervals are required, add a separate field with a schema version bump.
- `--eval-set golden|regression` currently labels the report without filtering rows (all runs score the non-sealed synthetic fixtures). Restrict accepted sets to `general_capability` until real set manifests exist (P1-06/P1-08), or filter by set membership. Never let a labelled "golden" report be mistaken for the sealed set (§2 invariant 5).
- `artifact_uri` defaults to `fake://evalgate/identity` even for oracle-vs-identity runs. Derive from challenger kind or require explicit URI for non-identity runs.
- Slice metrics can report `turns: 0` with perfect scores for neutral slices (e.g. `other_languages`). P2-09 must gate on `turns > 0` before treating a slice as "no regression".
- E2E booking accuracy from audio is the ONLY promotion metric (§2 invariant 4); better WER alone must never promote.

## CP-1 gate (lead)

**PASS (provisional, synthetic-fixture scope only; NOT production readiness).** Independent reviewer verified SDK `log_turn` → HTTP ingest → in-memory fakes, golden seal, baseline labelling and all nine Phase 1 handoffs. At review time repo-wide gates were red only in untracked Phase 2/3 WIP; Phase 1-scoped gates were green. Restore full-repo green before CP-2 and complete the production-readiness follow-ups listed in `docs/PROGRESS.md`. No promotion on the synthetic baseline.

## Phase 2 wave plan (pre-drafted)

- **Wave A (after CP-1, parallel):** P2-01 `services/triage/scoring/` · P2-05 `services/datasets/` root · P2-06 `services/trainers/core/` · P2-08 `services/trainers/vocab/`.
- **Wave B:** P2-02 `services/triage/queue/` (after P2-01) · P2-09 `services/evalgate/gate/` (after P2-06 + P1-07) · P2-12 `services/datasets/lineage/` + `services/*/auth/` (after P2-05) · P2-10 `infra/pipelines/` (after P2-05 + P2-06).
- **Wave C:** P2-03 `services/review_adapter/` (after P2-02) · P2-07 `services/trainers/parser/` (after P2-05 + P2-06) · P2-11 `infra/dashboards/` (after P2-02).
- **Wave D:** P2-04 `services/review_adapter/metrics/` + `docs/review_metrics.md` (after P2-03) · P2-13 `tests/integration/` (after P2-03, P2-07, P2-09).
- **Boundary rules:** P2-05 owns `services/datasets/` root only; it may import but not edit `golden/`, `filters/`, `lineage/`. P2-12 may add `auth/` subpackages inside services but must not edit a service's core files. P2-11 and P2-10 own disjoint `infra/` subdirectories. P2-09 owns `services/evalgate/gate/` only; P1-07 owns the evalgate root. P2-13 is the only task writing `tests/integration/`.
- **CP-2 invariant coverage:** P2-13 must produce a matrix mapping each of the 11 invariants in `context.md` §2 to at least one test (e.g. fail-open SDK test, golden-set sealed test, converted-artifact gate test, e2e-accuracy promotion test, call-level split property test, consent/PII filter test, lineage test, alias-flip rollback test, cheapest-tier routing test). Gate refuses promotion on deliberately worse models; rollback restores the previous champion.

## Review UI notes (from P4-03 review)

- Harness/docs quality PASS but roadmap acceptance remains NOT DONE: an independent person must compare time per item against the adapter-based tool. Exclude P4-03 from completed counts and CP-3 claims until then.
- Low hardening before any real build decision: make per-action `clicks_that_hurt` gate `go` in `ui/go_no_go.py:267-304`; return a structured fail-closed error instead of bare `ValueError` for malformed `sections.per_item.*` (`ui/go_no_go.py:231-235`, `ui/cli.py:49`); and tighten the `description`-key privacy bypass in `ui/privacy.py:64-66`.

## CP-2 gate (lead)

**PASS (provisional, synthetic-fixture scope only; NOT production readiness).** Independent reviewer verified the committed snapshot at `42cf8fb`: clean `git archive` run `1132 passed / 1 skipped / 1 xfailed`, green ruff/format/mypy, and the full §2 invariant matrix in `tests/integration/README.md` / `docs/handoffs/P2-13.md`. The card-number-as-mapping-key XFAIL remains tracked and unresolved. Production-readiness seams still open: real review tool/Postgres, human-reviewed golden labels, converted/quantised artifacts, real backends, P1-02 ingest app wiring, process-wide trainer lock and §14 threshold sign-off.

Non-blocking CP-2 follow-ups:
- Reword `tests/integration/README.md:3` and `tests/integration/__init__.py:4` from “NOT CP-2 EVIDENCE” to “SCOPED synthetic CP-2 rehearsal evidence; NOT production-readiness evidence.”
- Add an explicit result→reviewed-item routing/failure-type assertion, or narrow the invariant #11 claim to the cheapest-tier unit evidence.
- Update `docs/LEAD_BRIEFS.md:69` from “before CP-2” to “before any production claim / CP-3.”

## CP-3 gate (lead)

**PASS — PROVISIONAL, SYNTHETIC/FIXTURE SCOPE ONLY; NOT production readiness.**
Independent re-review at `ecf0f62` verified the current tree (`22 passed / 1
xfailed` scoped; `1368 passed / 1 skipped / 1 xfailed` full; green ruff/format/
mypy) and both a fresh `git archive` extraction and detached worktree with the
same full-suite and static-gate results. All protected hashes reproduce in both
clean forms, including LF `booking.schema.json` (`27e9553c...`), CRLF fixture
(`aca23a30...`), CRLF golden JSONs and verbatim `audit.jsonl`.

The initial CP-3 gate FAILED only on clean-checkout EOL handling:
`core.autocrlf=true` converted the LF booking schema to CRLF, breaking its pin.
The first lead fix used a blanket `-text` rule, which broke the CRLF-pinned
fixture; `ecf0f62` replaced it with path-scoped rules (LF schema JSON, CRLF
fixture/golden JSON, verbatim `audit.jsonl`). No schema content, hash pin,
threshold or golden artifact changed. The stale P3-12 handoff was also brought
into roadmap-template form.

Excluded from CP-3: P4-03 human usability, P4-04 reviewed labels/real teacher,
P4-05 §14 contract bumps and cross-service wiring, and P4-06 human runbook
follow-through. Open real seams remain CTranslate2/ONNX/GPU, live
traffic/registry/MLflow, human-reviewed golden/multilingual labels, real shadow
or canary traffic, and §14 threshold sign-off.

## Hardening wave (lead, post-CP-3)

Lane-scoped commits: `c0be055` (format collapse in `tests/unit/evalgate_gate/test_shadow_evidence.py`), `8f425da` (drift policy/runner explicit-audit-sink fail-closed + unit tests), `24a2420` (canary `_DIGIT_RUN` search rejection, `calls_duplicate_observation` incomplete-evidence counting in `metrics.py`, `CHAMPION_ALIAS` pin in `rollback.py`), `29c1414` (Whisper LoRA non-finite alpha/max_scaling/weight rejection, digest regex `[0-9a-f]{64}` fullmatch, adapter lora required keys/types), `171cb2f` (dataset builder `_iter_json_strings` yields string mapping keys; integration regression `test_card_number_as_mapping_key_is_screened` passes), `ca3c9f0` (handoff notes).

Full-repo gates green on the hardening tree: `pytest tests/unit` 1385 passed / 1 skipped; `pytest tests/integration/test_failure_injection.py` 5 passed; `ruff check .`, `ruff format --check .` (627 files) and `mypy .` (521 files) all clean. Protected hashes re-verified after hardening: fixture `aca23a30...0a4453fd`, golden `662cdaf4...03da8e` via `verify_seal` ok, booking schema `27e9553c...b9d382aa`. No schema, threshold, alias, promotion, golden or fixture change was made.

## Non-human wave (roadmap P4-03/04/05/06 — not-human parts)

Lane-scoped commits landed and reviewer-agent-approved: `2622d56` (docs(P4-05) handoff verbatim quote), `50db99a` (P4-03 ui/ hardening regression tests), `ce0b6b9` (P4-04 teacher pre-declared operating point + `validate_report` hardening), `1de202c` (P4-06 runbook verify-section checker + links). Full-repo gates green on the tree: `pytest tests/unit` — 1421 passed, 1 skipped; `ruff check .`, `ruff format --check .` (627 files) and `mypy .` (521 files) clean; scoped `pytest tests/unit/triage_teacher tests/unit/review_ui tests/unit/runbooks` — 141 passed. Protected hashes re-verified unchanged (fixture `aca23a30...`, golden `662cdaf4...` via `verify_seal`, booking schema `27e9553c...`).

## Unresolved external blockers (unchanged per handoffs P4-03/04/05/06)

## Phase 3 wave plan (pre-drafted)

- **Wave A (after CP-2):** P3-01 `services/trainers/whisper/` · P3-02 `services/trainers/nemo/` · P3-05 `services/evalgate/benchmarks/` · P3-06 `services/release/sync/` · P3-09 `services/datasets/golden/` (audited extension only; sealed-set rules still apply) · P3-10 `services/datasets/redaction/`.
- **Wave B:** P3-03 `services/datasets/augment/` (after P3-01) · P3-04 `services/evalgate/artifact/` (after P3-01) · P3-07 `services/release/shadow/` (after P3-06).
- **Wave C:** P3-08 `services/evalgate/gate/` (after P3-04 + P3-07; only the lead may change promotion thresholds, and context.md §14 says escalate for that) · P3-12 `tests/integration/` (after P3-01, P3-04, P3-07).
- **CP-3 gate:** STT path gated end to end with shadow evidence; broken/empty/hallucinating artifacts caught before promotion; alias rollback rehearsed.
- **P3-11 note:** compliance is a questionnaire only; no legal conclusion may be treated as final by any later task.

## Phase 4 wave plan (pre-drafted)

- After CP-3, all lanes are independent: P4-01 `services/release/canary/`, P4-02 `infra/pipelines/drift/`, P4-03 `ui/`, P4-04 `services/triage/teacher/`, P4-05 cross-cutting tenant scoping (lead — needs its own contract bump and an explicit file list before workers touch it), P4-06 `docs/runbooks/`.
- P4-03 go/no-go must use P2-04 review metrics (which clicks hurt), not a subjective preference. P4-06 runbooks must be followed by someone who did not write them before completion.
