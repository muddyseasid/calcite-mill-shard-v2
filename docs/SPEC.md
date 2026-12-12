# Technical Specification: Calcite Mill Shard

## 1. Input Telemetry Schema

Each telemetry frame submitted to `ClassifierIntakeService` or `POST /api/v1/mill/batches` carries the following fields:

| Field | Type | Constraints |
| --- | --- | --- |
| `mill_line` | `str` | Non-empty vertical roller mill identifier (e.g., `VRM-A`). |
| `wheel_ch` | `str` | Non-empty classifier wheel channel identifier (e.g., `W1`..`W4`). |
| `laser_seq` | `int` | Non-negative laser diffraction sequence counter. |
| `event_ts_ms` | `int` | Event timestamp in epoch milliseconds; must satisfy `window_start_ts_ms <= event_ts_ms <= cutoff_ts_ms`. |
| `rotor_rpm` | `Decimal` | Finite, `>= 0` (upper bound configurable via `IntakeWindowPolicy`). |
| `grinding_pressure_mpa` | `Decimal` | Finite, `>= 0`. |
| `air_sweep_m3h` | `Decimal` | Finite, `>= 0`. |
| `feed_moisture_pct` | `Decimal` | Finite, `>= 0`. |
| `d50_um` | `Decimal` | Finite, strictly `> 0`. |
| `d97_um` | `Decimal` | Finite, `>= d50_um`. |
| `is_bypass` | `bool` | Optional (default `false`); when `true`, frame is masked prior to numeric reduction. |
| `is_padded` | `bool` | Optional (default `false`); when `true`, sentinel frame is masked prior to numeric reduction. |

## 2. Numerical Invariants

1. **Six-Mode Equivalence**: For any valid frame set `S`, executing `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes MUST yield identical `fold_digest`, `d50_mean`, `d97_mean`, `d97_variance`, `span_mean`, and `grad_step_digest`.
2. **Shift Invariance**: Adding a constant offset up to `10^12` to `d50_um` and `d97_um` MUST preserve exact `variance`, `std_dev`, `span_um` mean, and standardized z-scores.
3. **Channel Edge Guards**: Constant-valued channels MUST yield `std_dev == 0`, `constant_channel == True`, and finite zero z-scores. Empty channels MUST yield `sample_count == 0` and `empty_channel == True`.
4. **Channel Weight Stability**: Shifted channel weighting MUST return finite non-negative weights summing to `1.0` (within `1e-6`) for extreme logit ranges such as `[+5000, +4999]` and `[-5000, -5001]`.
5. **Retraction Exactness**: Retracting wheel channel `C` from a folded batch MUST yield the exact same `fold_digest` as folding the input batch with channel `C` omitted from the start.
6. **Standing Retraction**: A booked retraction of channel `C` is a ledger fact independent of model calibration. Every subsequently submitted batch MUST fold with `C` excluded; a new batch MUST NOT be biased by a channel already retracted on an earlier batch.
7. **Booked-Value Correction**: A retraction MUST recompute the fold of every still-`ACTIVE` booked run whose retained two-level shard evidence contains `C`, using exact omission of `C`, and MUST record each decision with its basis. Runs already `ROLLED_BACK` are not booked values and are audited without recompute; runs without retained evidence are reported as uncorrectable rather than guessed. Retraction and correction MUST NOT mutate model weights, scaling anchors, drift baselines, or step counts.
8. **Replay Consistency**: Replaying an existing `batch_key` after one or more corrections MUST return the current booked summary (the post-correction value), byte-for-byte equal to the retraction receipt's corrected statistics, regardless of arrival order or whether a rollback intervened.
9. **Rollback Fence Does Not Resurrect Retractions**: Rolling back calibration to a `target_version` MUST restore weights, anchors, and drift baseline only; retraction and correction facts MUST remain standing, so rollback can never re-admit a retracted channel to a new batch or restore a retracted value to a booked run.

## 3. SQLite WAL Ledger Contracts

Database tables created in `MillStateLedgerService`:

- `ledger_meta(id, active_version, current_epoch)`
- `mill_versions(version_id, parent_version, epoch, batch_key, payload_hash, weights_json, step_count, norm_anchors_json, status, created_at_ms)`
- `classifier_runs(batch_key, version_id, epoch, payload_hash, record_count, summary_json, status, created_at_ms)`
- `retracted_channels(retraction_id, wheel_ch, batch_key, reason, applied_version, created_at_ms)`
- `run_fold_evidence(batch_key, shard_evidence_json, applied_retractions_json, created_at_ms)`
- `run_corrections(correction_id, retraction_id, batch_key, wheel_ch, channel_present, action, basis, previous_digest, corrected_digest, previous_d97_mean, corrected_d97_mean, previous_status, new_status, applied_version, created_at_ms)`

`run_fold_evidence` stores the exact Level-1 shard moment summaries and the retractions already applied to each booked run. It lets a later retraction recompute any booked run's fold bit-for-bit without retaining raw telemetry payloads. `run_corrections` is the audit trail of every correction decision and its recorded basis; each row is written atomically with the retraction that triggered it.

Correction `action` values:
- `RECOMPUTED`: channel present in the booked fold; summary recomputed exactly from retained shard evidence.
- `VERIFIED_ABSENT`: channel never appeared in the booked fold; booked value already exact.
- `VERIFIED_ALREADY_RETRACTED`: channel was already excluded; booked value already exact.
- `SKIPPED_INACTIVE`: run status is not `ACTIVE` (rolled back); not a booked value.
- `SKIPPED_NO_EVIDENCE`: no retained evidence (legacy run); reported uncorrectable rather than guessed.

Error mapping in HTTP API:
- `400 Bad Request`: malformed JSON, missing required fields, or invalid types.
- `404 Not Found`: unknown route or inactive/missing `target_version` on rollback.
- `409 Conflict`: `IdempotencyConflictError` (reused `batch_key` with mismatched payload hash) or `LedgerConcurrencyError` (stale `expected_epoch`).

## 4. CLI Contract

```text
python3 -m calcite_mill_shard demo [--db PATH]
python3 -m calcite_mill_shard bench [--items N] [--batches B] [--shards S]
python3 -m calcite_mill_shard fault-replay [--db PATH]
python3 -m calcite_mill_shard serve [--host HOST] [--port PORT] [--db PATH] [--config FILE]
```

All non-server subcommands write structured JSON to stdout and return exit code `0` on pass or non-zero on verification failure.

## 5. Performance and Memory Bounds

- Full unit test execution time MUST remain under `1.0s` on local Python 3.11.
- Benchmark runs (`bench`) track per-batch P95 latency and `tracemalloc` peak memory, enforcing linear memory growth without retaining unreferenced raw batch payloads across committed epochs.
