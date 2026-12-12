# Design Overview: Calcite Mill Shard

## 1. Domain Context

In ultrafine calcium carbonate vertical roller mill (VRM) operations, multiple classifier wheels operate in parallel and emit laser diffraction particle-size measurements (`d50_um`, `d97_um`) paired with mechanical process telemetry (`rotor_rpm`, `grinding_pressure_mpa`, `air_sweep_m3h`, `feed_moisture_pct`). Downstream process control relies on consistent batch summaries and D97 regression weight updates regardless of how telemetry packets arrive (single-frame streaming, micro-batches, full-window replays, shuffled network packets, multi-shard splits, or padded batches containing bypass channels).

## 2. Acyclic Module Topology

```text
classifier_intake  (causal window, mask isolation, canonical key sharding)
       |
       +----------------------------+
       v                            v
micron_span_norm            grinder_shard_fold
(midrange scaling)          (two-level compensated Decimal fold + retraction)
                                    |
                  +-----------------+-----------------+
                  v                                   v
          powder_grad_accum                   agglom_drift_fence
          (inverse-sqrt grad + fence)         (shifted softmax + quarantine)

mill_state_ledger  (SQLite WAL: mill_versions, classifier_runs, retracted_channels)

powder_parity_bench (six-mode parity, fault-replay, tracemalloc benchmark)
```

Top-level `CalciteMillPipeline` coordinates write paths, propagates version fences on rollback, and exposes deterministic JSON payloads to `http_api.py` and `cli.py`.

## 3. Numerical and Determinism Guarantees

### 3.1 Causal Intake and Mask Isolation
Frames flagged as `is_padded=True` or `is_bypass=True` are filtered before numeric parsing so filler sentinels (`NaN`, `Inf`, zeros) never alter counts, means, or variances. Timestamps strictly greater than `cutoff_ts_ms` are excluded to prevent future grind-window telemetry from leaking into historical passes. Valid frames are deduplicated and ordered by `(mill_line, wheel_ch, laser_seq)` and assigned to shards via SHA-256 of the canonical key.

### 3.2 Midrange-Anchored Scaling
Standardization anchors each feature channel at `(min_val + max_val) / 2` in 34-digit `Decimal` precision before accumulating centered residuals. Adding a large constant sensor offset shifts both the raw values and the midrange anchor identically, preserving exact residual dispersion without cancellation. Constant channels (`std_dev == 0`) and empty wheel channels return finite zero-valued z-scores and explicit diagnostic flags.

### 3.3 Two-Level Compensated Shard Fold
Level-1 shard reduction computes per-channel anchored first and second moments via compensated 34-digit `Decimal` accumulation. Level-2 merging re-anchors each shard summary onto the global midrange `(global_min + global_max) / 2` via exact parallel shift identities and merges channels in sorted key order. Published summaries are quantized to 12 decimal places, producing bit-for-bit identical digests across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution. Late channel retractions drop the retracted channel's summary and re-merge remaining active channels without residual drift.

### 3.3.1 Standing Retractions and Booked-Run Correction
A retraction is a standing ledger fact scoped to a wheel channel, not a one-off edit of the newest batch. On retraction of channel `C`:

1. Every subsequently submitted batch folds with `C` excluded, so a coarse-particle sensor fault cannot keep biasing later particle-size estimates.
2. Every still-`ACTIVE` booked run is examined against the two-level shard evidence stored at commit time. If `C` was present, the run's fold is recomputed exactly by omitting `C`; if `C` was already absent, the booked value is verified exact; if the run was rolled back or lacks evidence, the decision is audited without rewriting the value.
3. The retraction, all correction rows, and all corrected `classifier_runs.summary_json` values commit in one `BEGIN IMMEDIATE` transaction.

The correction pass touches only run summaries. Weights, normalization anchors, drift baseline, and step count are left untouched, so correcting booked history never churns model calibration or spawns versions. Each correction records a `basis`, so the question "which old batches must be corrected, and why" is answerable from the ledger alone. Because a replay reads the current booked summary, an out-of-order retry of an old batch reproduces its post-correction value rather than the pre-retraction receipt.

### 3.4 Micro-Batch Gradient Accumulation and Version Fencing
Per-sample D97 squared-error gradients are computed against fixed physical reference units and accumulated across micro-batches in 34-digit compensated `Decimal` arithmetic. At commit time, the average gradient is L2-clipped and applied with inverse-sqrt step decay `base_lr / sqrt(1 + step_count)`. Every stage and commit call verifies `active_version`, rejecting stale callers.

### 3.5 Agglomeration Drift Monitor and Wheel Quarantine
Per-channel agglomeration drift is evaluated against the active D97 baseline. Channels exhibiting extreme deviation relative to robust cross-channel dispersion (median and MAD) are quarantined and assigned zero weight so anomalous wheels cannot bias the plant-level weighted D97. Healthy channels are weighted using shift-stabilized exponential normalization, preventing overflow for large positive scores and avoiding zero-division underflow for large negative scores.

## 4. Transactional Persistence and Rollback Fencing

`MillStateLedgerService` configures SQLite with `PRAGMA journal_mode=WAL` and executes all state mutations inside explicit `BEGIN IMMEDIATE` transactions protected by an optimistic `expected_epoch` check:

- Replaying an existing `batch_key` with an identical canonical `payload_hash` returns `status="REPLAYED"` without mutating epoch or weights.
- Reusing an existing `batch_key` with a differing `payload_hash` raises `IdempotencyConflictError` (HTTP 409).
- Rolling back to `target_version` marks newer `mill_versions` and `classifier_runs` as `ROLLED_BACK`, increments the ledger epoch monotonically, and returns restored weights and step counts.
- `CalciteMillPipeline.rollback_version` atomically invokes `reset_for_version` on `micron_span_norm`, `rollback_to_version` (discarding pending staged micro-batches) on `powder_grad_accum`, and `reset_to_version` on `agglom_drift_fence`.
- Rollback restores calibration only. `retracted_channels`, `run_fold_evidence`, and `run_corrections` are not version-scoped and are never rolled back, so a rollback to a version predating a retraction cannot resurrect the retracted channel or its pre-correction value.

## 5. Phase-2 Evolution Hooks

1. **Multi-Quantile PSD Modeling**: Extend `MillTelemetryFrame` and `FEATURE_NAMES` to track D10, D90, and D99 laser channels while keeping the D50/D97 contract backward compatible.
2. **WAL Ledger Compaction**: Add an archival hook in `MillStateLedgerService` to compact `ROLLED_BACK` runs older than a configurable retention epoch into read-only audit snapshots.
3. **Cross-Line Distributed Shards**: Replace local in-process shard iteration in `CalciteMillPipeline` with an asynchronous worker pool consuming identical `ShardPartition` contracts over IPC.
