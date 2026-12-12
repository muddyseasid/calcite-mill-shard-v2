"""Top-level orchestrator coordinating intake, fold, gradients, drift, and ledger."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import threading

from calcite_mill_shard.agglom_drift_fence import AgglomDriftFenceService
from calcite_mill_shard.classifier_intake import (
    ClassifierIntakeService,
    IntakeBatchResult,
    IntakeWindowPolicy,
    MillTelemetryFrame,
)
from calcite_mill_shard.grinder_shard_fold import (
    FoldBatchResult,
    GrinderShardFoldService,
    dump_shard_summaries,
    load_shard_summaries,
)
from calcite_mill_shard.micron_span_norm import MicronSpanNormService
from calcite_mill_shard.mill_state_ledger import (
    CORRECTION_RECOMPUTED,
    CORRECTION_SKIPPED_INACTIVE,
    CORRECTION_SKIPPED_NO_EVIDENCE,
    CORRECTION_VERIFIED_ABSENT,
    CORRECTION_VERIFIED_ALREADY_RETRACTED,
    ClassifierRunRecord,
    CorrectionRecord,
    IdempotencyConflictError,
    LedgerConcurrencyError,
    MillStateLedgerService,
)
from calcite_mill_shard.powder_grad_accum import ModelWeightVector, PowderGradAccumService
from calcite_mill_shard.powder_parity_bench import PowderParityBenchService


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime parameters loaded from defaults.json or explicit overrides."""

    db_path: str = ":memory:"
    shard_count: int = 4
    base_learning_rate: Decimal = Decimal("0.05")
    gradient_clip_norm: Decimal = Decimal("1.50")
    softmax_temperature: Decimal = Decimal("1.0")
    agglom_quarantine_z: Decimal = Decimal("3.2")
    drift_alert_threshold: Decimal = Decimal("0.45")
    default_target_d97_um: Decimal = Decimal("10.0")

    @classmethod
    def from_json_file(cls, path: Path, db_path: str | None = None) -> PipelineConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        mill, srv = raw.get("mill_defaults", {}), raw.get("server", {})
        return cls(
            db_path=db_path if db_path is not None else str(srv.get("db_path", ":memory:")),
            shard_count=int(mill.get("shard_count", 4)),
            base_learning_rate=Decimal(str(mill.get("base_learning_rate", "0.05"))),
            gradient_clip_norm=Decimal(str(mill.get("gradient_clip_norm", "1.50"))),
            softmax_temperature=Decimal(str(mill.get("softmax_temperature", "1.0"))),
            agglom_quarantine_z=Decimal(str(mill.get("agglom_quarantine_z", "3.2"))),
            drift_alert_threshold=Decimal(str(mill.get("drift_alert_threshold", "0.45"))),
            default_target_d97_um=Decimal(str(mill.get("default_target_d97_um", "10.0"))),
        )


class CalciteMillPipeline:
    """End-to-end vertical roller mill shard aggregation and checkpoint pipeline."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self._lock = threading.RLock()
        self._intake = ClassifierIntakeService(default_shard_count=self._config.shard_count)
        self._norm = MicronSpanNormService(initial_version=0)
        self._fold = GrinderShardFoldService()
        self._grad = PowderGradAccumService(
            base_lr=self._config.base_learning_rate, clip_norm=self._config.gradient_clip_norm, initial_version=0
        )
        self._drift = AgglomDriftFenceService(
            default_baseline_d97_um=self._config.default_target_d97_um,
            temperature=self._config.softmax_temperature,
            quarantine_z_threshold=self._config.agglom_quarantine_z,
            drift_alert_threshold=self._config.drift_alert_threshold,
            initial_version=0,
        )
        self._ledger = MillStateLedgerService(db_path=self._config.db_path)
        self._bench = PowderParityBenchService(shard_count=self._config.shard_count)
        self._ledger.ensure_genesis(json.dumps(self._grad.weights.to_dict(), sort_keys=True), "{}")

    def close(self) -> None:
        self._ledger.close()

    def submit_batch(
        self,
        batch_key: str,
        raw_frames: Sequence[MillTelemetryFrame | Mapping[str, object]],
        cutoff_ts_ms: int,
        expected_epoch: int | None = None,
        retracted_channels: Sequence[str] = (),
        window_start_ts_ms: int = 0,
    ) -> dict[str, object]:
        """Execute causal intake, norm, shard fold, gradient step, drift fence, and commit."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        with self._lock:
            active_ver, current_epoch = self._ledger.current_head()
            target_epoch = current_epoch if expected_epoch is None else expected_epoch
            policy = IntakeWindowPolicy(cutoff_ts_ms=cutoff_ts_ms, window_start_ts_ms=window_start_ts_ms, shard_count=self._config.shard_count)
            intake_res = self._intake.ingest_frames(raw_frames, policy)
            requested_retractions = self._normalize_channels(retracted_channels)
            payload_hash = self._compute_payload_hash(intake_res.accepted, cutoff_ts_ms, requested_retractions)

            snap = self._ledger.snapshot()
            for existing in snap.runs:
                if existing.batch_key == batch_key:
                    if existing.payload_hash == payload_hash:
                        return self._replay_response(existing)
                    raise IdempotencyConflictError(f"batch_key={batch_key} already exists with different payload")

            if target_epoch != current_epoch:
                raise LedgerConcurrencyError(f"epoch mismatch: expected={target_epoch}, actual={current_epoch}")

            # A new batch must not be biased by a channel already retracted as a
            # standing sensor fault: combine ledger retractions with any the caller
            # requests on this payload. Retracting one channel therefore also drops
            # it from every subsequent fold, which is what keeps later particle-size
            # estimates from staying high.
            standing = tuple(sorted({rt.wheel_ch for rt in snap.retractions}))
            effective_retractions = tuple(sorted(set(standing) | set(requested_retractions)))
            fold_res = self._fold.merge_shards(
                [self._fold.fold_shard(sh) for sh in intake_res.shards],
                retracted_channels=effective_retractions,
            )
            next_ver = max((v.version_id for v in snap.versions), default=0) + 1
            norm_res = self._norm.normalize_batch(intake_res.accepted, version_id=next_ver)
            for sh in intake_res.shards:
                self._grad.stage_micro_batch(sh.frames, f"{batch_key}:s{sh.shard_id}", version_id=active_ver)
            step_res = self._grad.commit_step(expected_version=active_ver, next_version=next_ver)
            drift_res = self._drift.evaluate_fold(fold_res, version_id=next_ver)

            summary = self._build_summary(intake_res, fold_res, norm_res, step_res, drift_res)
            summary["retracted_channels"] = list(fold_res.retracted_channels)
            outcome = self._ledger.commit_batch(
                batch_key, payload_hash, target_epoch, len(intake_res.accepted),
                json.dumps(step_res.weights_after.to_dict(), sort_keys=True),
                step_res.step_count, json.dumps(self._norm.snapshot_anchors(), sort_keys=True),
                json.dumps(summary, sort_keys=True),
            )
            self._ledger.write_run_evidence(batch_key, dump_shard_summaries(fold_res.shard_summaries), fold_res.retracted_channels)
            return {"status": outcome.status, "replayed": outcome.replayed, "batch_key": outcome.batch_key, "version_id": outcome.version_id, "epoch": outcome.epoch, "summary": summary}

    def retract_channel(
        self, wheel_ch: str, batch_key: str, reason: str = "late_sensor_fault", expected_epoch: int | None = None
    ) -> dict[str, object]:
        """Record a late wheel-channel retraction and correct every affected booked run.

        The retraction is a standing ledger fact scoped to the named batch, but a
        coarse-particle sensor fault also biases every still-booked run that folded
        that channel. Each such run is corrected exactly from its retained two-level
        shard evidence, while calibration (weights, anchors, drift baseline) is left
        untouched so a full-line recompute cannot churn model versions. Runs that are
        already rolled back are not booked values and are only audited, and runs
        without retained evidence are reported as uncorrectable rather than guessed.
        """
        channel = wheel_ch.strip()
        if not channel:
            raise ValueError("wheel_ch must be non-empty")
        with self._lock:
            _, current_epoch = self._ledger.current_head()
            ledger_epoch = current_epoch if expected_epoch is None else expected_epoch
            snap = self._ledger.snapshot()
            # A retraction may arrive before its batch is booked under out-of-order
            # ingestion; it is still a valid standing exclusion, and the batch will
            # fold with the channel omitted when it does arrive.

            corrections: list[CorrectionRecord] = []
            summary_updates: dict[str, tuple[str, str]] = {}
            for run in snap.runs:
                corr = self._plan_correction(run, channel, snap.active_version)
                corrections.append(corr)
                if corr.action == CORRECTION_RECOMPUTED:
                    summary_updates[run.batch_key] = (corr.summary_json, corr.new_status)

            rec = self._ledger.record_retraction_with_corrections(
                channel, batch_key, reason, ledger_epoch,
                corrections=corrections, summary_updates=summary_updates,
            )
            _, new_epoch = self._ledger.current_head()
            named = next((c for c in corrections if c.batch_key == batch_key), None)
            booked = named is not None and not named.action.startswith("SKIPPED")
            return {
                "retraction_id": rec.retraction_id, "wheel_ch": rec.wheel_ch, "batch_key": rec.batch_key,
                "reason": rec.reason, "applied_version": rec.applied_version, "epoch": new_epoch,
                "named_action": named.action if named else "",
                "updated_fold_digest": named.corrected_digest if booked else "",
                "updated_d97_mean": named.corrected_d97_mean if booked else "0",
                "corrections": [self._correction_to_dict(c) for c in corrections],
            }

    def rollback_version(self, target_version: int, expected_epoch: int | None = None) -> dict[str, object]:
        """Atomically roll back ledger and fence norm, gradient, and drift modules.

        Rollback restores model calibration only. Retraction and correction facts
        live outside the version snapshots, so rolling back to a version that
        predates a retraction can never resurrect the retracted channel.
        """
        with self._lock:
            outcome = self._ledger.rollback_to_version(target_version=target_version, expected_epoch=expected_epoch)
            restored_weights = ModelWeightVector.from_dict(json.loads(outcome.restored_weights_json))
            self._norm.reset_for_version(outcome.target_version)
            buf = self._grad.rollback_to_version(outcome.target_version, restored_weights, outcome.restored_step_count)
            self._drift.reset_to_version(outcome.target_version)
            snap = self._ledger.snapshot()
            return {
                "target_version": outcome.target_version, "previous_version": outcome.previous_version,
                "new_epoch": outcome.new_epoch, "rolled_back_versions": list(outcome.rolled_back_versions),
                "restored_step_count": outcome.restored_step_count, "discarded_staged_batches": buf.discarded_stage_count,
                "module_versions": {"norm": self._norm.active_version, "grad": self._grad.active_version, "drift": self._drift.active_version},
                "retained_retractions": [{"wheel_ch": rt.wheel_ch, "batch_key": rt.batch_key} for rt in snap.retractions],
            }

    def get_ledger_state(self) -> dict[str, object]:
        """Return current ledger checkpoint, module fence versions, and history."""
        with self._lock:
            snap = self._ledger.snapshot()
            return {
                "active_version": snap.active_version, "current_epoch": snap.current_epoch, "journal_mode": snap.journal_mode,
                "module_versions": {"norm": self._norm.active_version, "grad": self._grad.active_version, "drift": self._drift.active_version},
                "weights": self._grad.weights.to_dict(), "step_count": self._grad.step_count,
                "versions": [{"version_id": v.version_id, "epoch": v.epoch, "batch_key": v.batch_key, "step_count": v.step_count, "status": v.status} for v in snap.versions],
                "runs": [{"batch_key": r.batch_key, "version_id": r.version_id, "record_count": r.record_count, "status": r.status} for r in snap.runs],
                "retractions": [{"retraction_id": rt.retraction_id, "wheel_ch": rt.wheel_ch, "batch_key": rt.batch_key, "reason": rt.reason, "applied_version": rt.applied_version} for rt in snap.retractions],
                "corrections": [self._correction_to_dict(c) for c in snap.corrections],
            }

    def _replay_response(self, run: ClassifierRunRecord) -> dict[str, object]:
        """Return the currently booked summary for an idempotent replay.

        The booked summary is the corrected value, so replaying an old batch after
        its channel was retracted reproduces the current ledger value rather than
        the pre-correction receipt.
        """
        return {
            "status": "REPLAYED", "replayed": True, "batch_key": run.batch_key,
            "version_id": run.version_id, "epoch": run.epoch, "run_status": run.status,
            "summary": json.loads(run.summary_json),
        }

    def _plan_correction(
        self, run: ClassifierRunRecord, channel: str, applied_version: int
    ) -> CorrectionRecord:
        """Decide whether a booked run needs a fold correction and compute it exactly.

        Basis rules (recorded on every correction row):
        - Run already ROLLED_BACK: not a booked value; audit as SKIPPED_INACTIVE.
        - No retained shard evidence: cannot recompute exactly; audit as
          SKIPPED_NO_EVIDENCE instead of guessing a value.
        - Channel already absent from the booked fold: the booked summary is already
          the exact clean-exclusion fold; audit as VERIFIED_ABSENT / ALREADY_RETRACTED.
        - Channel present: recompute the fold from the stored Level-1 summaries with
          the channel excluded; this equals folding the original batch with the
          channel omitted (Retraction Exactness), so record RECOMPUTED.
        """
        summary = json.loads(run.summary_json)
        previous_digest = str(summary.get("fold_digest", ""))
        previous_d97 = str(summary.get("d97_mean", "0"))
        already = tuple(summary.get("retracted_channels", ()))

        if run.status == "ROLLED_BACK" or run.status not in ("ACTIVE", "CORRECTED"):
            return self._correction(
                run, channel, False, CORRECTION_SKIPPED_INACTIVE,
                "run status is not an active booked value (already rolled back)",
                previous_digest, previous_digest, previous_d97, previous_d97,
                run.status, run.status, None,
            )

        evidence = self._ledger.read_run_evidence(run.batch_key)
        if evidence is None:
            return self._correction(
                run, channel, False, CORRECTION_SKIPPED_NO_EVIDENCE,
                "no retained two-level shard evidence; exact recompute not possible",
                previous_digest, previous_digest, previous_d97, previous_d97,
                run.status, run.status, applied_version,
            )

        shards = load_shard_summaries(evidence.shard_evidence_json)
        channel_present = any(channel in shard.channel_summaries for shard in shards)
        if not channel_present:
            action = (
                CORRECTION_VERIFIED_ALREADY_RETRACTED
                if channel in evidence.applied_retractions or channel in already
                else CORRECTION_VERIFIED_ABSENT
            )
            basis = (
                "channel was already excluded from this booked fold; booked value is exact"
                if action == CORRECTION_VERIFIED_ALREADY_RETRACTED
                else "channel never appeared in this booked fold; booked value is exact"
            )
            return self._correction(
                run, channel, False, action, basis,
                previous_digest, previous_digest, previous_d97, previous_d97,
                run.status, run.status, applied_version,
            )

        next_retractions = tuple(sorted(set(evidence.applied_retractions) | set(already) | {channel}))
        corrected = self._fold.merge_shards(shards, retracted_channels=next_retractions)
        corrected_summary = dict(summary)
        corrected_summary.update(
            {
                "accepted_count": corrected.active_count,
                "d50_mean": str(corrected.d50_mean), "d97_mean": str(corrected.d97_mean),
                "d97_variance": str(corrected.d97_variance), "span_mean": str(corrected.span_mean),
                "fold_digest": corrected.fold_digest,
                "retracted_channels": list(corrected.retracted_channels),
            }
        )
        corrected_summary["corrected_by_retraction_of"] = channel
        new_status = "CORRECTED" if run.status == "ACTIVE" else run.status
        return self._correction(
            run, channel, True, CORRECTION_RECOMPUTED,
            "channel present in booked fold; exact recompute from retained shard evidence",
            previous_digest, corrected.fold_digest, previous_d97, str(corrected.d97_mean),
            run.status, new_status, applied_version,
            summary_json=json.dumps(corrected_summary, sort_keys=True),
        )

    @staticmethod
    def _correction(
        run: ClassifierRunRecord, channel: str, channel_present: bool, action: str, basis: str,
        prev_digest: str, corrected_digest: str, prev_d97: str, corrected_d97: str,
        prev_status: str, new_status: str, applied_version: int | None, summary_json: str = "",
    ) -> CorrectionRecord:
        # correction_id / retraction_id / created_at_ms are assigned by the ledger
        # when the row is persisted; the retraction carries applied_version.
        return CorrectionRecord(
            correction_id=0, retraction_id=0, batch_key=run.batch_key, wheel_ch=channel,
            channel_present=channel_present, action=action, basis=basis,
            previous_digest=prev_digest, corrected_digest=corrected_digest,
            previous_d97_mean=prev_d97, corrected_d97_mean=corrected_d97,
            previous_status=prev_status, new_status=new_status,
            applied_version=0 if applied_version is None else applied_version,
            created_at_ms=0, summary_json=summary_json,
        )

    @staticmethod
    def _correction_to_dict(corr: CorrectionRecord) -> dict[str, object]:
        return {
            "batch_key": corr.batch_key, "wheel_ch": corr.wheel_ch,
            "channel_present": corr.channel_present, "action": corr.action, "basis": corr.basis,
            "previous_digest": corr.previous_digest, "corrected_digest": corr.corrected_digest,
            "previous_d97_mean": corr.previous_d97_mean, "corrected_d97_mean": corr.corrected_d97_mean,
            "previous_status": corr.previous_status, "new_status": corr.new_status,
        }

    @staticmethod
    def _normalize_channels(channels: Sequence[str]) -> tuple[str, ...]:
        return tuple(sorted({str(ch).strip() for ch in channels if str(ch).strip()}))

    @staticmethod
    def _build_summary(intake_res: IntakeBatchResult, fold_res: FoldBatchResult, norm_res, step_res, drift_res) -> dict[str, object]:
        return {
            "accepted_count": len(intake_res.accepted), "rejected_count": len(intake_res.rejected),
            "masked_count": intake_res.masked_count, "future_cutoff_count": intake_res.future_cutoff_count,
            "d50_mean": str(fold_res.d50_mean), "d97_mean": str(fold_res.d97_mean),
            "d97_variance": str(fold_res.d97_variance), "span_mean": str(fold_res.span_mean),
            "fold_digest": fold_res.fold_digest, "norm_digest": norm_res.norm_digest,
            "grad_step_digest": step_res.step_digest, "learning_rate": str(step_res.learning_rate),
            "was_clipped": step_res.was_clipped, "weighted_d97_um": str(drift_res.weighted_d97_um),
            "quarantined_channels": list(drift_res.quarantined_channels), "alert_triggered": drift_res.alert_triggered,
        }

    def run_parity_audit(self, sample_count: int = 24, seed: int = 1509) -> dict[str, object]:
        """Run six-mode equivalence audit across deterministic synthetic mill frames."""
        frames = self._bench.generate_mill_frames(max(4, sample_count), seed=seed)
        report = self._bench.run_six_mode_parity(frames, cutoff_ts_ms=frames[-1].event_ts_ms + 10_000)
        return {
            "all_equal": report.all_equal, "reference_fold_digest": report.reference_fold_digest,
            "reference_grad_digest": report.reference_grad_digest, "mismatches": list(report.mismatches),
            "modes": {
                name: {"active_count": s.active_count, "d50_mean": str(s.d50_mean), "d97_mean": str(s.d97_mean), "d97_variance": str(s.d97_variance), "fold_digest": s.fold_digest, "grad_step_digest": s.grad_step_digest}
                for name, s in report.modes.items()
            },
        }

    def run_demo(self) -> dict[str, object]:
        """Execute a complete local demonstration across all seven modules."""
        frames = self._bench.generate_mill_frames(24, seed=1509)
        cutoff = frames[-1].event_ts_ms + 10_000
        b1 = self.submit_batch("demo-batch-1", frames[:12], cutoff_ts_ms=cutoff)
        b1_replay = self.submit_batch("demo-batch-1", frames[:12], cutoff_ts_ms=cutoff)
        b2 = self.submit_batch("demo-batch-2", frames[12:], cutoff_ts_ms=cutoff)
        retract = self.retract_channel("W3", "demo-batch-2", reason="wheel_seal_purge")
        b2_replay = self.submit_batch("demo-batch-2", frames[12:], cutoff_ts_ms=cutoff)
        rb = self.rollback_version(target_version=1)
        parity = self.run_parity_audit(sample_count=16)
        head = self.get_ledger_state()
        return {
            "batch_1": b1, "batch_1_replay": {"status": b1_replay["status"], "replayed": b1_replay["replayed"]},
            "batch_2": b2, "retraction": retract,
            "batch_2_replay_matches_correction": b2_replay["summary"]["fold_digest"] == retract["updated_fold_digest"],
            "rollback": rb, "parity_all_equal": parity["all_equal"],
            "ledger_head": {"active_version": head["active_version"], "current_epoch": head["current_epoch"]},
        }

    @staticmethod
    def _compute_payload_hash(
        frames: Sequence[MillTelemetryFrame], cutoff_ts_ms: int, retracted_channels: Sequence[str]
    ) -> str:
        payload = {
            "cutoff_ts_ms": cutoff_ts_ms,
            "retracted": sorted(retracted_channels),
            "frames": [[f.mill_line, f.wheel_ch, f.laser_seq, f.event_ts_ms, str(f.rotor_rpm), str(f.grinding_pressure_mpa), str(f.air_sweep_m3h), str(f.feed_moisture_pct), str(f.d50_um), str(f.d97_um)] for f in frames],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
