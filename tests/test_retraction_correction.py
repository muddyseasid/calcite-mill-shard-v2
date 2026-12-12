"""Tests for late-channel retraction, booked-run correction, and rollback fencing."""

from __future__ import annotations

from decimal import Decimal
import unittest

from calcite_mill_shard.classifier_intake import IntakeWindowPolicy
from calcite_mill_shard.grinder_shard_fold import (
    GrinderShardFoldService,
    dump_shard_summaries,
    load_shard_summaries,
)
from calcite_mill_shard.mill_state_ledger import (
    CORRECTION_RECOMPUTED,
    CORRECTION_SKIPPED_INACTIVE,
    CORRECTION_VERIFIED_ABSENT,
)
from calcite_mill_shard.pipeline import CalciteMillPipeline, PipelineConfig
from calcite_mill_shard.powder_parity_bench import PowderParityBenchService


def _frames(count: int = 24, seed: int = 3):
    return PowderParityBenchService().generate_mill_frames(count, seed=seed)


class TestRetractionCorrection(unittest.TestCase):
    """Retraction is a standing fact; booked runs are corrected exactly on evidence."""

    def setUp(self) -> None:
        self.frames = _frames()
        self.cutoff = self.frames[-1].event_ts_ms + 1_000
        self.pipeline = CalciteMillPipeline(PipelineConfig(db_path=":memory:"))

    def tearDown(self) -> None:
        self.pipeline.close()

    def _corrected_value(self, frames) -> str:
        policy = IntakeWindowPolicy(cutoff_ts_ms=self.cutoff, shard_count=4)
        intake = self.pipeline._intake.ingest_frames(frames, policy)  # noqa: SLF001
        fold = GrinderShardFoldService()
        return fold.merge_shards([fold.fold_shard(sh) for sh in intake.shards]).fold_digest

    def test_retraction_corrects_named_and_other_booked_batches_exactly(self) -> None:
        self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        self.pipeline.submit_batch("b2", self.frames[8:16], cutoff_ts_ms=self.cutoff)
        receipt = self.pipeline.retract_channel("W4", "b1")

        corrected = {c["batch_key"]: c for c in receipt["corrections"]}
        self.assertEqual(corrected["b1"]["action"], CORRECTION_RECOMPUTED)
        self.assertEqual(corrected["b2"]["action"], CORRECTION_RECOMPUTED)
        self.assertEqual(receipt["updated_fold_digest"], corrected["b1"]["corrected_digest"])
        self.assertEqual(
            receipt["updated_fold_digest"],
            self._corrected_value([f for f in self.frames[:8] if f.wheel_ch != "W4"]),
        )

    def test_unaffected_batch_is_verified_absent(self) -> None:
        # b1 carries W1..W4; a W2-only batch has no W4 channel to correct.
        self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        w2_only = [f for f in self.frames[8:16] if f.wheel_ch == "W2"]
        self.pipeline.submit_batch("w2", w2_only, cutoff_ts_ms=self.cutoff)
        receipt = self.pipeline.retract_channel("W4", "b1")
        actions = {c["batch_key"]: c["action"] for c in receipt["corrections"]}
        self.assertEqual(actions["w2"], CORRECTION_VERIFIED_ABSENT)

    def test_old_batch_replay_reproduces_current_booked_value(self) -> None:
        self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        receipt = self.pipeline.retract_channel("W4", "b1")
        replay = self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["summary"]["fold_digest"], receipt["updated_fold_digest"])

    def test_new_batch_is_not_biased_by_retracted_channel(self) -> None:
        self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        self.pipeline.retract_channel("W4", "b1")
        new = self.pipeline.submit_batch("b3", self.frames[16:24], cutoff_ts_ms=self.cutoff)
        self.assertEqual(new["summary"]["retracted_channels"], ["W4"])
        self.assertEqual(
            new["summary"]["fold_digest"],
            self._corrected_value([f for f in self.frames[16:24] if f.wheel_ch != "W4"]),
        )

    def test_retraction_does_not_churn_calibration(self) -> None:
        self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        before = self.pipeline.get_ledger_state()["weights"]
        step_before = self.pipeline.get_ledger_state()["step_count"]
        self.pipeline.retract_channel("W4", "b1")
        after = self.pipeline.get_ledger_state()
        self.assertEqual(before, after["weights"])
        self.assertEqual(step_before, after["step_count"])

    def test_rollback_keeps_retraction_standing(self) -> None:
        self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        self.pipeline.submit_batch("b2", self.frames[8:16], cutoff_ts_ms=self.cutoff)
        receipt = self.pipeline.retract_channel("W4", "b1")
        self.pipeline.rollback_version(target_version=1)

        state = self.pipeline.get_ledger_state()
        self.assertEqual(state["active_version"], 1)
        self.assertEqual([rt["wheel_ch"] for rt in state["retractions"]], ["W4"])
        self.assertEqual([rt["wheel_ch"] for rt in self.pipeline.rollback_version(1)["retained_retractions"]], ["W4"])

        replay = self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        self.assertEqual(replay["summary"]["fold_digest"], receipt["updated_fold_digest"])

        new = self.pipeline.submit_batch("b4", self.frames[16:24], cutoff_ts_ms=self.cutoff)
        self.assertEqual(new["summary"]["retracted_channels"], ["W4"])

    def test_rolled_back_run_is_audited_not_recomputed(self) -> None:
        self.pipeline.submit_batch("b1", self.frames[:8], cutoff_ts_ms=self.cutoff)
        self.pipeline.submit_batch("b2", self.frames[8:16], cutoff_ts_ms=self.cutoff)
        self.pipeline.rollback_version(target_version=1)  # b2 now ROLLED_BACK
        receipt = self.pipeline.retract_channel("W4", "b1")
        actions = {c["batch_key"]: c["action"] for c in receipt["corrections"]}
        self.assertEqual(actions["b2"], CORRECTION_SKIPPED_INACTIVE)
        self.assertEqual(actions["b1"], CORRECTION_RECOMPUTED)

    def test_retraction_before_batch_booking_still_excludes_channel(self) -> None:
        # Out-of-order ingestion: retraction arrives first, batch is booked later.
        self.pipeline.submit_batch("b0", [f for f in self.frames[:8] if f.wheel_ch == "W1"], cutoff_ts_ms=self.cutoff)
        self.pipeline.retract_channel("W4", "future-batch")  # no such booked run yet
        late = self.pipeline.submit_batch("future-batch", self.frames[8:16], cutoff_ts_ms=self.cutoff)
        self.assertEqual(late["summary"]["retracted_channels"], ["W4"])
        self.assertEqual(
            late["summary"]["fold_digest"],
            self._corrected_value([f for f in self.frames[8:16] if f.wheel_ch != "W4"]),
        )

    def test_shard_evidence_round_trips_exactly(self) -> None:
        fold = GrinderShardFoldService()
        shards = [fold.fold_frames(self.frames[:6], 0), fold.fold_frames(self.frames[6:12], 1)]
        rebuilt = load_shard_summaries(dump_shard_summaries(shards))
        full = fold.merge_shards(shards)
        restored = fold.merge_shards(rebuilt)
        self.assertEqual(full.fold_digest, restored.fold_digest)
        self.assertEqual(full.d97_variance, restored.d97_variance)
        retracted_a = fold.retract_channel(full, "W3")
        retracted_b = fold.retract_channel(restored, "W3")
        self.assertEqual(retracted_a.fold_digest, retracted_b.fold_digest)


if __name__ == "__main__":
    unittest.main()
