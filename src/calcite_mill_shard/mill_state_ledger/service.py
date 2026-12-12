"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic epoch concurrency."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

from collections.abc import Mapping, Sequence

from calcite_mill_shard.mill_state_ledger.contracts import (
    ClassifierRunRecord,
    CommitBatchOutcome,
    CorrectionRecord,
    IdempotencyConflictError,
    LedgerConcurrencyError,
    LedgerSnapshot,
    MillVersionRecord,
    RetractedChannelRecord,
    RollbackOutcome,
    RunFoldEvidence,
    VersionNotFoundError,
)

DDL_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (id INTEGER PRIMARY KEY CHECK (id = 1), active_version INTEGER NOT NULL, current_epoch INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS mill_versions (version_id INTEGER PRIMARY KEY, parent_version INTEGER NOT NULL, epoch INTEGER NOT NULL, batch_key TEXT NOT NULL, payload_hash TEXT NOT NULL, weights_json TEXT NOT NULL, step_count INTEGER NOT NULL, norm_anchors_json TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS classifier_runs (batch_key TEXT PRIMARY KEY, version_id INTEGER NOT NULL, epoch INTEGER NOT NULL, payload_hash TEXT NOT NULL, record_count INTEGER NOT NULL, summary_json TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retracted_channels (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, wheel_ch TEXT NOT NULL, batch_key TEXT NOT NULL, reason TEXT NOT NULL, applied_version INTEGER NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS run_fold_evidence (batch_key TEXT PRIMARY KEY, shard_evidence_json TEXT NOT NULL, applied_retractions_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS run_corrections (correction_id INTEGER PRIMARY KEY AUTOINCREMENT, retraction_id INTEGER NOT NULL, batch_key TEXT NOT NULL, wheel_ch TEXT NOT NULL, channel_present INTEGER NOT NULL, action TEXT NOT NULL, basis TEXT NOT NULL, previous_digest TEXT NOT NULL, corrected_digest TEXT NOT NULL, previous_d97_mean TEXT NOT NULL, corrected_d97_mean TEXT NOT NULL, previous_status TEXT NOT NULL, new_status TEXT NOT NULL, applied_version INTEGER NOT NULL, created_at_ms INTEGER NOT NULL)",
)


class MillStateLedgerService:
    """Persists mill versions, classifier runs, and retractions in SQLite WAL."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(mode_row[0]).lower() if mode_row else "unknown"
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in DDL_STATEMENTS:
                    self._conn.execute(stmt)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return mode

    def ensure_genesis(self, weights_json: str, norm_anchors_json: str = "{}") -> tuple[int, int]:
        """Ensure version 0 / epoch 0 genesis checkpoint exists."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                meta = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
                if meta is not None:
                    self._conn.execute("COMMIT")
                    return int(meta["active_version"]), int(meta["current_epoch"])
                now_ms = int(time.time() * 1000)
                self._conn.execute(
                    "INSERT INTO mill_versions VALUES (0, 0, 0, 'genesis', 'genesis', ?, 0, ?, 'ACTIVE', ?)",
                    (weights_json, norm_anchors_json, now_ms),
                )
                self._conn.execute("INSERT INTO ledger_meta VALUES (1, 0, 0)")
                self._conn.execute("COMMIT")
                return 0, 0
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def current_head(self) -> tuple[int, int]:
        """Return (active_version, current_epoch)."""
        with self._lock:
            row = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
            return (0, 0) if row is None else (int(row["active_version"]), int(row["current_epoch"]))

    def commit_batch(
        self,
        batch_key: str,
        payload_hash: str,
        expected_epoch: int,
        record_count: int,
        weights_json: str,
        step_count: int,
        norm_anchors_json: str,
        summary_json: str,
    ) -> CommitBatchOutcome:
        """Atomically commit a batch with idempotency and optimistic epoch fencing."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT version_id, epoch, payload_hash FROM classifier_runs WHERE batch_key = ?",
                    (batch_key,),
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) == payload_hash:
                        self._conn.execute("COMMIT")
                        return CommitBatchOutcome(int(existing["version_id"]), int(existing["epoch"]), batch_key, True, "REPLAYED")
                    self._conn.execute("ROLLBACK")
                    raise IdempotencyConflictError(f"batch_key={batch_key} payload hash mismatch")

                meta = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
                if meta is None:
                    self._conn.execute("ROLLBACK")
                    raise LedgerConcurrencyError("ledger genesis not initialized")
                active_ver, current_epoch = int(meta["active_version"]), int(meta["current_epoch"])
                if current_epoch != expected_epoch:
                    self._conn.execute("ROLLBACK")
                    raise LedgerConcurrencyError(f"epoch mismatch: expected={expected_epoch}, actual={current_epoch}")

                max_row = self._conn.execute("SELECT COALESCE(MAX(version_id), 0) AS max_v FROM mill_versions").fetchone()
                next_ver, next_epoch = int(max_row["max_v"]) + 1, current_epoch + 1
                now_ms = int(time.time() * 1000)

                self._conn.execute(
                    "INSERT INTO mill_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                    (next_ver, active_ver, next_epoch, batch_key, payload_hash, weights_json, step_count, norm_anchors_json, now_ms),
                )
                self._conn.execute(
                    "INSERT INTO classifier_runs VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                    (batch_key, next_ver, next_epoch, payload_hash, record_count, summary_json, now_ms),
                )
                self._conn.execute("UPDATE ledger_meta SET active_version = ?, current_epoch = ? WHERE id = 1", (next_ver, next_epoch))
                self._conn.execute("COMMIT")
                return CommitBatchOutcome(next_ver, next_epoch, batch_key, False, "COMMITTED")
            except (IdempotencyConflictError, LedgerConcurrencyError):
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_retraction(
        self, wheel_ch: str, batch_key: str, reason: str, expected_epoch: int
    ) -> RetractedChannelRecord:
        """Persist a late wheel channel retraction and advance ledger epoch."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rec = self._insert_retraction(wheel_ch, batch_key, reason, expected_epoch)
                self._conn.execute("COMMIT")
                return rec
            except LedgerConcurrencyError:
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _insert_retraction(
        self, wheel_ch: str, batch_key: str, reason: str, expected_epoch: int
    ) -> RetractedChannelRecord:
        meta = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
        if meta is None:
            raise LedgerConcurrencyError("ledger genesis not initialized")
        active_ver, current_epoch = int(meta["active_version"]), int(meta["current_epoch"])
        if current_epoch != expected_epoch:
            raise LedgerConcurrencyError(f"retraction epoch mismatch: expected={expected_epoch}, actual={current_epoch}")
        now_ms = int(time.time() * 1000)
        cur = self._conn.execute(
            "INSERT INTO retracted_channels (wheel_ch, batch_key, reason, applied_version, created_at_ms) VALUES (?, ?, ?, ?, ?)",
            (wheel_ch, batch_key, reason, active_ver, now_ms),
        )
        self._conn.execute("UPDATE ledger_meta SET current_epoch = ? WHERE id = 1", (current_epoch + 1,))
        return RetractedChannelRecord(int(cur.lastrowid or 0), wheel_ch, batch_key, reason, active_ver, now_ms)

    def record_retraction_with_corrections(
        self,
        wheel_ch: str,
        batch_key: str,
        reason: str,
        expected_epoch: int,
        corrections: Sequence[CorrectionRecord],
        summary_updates: Mapping[str, tuple[str, str]] | None = None,
    ) -> RetractedChannelRecord:
        """Atomically persist a retraction alongside its run corrections.

        The retraction row, every correction audit row, and every corrected run
        summary commit or roll back as one unit, so a retraction receipt can never
        be observed without the booked-value corrections it justifies.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rec = self._insert_retraction(wheel_ch, batch_key, reason, expected_epoch)
                now_ms = int(time.time() * 1000)
                for corr in corrections:
                    self._conn.execute(
                        "INSERT INTO run_corrections (retraction_id, batch_key, wheel_ch, channel_present, action, basis, previous_digest, corrected_digest, previous_d97_mean, corrected_d97_mean, previous_status, new_status, applied_version, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            rec.retraction_id, corr.batch_key, corr.wheel_ch, int(corr.channel_present),
                            corr.action, corr.basis, corr.previous_digest, corr.corrected_digest,
                            corr.previous_d97_mean, corr.corrected_d97_mean, corr.previous_status,
                            corr.new_status, corr.applied_version, now_ms,
                        ),
                    )
                for run_key, (summary_json, new_status) in (summary_updates or {}).items():
                    self._conn.execute(
                        "UPDATE classifier_runs SET summary_json = ?, status = ? WHERE batch_key = ?",
                        (summary_json, new_status, run_key),
                    )
                self._conn.execute("COMMIT")
                return rec
            except LedgerConcurrencyError:
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def write_run_evidence(
        self, batch_key: str, shard_evidence_json: str, applied_retractions: Sequence[str]
    ) -> None:
        """Persist exact fold evidence for a booked run (idempotent on batch_key)."""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO run_fold_evidence (batch_key, shard_evidence_json, applied_retractions_json, created_at_ms) VALUES (?, ?, ?, ?)",
                (batch_key, shard_evidence_json, json.dumps(sorted(applied_retractions)), int(time.time() * 1000)),
            )

    def read_run_evidence(self, batch_key: str) -> RunFoldEvidence | None:
        """Return retained two-level fold evidence for a booked run, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT batch_key, shard_evidence_json, applied_retractions_json, created_at_ms FROM run_fold_evidence WHERE batch_key = ?",
                (batch_key,),
            ).fetchone()
            if row is None:
                return None
            return RunFoldEvidence(
                str(row["batch_key"]), str(row["shard_evidence_json"]),
                tuple(json.loads(row["applied_retractions_json"])), int(row["created_at_ms"]),
            )

    def rollback_to_version(self, target_version: int, expected_epoch: int | None = None) -> RollbackOutcome:
        """Roll back ledger head to target_version and bump epoch to fence writers."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                meta = self._conn.execute("SELECT active_version, current_epoch FROM ledger_meta WHERE id = 1").fetchone()
                if meta is None:
                    self._conn.execute("ROLLBACK")
                    raise VersionNotFoundError("ledger has no versions")
                prev_ver, current_epoch = int(meta["active_version"]), int(meta["current_epoch"])
                if expected_epoch is not None and current_epoch != expected_epoch:
                    self._conn.execute("ROLLBACK")
                    raise LedgerConcurrencyError(f"rollback epoch mismatch: expected={expected_epoch}, actual={current_epoch}")

                target = self._conn.execute(
                    "SELECT version_id, weights_json, step_count, norm_anchors_json, status FROM mill_versions WHERE version_id = ?",
                    (target_version,),
                ).fetchone()
                if target is None or str(target["status"]) != "ACTIVE":
                    self._conn.execute("ROLLBACK")
                    raise VersionNotFoundError(f"active version {target_version} not found for rollback")

                stale_rows = self._conn.execute(
                    "SELECT version_id FROM mill_versions WHERE version_id > ? AND status = 'ACTIVE' ORDER BY version_id ASC",
                    (target_version,),
                ).fetchall()
                rolled_back = tuple(int(r["version_id"]) for r in stale_rows)
                self._conn.execute("UPDATE mill_versions SET status = 'ROLLED_BACK' WHERE version_id > ?", (target_version,))
                self._conn.execute("UPDATE classifier_runs SET status = 'ROLLED_BACK' WHERE version_id > ?", (target_version,))
                new_epoch = current_epoch + 1
                self._conn.execute("UPDATE ledger_meta SET active_version = ?, current_epoch = ? WHERE id = 1", (target_version, new_epoch))
                self._conn.execute("COMMIT")
                return RollbackOutcome(
                    target_version, prev_ver, new_epoch, rolled_back,
                    str(target["weights_json"]), int(target["step_count"]), str(target["norm_anchors_json"]),
                )
            except (LedgerConcurrencyError, VersionNotFoundError):
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def snapshot(self) -> LedgerSnapshot:
        """Read a consistent snapshot of all ledger tables."""
        with self._lock:
            active_ver, current_epoch = self.current_head()
            ver_rows = self._conn.execute("SELECT * FROM mill_versions ORDER BY version_id ASC").fetchall()
            run_rows = self._conn.execute("SELECT * FROM classifier_runs ORDER BY version_id ASC, batch_key ASC").fetchall()
            ret_rows = self._conn.execute("SELECT * FROM retracted_channels ORDER BY retraction_id ASC").fetchall()
            corr_rows = self._conn.execute("SELECT * FROM run_corrections ORDER BY correction_id ASC").fetchall()
            return LedgerSnapshot(
                active_version=active_ver,
                current_epoch=current_epoch,
                journal_mode=self._journal_mode,
                versions=tuple(
                    MillVersionRecord(
                        int(r["version_id"]), int(r["parent_version"]), int(r["epoch"]), str(r["batch_key"]),
                        str(r["payload_hash"]), str(r["weights_json"]), int(r["step_count"]),
                        str(r["norm_anchors_json"]), str(r["status"]), int(r["created_at_ms"]),
                    )
                    for r in ver_rows
                ),
                runs=tuple(
                    ClassifierRunRecord(
                        str(r["batch_key"]), int(r["version_id"]), int(r["epoch"]), str(r["payload_hash"]),
                        int(r["record_count"]), str(r["summary_json"]), str(r["status"]), int(r["created_at_ms"]),
                    )
                    for r in run_rows
                ),
                retractions=tuple(
                    RetractedChannelRecord(
                        int(r["retraction_id"]), str(r["wheel_ch"]), str(r["batch_key"]),
                        str(r["reason"]), int(r["applied_version"]), int(r["created_at_ms"]),
                    )
                    for r in ret_rows
                ),
                corrections=tuple(
                    CorrectionRecord(
                        int(r["correction_id"]), int(r["retraction_id"]), str(r["batch_key"]),
                        str(r["wheel_ch"]), bool(r["channel_present"]), str(r["action"]),
                        str(r["basis"]), str(r["previous_digest"]), str(r["corrected_digest"]),
                        str(r["previous_d97_mean"]), str(r["corrected_d97_mean"]),
                        str(r["previous_status"]), str(r["new_status"]),
                        int(r["applied_version"]), int(r["created_at_ms"]),
                    )
                    for r in corr_rows
                ),
            )
