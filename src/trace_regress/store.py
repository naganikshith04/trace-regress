"""SQLite golden and run store: parameterized queries, WAL, migrations, staleness metadata."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from trace_regress.schema import SCHEMA_VER, NormTrace, Tolerance

MIGRATIONS = [
    """
    CREATE TABLE golden(
        task_id TEXT NOT NULL,
        model_family TEXT NOT NULL,
        approved_at TEXT NOT NULL,
        approved_by TEXT NOT NULL,
        trace_json TEXT NOT NULL,
        tolerance_json TEXT NOT NULL,
        schema_ver INTEGER NOT NULL,
        model_digest TEXT NOT NULL DEFAULT '',
        prompt_hash TEXT NOT NULL DEFAULT '',
        tool_schema_hash TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (task_id, model_family)
    );
    CREATE TABLE runs(
        run_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        model TEXT NOT NULL,
        idx INTEGER NOT NULL,
        trace_json TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (run_id, idx)
    );
    CREATE INDEX runs_task_model ON runs(task_id, model);
    CREATE TABLE cross_model_ok(
        task_id TEXT NOT NULL,
        model_a TEXT NOT NULL,
        model_b TEXT NOT NULL,
        PRIMARY KEY (task_id, model_a, model_b)
    );
    """,
]


class ApprovalRequired(PermissionError):
    """Raised when a golden is written without an explicit approve=True."""


class GoldenExists(Exception):
    """Raised instead of silently overwriting an existing golden."""


@dataclass(frozen=True)
class GoldenRecord:
    task_id: str
    model_family: str
    approved_at: str
    approved_by: str
    trace: NormTrace
    tolerance: Tolerance
    schema_ver: int
    model_digest: str
    prompt_hash: str
    tool_schema_hash: str

    def to_export(self) -> dict:
        return {
            "task_id": self.task_id, "model_family": self.model_family,
            "approved_at": self.approved_at, "approved_by": self.approved_by,
            "trace": self.trace.to_dict(), "tolerance": self.tolerance.to_dict(),
            "schema_ver": self.schema_ver, "model_digest": self.model_digest,
            "prompt_hash": self.prompt_hash, "tool_schema_hash": self.tool_schema_hash,
        }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id() -> str:
    return "r-" + uuid.uuid4().hex[:8]


class Store:
    def __init__(self, path, timeout: float = 5.0):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, timeout=timeout)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._migrate()

    def close(self) -> None:
        self.conn.close()

    @property
    def user_version(self) -> int:
        return int(self.conn.execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        version = self.user_version
        for i in range(version, len(MIGRATIONS)):
            self.conn.executescript(MIGRATIONS[i])
            self.conn.execute(f"PRAGMA user_version={i + 1}")
            self.conn.commit()

    # -- runs -----------------------------------------------------------------
    def save_run(self, run_id: str, task_id: str, model: str, idx: int, trace: NormTrace,
                 status: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO runs(run_id, task_id, model, idx, trace_json, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, task_id, model, idx, json.dumps(trace.to_dict(), sort_keys=True),
                 status, utc_now()),
            )

    def latest_run_id(self, task_id: str, model: str) -> str | None:
        row = self.conn.execute(
            "SELECT run_id FROM runs WHERE task_id = ? AND model = ? ORDER BY rowid DESC LIMIT 1",
            (task_id, model),
        ).fetchone()
        return row["run_id"] if row else None

    def load_runs(self, run_id: str) -> list:
        rows = self.conn.execute(
            "SELECT idx, trace_json FROM runs WHERE run_id = ? ORDER BY idx", (run_id,)
        ).fetchall()
        return [NormTrace.from_dict(json.loads(r["trace_json"])) for r in rows]

    def latest_run(self, task_id: str, model: str) -> NormTrace | None:
        row = self.conn.execute(
            "SELECT trace_json FROM runs WHERE task_id = ? AND model = ? "
            "ORDER BY rowid DESC LIMIT 1", (task_id, model)).fetchone()
        return NormTrace.from_dict(json.loads(row["trace_json"])) if row else None

    # -- goldens --------------------------------------------------------------
    def save_golden(self, task_id: str, model_family: str, trace: NormTrace,
                    tolerance: Tolerance, *, approve: bool = False, replace: bool = False,
                    approved_by: str = "local", model_digest: str = "", prompt_hash: str = "",
                    tool_schema_hash: str = "") -> None:
        if approve is not True:
            raise ApprovalRequired("writing a golden requires an explicit approve=True")
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        try:
            with self.conn:
                self.conn.execute(
                    f"{verb} INTO golden(task_id, model_family, approved_at, approved_by, "
                    "trace_json, tolerance_json, schema_ver, model_digest, prompt_hash, "
                    "tool_schema_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (task_id, model_family, utc_now(), approved_by,
                     json.dumps(trace.to_dict(), sort_keys=True),
                     json.dumps(tolerance.to_dict(), sort_keys=True), SCHEMA_VER,
                     model_digest, prompt_hash, tool_schema_hash),
                )
        except sqlite3.IntegrityError as exc:
            raise GoldenExists(
                f"a golden for task '{task_id}' and model '{model_family}' already exists; "
                "re-approve with replace=True") from exc

    @staticmethod
    def _record(row) -> GoldenRecord:
        return GoldenRecord(
            task_id=row["task_id"], model_family=row["model_family"],
            approved_at=row["approved_at"], approved_by=row["approved_by"],
            trace=NormTrace.from_dict(json.loads(row["trace_json"])),
            tolerance=Tolerance.from_dict(json.loads(row["tolerance_json"])),
            schema_ver=row["schema_ver"], model_digest=row["model_digest"],
            prompt_hash=row["prompt_hash"], tool_schema_hash=row["tool_schema_hash"],
        )

    def load_golden(self, task_id: str, model_family: str) -> GoldenRecord | None:
        row = self.conn.execute(
            "SELECT * FROM golden WHERE task_id = ? AND model_family = ?",
            (task_id, model_family)).fetchone()
        return self._record(row) if row else None

    def list_goldens(self) -> list:
        rows = self.conn.execute(
            "SELECT * FROM golden ORDER BY task_id, model_family").fetchall()
        return [self._record(r) for r in rows]

    def stale_reasons(self, task_id: str, model_family: str, *, prompt_hash: str = "",
                      tool_schema_hash: str = "", model_digest: str = "") -> list:
        g = self.load_golden(task_id, model_family)
        if g is None:
            return ["golden missing"]
        reasons = []
        for label, stored, current in (
            ("prompt hash", g.prompt_hash, prompt_hash),
            ("tool schema hash", g.tool_schema_hash, tool_schema_hash),
            ("model digest", g.model_digest, model_digest),
        ):
            if stored and current and stored != current:
                reasons.append(f"{label} changed")
        return reasons

    def is_stale(self, task_id: str, model_family: str, **current) -> bool:
        return bool(self.stale_reasons(task_id, model_family, **current))

    # -- export / import ------------------------------------------------------
    def export_goldens(self) -> str:
        items = [g.to_export() for g in self.list_goldens()]
        return json.dumps(items, sort_keys=True, indent=2) + "\n"

    def import_goldens(self, text: str, *, replace: bool = False,
                       skip_existing: bool = False) -> int:
        items = json.loads(text)
        if not isinstance(items, list):
            raise ValueError("golden export must be a JSON list")
        count = 0
        for it in items:
            if int(it.get("schema_ver", SCHEMA_VER)) > SCHEMA_VER:
                raise ValueError("golden was written by a newer trace-regress schema")
            if skip_existing and self.load_golden(it["task_id"], it["model_family"]):
                continue
            verb = "INSERT OR REPLACE" if replace else "INSERT"
            try:
                with self.conn:
                    self.conn.execute(
                        f"{verb} INTO golden(task_id, model_family, approved_at, approved_by, "
                        "trace_json, tolerance_json, schema_ver, model_digest, prompt_hash, "
                        "tool_schema_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (it["task_id"], it["model_family"], it["approved_at"], it["approved_by"],
                         json.dumps(it["trace"], sort_keys=True),
                         json.dumps(it["tolerance"], sort_keys=True),
                         int(it.get("schema_ver", SCHEMA_VER)), it.get("model_digest", ""),
                         it.get("prompt_hash", ""), it.get("tool_schema_hash", "")),
                    )
            except sqlite3.IntegrityError as exc:
                raise GoldenExists(
                    f"golden for '{it['task_id']}'/'{it['model_family']}' already exists; "
                    "pass replace=True to overwrite") from exc
            count += 1
        return count

    # -- cross-model ----------------------------------------------------------
    def mark_cross_model_ok(self, task_id: str, model_a: str, model_b: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO cross_model_ok(task_id, model_a, model_b) VALUES (?, ?, ?)",
                (task_id, model_a, model_b))

    def is_cross_model_ok(self, task_id: str, model_a: str, model_b: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM cross_model_ok WHERE task_id = ? AND model_a = ? AND model_b = ?",
            (task_id, model_a, model_b)).fetchone()
        return row is not None
