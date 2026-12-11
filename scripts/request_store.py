"""Durable, lossless request evidence shared by the monitor and cache probe.

Construction and reads never create a database. Each write has its own FULL-sync
SQLite transaction; WAL allows the monitor, probe and analysis to run together.
The indexed columns support selection, while compressed JSON retains the complete
record (including original float values and explicit nulls).
"""

import json
import errno
import os
import sqlite3
import tempfile
import time
import zlib
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path


SCHEMA_VERSION = 1
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "runtime"
DEFAULT_REQUEST_DB = DEFAULT_DATA_DIR / "request_audit.sqlite3"
DEFAULT_MONITOR_LOCK = DEFAULT_DATA_DIR / "monitor_audit.lock"
_APPLICATION_ID = 0x44534D31  # DSM1: do not adopt an unrelated SQLite database.
_TZ = timezone(timedelta(hours=8))
_REDACTED = "[REDACTED]"
_INDEX_FIELDS = (
    "attempt_id", "run_id", "source", "model", "request_kind", "started_at", "status",
)
_IDENTITY_FIELDS = frozenset((*_INDEX_FIELDS[:-1], "sample_id", "attempt_number",
                              "session_id", "request_sha256"))


def _scrub(value):
    """Remove credentials defensively, without altering ordinary response data."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = "".join(c for c in str(key).lower() if c.isalnum())
            secret = normalized.endswith("apikey") or normalized in {
                "authorization", "proxyauthorization", "accesstoken", "refreshtoken",
            }
            result[key] = _REDACTED if secret else _scrub(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_scrub(item) for item in value]
    return value


def _encode(document):
    return json.dumps(_scrub(document), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _decode(blob):
    return json.loads(zlib.decompress(blob).decode("utf-8"))


def _time_key(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Request timestamps must include a timezone offset")
    return stamp.astimezone(_TZ).isoformat(timespec="microseconds")


def _indexed(record):
    values = []
    for field in _INDEX_FIELDS:
        value = record.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Request record requires nonempty string {field!r}")
        values.append(_time_key(value) if field == "started_at" else value)
    return values


class RequestStore:
    def __init__(self, path=DEFAULT_REQUEST_DB):
        self.path = Path(path)

    @staticmethod
    def _check_schema(connection):
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        application = connection.execute("PRAGMA application_id").fetchone()[0]
        if version != SCHEMA_VERSION or application != _APPLICATION_ID:
            raise RuntimeError(f"Unsupported request database schema/application: {version}/{application}")

    def _write_connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            connection.execute("PRAGMA busy_timeout=30000")
            # Validate before changing persistent settings on an existing database.
            # Keep these reads in one snapshot while another process initializes.
            connection.execute("BEGIN")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            application = connection.execute("PRAGMA application_id").fetchone()[0]
            if (version, application) != (0, 0):
                self._check_schema(connection)
            elif connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone():
                raise RuntimeError("Refusing to adopt an unrelated SQLite database")
            connection.commit()
            # Initial simultaneous openers can contend while switching journal
            # modes; SQLite does not consistently apply busy_timeout to this
            # PRAGMA. Existing WAL databases need no journal-mode mutation.
            deadline = time.monotonic() + 30
            while True:
                try:
                    mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
                    if mode.lower() != "wal":
                        connection.execute("PRAGMA journal_mode=WAL")
                    break
                except sqlite3.OperationalError as error:
                    code = getattr(error, "sqlite_errorcode", 0) & 0xFF
                    if code not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                connection.execute("""CREATE TABLE request_templates (
                    request_sha256 TEXT PRIMARY KEY,
                    document BLOB NOT NULL
                )""")
                connection.execute("""CREATE TABLE request_attempts (
                    attempt_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    model TEXT NOT NULL,
                    request_kind TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_sha256 TEXT NOT NULL REFERENCES request_templates(request_sha256),
                    document BLOB NOT NULL
                )""")
                for field in ("run_id", "source", "model", "request_kind", "status"):
                    connection.execute(f"CREATE INDEX attempts_{field}_time ON request_attempts({field}, started_at)")
                connection.execute("CREATE INDEX attempts_time ON request_attempts(started_at, attempt_id)")
                connection.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            else:
                self._check_schema(connection)
            connection.commit()
            return connection
        except BaseException:
            connection.close()
            raise

    def _read_connection(self):
        if not self.path.exists():
            return None
        connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True,
                                     timeout=30, isolation_level=None)
        try:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("PRAGMA busy_timeout=30000")
            self._check_schema(connection)
            return connection
        except BaseException:
            connection.close()
            raise

    def start_attempt(self, record, template):
        """Commit the start marker and deduplicated body before sending a request."""
        if record.get("status") != "started":
            raise ValueError("New attempt status must be 'started'")
        indexed = _indexed(record)
        request_hash = record.get("request_sha256")
        if not isinstance(request_hash, str) or not request_hash:
            raise ValueError("Request record requires request_sha256")
        record_bytes, template_bytes = _encode(record), _encode(template)
        connection = self._write_connection()
        try:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute("SELECT document FROM request_templates WHERE request_sha256=?",
                                          (request_hash,)).fetchone()
            if previous is not None and zlib.decompress(previous[0]) != template_bytes:
                raise ValueError(f"Different request templates share hash {request_hash!r}")
            if previous is None:
                connection.execute("INSERT INTO request_templates VALUES (?, ?)",
                                   (request_hash, zlib.compress(template_bytes)))
            connection.execute("INSERT INTO request_attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                               (*indexed, request_hash, zlib.compress(record_bytes)))
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def finish_attempt(self, attempt_id, updates):
        """Atomically merge response/error evidence into the corresponding start."""
        connection = self._write_connection()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT document FROM request_attempts WHERE attempt_id=?",
                                     (attempt_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown request attempt {attempt_id!r}")
            record = _decode(row[0])
            for key in _IDENTITY_FIELDS.intersection(updates):
                if updates[key] != record.get(key):
                    raise ValueError(f"Cannot change request identity field {key!r}")
            record.update(_scrub(updates))
            indexed = _indexed(record)
            document = zlib.compress(_encode(record))
            connection.execute("""UPDATE request_attempts SET
                run_id=?, source=?, model=?, request_kind=?, started_at=?, status=?, document=?
                WHERE attempt_id=?""", (*indexed[1:], document, attempt_id))
            connection.commit()
            return record
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def annotate_signature(self, attempt_id, signature_id, signature_is_new, signature_state_file=None):
        updates = {"signature_id": signature_id, "signature_is_new": signature_is_new}
        if signature_state_file is not None:
            updates["signature_state_file"] = str(signature_state_file)
        return self.finish_attempt(attempt_id, updates)

    def _get(self, table, key, value):
        connection = self._read_connection()
        if connection is None:
            return None
        try:
            row = connection.execute(f"SELECT document FROM {table} WHERE {key}=?", (value,)).fetchone()
            return None if row is None else _decode(row[0])
        finally:
            connection.close()

    def get_attempt(self, attempt_id):
        return self._get("request_attempts", "attempt_id", attempt_id)

    def get_template(self, request_hash):
        return self._get("request_templates", "request_sha256", request_hash)

    def iter_attempts(self, run_id=None, source=None, model=None, request_kind=None,
                      since=None, until=None, limit=None):
        conditions, arguments = [], []
        for field, value in (("run_id", run_id), ("source", source), ("model", model),
                             ("request_kind", request_kind)):
            if value is not None:
                conditions.append(f"{field}=?")
                arguments.append(value)
        for operator, value in ((">=", since), ("<", until)):
            if value is not None:
                conditions.append(f"started_at {operator} ?")
                arguments.append(_time_key(value))
        sql = "SELECT document FROM request_attempts"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY started_at, attempt_id"
        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
                raise ValueError("limit must be a nonnegative integer")
            sql += " LIMIT ?"
            arguments.append(limit)
        connection = self._read_connection()
        if connection is None:
            return
        try:
            for row in connection.execute(sql, arguments):
                yield _decode(row[0])
        finally:
            connection.close()


def atomic_write_json(path, document):
    """Replace state only after valid JSON is completely written and fsynced."""
    destination = Path(path)
    payload = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                             dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        if os.name != "nt":
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class MonitorAlreadyRunning(RuntimeError):
    """Another monitor owns the state registry's write lock."""


@contextmanager
def monitor_lock(path=DEFAULT_MONITOR_LOCK):
    """Nonblocking process lock for the entire monitor state read/update cycle.

    The probe and forensic readers need no lock. The lock file is deliberately
    retained: deleting it could let two processes lock different file objects at
    the same path. The OS releases ownership on close, including process death.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as handle:
        # Windows byte-range locks require a fixed position shared by all runs.
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise MonitorAlreadyRunning(f"Another monitor run holds {path}") from error
            raise
        # Closing this handle releases ownership even when the caller raises.
        yield
