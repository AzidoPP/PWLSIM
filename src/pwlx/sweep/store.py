"""Small dependency-free SQLite store for sweep points and quantities."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from collections.abc import Mapping

import numpy as np


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype), "shape": value.shape}
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, complex):
        return {"__complex__": [float(value.real), float(value.imag)]}
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (float, int, str, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return {"__float__": value.hex()}
        return value
    return repr(value)


def _restore(value):
    if isinstance(value, list):
        return [_restore(v) for v in value]
    if isinstance(value, dict):
        if "__complex__" in value:
            return complex(*value["__complex__"])
        if "__ndarray__" in value:
            return np.asarray(value["__ndarray__"], dtype=value.get("dtype"))
        if "__float__" in value:
            return float.fromhex(value["__float__"])
        return {k: _restore(v) for k, v in value.items()}
    return value


def canonical_point(point):
    """Return a stable point identifier and its canonical parameter JSON."""
    data = _jsonable(dict(sorted(point.items())))
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:32], encoded


def _table_name(kind):
    key = re.sub(r"[^A-Za-z0-9_]", "_", str(kind).lower()).strip("_") or "json"
    if key[0].isdigit():
        key = "k_" + key
    return "quantities_" + key


def _quantity_kind(value):
    if isinstance(value, Mapping):
        return "json"
    if isinstance(value, (str, bytes)):
        return "text"
    if np.isscalar(value):
        return "scalar"
    try:
        array = np.asarray(value)
    except Exception:
        return "json"
    return "scalar" if array.ndim == 0 else "vector"


class ResultStore:
    """Transactional SQLite persistence for resumable sweep execution.

    Every point has one latest status in ``points`` and every attempted solve is
    retained in ``attempts``.  Quantities are split into independently queryable
    ``quantities_<kind>`` tables.  A lane can write its own database and merge
    later without requiring a shared filesystem lock.
    """

    def __init__(self, path, *, provenance="", create=True):
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        if str(self.path) != ":memory:":
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=NORMAL")
        self.provenance = str(provenance)
        if create:
            self._create()

    def _create(self):
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS points (
                point_id TEXT PRIMARY KEY,
                parameters_json TEXT NOT NULL,
                kinds_json TEXT NOT NULL,
                status TEXT NOT NULL,
                provenance TEXT NOT NULL,
                duration_s REAL NOT NULL,
                warm_from TEXT,
                reason TEXT,
                mode_json TEXT,
                lane INTEGER,
                requested INTEGER NOT NULL,
                attempt INTEGER NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS attempts (
                point_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                provenance TEXT NOT NULL,
                duration_s REAL NOT NULL,
                warm_from TEXT,
                mode_json TEXT,
                lane INTEGER,
                requested INTEGER NOT NULL,
                PRIMARY KEY (point_id, attempt),
                FOREIGN KEY (point_id) REFERENCES points(point_id) ON DELETE CASCADE
            );
            """
        )
        self.connection.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)",
                                ("provenance", self.provenance))
        self.connection.commit()

    def close(self):
        if self.connection is not None:
            self.connection.commit()
            self.connection.close()
            self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _ensure_quantity_table(self, kind):
        table = _table_name(kind)
        self.connection.execute(
            f"""CREATE TABLE IF NOT EXISTS {table} (
                point_id TEXT NOT NULL,
                quantity TEXT NOT NULL,
                parameters_json TEXT NOT NULL,
                status TEXT NOT NULL,
                provenance TEXT NOT NULL,
                duration_s REAL NOT NULL,
                value_json TEXT,
                unit TEXT,
                PRIMARY KEY (point_id, quantity),
                FOREIGN KEY (point_id) REFERENCES points(point_id) ON DELETE CASCADE
            )""")
        return table

    def save(self, record, *, kinds=None, lane=None, attempt=None):
        """Persist a record and return its stable point id.

        ``record`` may be a sweep ``SweepRecord`` or any object exposing the
        documented fields ``point``, ``status``, ``quantities`` and timing.
        """
        point = dict(record.point)
        point_id, parameters_json = canonical_point(point)
        status = str(getattr(record, "status", "success"))
        provenance = str(getattr(record, "provenance", "") or self.provenance)
        duration = float(getattr(record, "duration_s", getattr(record, "duration", 0.0)) or 0.0)
        warm_from = getattr(record, "warm_from", None)
        reason = getattr(record, "reason", None)
        mode = getattr(record, "mode", None)
        mode_json = json.dumps(_jsonable(mode), sort_keys=True, separators=(",", ":")) if mode is not None else None
        lane = getattr(record, "lane", lane)
        requested = 1 if getattr(record, "requested", True) else 0
        attempt = int(getattr(record, "attempt", attempt if attempt is not None else 1))
        kinds_map = dict(kinds or getattr(record, "parameter_kinds", {}) or {})
        with self.connection:
            self.connection.execute(
                """INSERT INTO points(point_id,parameters_json,kinds_json,status,provenance,duration_s,
                   warm_from,reason,mode_json,lane,requested,attempt)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(point_id) DO UPDATE SET parameters_json=excluded.parameters_json,
                   kinds_json=excluded.kinds_json,status=excluded.status,provenance=excluded.provenance,
                   duration_s=excluded.duration_s,warm_from=excluded.warm_from,reason=excluded.reason,
                   mode_json=excluded.mode_json,lane=excluded.lane,requested=excluded.requested,
                   attempt=excluded.attempt,updated_at=CURRENT_TIMESTAMP""",
                (point_id, parameters_json, json.dumps(_jsonable(kinds_map), sort_keys=True), status,
                 provenance, duration, warm_from, reason, mode_json, lane, requested, attempt))
            self.connection.execute(
                """INSERT OR REPLACE INTO attempts(point_id,attempt,status,reason,provenance,duration_s,
                   warm_from,mode_json,lane,requested) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (point_id, attempt, status, reason, provenance, duration, warm_from, mode_json, lane, requested))
            quantities = getattr(record, "quantities", None) or {}
            if not isinstance(quantities, Mapping):
                quantities = {"value": quantities}
            units = getattr(record, "units", {}) or {}
            for name, value in quantities.items():
                kind = _quantity_kind(value)
                table = self._ensure_quantity_table(kind)
                encoded = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
                self.connection.execute(
                    f"""INSERT OR REPLACE INTO {table}
                    (point_id,quantity,parameters_json,status,provenance,duration_s,value_json,unit)
                    VALUES (?,?,?,?,?,?,?,?)""",
                    (point_id, str(name), parameters_json, status, provenance, duration,
                     encoded, str(units.get(name, ""))))
        return point_id

    def status(self, point):
        point_id, _ = canonical_point(point)
        row = self.connection.execute("SELECT * FROM points WHERE point_id=?", (point_id,)).fetchone()
        return None if row is None else dict(row)

    def attempts(self, point):
        point_id, _ = canonical_point(point)
        return [dict(row) for row in self.connection.execute(
            "SELECT * FROM attempts WHERE point_id=? ORDER BY attempt", (point_id,))]

    def records(self, *, status=None):
        query = "SELECT * FROM points"
        args = ()
        if status is not None:
            query += " WHERE status=?"
            args = (str(status),)
        query += " ORDER BY rowid"
        return [dict(row) for row in self.connection.execute(query, args)]

    def quantities(self, point):
        point_id, _ = canonical_point(point)
        result = {}
        tables = self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'quantities_%'").fetchall()
        for row in tables:
            for item in self.connection.execute(
                    f"SELECT quantity,value_json,unit FROM {row['name']} WHERE point_id=?", (point_id,)):
                result[item["quantity"]] = _restore(json.loads(item["value_json"]))
        return result

    def export_csv(self, path, *, status=None):
        rows = self.records(status=status)
        fields = {"point_id", "status", "provenance", "duration_s", "reason", "mode"}
        decoded = []
        for row in rows:
            params = _restore(json.loads(row["parameters_json"]))
            values = self.quantities(params)
            item = {"point_id": row["point_id"], "status": row["status"],
                    "provenance": row["provenance"], "duration_s": row["duration_s"],
                    "reason": row["reason"] or "", "mode": row["mode_json"] or ""}
            item.update(params)
            item.update({name: json.dumps(_jsonable(value), separators=(",", ":"))
                         if not np.isscalar(value) or isinstance(value, (str, bytes)) else value
                         for name, value in values.items()})
            fields.update(item)
            decoded.append(item)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                             newline="", encoding="utf-8") as stream:
                scratch = stream.name
                writer = csv.DictWriter(stream, fieldnames=sorted(fields), extrasaction="ignore")
                writer.writeheader()
                writer.writerows(decoded)
            os.replace(scratch, path)
        finally:
            if scratch is not None:
                Path(scratch).unlink(missing_ok=True)
        return path

    def merge(self, sources, *, require_provenance=True):
        """Merge lane databases, retaining all attempts and latest point state."""
        if isinstance(sources, (str, os.PathLike)):
            sources = (sources,)
        for source in sources:
            with ResultStore(source, create=False) as other:
                source_provenance = other.connection.execute(
                    "SELECT value FROM metadata WHERE key='provenance'").fetchone()
                if (require_provenance and source_provenance is not None and self.provenance and
                        source_provenance[0] != self.provenance):
                    raise ValueError("cannot merge stores with different provenance stamps")
                for row in other.records():
                    point = _restore(json.loads(row["parameters_json"]))
                    class Row:
                        pass
                    attempts = other.attempts(point)
                    if not attempts:
                        attempts = [{"attempt": row["attempt"], "status": row["status"],
                                     "reason": row["reason"], "duration_s": row["duration_s"],
                                     "warm_from": row["warm_from"], "mode_json": row["mode_json"],
                                     "lane": row["lane"], "requested": row["requested"]}]
                    for attempt in attempts:
                        item = Row()
                        item.point = point
                        item.status = attempt["status"]
                        item.reason = attempt["reason"]
                        item.duration_s = attempt["duration_s"]
                        item.warm_from = attempt["warm_from"]
                        item.mode = (_restore(json.loads(attempt["mode_json"]))
                                     if attempt["mode_json"] else None)
                        item.provenance = attempt["provenance"]
                        item.requested = bool(attempt["requested"])
                        item.quantities = (other.quantities(point)
                                           if attempt["attempt"] == row["attempt"] else {})
                        self.save(item, attempt=attempt["attempt"], lane=attempt["lane"])
        return self

    def __len__(self):
        return int(self.connection.execute("SELECT COUNT(*) FROM points").fetchone()[0])


__all__ = ["ResultStore", "canonical_point"]
