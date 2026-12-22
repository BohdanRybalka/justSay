"""Transcript history — SQLite store at ``<output_dir>/history.db``.

One shared sqlite3 connection per database path, every access serialised
through the module-level ``_lock``; ``search``, ``words`` and ``vector_store``
read ``entries`` through ``_ensure_conn_locked`` under that same lock (ADR 072).
DDL, column lists and migrations live in ``schema.py``, moving the file in
``relocation.py``. The output directory is pushed in by ``bootstrap`` or by
``relocation.relocate``: this module never imports ``user_settings``.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Literal, NamedTuple

import sqlite_vec
from pydantic import BaseModel, ConfigDict, Field

from app.core.app_paths import resolve_app_data_root
from app.transcripts import schema

log = logging.getLogger(__name__)

EntrySource = Literal["dictation", "file", "meeting"]
MeetingSide = Literal["you", "others"]

HISTORY_FILENAME = "history.db"
STATS_TTL_SECONDS = 5.0
HISTORY_LIMIT_MAX = 200

CURSOR_TS_MIN = -(2**63)
CURSOR_TS_MAX = 2**63 - 1
ROW_VALUE_MIN_SQLITE_VERSION = (3, 15)

_lock = threading.Lock()
_output_dir: Path | None = None
_conn: sqlite3.Connection | None = None
_page_total_cache: tuple[float, int, sqlite3.Connection, int] | None = None
_derived_generation = 0

_vec_available: bool = False
_vec_load_warned = False


class MeetingTurn(NamedTuple):
    """What one side of a meeting said without a long pause, by seconds into the recording."""

    side: MeetingSide
    start_seconds: float
    end_seconds: float
    text: str


class HistoryEntry(BaseModel):
    """One stored transcript as the app reads it.

    ``timestamp`` is ``None`` for a row whose recording time could not be
    recovered (``schema.UNKNOWN_TS``); the rest of such a row is intact.
    """

    id: str
    timestamp: str | None
    language: str
    text: str
    duration_ms: int
    model_name: str | None = None
    tokens_used: int | None = None
    audio_duration_seconds: float | None = None
    word_count: int | None = None
    source: EntrySource = "dictation"
    source_name: str | None = None
    starred: bool = False


class HistoryFilter(BaseModel):
    """Which rows a History read keeps: one ``source`` (``None`` keeps every kind),
    and only starred rows when ``starred``. The two combine.

    ``conditions`` reads its value from the named parameter ``:source``.
    """

    model_config = ConfigDict(frozen=True)

    source: EntrySource | None = None
    starred: bool = False

    def conditions(self, alias: str = "") -> list[str]:
        prefix = f"{alias}." if alias else ""
        return [
            condition
            for condition, wanted in (
                (f"{prefix}source = :source", self.source is not None),
                (f"{prefix}starred = 1", self.starred),
            )
            if wanted
        ]

    def keeps(self, entry: HistoryEntry) -> bool:
        return (self.source is None or entry.source == self.source) and (
            entry.starred or not self.starred
        )


EVERY_ENTRY = HistoryFilter()


class HistoryCursor(BaseModel):
    """A position in the total order ``(ts DESC, id DESC)``, minted by the server.

    ``id`` is the tiebreaker that makes the ordering total (ADR 053). ``ts`` is
    bounded on the model, so a cursor built out of range is a ``ValidationError``.
    """

    ts: int = Field(ge=CURSOR_TS_MIN, le=CURSOR_TS_MAX)
    id: str


class HistoryDay(BaseModel):
    """One local day's totals, counted over every row of that day, not the page's.

    ``date`` is ``YYYY-MM-DD`` in the machine's time zone; ``None`` gathers the
    rows whose recording time is unknown.
    """

    date: str | None
    recordings: int
    words: int


class HistoryPage(BaseModel):
    """One page, the total it is a page of, where the next one starts, its days.

    ``next_cursor`` is ``None`` on the last page and on a newer-rows read.
    ``newest_cursor`` is the position of the newest row in ``entries``, the one
    a later newer-rows read asks after. ``days`` covers every day in ``entries``.
    """

    entries: list[HistoryEntry]
    total: int
    next_cursor: HistoryCursor | None = None
    newest_cursor: HistoryCursor | None = None
    days: list[HistoryDay] = []


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open a connection with the canonical PRAGMAs.

    ``timeout=0.2`` maps to PRAGMA busy_timeout = 200 ms; ``isolation_level=None``
    means every mutating function MUST issue an explicit BEGIN/COMMIT.
    """
    conn = sqlite3.connect(
        db_path,
        timeout=0.2,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.execute("PRAGMA journal_mode = DELETE")
    conn.execute("PRAGMA synchronous = FULL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row

    global _vec_available, _vec_load_warned
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        _vec_available = True
    except Exception as e:
        _vec_available = False
        if not _vec_load_warned:
            log.warning("sqlite-vec extension failed to load — semantic search disabled: %s", e)
            _vec_load_warned = True

    return conn


def _resolve_output_dir() -> Path:
    """`_output_dir` if `bootstrap()`/`relocation.relocate()` has already set one, else a
    lazy fallback resolved fresh on every call -- never cached at import time
    (ADR 014)."""
    return _output_dir if _output_dir is not None else resolve_app_data_root()


def history_path() -> Path:
    """Lock-free read of the current history.db path."""
    return _resolve_output_dir() / HISTORY_FILENAME


def bootstrap(target: Path) -> None:
    """Lifespan helper: open the SQLite connection at ``<target>/history.db``.

    Leaves no connection behind when it fails, and keeps ``_output_dir``, so
    ``_ensure_conn_locked`` re-opens at ``target`` on the first request for it.
    """
    global _output_dir, _conn
    with _lock:
        _close_conn_locked()
        _output_dir = target
        invalidate_derived_caches_locked()
        target.mkdir(parents=True, exist_ok=True)
        _conn = _connect(target / HISTORY_FILENAME)
        try:
            schema._init_schema(_conn)
        except Exception:
            _close_conn_locked()
            raise


def adopt_store_locked(directory: Path, conn: sqlite3.Connection | None = None) -> None:
    """Point the store at ``directory``, adopting ``conn`` as its connection.

    Caller MUST hold ``_lock`` and ``directory`` MUST exist. ``conn`` MUST be open
    on that directory's history file; ``None`` opens and migrates one there.
    Raises ``OSError``, ``sqlite3.Error`` or ``ValueError``, and such a failure
    moves neither half and closes only a connection this call opened.
    """
    global _output_dir, _conn, _page_total_cache
    adopted = _connect(directory / HISTORY_FILENAME) if conn is None else conn
    try:
        _require_store_file(adopted, directory)
        if conn is None:
            schema._init_schema(adopted)
    except Exception:
        if conn is None:
            _close_quietly(adopted)
        raise
    previous = _conn
    _conn = adopted
    if previous is not None and previous is not adopted:
        _close_quietly(previous)
    _page_total_cache = None
    invalidate_derived_caches_locked()
    _output_dir = directory


def _require_store_file(conn: sqlite3.Connection, directory: Path) -> None:
    """Raises ``ValueError`` unless ``conn`` is attached to ``directory``'s store file.

    Compares the file ``conn``'s ``main`` database is attached to against
    ``directory``'s history file, both resolved and case-normalised the way the
    running platform compares paths. A connection carrying no ``main`` database
    raises by name rather than escaping as ``StopIteration``.
    """
    rows = conn.execute("PRAGMA database_list").fetchall()
    main = next((row[2] for row in rows if row[1] == "main"), None)
    if main is None:
        raise ValueError(f"connection {conn!r} has no main database")
    attached = Path(main)
    expected = directory / HISTORY_FILENAME
    if os.path.normcase(str(attached.resolve())) != os.path.normcase(str(expected.resolve())):
        raise ValueError(f"connection is open on {attached}, not on {expected}")


def _iso_to_epoch_ms(ts: str) -> int:
    """Parse ISO 8601 (Python 3.10-safe via Z→+00:00 shim) → unix epoch ms."""
    return int(round(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000))


def _epoch_ms_to_iso(ms: int) -> str | None:
    """The stored ``ts`` as ISO 8601, or ``None`` when there is no date to show.

    Anything outside ``UNKNOWN_TS < ts <= schema.STORED_TS_MAX``, and any value
    that is not an ``int``, answers ``None`` rather than raising: the row keeps its
    place and renders a dash.
    """
    if not isinstance(ms, int) or not schema.UNKNOWN_TS < ms <= schema.STORED_TS_MAX:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()



def save_entry(
    text: str,
    duration_ms: int,
    language: str = "uk",
    model_name: str | None = None,
    tokens_used: int | None = None,
    audio_duration_seconds: float | None = None,
    word_count: int | None = None,
    source: EntrySource = "dictation",
    source_name: str | None = None,
    raw_text: str | None = None,
    turns: Sequence[MeetingTurn] = (),
) -> HistoryEntry:
    """Append a new entry: ``text`` is what the user got, ``raw_text`` the transcript before
    cleanup, ``text`` itself when omitted.

    ``source_name`` is stored as its last path component, cut to
    ``schema.SOURCE_NAME_MAX`` characters; blank is stored as ``None``. ``turns`` go with it.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    entry = HistoryEntry(
        id=uuid.uuid4().hex[:12],
        timestamp=timestamp,
        language=language,
        text=text,
        duration_ms=duration_ms,
        model_name=model_name,
        tokens_used=tokens_used,
        audio_duration_seconds=audio_duration_seconds,
        word_count=word_count,
        source=source,
        source_name=_stored_source_name(source_name),
    )
    ts_ms = _iso_to_epoch_ms(timestamp)

    with _lock:
        conn = _ensure_conn_locked()
        conn.execute("BEGIN")
        try:
            conn.execute(
                f"INSERT INTO entries({schema.columns_sql(schema.ENTRY_COLUMNS)}) "
                f"VALUES ({', '.join(':' + name for name in schema.ENTRY_COLUMNS)})",
                {
                    "id": entry.id,
                    "ts": ts_ms,
                    "language": entry.language,
                    "raw_text": entry.text if raw_text is None else raw_text,
                    "cleaned_text": entry.text,
                    "duration_ms": entry.duration_ms,
                    "audio_duration_seconds": entry.audio_duration_seconds,
                    "word_count": entry.word_count,
                    "model_name": entry.model_name,
                    "tokens_used": entry.tokens_used,
                    "source": entry.source,
                    "source_name": entry.source_name,
                    "starred": int(entry.starred),
                },
            )
            conn.executemany(
                "INSERT INTO meeting_turns VALUES (?, ?, ?, ?, ?, ?)",
                [(entry.id, position, *turn) for position, turn in enumerate(turns)],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        invalidate_derived_caches_locked()

    return entry


def _stored_source_name(name: str | None) -> str | None:
    base = PureWindowsPath(name).name.strip() if name else ""
    return base[: schema.SOURCE_NAME_MAX] or None


def _clamp_limit(limit: int) -> int:
    """``get_page``'s own bound, applied before the router's is trusted.

    ``words.top_words`` and ``search.search_history`` clamp against their own
    maxima: a FastAPI signature is not a bound, and ``LIMIT -1`` reads every row.
    """
    return max(1, min(int(limit), HISTORY_LIMIT_MAX))


_BEFORE_CURSOR = "(ts, id) < (:before_ts, :before_id)"
_AFTER_CURSOR = "(ts, id) > (:after_ts, :after_id)"
_CURSOR_PAGE_WHERE = f"WHERE {_BEFORE_CURSOR} "
_CURSOR_PAGE_ORDER = "ORDER BY ts DESC, id DESC LIMIT :row_limit"
_NEWER_PAGE_ORDER = "ORDER BY ts ASC, id ASC LIMIT :row_limit"
_LOCAL_DAY = "date(ts / 1000, 'unixepoch', 'localtime')"
_KNOWN_TS = f"ts > {schema.UNKNOWN_TS} AND ts <= {schema.STORED_TS_MAX}"


def _where(*conditions: str | None) -> str:
    kept = [condition for condition in conditions if condition]
    return f"WHERE {' AND '.join(kept)} " if kept else ""


def _entries_locked(
    conn: sqlite3.Connection, limit: int, before: HistoryCursor | None, shown: HistoryFilter
) -> list[sqlite3.Row]:
    """Caller MUST hold ``_lock``. Newest first, at most ``limit`` rows returned.

    "Is there another page" is ``_has_more_locked``'s separate key-only question
    (ADR 055). Needs SQLite >= ``ROW_VALUE_MIN_SQLITE_VERSION`` for the row value.
    """
    where = _where(_BEFORE_CURSOR if before is not None else None, *shown.conditions())
    params: dict[str, object] = {"row_limit": limit, "source": shown.source}
    if before is not None:
        params["before_ts"] = before.ts
        params["before_id"] = before.id
    return conn.execute(
        f"SELECT {schema.columns_sql(schema.ENTRY_READ_COLUMNS)} FROM entries "
        f"{where}{_CURSOR_PAGE_ORDER}",
        params,
    ).fetchall()


def _newer_entries_locked(
    conn: sqlite3.Connection, limit: int, after: HistoryCursor, shown: HistoryFilter
) -> list[sqlite3.Row]:
    """Caller MUST hold ``_lock``. Rows strictly newer than ``after``, oldest first."""
    return conn.execute(
        f"SELECT {schema.columns_sql(schema.ENTRY_READ_COLUMNS)} FROM entries "
        f"{_where(_AFTER_CURSOR, *shown.conditions())}{_NEWER_PAGE_ORDER}",
        {"after_ts": after.ts, "after_id": after.id, "row_limit": limit, "source": shown.source},
    ).fetchall()


def _has_known_ts(ts: object) -> bool:
    return isinstance(ts, int) and schema.UNKNOWN_TS < ts <= schema.STORED_TS_MAX


def _days_locked(
    conn: sqlite3.Connection, rows: list[sqlite3.Row], shown: HistoryFilter
) -> list[HistoryDay]:
    """Caller MUST hold ``_lock``. Whole-day totals for every local day in ``rows``.

    ``rows`` is contiguous in ``(ts, id)`` order among the rows ``shown``
    keeps, so every kept row between the start of its oldest day and the end of
    its newest belongs to one of its own days, and only kept rows are counted.
    """
    kept = shown.conditions()
    known = [row["ts"] for row in rows if _has_known_ts(row["ts"])]
    days: list[HistoryDay] = []
    if known:
        start, end = conn.execute(
            "SELECT CAST(strftime('%s', date(:oldest / 1000, 'unixepoch', 'localtime'), "
            "'utc') AS INTEGER) * 1000, "
            "CAST(strftime('%s', date(:newest / 1000, 'unixepoch', 'localtime'), "
            "'+1 day', 'utc') AS INTEGER) * 1000",
            {"oldest": min(known), "newest": max(known)},
        ).fetchone()
        days = [
            HistoryDay(date=day, recordings=recordings, words=words)
            for day, recordings, words in conn.execute(
                f"SELECT {_LOCAL_DAY} AS day, COUNT(*), COALESCE(SUM(word_count), 0) "
                f"FROM entries {_where('ts >= :start AND ts < :end', *kept)}"
                "GROUP BY day ORDER BY day DESC",
                {
                    "start": max(start, schema.UNKNOWN_TS + 1),
                    "end": min(end, schema.STORED_TS_MAX + 1),
                    "source": shown.source,
                },
            ).fetchall()
        ]
    if len(known) < len(rows):
        recordings, words = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(word_count), 0) FROM entries "
            f"{_where(f'NOT ({_KNOWN_TS})', *kept)}",
            {"source": shown.source},
        ).fetchone()
        days.append(HistoryDay(date=None, recordings=recordings, words=words))
    return days


def _has_more_locked(
    conn: sqlite3.Connection, after_ts: int, after_id: str, shown: HistoryFilter
) -> bool:
    """Caller MUST hold ``_lock``. Whether a kept row exists strictly after that position.

    Takes primitives, so no ``HistoryCursor`` is built until the answer is yes. Unfiltered,
    it selects no transcript column, so ``entries_ts_id_idx`` answers without a row.
    """
    where = _where(_BEFORE_CURSOR, *shown.conditions())
    return (
        conn.execute(
            f"SELECT 1 FROM entries {where}{_CURSOR_PAGE_ORDER}",
            {"before_ts": after_ts, "before_id": after_id, "row_limit": 1, "source": shown.source},
        ).fetchone()
        is not None
    )


_CURSOR_SEEK_PLAN_SHAPES = (
    ("page read", "id, cleaned_text", False),
    ("has-more probe", "1", True),
)


def cursor_seek_plan_failure() -> str | None:
    """Whether the SQLite actually loaded plans the cursored read as a seek.

    ``None`` when it does; otherwise a message naming every statement shape that
    failed and every condition it failed. Run by ``vector_store.selftest``.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE entries "
            "(id TEXT PRIMARY KEY, ts INTEGER NOT NULL, cleaned_text TEXT NOT NULL)"
        )
        conn.executescript(schema._REPLACE_TS_INDEX_WITH_TS_ID_INDEX)
        plans = [
            (
                shape,
                requires_covering,
                " ".join(
                    str(row[3])
                    for row in conn.execute(
                        f"EXPLAIN QUERY PLAN SELECT {projection} FROM entries "
                        f"{_CURSOR_PAGE_WHERE}{_CURSOR_PAGE_ORDER}",
                        {"before_ts": 0, "before_id": "", "row_limit": 1},
                    ).fetchall()
                ),
            )
            for shape, projection, requires_covering in _CURSOR_SEEK_PLAN_SHAPES
        ]
    finally:
        conn.close()
    failures: list[str] = []
    for shape, requires_covering, plan in plans:
        reasons: list[str] = []
        if "SEARCH" not in plan or "entries_ts_id_idx" not in plan:
            reasons.append("does not seek entries_ts_id_idx")
        if "SCAN entries" in plan:
            reasons.append("walks the entries table")
        if "TEMP B-TREE" in plan.upper():
            reasons.append("sorts the result afterwards")
        if requires_covering and "COVERING INDEX" not in plan.upper():
            reasons.append("reaches the entries table instead of answering from the index")
        if reasons:
            failures.append(
                f"SQLite {sqlite3.sqlite_version} {', and '.join(reasons)} for the "
                f"cursored history {shape}: {plan}"
            )
    return "; ".join(failures) if failures else None


def _count_locked(conn: sqlite3.Connection) -> int:
    """Caller MUST hold ``_lock``. The row count, memoised until it can have changed.

    Reads and *rewrites* ``_page_total_cache``, keyed on age, derived generation
    and connection identity, all three of which must hold for a hit (ADR 055).
    """
    global _page_total_cache
    cached = _page_total_cache
    if (
        cached is not None
        and (time.monotonic() - cached[0]) < STATS_TTL_SECONDS
        and cached[1] == _derived_generation
        and cached[2] is conn
    ):
        return cached[3]
    total = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
    _page_total_cache = (time.monotonic(), _derived_generation, conn, total)
    return total


def _filtered_count_locked(conn: sqlite3.Connection, shown: HistoryFilter) -> int:
    """Caller MUST hold ``_lock``. How many rows ``shown`` keeps, counted afresh."""
    return conn.execute(
        f"SELECT COUNT(*) FROM entries {_where(*shown.conditions())}", {"source": shown.source}
    ).fetchone()[0]


def get_page(
    limit: int = 50,
    before: HistoryCursor | None = None,
    after: HistoryCursor | None = None,
    shown: HistoryFilter = EVERY_ENTRY,
) -> HistoryPage:
    """The page past ``before`` (older) or ``after`` (newer, oldest first), and its context.

    ``shown`` narrows rows, days and total to the rows it keeps. One acquisition of
    ``_lock`` covers every read; the unfiltered total may be up to ``STATS_TTL_SECONDS``
    behind (ADR 055).
    """
    clamped_limit = _clamp_limit(limit)
    with _lock:
        conn = _ensure_conn_locked()
        next_cursor: HistoryCursor | None = None
        if after is not None:
            rows = _newer_entries_locked(conn, clamped_limit, after, shown)
            newest = rows[-1] if rows else None
        else:
            rows = _entries_locked(conn, clamped_limit, before, shown)
            newest = rows[0] if rows else None
            if len(rows) == clamped_limit and _has_more_locked(
                conn, rows[-1]["ts"], rows[-1]["id"], shown
            ):
                next_cursor = HistoryCursor(ts=rows[-1]["ts"], id=rows[-1]["id"])
        days = _days_locked(conn, rows, shown)
        total = _count_locked(conn) if shown == EVERY_ENTRY else _filtered_count_locked(conn, shown)
    return HistoryPage(
        entries=[_row_to_entry(r) for r in rows],
        total=total,
        next_cursor=next_cursor,
        newest_cursor=None if newest is None else HistoryCursor(ts=newest["ts"], id=newest["id"]),
        days=days,
    )


def processing_speeds(model_name: str, limit: int) -> list[float]:
    """Audio seconds per millisecond of work for the newest ``limit`` rows ``model_name`` wrote.

    Rows without a measured audio length or work time are skipped, newest first.
    """
    with _lock:
        conn = _ensure_conn_locked()
        rows = conn.execute(
            "SELECT audio_duration_seconds / duration_ms FROM entries "
            "WHERE model_name = ? AND audio_duration_seconds > 0 AND duration_ms > 0 "
            "ORDER BY ts DESC, id DESC LIMIT ?",
            (model_name, _clamp_limit(limit)),
        ).fetchall()
    return [row[0] for row in rows]


def set_starred(entry_id: str, starred: bool) -> bool:
    """Stars or unstars one entry; ``False`` when no entry has that id.

    No derived cache counts stars, so none is invalidated.
    """
    with _lock:
        conn = _ensure_conn_locked()
        conn.execute("BEGIN")
        try:
            cursor = conn.execute(
                "UPDATE entries SET starred = ? WHERE id = ?", (int(starred), entry_id)
            )
            found = cursor.rowcount > 0
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return found


def has_entry(entry_id: str) -> bool:
    with _lock:
        row = _ensure_conn_locked().execute("SELECT 1 FROM entries WHERE id = ?", (entry_id,))
        return row.fetchone() is not None


def delete_entry(entry_id: str) -> bool:
    with _lock:
        conn = _ensure_conn_locked()
        conn.execute("BEGIN")
        try:
            cursor = conn.execute("DELETE FROM entries WHERE id = ?", (entry_id,))
            deleted = cursor.rowcount > 0
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        if deleted:
            invalidate_derived_caches_locked()

    return deleted


def clear_all() -> int:
    """Deletes every entry and returns how many rows the DELETE actually removed.

    The number comes from the statement itself rather than from a count taken
    beforehand, which may be served from the memoised total (ADR 055).
    """
    with _lock:
        conn = _ensure_conn_locked()
        conn.execute("BEGIN")
        try:
            count = conn.execute("DELETE FROM entries").rowcount
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        invalidate_derived_caches_locked()

    return count


def invalidate_derived_caches_locked() -> None:
    """Drop every cache derived from ``entries``. Caller MUST hold ``_lock``.

    Bumps ``derived_generation_locked``; the page-total, insights and word-frequency
    caches read that counter, so the bump is the invalidation.
    """
    global _derived_generation
    _derived_generation += 1


def derived_generation_locked() -> int:
    """The counter ``invalidate_derived_caches_locked`` bumps. Caller MUST hold ``_lock``."""
    return _derived_generation


def _row_to_entry(row: sqlite3.Row) -> HistoryEntry:
    return HistoryEntry(
        id=row["id"],
        timestamp=_epoch_ms_to_iso(row["ts"]),
        language=row["language"],
        text=row["cleaned_text"],
        duration_ms=row["duration_ms"],
        audio_duration_seconds=row["audio_duration_seconds"],
        word_count=row["word_count"],
        model_name=row["model_name"],
        tokens_used=row["tokens_used"],
        source=row["source"],
        source_name=row["source_name"],
        starred=bool(row["starred"]),
    )


def _ensure_conn_locked() -> sqlite3.Connection:
    """Caller MUST hold ``_lock``. Lazy-opens the connection on demand
    (covers the case where the output directory was set but ``bootstrap``
    was not called)."""
    global _conn
    if _conn is None:
        _conn = _connect(_resolve_output_dir() / HISTORY_FILENAME)
        schema._init_schema(_conn)
    return _conn


def _reopen_conn_locked(directory: Path) -> None:
    """Reopen the connection against the history file in ``directory``.

    Caller MUST hold ``_lock``. Closes, connects, applies the schema, invalidates
    the derived caches. ``_output_dir`` is left alone (ADR 014) for the caller.
    """
    global _conn
    _close_conn_locked()
    _conn = _connect(directory / HISTORY_FILENAME)
    schema._init_schema(_conn)
    invalidate_derived_caches_locked()


def _close_conn_locked() -> None:
    """Caller MUST hold ``_lock``. Closes the connection and drops the page total.

    Dropping ``_page_total_cache`` releases the strong reference that would
    otherwise retain a closed connection for the life of the process.
    """
    global _conn, _page_total_cache
    _page_total_cache = None
    if _conn is not None:
        _close_quietly(_conn)
        _conn = None


def _close_quietly(conn: sqlite3.Connection) -> None:
    """Close ``conn``, swallowing the error a broken or already-closed handle raises."""
    try:
        conn.close()
    except sqlite3.Error:
        pass
